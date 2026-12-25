"""Train a MobileNetV2 head, select the threshold and export/test ONNX."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .common import INPUT_SIZE, confusion, crop_rgb, load_rgb, manifest, model_input, session_for


class Classifier(nn.Module):
    def __init__(self, weights=None, pretrained=True):
        super().__init__()
        self.net = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT if pretrained and weights is None else None)
        if weights is not None:
            self.net.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.net.requires_grad_(False)
        self.net.classifier[1] = nn.Linear(self.net.last_channel, 2)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        self.register_buffer('scale', 1 / (255 * std))
        self.register_buffer('bias', -mean / std)

    def features(self, rgb):
        normalized = rgb * self.scale + self.bias
        return self.net.features(normalized).mean(dim=(2, 3))

    def forward(self, rgb):
        return self.net.classifier(self.features(rgb))


def schedule(rows, epochs, seed, cap):
    healthy = [i for i, row in enumerate(rows) if row['label'] == '0']
    by_source = defaultdict(list)
    for i, row in enumerate(rows):
        if row['label'] == '1':
            by_source[row['source_label']].append(i)
    if len(by_source) != 9 or len(healthy) < 9:
        raise ValueError('balanced training needs healthy images and all nine unhealthy sources')
    rng = np.random.default_rng(seed)
    count = min(len(healthy), cap) if cap else len(healthy)
    if count < 9:
        raise ValueError('per-class cap must be at least nine')
    schedules = []
    for _ in range(epochs):
        healthy_ids = rng.choice(healthy, count, replace=False)
        quotas = np.full(len(by_source), count // len(by_source))
        quotas[:count % len(quotas)] += 1
        unhealthy_ids = [rng.choice(ids, quota, replace=len(ids) < quota)
                         for ids, quota in zip(by_source.values(), quotas)]
        order = np.concatenate([healthy_ids, *unhealthy_ids])
        rng.shuffle(order)
        schedules.append(order)
    return schedules


def cached_features(model, rows, image_root, device, augment=False, seed=230):
    rng = np.random.default_rng(seed)
    chunks = []
    shape = (INPUT_SIZE, INPUT_SIZE)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            inputs = []
            for row in rows[start:start + 32]:
                crop = crop_rgb(load_rgb(image_root / row['image']))
                if augment:
                    crop = crop.resize(shape, Image.Resampling.BILINEAR)
                    crop = crop.rotate(float(rng.uniform(-10, 10)), Image.Resampling.BILINEAR,
                                       fillcolor=crop.getpixel((0, 0)))
                    if rng.random() < 0.5:
                        crop = crop.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                    crop = ImageEnhance.Brightness(crop).enhance(float(rng.uniform(0.90, 1.10)))
                inputs.append(model_input(crop))
            batch = torch.from_numpy(np.concatenate(inputs)).to(device=device, dtype=torch.float32)
            chunks.append(model.features(batch.contiguous(memory_format=torch.channels_last)).cpu())
            if start % 512 == 0:
                print(f'features {start}/{len(rows)}', flush=True)
    return torch.cat(chunks).clone()


def select_threshold(truth, scores):
    candidates = []
    for threshold in np.arange(5, 96) / 100:
        metrics = confusion(truth, scores >= threshold)
        candidates.append((metrics['macro_f1'], -abs(threshold - 0.50), float(threshold), metrics))
    _, _, threshold, metrics = max(candidates, key=lambda item: item[:3])
    return threshold, metrics


def verify_onnx(model, onnx_path, rows, image_root, threshold):
    session = session_for(onnx_path)
    max_delta = 0.0
    count = 0
    for label in ('0', '1'):
        selected = [row for row in rows if row['label'] == label][:8]
        for row in selected:
            batch = model_input(crop_rgb(load_rgb(image_root / row['image']))).astype(np.float32)
            with torch.inference_mode():
                original = model(torch.from_numpy(batch)).numpy()
            converted = session.run(['logits'], {'rgb': batch})[0]
            np.testing.assert_allclose(original, converted, rtol=1e-4, atol=1e-4)
            for pair in (original, converted):
                if not np.all(np.isfinite(pair)):
                    raise ValueError('non-finite logit')
            raw_score = lambda pair: float(torch.softmax(torch.from_numpy(pair), dim=1)[0, 1])
            if (raw_score(original) >= threshold) != (raw_score(converted) >= threshold):
                raise ValueError('ONNX label differs at the frozen threshold')
            max_delta = max(max_delta, float(np.max(np.abs(original - converted))))
            count += 1
    return dict(images=count, max_abs_logit_delta=max_delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=Path('data/tomato/manifest.csv'))
    parser.add_argument('--output', type=Path, default=Path('artifacts'))
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--seed', type=int, default=230)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--per-class-cap', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train = manifest(args.manifest, 'train')
    val = manifest(args.manifest, 'val')
    if args.epochs < 1 or args.batch < 1 or args.lr <= 0 or {row['label'] for row in val} != {'0', '1'}:
        parser.error('positive training options and both validation classes are required')
    schedules = schedule(train, args.epochs, args.seed, args.per_class_cap)
    used = sorted(set(np.concatenate(schedules).tolist()))
    source_to_cache = {source: cache for cache, source in enumerate(used)}
    model = Classifier(args.weights).to(device, memory_format=torch.channels_last)
    print(f'device={device}; train feature images={len(used)}; validation images={len(val)}', flush=True)
    x_train = cached_features(model, [train[i] for i in used], args.manifest.parent, device, True, args.seed)
    x_val = cached_features(model, val, args.manifest.parent, device)
    truth = np.array([int(row['label']) for row in val])
    y_train = torch.tensor([int(train[i]['label']) for i in used])
    head = model.net.classifier.cpu()
    optimizer = torch.optim.Adam(head.parameters(), lr=args.lr)
    history, best_weights, best_f1 = [], None, -1.0
    for epoch, order in enumerate(schedules, 1):
        head.train()
        indices = torch.tensor([source_to_cache[i] for i in order])
        for batch in indices.split(args.batch):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(head(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.inference_mode():
            scores = torch.softmax(head(x_val), dim=1)[:, 1].numpy()
        threshold, metrics = select_threshold(truth, scores)
        history.append(dict(epoch=epoch, threshold=threshold, **metrics))
        print(history[-1], flush=True)
        if metrics['macro_f1'] > best_f1:
            best_f1 = metrics['macro_f1']
            best_weights = {key: tensor.detach().clone() for key, tensor in head.state_dict().items()}
            best = history[-1]

    model.cpu().eval()
    head.load_state_dict(best_weights)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / 'tomato.pt'
    torch.save(model.state_dict(), checkpoint)
    onnx_path = args.output / 'tomato.onnx'
    torch.onnx.export(model, torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE), onnx_path,
                      export_params=True, opset_version=13, input_names=['rgb'],
                      output_names=['logits'], dynamo=False)
    parity = verify_onnx(model, onnx_path, val, args.manifest.parent, best['threshold'])
    digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    metadata = dict(model_version='mobilenetv2-' + digest[:12], threshold=best['threshold'],
                    labels={'0': '健康', '1': '非健康'}, output_type='logits',
                    input_shape=[1, 3, INPUT_SIZE, INPUT_SIZE], input='RGB NCHW float32 0..255',
                    normalization='ImageNet normalization in ONNX graph', onnx_sha256=digest,
                    seed=args.seed, batch=args.batch, learning_rate=args.lr,
                    training_images_per_class_per_epoch=len(schedules[0]) // 2,
                    unique_training_images=len(used), validation=best, history=history, onnx_parity=parity)
    (args.output / 'model.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(parity), flush=True)


if __name__ == '__main__':
    main()
