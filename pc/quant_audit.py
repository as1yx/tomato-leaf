"""Offline preprocessing sensitivity and matched KModel checks. Never writes to deploy/."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .common import confusion, crop_rgb, load_rgb, manifest, model_input, session_for
from .evaluate import rgb565_roundtrip
from decision import health_result


def score(logits):
    return health_result(np.asarray(logits).reshape(-1), threshold, 'logits')['score_unhealthy']


def save(name, rows):
    with (dest / name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(rows, ref, other):
    y = np.array([int(r['label']) for r in rows])
    a, b = (np.array([float(r[k]) for r in rows]) for k in (ref, other))
    diff = np.abs(b-a)
    return dict(n=len(y), baseline=confusion(y,a>=threshold), candidate=confusion(y,b>=threshold),
                flips=int(np.sum((a>=threshold)!=(b>=threshold))),
                mean=float(diff.mean()), p95=float(np.percentile(diff,95)), maximum=float(diff.max()))


def read_crop(row):
    return crop_rgb(load_rgb(data.parent / row['image']))


def run_val():
    onnx = Path('artifacts/tomato.onnx')
    assert hashlib.sha256(onnx.read_bytes()).hexdigest()==meta['onnx_sha256']
    session = session_for(onnx)
    rows = manifest(data, 'val')
    for i, row in enumerate(rows):
        crop = read_crop(row)
        for name, rgb in [('rgb',crop), ('rgb565',rgb565_roundtrip(crop))]:
            x = model_input(rgb).astype(np.float32)
            row[name] = score(session.run(['logits'], {'rgb':x})[0])
        if i%500==0:
            print(i, flush=True)
    save('validation.csv',rows)
    stats = compare(rows,'rgb','rgb565')
    stats['near'] = sum(abs(r['rgb565']-threshold)<=0.05 for r in rows)
    (dest/'preprocess.json').write_text(json.dumps(stats,indent=2))
    print(stats)


def run_kmodel(count):
    import nncase
    binary = (model/'tomato.kmodel').read_bytes()
    assert hashlib.sha256(binary).hexdigest()==meta['kmodel_sha256']
    sim = nncase.Simulator()
    sim.load_model(binary)
    print('Simulator ready',flush=True)
    rows = manifest(dest/'validation.csv')
    chosen = sorted(rows, key=lambda r:abs(float(r['rgb565'])-threshold))[:count]
    for i, row in enumerate(chosen):
        batch = model_input(rgb565_roundtrip(read_crop(row)))
        tensor = nncase.RuntimeTensor.from_numpy(batch)
        sim.set_input_tensor(0, tensor)
        sim.run()
        row['uint8'] = score(sim.get_output_tensor(0).to_numpy().copy())
        if (i+1)%4==0 or i==len(chosen)-1:
            save('boundary.csv',chosen[:i+1])
            print(i+1, row['uint8'],flush=True)
    stats = compare(chosen,'rgb565','uint8')
    (dest/'boundary.json').write_text(json.dumps(stats,indent=2))
    print(stats)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--boundary', type=int, default=0)
    args=parser.parse_args()
    dest=Path('results/codex_quant')
    dest.mkdir(exist_ok=True)
    data=Path('data/tomato/manifest.csv')
    model=Path('deploy/tomato')
    meta=json.loads((model/'model.json').read_text(encoding='utf8'))
    threshold=meta['threshold']
    if args.boundary:
        run_kmodel(args.boundary)
    else:
        run_val()
