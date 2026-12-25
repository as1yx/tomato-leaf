"""Use the compiler release matched to the board firmware to produce a K230 model."""

import argparse
from collections import defaultdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import random
import shutil

import numpy as np

from .common import crop_rgb, load_rgb, manifest, model_input, session_for
from decision import health_result


def choose_balanced(rows, count, seed):
    rng = random.Random(seed)
    healthy = [row for row in rows if row['label'] == '0']
    unhealthy = defaultdict(list)
    for row in rows:
        if row['label'] == '1':
            unhealthy[row['source_label']].append(row)
    if len(unhealthy) != 9 or count < 18 or count % 2:
        raise ValueError('an even calibration size of at least 18 and all nine unhealthy sources are required')
    categories = list(unhealthy.values())
    for values in categories:
        rng.shuffle(values)
    selected = rng.sample(healthy, count // 2)
    cursors = [0] * len(categories)
    while len(selected) < count:
        before = len(selected)
        for i, values in enumerate(categories):
            if cursors[i] < len(values) and len(selected) < count:
                selected.append(values[cursors[i]])
                cursors[i] += 1
        if before == len(selected):
            raise ValueError('not enough independent training photos for calibration')
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nncase-version', required=True)
    parser.add_argument('--manifest', type=Path, default=Path('data/tomato/manifest.csv'))
    parser.add_argument('--model', type=Path, default=Path('artifacts/tomato.onnx'))
    parser.add_argument('--output', type=Path, default=Path('deploy/tomato'))
    parser.add_argument('--samples', type=int, default=64)
    parser.add_argument('--seed', type=int, default=230)
    args = parser.parse_args()
    for package in ('nncase', 'nncase-kpu'):
        if version(package) != args.nncase_version:
            raise ValueError(f'{package} {version(package)} does not match firmware target {args.nncase_version}')
    import nncase

    metadata = json.loads(args.model.with_name('model.json').read_text(encoding='utf-8'))
    onnx_bytes = args.model.read_bytes()
    if metadata['onnx_sha256'] != hashlib.sha256(onnx_bytes).hexdigest():
        raise ValueError('ONNX and metadata came from different model runs')
    options = nncase.CompileOptions()
    options.target = 'k230'
    options.preprocess = True
    options.input_type = 'uint8'
    options.input_shape = metadata['input_shape']
    options.input_layout = 'NCHW'
    options.output_layout = 'NCHW'
    options.input_range = [0, 255]
    options.swapRB = False
    options.mean = [0, 0, 0]
    options.std = [1, 1, 1]
    ptq = nncase.PTQTensorOptions()
    ptq.samples_count = args.samples
    ptq.quant_type = 'uint8'
    ptq.w_quant_type = 'uint8'
    selected = choose_balanced(manifest(args.manifest, 'train'), args.samples, args.seed)
    inputs = [model_input(crop_rgb(load_rgb(args.manifest.parent / row['image']))) for row in selected]
    ptq.set_tensor_data([inputs])
    compiler = nncase.Compiler(options)
    compiler.import_onnx(onnx_bytes, nncase.ImportOptions())
    compiler.use_ptq(ptq)
    compiler.compile()
    binary = compiler.gencode_tobytes()

    args.output.mkdir(parents=True, exist_ok=True)
    kmodel = args.output / 'tomato.kmodel'
    kmodel.write_bytes(binary)
    metadata.update(onnx_input=metadata['input'], input='RGB NCHW uint8 0..255',
                    quantization={'data': 'uint8', 'weights': 'uint8'},
                    nncase_version=args.nncase_version, compile_target='k230',
                    kmodel_sha256=hashlib.sha256(binary).hexdigest(),
                    calibration_source_paths=[row['source_path'] for row in selected])
    (args.output / 'model.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    board = Path(__file__).resolve().parents[1] / 'board'
    for script in board.glob('*.py'):
        if script.name == 'install_on_boot.py':
            continue
        name = 'tomato_manual.py' if script.name == 'main.py' else script.name
        target = args.output / name
        shutil.copy2(script, target)

    # Save exact input bytes for a board-side KPU/ONNX comparison independent of the camera.
    session = session_for(args.model)
    val = manifest(args.manifest, 'val')
    parity = []
    for label in ('0', '1'):
        for index, row in enumerate([row for row in val if row['label'] == label][:2]):
            batch = model_input(crop_rgb(load_rgb(args.manifest.parent / row['image'])))
            name = f'check_{label}_{index}.bin'
            batch.tofile(args.output / name)
            logits = session.run(['logits'], {'rgb': batch.astype(np.float32)})[0][0]
            parity.append(dict(input=name, source=row['source_path'],
                               expected=health_result(logits, metadata['threshold'], metadata['output_type'])))
    (args.output / 'static_expected.json').write_text(json.dumps(parity, indent=2), encoding='utf-8')
    print(kmodel, len(binary), 'bytes', flush=True)


if __name__ == '__main__':
    main()
