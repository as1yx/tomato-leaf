"""Evaluate the frozen model on public images or independently labeled board photos."""

import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .common import confusion, crop_rgb, load_rgb, manifest, model_input, session_for
from decision import health_result, measure_counts
from settings import BLUE_LAB, GREEN_LAB, GLARE_LAB, EDGE_MARGIN


def rgb565_roundtrip(rgb):
    packed = np.asarray(rgb, dtype=np.uint8)
    r, g, b = packed[:, :, 0] >> 3, packed[:, :, 1] >> 2, packed[:, :, 2] >> 3
    return np.stack(((r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)), axis=-1)


def lab_pixels(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def within(lab, bounds):
    return np.all((lab >= bounds[::2]) & (lab <= bounds[1::2]), axis=-1)


def measure(crop):
    lab = lab_pixels(rgb565_roundtrip(crop))
    leaf = ~within(lab, BLUE_LAB)
    green = leaf & within(lab, GREEN_LAB)
    glare = leaf & within(lab, GLARE_LAB)
    leaf_px, green_px, glare_px = map(np.count_nonzero, (leaf, green, glare))
    inner = leaf[EDGE_MARGIN:-EDGE_MARGIN, EDGE_MARGIN:-EDGE_MARGIN]
    edge_px = leaf_px - np.count_nonzero(inner)
    status, green_pct = measure_counts(leaf_px, green_px, glare_px, edge_px, leaf.size)
    return dict(framing_status=status, leaf_px=leaf_px if status == 'ok' else None,
                green_px=green_px if status == 'ok' else None, green_pct=green_pct)


def predict(session, crop, metadata, camera=False):
    source = rgb565_roundtrip(crop) if camera else crop
    logits = session.run(['logits'], {'rgb': model_input(source).astype(np.float32)})[0][0]
    return health_result(logits, metadata['threshold'], metadata['output_type'])


def score_rows(rows, column):
    accepted = [row for row in rows if row.get(column) is not None]
    return {**confusion([int(row['label']) for row in accepted], [row[column] for row in accepted]),
            'total': len(rows), 'rejected': len(rows) - len(accepted),
            'rejected_unhealthy': sum(int(row['label']) for row in rows if row.get(column) is None)}


def write_results(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def run_public(args, session, metadata):
    rows = manifest(args.manifest, 'test')
    if not rows:
        raise ValueError('empty official test split')
    for index, row in enumerate(rows):
        crop = crop_rgb(load_rgb(args.manifest.parent / row['image']))
        row.update({f'model_{key}': value for key, value in predict(session, crop, metadata).items()})
        if index % 500 == 0:
            print(f'public test {index}/{len(rows)}', flush=True)
    fields = ['image', 'source_path', 'source_label', 'leaf_id', 'label', 'model_label', 'model_score_unhealthy']
    write_results(args.output / 'public_predictions.csv', rows, fields)
    write_results(args.output / 'public_errors.csv', [row for row in rows if int(row['label']) != row['model_label']], fields)
    return dict(model=score_rows(rows, 'model_label'),
                by_original_label={label: score_rows([row for row in rows if row['source_label'] == label], 'model_label')
                                   for label in sorted({row['source_label'] for row in rows})},
                green_baseline='requires a controlled blue background and separately labeled calibration leaves')


def run_field(args, session, metadata):
    rows = manifest(args.manifest)
    leaf_splits, conditions = {}, set()
    for row in rows:
        leaf = (row['plant_id'], row['leaf_id'])
        if not all(leaf) or row['split'] not in ('calibration', 'test') or row['label'] not in ('0', '1'):
            raise ValueError(f'invalid field sample: {row}')
        group = (row['split'], row['label'])
        if leaf_splits.setdefault(leaf, group) != group:
            raise ValueError(f'leaf crossed split or labels: {leaf}')
        condition = (*leaf, row['lighting'])
        if row['lighting'] not in ('standard', 'dark') or condition in conditions:
            raise ValueError(f'invalid or repeated leaf and lighting pair: {condition}')
        conditions.add(condition)
        start = time.perf_counter()
        crop = crop_rgb(load_rgb(args.manifest.parent / row['image']), camera=True)
        row.update(measure(crop))
        if row['split'] == 'test' and row['framing_status'] == 'ok':
            row.update({f'model_{key}': value for key, value in predict(session, crop, metadata, camera=True).items()})
        row['pc_latency_ms'] = (time.perf_counter() - start) * 1000
    calibration = [row for row in rows if row['split'] == 'calibration' and row['lighting'] == 'standard'
                   and row['green_pct'] is not None]
    truth = [int(row['label']) for row in calibration]
    if set(truth) != {0, 1}:
        raise ValueError('green baseline requires separate usable standard-light calibration leaves from both classes')
    green = np.asarray([row['green_pct'] for row in calibration])
    distinct = np.unique(green)
    cuts = np.concatenate(([0.0], (distinct[:-1] + distinct[1:]) / 2, [100.001]))
    threshold = max(cuts, key=lambda cut: (confusion(truth, green < cut)['macro_f1'], -abs(cut - 50)))
    evaluation = [row for row in rows if row['split'] == 'test']
    for row in evaluation:
        row['baseline_label'] = int(row['green_pct'] < threshold) if row['green_pct'] is not None else None
    results = {}
    for light in ('standard', 'dark'):
        samples = [row for row in evaluation if row['lighting'] == light]
        if samples:
            results[light] = dict(model=score_rows(samples, 'model_label'),
                                  green_baseline=score_rows(samples, 'baseline_label'))
    if 'standard' not in results:
        raise ValueError('test set needs standard-light photos')
    fields = ['split', 'image', 'plant_id', 'leaf_id', 'lighting', 'label', 'framing_status',
              'leaf_px', 'green_px', 'green_pct', 'model_label', 'model_score_unhealthy', 'baseline_label', 'pc_latency_ms']
    write_results(args.output / 'field_predictions.csv', rows, fields)
    write_results(args.output / 'field_errors.csv', [row for row in evaluation if row.get('model_label') != int(row['label'])], fields)

    comparisons = []
    for row in evaluation:
        if not row.get('leaf_mask') or not row.get('green_mask'):
            continue
        leaf_mask = np.asarray(crop_rgb(load_rgb(args.manifest.parent / row['leaf_mask']), camera=True))[:, :, 0] >= 128
        green_mask = np.asarray(crop_rgb(load_rgb(args.manifest.parent / row['green_mask']), camera=True))[:, :, 0] >= 128
        annotated_leaf = int(np.count_nonzero(leaf_mask))
        if not annotated_leaf or np.any(green_mask & ~leaf_mask):
            raise ValueError(f'bad manual masks for {row["image"]}')
        annotated_green_pct = 100.0 * np.count_nonzero(green_mask) / annotated_leaf
        comparisons.append(dict(image=row['image'], framing_status=row['framing_status'],
                                reference_leaf_px=annotated_leaf, reference_green_pct=annotated_green_pct,
                                leaf_error_px=row['leaf_px'] - annotated_leaf if row['leaf_px'] is not None else None,
                                green_error_pp=row['green_pct'] - annotated_green_pct if row['green_pct'] is not None else None))
    if comparisons:
        write_results(args.output / 'mask_errors.csv', comparisons, list(comparisons[0]))
    usable = [row for row in comparisons if row['green_error_pp'] is not None]
    return dict(green_threshold_pct=float(threshold), calibration_images=len(calibration), lighting=results,
                mask_total=len(comparisons), mask_usable=len(usable),
                green_mae_pp=float(np.mean([abs(row['green_error_pp']) for row in usable])) if usable else None,
                leaf_mae_px=float(np.mean([abs(row['leaf_error_px']) for row in usable])) if usable else None,
                engine='ONNX Runtime on PC; OpenCV LAB approximates sensor RGB565 + CanMV LAB')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind', choices=('public', 'field'))
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--model', type=Path, default=Path('artifacts/tomato.onnx'))
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = json.loads(args.model.with_name('model.json').read_text(encoding='utf-8'))
    session = session_for(args.model)
    result = (run_public if args.kind == 'public' else run_field)(args, session, metadata)
    summary = dict(model_version=metadata['model_version'], threshold=metadata['threshold'], **result)
    (args.output / f'{args.kind}_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
