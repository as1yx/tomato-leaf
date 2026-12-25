"""Build a tomato-only manifest from the authors' color ZIP and official splits."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import re
import zipfile

import numpy as np
from PIL import Image


TOMATO = 'Tomato___'
DISEASES = {
    'Bacterial_spot', 'Early_blight', 'Late_blight', 'Leaf_Mold',
    'Septoria_leaf_spot', 'Target_Spot', 'Tomato_Yellow_Leaf_Curl_Virus',
    'Tomato_mosaic_virus', 'Spider_mites Two-spotted_spider_mite',
}
LABELS = {TOMATO + name: int(name != 'healthy') for name in DISEASES | {'healthy'}}
FIELDS = ['split', 'image', 'label', 'source_label', 'leaf_id', 'family', 'source_path']


def leaf_key(path, source_label, leaf_map):
    stem = PurePosixPath(path).stem.lower().replace('_final_masked', '')
    candidates = [stem.rsplit('___', 1)[-1], stem]
    for candidate in candidates:
        suggestions = leaf_map.get(candidate.split('copy')[0].strip(), [])
        if len(suggestions) == 1:
            return 'official:' + str(suggestions[0])
        for suggestion in suggestions:
            if source_label.lower() in str(suggestion).lower():
                return 'official:' + str(suggestion)
    base = re.sub(r'(?:[ _-]+(?:copy|flip|rotat|augment)[\w() -]*)$', '', stem)
    return 'filename:' + source_label + ':' + base


def image_signatures(raw):
    with Image.open(io.BytesIO(raw)) as opened:
        pixels = opened.convert('RGB')
        exact = hashlib.sha256(str(pixels.size).encode() + pixels.tobytes()).hexdigest()
        small = pixels.convert('L').resize((24, 24), Image.Resampling.LANCZOS)
    hashes = set()
    for flip in (False, True):
        oriented = small.transpose(Image.Transpose.FLIP_LEFT_RIGHT) if flip else small
        for _ in range(4):
            matrix = np.asarray(oriented.resize((9, 8), Image.Resampling.LANCZOS))
            bits = np.packbits(matrix[:, 1:] > matrix[:, :-1])
            hashes.add(int.from_bytes(bits.tobytes(), 'little'))
            oriented = oriented.transpose(Image.Transpose.ROTATE_90)
    return exact, hashes


def collect(source, output):
    leaf_map = json.loads((source / 'leaf-map.json').read_text(encoding='utf-8-sig'))
    images = output / 'images'
    images.mkdir(parents=True, exist_ok=True)
    rows, signatures = [], []
    seen_paths = set()
    with zipfile.ZipFile(source / 'data.zip') as archive:
        entries = {}
        for name in archive.namelist():
            parts = PurePosixPath(name).parts
            if len(parts) >= 3 and parts[-3] == 'color' and parts[-2] in LABELS:
                key = '/'.join(parts[-3:])
                if PurePosixPath(name).suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                    if key in entries:
                        raise ValueError(f'multiple archive entries for {key}')
                    entries[key] = name
        for split in ('train', 'test'):
            listing = (source / f'color_{split}.txt').read_text(encoding='utf-8-sig').splitlines()
            for path in listing:
                path = path.strip().replace('\\', '/')
                parts = PurePosixPath(path).parts
                if len(parts) < 3 or parts[-2] not in LABELS:
                    continue
                original = parts[-2]
                key = '/'.join(parts[-3:])
                if (split, key) in seen_paths:
                    raise ValueError(f'duplicate path in official {split}: {path}')
                seen_paths.add((split, key))
                raw = archive.read(entries[key])
                filename = hashlib.sha1(key.encode()).hexdigest()[:20] + PurePosixPath(key).suffix.lower()
                destination = images / filename
                destination.write_bytes(raw)
                rows.append(dict(split=split, image='images/' + filename, label=LABELS[original],
                                 source_label=original, leaf_id=leaf_key(path, original, leaf_map),
                                 family='', source_path=path))
                signatures.append(image_signatures(raw))
            print(split, len(rows), flush=True)
    return rows, signatures


def split_groups(rows, signatures, seed):
    parent = list(range(len(rows)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def join(left, right):
        parent[root(left)] = root(right)

    leaf_ids, exacts = {}, {}
    bands = defaultdict(list)
    near_links = 0
    for index, (row, (exact, hashes)) in enumerate(zip(rows, signatures)):
        join(leaf_ids.setdefault(row['leaf_id'], index), index)
        join(exacts.setdefault(exact, index), index)
        # Hamming distance <= 3 has at least one unchanged 16-bit band.
        for signature in hashes:
            if not 10 <= signature.bit_count() <= 54:
                continue
            keys = [(band, (signature >> (16 * band)) & 65535) for band in range(4)]
            for key in keys:
                for other, previous in bands[key]:
                    if root(index) != root(other) and (signature ^ previous).bit_count() <= 3:
                        near_links += 1
                        join(other, index)
                bands[key].append((index, signature))

    groups = defaultdict(list)
    for index, row in enumerate(rows):
        members = groups[root(index)]
        row['family'] = 'family-' + str(root(index))
        members.append(row)
    rng = random.Random(seed)
    strata = defaultdict(list)
    excluded = 0
    for members in groups.values():
        if any(row['split'] == 'test' for row in members):
            for row in members:
                if row['split'] == 'train':
                    row['split'] = 'excluded_overlap'
                    excluded += 1
        else:
            common_label = Counter(row['source_label'] for row in members).most_common(1)[0][0]
            strata[common_label].append(members)
    for candidates in strata.values():
        rng.shuffle(candidates)
        target = sum(map(len, candidates)) * 0.20
        selected = 0
        for members in candidates[:-1]:
            if selected and abs(selected - target) <= abs(selected + len(members) - target):
                continue
            for row in members:
                row['split'] = 'val'
            selected += len(members)
    return {
        'families': len(groups), 'near_links': near_links,
        'fallback_leaf_id_rows': sum(row['leaf_id'].startswith('filename:') for row in rows),
        'cross_binary_label_families': sum(len({row['label'] for row in group}) > 1 for group in groups.values()),
        'excluded_training_overlap': excluded,
        'split_counts': dict(Counter(row['split'] for row in rows)),
        'source_counts': {split: dict(Counter(row['source_label'] for row in rows if row['split'] == split))
                          for split in ('train', 'val', 'test', 'excluded_overlap')},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('data/plantvillage'))
    parser.add_argument('--output', type=Path, default=Path('data/tomato'))
    parser.add_argument('--seed', type=int, default=230)
    args = parser.parse_args()
    rows, signatures = collect(args.source, args.output)
    audit = split_groups(rows, signatures, args.seed)
    for split in ('train', 'val', 'test'):
        if {row['label'] for row in rows if row['split'] == split} != {0, 1}:
            raise ValueError(f'{split} needs both binary classes')
    if {row['source_label'] for row in rows if row['split'] == 'train'} != LABELS.keys():
        raise ValueError('training set must cover all ten original labels')
    with (args.output / 'manifest.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (args.output / 'audit.json').write_text(json.dumps(audit, indent=2), encoding='utf-8')
    print(json.dumps(audit['split_counts']), flush=True)


if __name__ == '__main__':
    main()
