"""Plot measured greenness and visible projected area, one line per board session."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sessions = defaultdict(list)
    with (args.directory / 'measurements.csv').open(newline='', encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            sessions[row['session']].append(row)
    for field, name, units in [('green_pct', 'Greenness', '%'), ('leaf_px', 'Visible projection', 'px')]:
        figure, axis = plt.subplots(figsize=(8, 4), layout='constrained')
        for session, rows in sessions.items():
            rows.sort(key=lambda row: int(row['elapsed_s']))
            axis.plot([int(row['elapsed_s']) for row in rows],
                      [float(row[field]) if row[field] else np.nan for row in rows], '-o', label=session)
        axis.set(xlabel='Elapsed time (s)', ylabel=f'{name} ({units})')
        axis.grid(alpha=0.25)
        if sessions:
            axis.legend()
        figure.savefig(args.output / f'{field}.png', dpi=160)
        plt.close(figure)
    timing = args.directory / 'timing.csv'
    if timing.exists():
        values = defaultdict(list)
        with timing.open(newline='', encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                values[row['session']].append(float(row['latency_ms']))
        summary = {session: dict(n=len(samples), median=float(np.median(samples)),
                                 p95=float(np.percentile(samples, 95)), max=max(samples))
                   for session, samples in values.items()}
        (args.output / 'board_latency_ms.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
