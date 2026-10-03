# -*- coding: utf-8 -*-
"""
Shuffles the simulation runs and splits them into train / val / test.

    python make_split.py --src ../Dataset            # -> splits/Dataset_split.csv/.json
    python make_split.py --pattern "run_20261003_*"  # only runs matching the pattern

Runs whose simulation did not finish, or whose result files are incomplete,
are excluded (listed with the reason). The split is stratified by batch
(run_<date>_<time>_*) and scan speed, so every speed is represented in the
training set and val/test get a proportional mix. The data is not moved.
"""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from SimDataset import find_used_config, parse_config

HERE = Path(__file__).resolve().parent


def run_status(d):
    """-> (problem or None, info dict); checks files only, does not decode data"""
    log = d/'logs'/'simulation.log'
    if log.exists() and 'Simulation complete' not in log.read_text(errors='replace'):
        return 'simulation not complete (log)', {}
    cfg = find_used_config(d)
    if cfg is None:
        return 'no config', {}
    p = parse_config(cfg)
    f = p['fixed']
    z = d/'results'/'temperature_history.zarr'
    try:
        zm = json.loads((z/'.zarray').read_text())
    except (OSError, ValueError):
        return '.zarray missing or empty', {}
    nt, sep = zm['shape'][0], zm.get('dimension_separator', '.')
    keys = [sep.join([str(t)] + ['0']*(len(zm['shape']) - 1)) for t in range(nt)]
    missing = sum(not (z/k).exists() or (z/k).stat().st_size == 0 for k in keys)
    if missing:
        return f'{missing}/{nt} frame files missing or empty', {}
    # the simulator rounds the number of saved steps up
    expected = math.ceil(f['total_time']/f['sampling_interval'] - 1e-6) + 1
    if nt != expected:
        return f'{nt} frames, config implies {expected}', {}
    return None, {'speed_mm_s': round(p['velocity']*1e3, 3),
                  'heating_ms': round(f['heating_time']*1e3, 3),
                  'total_ms': round(f['total_time']*1e3, 3),
                  'n_frames': nt, 'shape': 'x'.join(map(str, zm['shape']))}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--src', default=HERE.parent/'Dataset')
    ap.add_argument('--pattern', default='run_*',
                    help='only use run folders matching this pattern')
    ap.add_argument('--val', type=float, default=0.15)
    ap.add_argument('--test', type=float, default=0.15)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', help='default: splits/<src folder name>_split')
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out) if args.out else HERE/'splits'/f'{src.name}_split'
    out.parent.mkdir(parents=True, exist_ok=True)

    rows, excluded = [], {}
    for d in sorted(x for x in src.glob(args.pattern) if x.is_dir()):
        problem, info = run_status(d)
        if problem:
            excluded[d.name] = problem
        else:
            m = re.match(r'run_(.+)_\d+$', d.name)
            rows.append({'run': d.name, 'batch': m.group(1) if m else '', **info})
    print(f'{len(rows) + len(excluded)} runs matching {args.pattern} in {src}: '
          f'{len(rows)} usable, {len(excluded)} excluded')
    for name, why in excluded.items():
        print(f'  excluded {name}: {why}')

    # stratified shuffle: group by (batch, speed), shuffle inside each group,
    # then deal out test/val/train evenly along the grouped list
    rng = np.random.default_rng(args.seed)
    groups = defaultdict(list)
    for r in rows:
        groups[(r['batch'], r['speed_mm_s'])].append(r)
    order = []
    for key in sorted(groups):
        g = groups[key]
        order += [g[i] for i in rng.permutation(len(g))]
    acc_test, acc_val = rng.random(), rng.random()
    for r in order:
        acc_test += args.test
        acc_val += args.val
        if acc_test >= 1:
            r['split'], acc_test = 'test', acc_test - 1
        elif acc_val >= 1:
            r['split'], acc_val = 'val', acc_val - 1
        else:
            r['split'] = 'train'

    df = pd.DataFrame(order).sort_values(['split', 'run'])
    ex = pd.DataFrame([{'run': k, 'split': 'excluded', 'reason': v} for k, v in excluded.items()])
    pd.concat([df, ex], ignore_index=True).to_csv(out.with_suffix('.csv'), index=False)
    split = {s: df.loc[df.split == s, 'run'].tolist() for s in ('train', 'val', 'test')}
    with open(out.with_suffix('.json'), 'w') as f:
        json.dump({'source': str(src.resolve()), 'pattern': args.pattern, 'seed': args.seed,
                   'fractions': {'val': args.val, 'test': args.test},
                   **split, 'excluded': excluded}, f, indent=1)

    print(f"\n{'':10s}" + ''.join(f'{s:>8s}' for s in ('train', 'val', 'test')))
    print(f"{'runs':10s}" + ''.join(f'{len(split[s]):8d}' for s in ('train', 'val', 'test')))
    for b, gb in df.groupby('batch'):
        print(f'{"batch " + b[-6:]:10s}' + ''.join(f'{(gb.split == s).sum():8d}'
                                                   for s in ('train', 'val', 'test')))
    print('\nruns per speed (train / val / test):')
    for (b, v), g in df.groupby(['batch', 'speed_mm_s']):
        c = [(g.split == s).sum() for s in ('train', 'val', 'test')]
        print(f'  batch {b[-6:]}  {v:8.3f} mm/s: {c[0]:2d} / {c[1]} / {c[2]}')
    print(f'\nsaved {out.with_suffix(".csv")} and {out.with_suffix(".json")}')


if __name__ == '__main__':
    main()
