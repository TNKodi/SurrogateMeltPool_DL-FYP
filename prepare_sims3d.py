# -*- coding: utf-8 -*-
"""
Builds the training cache for 3D simulations (temperature_history.zarr with
shape (time, z, y, x)) from a split file made by make_split.py.

    python prepare_sims3d.py --split splits/Dataset_split.json --pool 2
    # -> Datasets/Dataset_3d_pool2_cache

--pool averages blocks of pool x pool x pool cells (pool 2: 10 um -> 20 um
cells, 8x less data). Each run is stored as <run>.npy, float16 (T - ambient),
shape (n_frames, nz, ny, nx); z = 0 is the top surface. Feature ranges are
taken from the training runs only.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numcodecs
import numpy as np

from SimDataset import feature_ranges, find_used_config, parse_config

HERE = Path(__file__).resolve().parent
TIME_KEYS = ('heating_time', 'total_time', 'sampling_interval')


def pool_mean(a, k):
    """block mean over the last 3 axes (sizes must be divisible by k)"""
    if k == 1:
        return a
    nz, ny, nx = a.shape[-3:]
    return a.reshape(*a.shape[:-3], nz//k, k, ny//k, k, nx//k, k).mean(axis=(-5, -3, -1))


def convert_run(job):
    run_dir, out_file, pool, ambient, melt = job
    z = Path(run_dir)/'results'/'temperature_history.zarr'
    zm = json.loads((z/'.zarray').read_text())
    codec = numcodecs.get_codec(zm['compressor'])
    sep = zm.get('dimension_separator', '.')
    nt, nz, ny, nx = zm['shape']
    out = np.lib.format.open_memmap(out_file, mode='w+', dtype=np.float16,
                                    shape=(nt, nz//pool, ny//pool, nx//pool))
    t_max, melt_full, melt_pooled, bad = -np.inf, 0, 0, []
    for t in range(nt):
        try:
            raw = (z/sep.join([str(t), '0', '0', '0'])).read_bytes()
            a = np.frombuffer(codec.decode(raw), dtype=zm['dtype']).reshape(zm['chunks'])[0]
            if not np.isfinite(a).all():
                raise ValueError('non-finite values')
        except Exception:
            bad.append(t)
            out[t] = np.nan
            continue
        p = pool_mean(a.astype(np.float32), pool)
        out[t] = (p - ambient).astype(np.float16)
        t_max = max(t_max, float(p.max()))
        melt_full += int((a > melt).sum())
        melt_pooled += int((p > melt).sum())
    out.flush()
    return {'n_frames': nt, 'bad': bad, 'T_max': t_max,
            'melt_full': melt_full, 'melt_pooled': melt_pooled}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', default=HERE/'splits'/'Dataset_split.json')
    ap.add_argument('--pool', type=int, default=2)
    ap.add_argument('--out', help='default: Datasets/<source>_3d_pool<k>_cache')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    with open(args.split) as f:
        split = json.load(f)
    src = Path(split['source'])
    name = f'{src.name}_3d_pool{args.pool}'
    out = Path(args.out) if args.out else HERE/'Datasets'/f'{name}_cache'
    out.mkdir(parents=True, exist_ok=True)
    runs = split['train'] + split['val'] + split['test']

    params = {r: parse_config(find_used_config(src/r)) for r in runs}
    ref = params[split['train'][0]]['fixed']
    diff = {r: [k for k in ref if k not in TIME_KEYS and p['fixed'][k] != ref[k]]
            for r, p in params.items()}
    diff = {r: d for r, d in diff.items() if d}
    if diff:
        raise SystemExit(f'Runs with different simulation settings: {diff}')
    shape = json.loads((src/runs[0]/'results'/'temperature_history.zarr'/'.zarray')
                       .read_text())['shape'][1:]
    if any(n % args.pool for n in shape):
        raise SystemExit(f'grid {shape} is not divisible by --pool {args.pool}')

    print(f'{len(runs)} runs ({len(split["train"])} train / {len(split["val"])} val / '
          f'{len(split["test"])} test), grid {shape} -> '
          f'{[n//args.pool for n in shape]} (pool {args.pool}), writing {out}')
    jobs = [(str(src/r), str(out/f'{r}.npy'), args.pool, ref['ambient_temp'],
             ref['melt_pool_temp']) for r in runs]
    t0, res = time.time(), {}
    with ProcessPoolExecutor(args.workers) as ex:
        for k, (r, info) in enumerate(zip(runs, ex.map(convert_run, jobs)), 1):
            res[r] = info
            if k % 20 == 0 or k == len(runs):
                print(f'  {k}/{len(runs)} runs ({time.time() - t0:.0f} s)', flush=True)

    meta = {'dataset': name, 'source': str(src), 'split_file': str(Path(args.split).resolve()),
            'split': {s: split[s] for s in ('train', 'val', 'test')},
            'runs': {}, 'skipped': {}}
    for r in runs:
        p, info = params[r], res[r]
        if info['bad']:
            meta['skipped'][r] = f"{len(info['bad'])} unreadable frames"
            continue
        f = p['fixed']
        meta['runs'][r] = {
            'params': {'velocity': p['velocity'], 'spots': p['spots']},
            'heating_time': f['heating_time'], 'total_time': f['total_time'],
            'sampling_interval': f['sampling_interval'], 'n_frames': info['n_frames'],
            'config': str(find_used_config(src/r)),
            'valid_frames': list(range(info['n_frames'])),
        }
    for s in ('train', 'val', 'test'):
        meta['split'][s] = [r for r in meta['split'][s] if r in meta['runs']]
    used = meta['runs']
    T_max = max(res[r]['T_max'] for r in used)
    meta.update({
        'feature_ranges': feature_ranges([params[r] for r in meta['split']['train']]),
        'shape': [n//args.pool for n in shape], 'original_shape': shape, 'pool': args.pool,
        'ambient': ref['ambient_temp'], 'melt_pool_temp': ref['melt_pool_temp'],
        'T_max': float(np.ceil(T_max/100)*100),
        'time_scale': max(r['total_time'] for r in used.values()),
        'dx': ref['dx']*args.pool, 'dy': ref['dy']*args.pool,
        'dz': ref['dz']*args.pool,
        'n_spots': len(next(iter(used.values()))['params']['spots']),
    })
    with open(out/'meta.json', 'w') as fh:
        json.dump(meta, fh, indent=1)

    mf = sum(res[r]['melt_full'] for r in used)
    mp = sum(res[r]['melt_pooled'] for r in used)
    print(f"\nruns cached: {len(used)} | skipped: {meta['skipped'] or 'none'}"
          f"\nT max after pooling: {T_max:.0f} K (normalization T_max = {meta['T_max']:.0f} K)"
          f"\nmelted voxels (T > {ref['melt_pool_temp']:g} K), all frames: full res {mf:,}, "
          f"after pooling {mp:,} ({mp*args.pool**3:,} in full-res units, "
          f"{100*mp*args.pool**3/max(mf, 1):.0f}%)"
          f"\ncache: {sum(p.stat().st_size for p in out.glob('*.npy'))/2**30:.1f} GB in {out}")


if __name__ == '__main__':
    main()
