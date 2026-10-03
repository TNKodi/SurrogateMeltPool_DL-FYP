# -*- coding: utf-8 -*-
"""
Validates the simulation runs and converts them into the training cache.

    python prepare_sims.py --src ../datasets/FYP_Simulations
    # -> Datasets/FYP_Simulations_cache

For every run_* folder it
  - picks the config of the completed simulation (from logs/simulation.log,
    or the only config file when there is no log),
  - cross-checks it against data_gen.csv (if present),
  - decodes every frame chunk of temperature_history.zarr and flags frames
    that are missing/empty/corrupt (e.g. from an interrupted copy),
  - stores the valid frames as <out>/<run>.npy, float16 (T - ambient),
    shape (n_frames, ny, nx), invalid frames = NaN.
Runs with too many missing frames are skipped. Heating time, total time and
sampling interval may differ between runs (heating time is a model input);
runs whose other settings (grid, material, ambient...) differ from the most
common ones are skipped, because those are not model inputs.
"""
import argparse
import ast
import json
from collections import Counter
from pathlib import Path

import numcodecs
import numpy as np
import pandas as pd

from SimDataset import find_used_config, parse_config, feature_ranges

# settings that may differ between runs of one dataset
TIME_KEYS = ('heating_time', 'total_time', 'sampling_interval')


def read_zarr_meta(zdir):
    p = zdir / '.zarray'
    if p.exists() and p.stat().st_size > 0:
        return json.loads(p.read_text())
    return None


def read_frames(zdir, zmeta):
    """Decodes the zarr chunks one by one -> (frames (nt, ny, nx) float32, valid mask)"""
    shape, chunks = zmeta['shape'], zmeta['chunks']
    if chunks[0] != 1 or list(chunks[1:]) != list(shape[1:]) or shape[1] != 1:
        raise ValueError(f'{zdir}: expected one chunk per frame and a single '
                         f'z-layer, got shape={shape} chunks={chunks}')
    codec = numcodecs.get_codec(zmeta['compressor']) if zmeta['compressor'] else None
    sep = zmeta.get('dimension_separator', '.')
    nt, ny, nx = shape[0], shape[2], shape[3]
    frames = np.full((nt, ny, nx), np.nan, dtype=np.float32)
    valid = np.zeros(nt, dtype=bool)
    for t in range(nt):
        p = zdir / sep.join([str(t)] + ['0']*(len(shape)-1))
        try:
            raw = p.read_bytes()
            if not raw:
                continue
            raw = codec.decode(raw) if codec else raw
            a = np.frombuffer(raw, dtype=zmeta['dtype']).reshape(chunks)[0, 0]
        except Exception:
            continue
        if np.isfinite(a).all():
            frames[t], valid[t] = a, True
    return frames, valid


def check_csv(params, row):
    pos = np.array(ast.literal_eval(row.positions))
    r = np.array(ast.literal_eval(row.radii))
    P = np.array(ast.literal_eval(row.powers))
    spots = np.array(params['spots'])
    return (np.isclose(params['velocity'], row.velocity)
            and np.allclose(spots[:, :2], pos) and np.allclose(spots[:, 2], r)
            and np.allclose(spots[:, 3], P, rtol=1e-3))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent  # defaults work from any working directory
    ap.add_argument('--src', default=here.parent/'datasets'/'FYP_Simulations')
    ap.add_argument('--out', help='default: Datasets/<src folder name>_cache')
    ap.add_argument('--min-valid', type=float, default=0.9,
                    help='skip runs with a smaller fraction of valid frames')
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out) if args.out else here/'Datasets'/f'{src.name}_cache'
    out.mkdir(parents=True, exist_ok=True)

    csv = pd.read_csv(src/'data_gen.csv') if (src/'data_gen.csv').exists() else None
    run_dirs = sorted(d for d in src.glob('run_*') if d.is_dir())
    print(f'Found {len(run_dirs)} runs in {src}')
    if not run_dirs:
        raise SystemExit('No run_* folders found')

    # configs first: a good .zarray is needed as reference for runs whose
    # metadata is broken, and the most common simulation setup is kept
    params, cfg_files, ref_zmeta = {}, {}, None
    for d in run_dirs:
        cfg = find_used_config(d)
        if cfg is not None:
            cfg_files[d.name] = cfg
            params[d.name] = parse_config(cfg)
        zm = read_zarr_meta(d/'results'/'temperature_history.zarr')
        ref_zmeta = ref_zmeta or zm
    if ref_zmeta is None:
        raise SystemExit('No readable temperature_history.zarr/.zarray found')
    # heating/total time and sampling may differ between runs (heating time is
    # a model input); everything else (grid, material, ...) must be the same
    setup = lambda p: json.dumps({k: v for k, v in p['fixed'].items()
                                  if k not in TIME_KEYS}, sort_keys=True)
    ref_setup = Counter(setup(p) for p in params.values()).most_common(1)[0][0]
    ref_fixed = json.loads(ref_setup)
    ranges = feature_ranges([p for p in params.values() if setup(p) == ref_setup])

    meta = {'runs': {}, 'skipped': {}, 'feature_ranges': ranges}
    T_max = -np.inf
    w = max(len(d.name) for d in run_dirs)
    print(f"\n{'run':{w}s} {'status':8s} {'frames':>8s}  config")
    for d in run_dirs:
        name = d.name
        zdir = d/'results'/'temperature_history.zarr'
        notes = []
        if name not in params:
            meta['skipped'][name] = 'no completed config found'
            print(f'{name:{w}s} SKIP     {"-":>8s}  no config found')
            continue
        p = params[name]
        diff = [k for k in ref_fixed if p['fixed'][k] != ref_fixed[k]]
        if diff:
            why = ', '.join(f"{k}={p['fixed'][k]} (others: {ref_fixed[k]})" for k in diff)
            meta['skipped'][name] = f'different simulation setup: {why}'
            print(f'{name:{w}s} SKIP     {"-":>8s}  {cfg_files[name].name}\n'
                  f'{"":{w+10}s}! different simulation setup: {why}')
            continue
        idx = int(name.split('_')[-1])
        if csv is not None and idx < len(csv) and not check_csv(p, csv.iloc[idx]):
            notes.append('does NOT match data_gen.csv row')
        zm = read_zarr_meta(zdir)
        if zm is None:
            notes.append('.zarray empty -> used reference metadata')
            zm = ref_zmeta
        frames, valid = read_frames(zdir, zm)
        n_valid = int(valid.sum())
        pf = p['fixed']
        expected = int(round(pf['total_time']/pf['sampling_interval'])) + 1
        if len(valid) != expected:
            notes.append(f'{len(valid)} frames, but total_time/sampling_interval '
                         f'gives {expected}: check the time settings')
        status = 'OK' if n_valid == len(valid) else 'PARTIAL'
        if n_valid < args.min_valid*len(valid):
            status = 'SKIP'
            meta['skipped'][name] = f'only {n_valid}/{len(valid)} valid frames'
        else:
            amb = pf['ambient_temp']
            np.save(out/f'{name}.npy', (frames - amb).astype(np.float16))
            T_max = max(T_max, float(np.nanmax(frames)))
            meta['runs'][name] = {
                'params': {'velocity': p['velocity'], 'spots': p['spots']},
                'heating_time': pf['heating_time'], 'total_time': pf['total_time'],
                'sampling_interval': pf['sampling_interval'], 'n_frames': len(valid),
                'config': str(cfg_files[name]),
                'valid_frames': np.flatnonzero(valid).tolist(),
            }
            _, ny, nx = frames.shape
        print(f'{name:{w}s} {status:8s} {n_valid:4d}/{len(valid):<3d}  '
              f'heat {pf["heating_time"]:g}/{pf["total_time"]:g} s  '
              f'{cfg_files[name].name}' + ''.join(f'\n{"":{w+10}s}! {n}' for n in notes))

    if not meta['runs']:
        raise SystemExit('No usable runs.')
    f, used = ref_fixed, meta['runs']
    meta.update({
        'dataset': src.name,
        'shape': [ny, nx],
        'ambient': f['ambient_temp'], 'melt_pool_temp': f['melt_pool_temp'],
        # normalization constants: T rounded up like Tmax in GenClass, and
        # times are divided by the longest simulated time
        'T_max': float(np.ceil(T_max/100)*100),
        'time_scale': max(r['total_time'] for r in used.values()),
        'dx': f['dx'], 'dy': f['dy'],
        'n_spots': len(next(iter(used.values()))['params']['spots']),
    })
    with open(out/'meta.json', 'w') as fh:
        json.dump(meta, fh, indent=1)

    vel = sorted({round(r['params']['velocity']*1e3, 3) for r in used.values()})
    timing = Counter((r['heating_time'], r['total_time']) for r in used.values())
    timing = ', '.join(f'{h:g}/{t:g} ({n} runs)' for (h, t), n in sorted(timing.items()))
    print(f"\nUsable runs: {len(used)}/{len(run_dirs)} | skipped: {len(meta['skipped'])}"
          f"\nVelocities covered (mm/s): {vel}"
          f"\nHeating / total time (s): {timing}"
          f"\nT_max (normalization) = {meta['T_max']} K, ambient = {meta['ambient']} K"
          f"\nCache written to {out.resolve()}")


if __name__ == '__main__':
    main()
