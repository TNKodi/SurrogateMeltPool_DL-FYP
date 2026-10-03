# -*- coding: utf-8 -*-
"""
Dataset utilities for the 2D multi-spot laser heating simulations
(datasets/sims/run_XXXX/{configs,logs,results/temperature_history.zarr}).

Run prepare_sims.py once to convert the zarr outputs into the cache read here.
"""
import json
import re
from pathlib import Path

import numpy as np
import torch
import yaml

SPOT_FEATURES = ('x', 'y', 'r', 'P')  # per laser spot, after 'velocity'


# %% Simulation config parsing
def find_used_config(run_dir):
    """
    Returns the config file of the last *completed* simulation in run_dir.
    A run folder can hold several configs (failed / restarted attempts); the
    log says which one was archived right before 'Simulation complete'.
    """
    run_dir = Path(run_dir)
    log = run_dir / 'logs' / 'simulation.log'
    last, used = None, None
    if log.exists():
        for line in log.read_text(errors='replace').splitlines():
            m = re.search(r'Config archived to: .*?/configs/(\S+\.yaml)', line)
            if m:
                last = m.group(1)
            if 'Simulation complete' in line:
                used = last
    if used is not None and (run_dir / 'configs' / used).exists():
        return run_dir / 'configs' / used
    configs = list((run_dir / 'configs').glob('*.yaml'))
    return configs[0] if len(configs) == 1 else None


def parse_config(path):
    """Extracts the varying process parameters and the fixed settings."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    # PyYAML reads numbers like '6e-05' (no decimal point) as strings
    num = float
    L, S, G = cfg['laser'], cfg['sim_params'], cfg['grid']
    if not isinstance(L['i0'], list):
        raise ValueError(f'{path}: expected a multi-spot laser (lists for i0/r0)')
    i0 = [num(v) for v in L['i0']]
    r0 = [num(v) for v in L['r0']]
    pos = [[num(a), num(b)] for a, b in L['local_poss']]
    spots = [(x, y, r, i*np.pi*r**2) for (x, y), r, i in zip(pos, r0, i0)]
    # newer configs: scan_length sets the heating time (same track length for
    # every speed) and cooling_time the total time; the simulator then ignores
    # heating_time / total_time
    heating, total = num(S['heating_time']), num(S['total_time'])
    if S.get('scan_length') is not None:
        heating = num(S['scan_length']) / num(L['speed'])
    if S.get('cooling_time') is not None:
        total = heating + num(S['cooling_time'])
    fixed = {
        'direction': num(L['direction']), 'x0': num(L['x0']), 'y0': num(L['y0']),
        'heating_time': heating, 'total_time': total,
        'sampling_interval': num(G['sampling_interval']),
        'ambient_temp': num(S['ambient_temp']),
        'melt_pool_temp': num(S['melt_pool_temp']),
        'length': num(G['length']), 'width': num(G['width']),
        'dx': num(G['dx']), 'dy': num(G['dy']),
        'dz': num(G['dz']) if G.get('dz') is not None else None,
        'metal': json.dumps(cfg.get('metal'), sort_keys=True),
        'fluid': json.dumps(cfg.get('fluid'), sort_keys=True),
    }
    return {'velocity': num(L['speed']), 'spots': spots, 'fixed': fixed}


# %% Input encoding: [velocity, (x, y, r, P) for each spot, t] scaled to [0, 1]
def feature_ranges(params_list):
    vals = {'velocity': [p['velocity'] for p in params_list]}
    for k, name in enumerate(SPOT_FEATURES):
        vals[name] = [s[k] for p in params_list for s in p['spots']]
    return {name: [float(min(v)), float(max(v))] for name, v in vals.items()}


def static_features(params, ranges):
    # spots are an unordered set: sort them (by x, then y) so that the same
    # physical setup always maps to the same input vector
    spots = sorted(params['spots'], key=lambda s: (s[0], s[1]))
    names = ['velocity'] + [n for _ in spots for n in SPOT_FEATURES]
    raw = [params['velocity']] + [v for s in spots for v in s]
    lo = np.array([ranges[n][0] for n in names])
    hi = np.array([ranges[n][1] for n in names])
    span = np.where(hi > lo, hi - lo, 1.0)
    return ((np.array(raw) - lo) / span).astype(np.float32)


TIME_FEATURES = ('t', 'laser_on', 't_since_off')


def encode(static, times, heating_time, time_scale):
    """
    static: (F,) from static_features, times [s] -> (N, F+3)
    The laser is on from t = 0 until heating_time, so the time inputs are
    t, laser on (1/0) and time since the laser switched off, scaled by
    time_scale (the longest simulated time).
    """
    t = np.atleast_1d(np.asarray(times, dtype=np.float64))
    on = t <= heating_time + 1e-9
    since_off = np.maximum(t - heating_time, 0)
    tf = np.stack([t/time_scale, on, since_off/time_scale], 1).astype(np.float32)
    return np.concatenate([np.repeat(static[None], len(t), 0), tf], 1)


def n_inputs(n_spots):
    return 1 + len(SPOT_FEATURES)*n_spots + len(TIME_FEATURES)


def run_timing(meta, run):
    """(sampling_interval, heating_time, total_time) [s] of a cached run"""
    r = meta['runs'][run]
    if 'heating_time' in r:
        return r['sampling_interval'], r['heating_time'], r['total_time']
    # caches from the first version of prepare_sims.py: one timing for all runs
    si = meta['sampling_interval']
    return si, meta['heating_end_frame']*si, (meta['n_frames'] - 1)*si


def time_scale(meta):
    return meta.get('time_scale') or max(run_timing(meta, r)[2] for r in meta['runs'])


# %% Cached dataset
def load_meta(cache_dir):
    with open(Path(cache_dir) / 'meta.json') as f:
        return json.load(f)


def latest_cache(root=Path(__file__).resolve().parent / 'Datasets'):
    """the most recently prepared cache folder (written by prepare_sims.py)"""
    metas = list(Path(root).glob('*/meta.json'))
    return max(metas, key=lambda p: p.stat().st_mtime).parent if metas else None


class SimDataset(torch.utils.data.Dataset):
    """
    Items are (x, T): x = encoded (params, time), T = (1, ny, nx) temperature
    rise normalized as (T - ambient) / (T_max - ambient), same as GenClass.
    """

    def __init__(self, cache_dir, meta, runs, t_stride=1):
        super().__init__()
        self.cache_dir = Path(cache_dir)
        self.runs = list(runs)
        self.timing = {r: run_timing(meta, r) for r in self.runs}
        self.time_scale = time_scale(meta)
        self.scale = meta['T_max'] - meta['ambient']
        self.static = {r: static_features(meta['runs'][r]['params'],
                                          meta['feature_ranges'])
                       for r in self.runs}
        self.index = [(r, f) for r in self.runs
                      for f in meta['runs'][r]['valid_frames']
                      if f % t_stride == 0]
        self._arrays = {}

    def __getstate__(self):
        # memmaps are reopened inside each DataLoader worker
        state = self.__dict__.copy()
        state['_arrays'] = {}
        return state

    def array(self, run):
        if run not in self._arrays:
            self._arrays[run] = np.load(self.cache_dir / f'{run}.npy',
                                        mmap_mode='r')
        return self._arrays[run]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        run, f = self.index[i]
        T = self.array(run)[f].astype(np.float32) / self.scale
        si, heating, _ = self.timing[run]
        x = encode(self.static[run], f*si, heating, self.time_scale)[0]
        return torch.from_numpy(x), torch.from_numpy(T).unsqueeze(0)
