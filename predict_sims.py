# -*- coding: utf-8 -*-
"""
Use a surrogate trained by TrainSims.py.

  # type in heating/total time, speed, spot positions, radii and powers when asked
  python predict_sims.py

  # the same from the command line: times [s], speed [mm/s], then one --spot
  # per laser spot with x, y [mm] (like local_poss), beam radius r0 [mm], power [W]
  python predict_sims.py --heating-time 1.5 --total-time 1.7 --velocity 0.4 \
      --spot 0.1 0.4 0.05 40 --spot 0.3 0.3 0.08 20 --spot 0.2 0.1 0.06 30 --spot 0.4 0.2 0.07 10

  # predict for a simulation config (heating_time / total_time are read from it)
  python predict_sims.py --config my_config.yaml --out pred.npy

  # compare against simulated run(s) from the cache (RMSE + figure)
  python predict_sims.py --run run_20260922_152537_0030

The laser is on from t = 0 until the heating time, then the plate cools until
the total time. Predictions are saved as --out (.npy, temperature [K], shape
(time, y, x)) plus a figure; --dt sets the output time step. --model defaults
to the latest trained model in Results/.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from Model2D import Generator2d, predict_fields
from SimDataset import (SPOT_FEATURES, encode, latest_cache, load_meta,
                        parse_config, run_timing, static_features)

Device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HERE = Path(__file__).resolve().parent  # defaults work from any working directory


class Surrogate:
    """T-CNN, or MT-CNN (T-CNN + M-CNN masker) when the masker was trained."""

    def __init__(self, model_dir, device=Device, masked=True):
        model_dir = Path(model_dir)
        self.device = device

        def load(stage):
            ckpt = torch.load(model_dir/f'{stage}.pt', map_location=device)
            net = Generator2d(**ckpt['model_kwargs']).to(device).eval()
            net.load_state_dict(ckpt['state_dict'])
            return net, ckpt['norm']

        self.masker = None
        if masked and (model_dir/'mtcnn.pt').exists():
            self.model, self.norm = load('mtcnn')
            self.masker, _ = load('mcnn')
        else:
            self.model, self.norm = load('tcnn')
        if self.norm.get('time_encoding') != 'seconds':
            raise SystemExit(f'{model_dir} was trained with an earlier version of the '
                             f'code (fixed heating time). Retrain it with TrainSims.py.')

    def inputs(self, params, times):
        if len(params['spots']) != self.norm['n_spots']:
            raise ValueError(f"model expects {self.norm['n_spots']} spots")
        static = static_features(params, self.norm['feature_ranges'])
        X = encode(static, times, params['heating_time'], self.norm['time_scale'])
        return torch.from_numpy(X).to(self.device)

    def predict(self, params, times):
        """
        params: velocity, spots (SI units) and heating_time [s]; times [s]
        -> temperature fields in Kelvin, shape (len(times), ny, nx)
        """
        X = self.inputs(params, times)
        T = predict_fields(self.model, X, self.masker).cpu().numpy()
        n = self.norm
        return n['ambient'] + (n['T_max'] - n['ambient'])*T


# %% Metrics and plots
def iou(a, b):
    ax = tuple(range(1, a.ndim))
    u = np.logical_or(a, b).sum(ax)
    return np.where(u > 0, np.logical_and(a, b).sum(ax)/np.maximum(u, 1), np.nan)


def frame_max(T):
    return T.reshape(len(T), -1).max(1)


def views(info, T_ref):
    """
    2D views to plot: the field itself (2D models), or for 3D (nz, ny, nx)
    fields the top surface and a lengthwise (x-z) section through the hottest y
    -> [(name, slicer, extent, origin, y label)]
    """
    shape = info['shape']
    ny, nx = shape[-2:]
    top_ext = [0, nx*info['dx']*1e3, 0, ny*info['dy']*1e3]
    if len(shape) == 2:
        return [('', lambda F: F, top_ext, 'lower', 'y [mm]')]
    y_hot = int(np.argmax(T_ref[:, 0].max(axis=(0, 2))))
    nz = shape[0]
    sec_ext = [0, nx*info['dx']*1e3, nz*info['dz']*1e3, 0]
    return [('_top', lambda F: F[:, 0], top_ext, 'lower', 'y [mm]'),
            ('_section', lambda F: F[:, :, y_hot, :], sec_ext, 'upper',
             f'depth [mm]\n(y = {y_hot*info["dy"]*1e3:.2f} mm)')]


def compare_run(sur, run, meta, cache_dir):
    si, heating, total = run_timing(meta, run)
    frames = np.array(meta['runs'][run]['valid_frames'])
    T = np.load(Path(cache_dir)/f'{run}.npy', mmap_mode='r')[frames].astype(np.float32)
    T += meta['ambient']
    times = frames*si
    T_pred = sur.predict({**meta['runs'][run]['params'], 'heating_time': heating}, times)
    err = T_pred - T
    hot = T > meta['ambient'] + 0.1*(meta['T_max'] - meta['ambient'])
    melt = meta['melt_pool_temp']
    stats = {
        'rmse_K': float(np.sqrt((err**2).mean())),
        'rmse_hot_K': float(np.sqrt((err[hot]**2).mean())) if hot.any() else None,
        'max_abs_err_K': float(np.abs(err).max()),
        'peak_T_err_K': float(np.abs(frame_max(T_pred) - frame_max(T)).mean()),
        'iou_melt': float(np.nanmean(iou(T > melt, T_pred > melt)))
        if ((T > melt).any() or (T_pred > melt).any()) else None,
    }
    return times, T, T_pred, stats


def plot_fields(times, T, T_pred, info, title, save):
    """one figure per view (2D: one, 3D: top surface and depth section)"""
    saved = []
    for suffix, cut, ext, origin, ylabel in views(info, T_pred if T is None else T):
        path = Path(save)
        path = path.with_name(path.stem + suffix + path.suffix)
        plot_run(times, None if T is None else cut(T), cut(T_pred), info, title, path,
                 ext, origin, ylabel)
        saved.append(path)
    return saved


def fmt_time(t, end):
    return f'{t*1e3:.1f} ms' if end < 1 else f'{t:.3f} s'


def plot_run(times, T, T_pred, info, title, save, ext=None, origin='lower',
             ylabel='y [mm]'):
    """rows: simulation, CNN, error (only the CNN row when T is None)"""
    he, end = info['heating_time'], times[-1]
    wanted = [he/6, he/2, 5*he/6, he, he + (end - he)/4, end]
    idx = sorted({int(np.argmin(np.abs(times - w))) for w in wanted})
    if ext is None:
        ny, nx = info['shape'][-2:]
        ext = [0, nx*info['dx']*1e3, 0, ny*info['dy']*1e3]
    # depth sections are thin: stretch them vertically so they stay readable
    aspect = 'auto' if origin == 'upper' else 'equal'
    vmax = max((T_pred if T is None else T).max(), 400)
    temp = dict(origin=origin, extent=ext, cmap='jet', vmin=info['ambient'], vmax=vmax,
                aspect=aspect)
    if T is None:
        rows = [('CNN', T_pred)]
    else:
        rows = [('Simulation', T), ('CNN', T_pred), ('Error', T_pred - T)]
        emax = max(np.abs(T_pred - T).max(), 1)
    fig, ax = plt.subplots(len(rows), len(idx),
                           figsize=(3.2*len(idx), max(1.55*len(rows), 2.2)),
                           sharex=True, sharey=True, squeeze=False)
    for a in ax[-1]:
        a.set_xlabel('x [mm]')
    for k, (lbl, F) in enumerate(rows):
        for j, i in enumerate(idx):
            if lbl == 'Error':
                im_err = ax[k, j].imshow(F[i], origin=origin, extent=ext, aspect=aspect,
                                         cmap='seismic', vmin=-emax, vmax=emax)
                rmse = np.sqrt((F[i]**2).mean())
                ax[k, j].set_xlabel(f'x [mm]\nRMSE {rmse:.1f} K', fontsize=9)
            else:
                im_T = ax[k, j].imshow(F[i], **temp)
        ax[k, 0].set_ylabel(f'{lbl}\n{ylabel}', fontsize=9)
    for j, i in enumerate(idx):
        state = 'laser on' if times[i] <= he + 1e-9 else 'cooling'
        ax[0, j].set_title(f't = {fmt_time(times[i], end)} ({state})', fontsize=10)
    n_T = 1 if T is None else 2
    fig.colorbar(im_T, ax=ax[:n_T].ravel().tolist(), label='T [K]', fraction=0.02)
    if T is not None:
        fig.colorbar(im_err, ax=ax[2].ravel().tolist(), label='error [K]', fraction=0.02)
    fig.suptitle(title, fontsize=11)
    fig.savefig(save, dpi=130, bbox_inches='tight')
    plt.close(fig)


def evaluate(model_dir, runs, cache_dir, masked=True, plot=True, fig_dir=None):
    meta = load_meta(cache_dir)
    sur = Surrogate(model_dir, masked=masked)
    fig_dir = Path(fig_dir or model_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for run in runs:
        times, T, T_pred, stats = compare_run(sur, run, meta, cache_dir)
        results[run] = stats
        if plot:
            p = meta['runs'][run]['params']
            _, he, total = run_timing(meta, run)
            info = {**{k: meta.get(k) for k in ('ambient', 'shape', 'dx', 'dy', 'dz')},
                    'heating_time': he}
            plot_fields(times, T, T_pred, info,
                        f"{run}  v={p['velocity']*1e3:.3f} mm/s  "
                        f"P={[round(s[3]) for s in p['spots']]} W  "
                        f"heating {fmt_time(he, total)} of {fmt_time(total, total)}   "
                        f"RMSE={stats['rmse_K']:.1f} K",
                        fig_dir/f'compare_{run}.png')
    return results


def latest_model(root=HERE/'Results'):
    # Results/<dataset>/<model>; prefer completed trainings (val_metrics.json
    # is written at the very end)
    for marker in ('val_metrics.json', 'tcnn.pt'):
        dirs = [p.parent for p in Path(root).glob(f'*/*/{marker}')]
        if dirs:
            return max(dirs, key=lambda d: (d/marker).stat().st_mtime)
    return None


def model_cache(model_dir):
    """the prepared data the model was trained on"""
    try:
        with open(Path(model_dir)/'train_config.json') as f:
            cache = Path(json.load(f)['cache'])
        if (cache/'meta.json').exists():
            return cache
    except (OSError, KeyError):
        pass
    return latest_cache()


def training_velocities(model_dir, cache_dir):
    try:
        with open(Path(model_dir)/'train_config.json') as f:
            runs = json.load(f)['train_runs']
        meta = load_meta(cache_dir)
        return sorted({meta['runs'][r]['params']['velocity'] for r in runs})
    except (OSError, KeyError):
        return None


# %% Predictions from typed-in parameters
# user units: name -> (label, unit, factor from the SI units used by the model)
UNITS = {'velocity': ('scan speed', 'mm/s', 1e3), 'x': ('x position', 'mm', 1e3),
         'y': ('y position', 'mm', 1e3), 'r': ('beam radius r0', 'mm', 1e3),
         'P': ('power', 'W', 1)}


def params_from_user(velocity, spots, heating_time, total_time):
    """velocity [mm/s], spots [(x [mm], y [mm], r0 [mm], P [W])], times [s] -> SI"""
    return {'velocity': velocity/1e3,
            'spots': [(x/1e3, y/1e3, r/1e3, P) for x, y, r, P in spots],
            'heating_time': heating_time, 'total_time': total_time}


def ask_params(norm):
    R = norm['feature_ranges']

    def ask(text):
        while True:
            try:
                s = input(f'  {text}: ')
            except EOFError:
                raise SystemExit('No input available, use the command line options instead')
            try:
                return float(s)
            except ValueError:
                print('  please enter a number')

    def ask_feature(name):
        label, unit, k = UNITS[name]
        return ask(f'{label} [{unit}] (data: {R[name][0]*k:.4g} to {R[name][1]*k:.4g})')

    print('Enter the simulation settings. The laser is on from t = 0 until the '
          'heating time.\nSpot positions are relative to the laser start point, '
          'like local_poss in the config files.')
    he = ask(f"heating time [s] (training data: {norm['train_heating_times']})")
    total = ask(f"total time [s] (longest simulation: {norm['time_scale']:g})")
    v = ask_feature('velocity')
    spots = []
    for k in range(norm['n_spots']):
        print(f"Spot {k+1} of {norm['n_spots']}:")
        spots.append([ask_feature(n) for n in SPOT_FEATURES])
    return params_from_user(v, spots, he, total)


def check_inputs(params, norm, train_vels):
    he, total = params['heating_time'], params['total_time']
    if not 0 < he <= total:
        raise SystemExit(f'Need 0 < heating time ({he:g} s) <= total time ({total:g} s)')
    R = norm['feature_ranges']
    vals = [('velocity', params['velocity'])]
    vals += [(n, s[k]) for s in params['spots'] for k, n in enumerate(SPOT_FEATURES)]
    for name, v in vals:
        label, unit, k = UNITS[name]
        lo, hi = R[name]
        tol = 1e-6*abs(hi)
        if not lo - tol <= v <= hi + tol:
            print(f'WARNING: {label} {v*k:.4g} {unit} is outside the data range '
                  f'({lo*k:.4g} to {hi*k:.4g} {unit})')
    if train_vels and not np.isclose(params['velocity'], train_vels).any():
        print(f"WARNING: speed {params['velocity']*1e3:.3f} mm/s was not in the "
              f"training data {[round(v*1e3, 3) for v in train_vels]} mm/s, "
              f"expect larger errors")
    hs = norm['train_heating_times']
    if not min(hs) - 1e-9 <= he <= max(hs) + 1e-9:
        print(f'WARNING: heating time {he:g} s is outside the training data '
              f'({min(hs):g} to {max(hs):g} s), expect large errors')
    elif not np.isclose(he, hs).any():
        print(f'note: heating time {he:g} s was not in the training data {hs} s, '
              f'the model interpolates')
    if total > norm['time_scale'] + 1e-9:
        print(f"WARNING: total time {total:g} s is longer than any training "
              f"simulation ({norm['time_scale']:g} s), expect large errors after that")
    if total - he > norm['train_max_cooling'] + 1e-9:
        print(f"WARNING: {total - he:g} s of cooling is longer than in any training "
              f"simulation ({norm['train_max_cooling']:g} s)")


def check_config_settings(fixed, meta):
    """grid / ambient must match the training data (they are not model inputs)"""
    pool = meta.get('pool', 1)  # 3D caches may be block-averaged
    ny, nx = meta.get('original_shape', meta['shape'])[-2:]
    dx, dy = meta['dx']/pool, meta['dy']/pool
    trained = {'length': nx*dx, 'width': ny*dy, 'dx': dx, 'dy': dy,
               'ambient_temp': meta['ambient']}
    for k, v in trained.items():
        if not np.isclose(fixed[k], v):
            print(f'WARNING: {k} = {fixed[k]:g} in this config, but all training '
                  f'simulations used {k} = {v:g}. It is not a model input, so the '
                  f'prediction is for {k} = {v:g}')


def output_times(total, dt):
    if dt <= 0:
        raise SystemExit('--dt must be > 0')
    return np.arange(int(np.floor(total/dt + 1e-9)) + 1)*dt


def predict_and_save(sur, params, info, title, out, plot, times):
    sur.predict(params, [0])  # GPU warm-up, so the timing below is representative
    t0 = time.time()
    T = sur.predict(params, times)
    dt = time.time() - t0
    np.save(out, T.astype(np.float32))

    melt, he, end = info['melt_pool_temp'], params['heating_time'], times[-1]
    is3d = T.ndim == 4
    # melted area (2D, mm^2) or volume (3D, mm^3)
    cell = info['dx']*info['dy']*1e6*(info['dz']*1e3 if is3d else 1)
    what = f"{'volume' if is3d else 'area'} > {melt:g} K [mm^{3 if is3d else 2}]"
    step_tab = 0.25 if end >= 1 else end/8
    print(f"\n{'time':>10s} {'laser':>6s} {'peak T [K]':>11s} {what:>26s}")
    for target in sorted(set(np.arange(0, end + 1e-12, step_tab)) | {he, end}):
        i = int(np.argmin(np.abs(times - target)))
        print(f"{fmt_time(times[i], end):>10s} {'on' if times[i] <= he + 1e-9 else 'off':>6s} "
              f"{T[i].max():11.0f} {(T[i] > melt).sum()*cell:26.5f}")
    step = times[1] - times[0] if len(times) > 1 else 0
    print(f'\npredicted {len(T)} time steps (dt = {step:g} s, t = 0 to {end:g} s, '
          f'laser on until {he:g} s) in {dt:.2f} s')
    print(f"temperature history [K], shape {T.shape} ({'time, z, y, x' if is3d else 'time, y, x'}), "
          f'{Path(out).stat().st_size/2**20:.0f} MB: {Path(out).resolve()}')
    for p in plot_fields(times, None, T, {**info, 'heating_time': he}, title, plot):
        print(f'figure: {p.resolve()}')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', help='TrainSims.py output dir (default: latest)')
    ap.add_argument('--cache', help='prepared data (default: the one the model '
                                    'was trained on)')
    ap.add_argument('--heating-time', type=float,
                    help='laser on from t = 0 until this time [s]')
    ap.add_argument('--total-time', type=float, help='predict until this time [s]')
    ap.add_argument('--velocity', type=float, help='scan speed [mm/s]')
    ap.add_argument('--spot', type=float, nargs=4, action='append',
                    metavar=('X', 'Y', 'R', 'P'),
                    help='one laser spot: x, y [mm] (like local_poss), beam '
                         'radius r0 [mm], power [W]; repeat for every spot')
    ap.add_argument('--config', help='simulation YAML to predict (its heating/total '
                                     'time are used unless given above)')
    ap.add_argument('--run', nargs='*', help='compare against cached run(s)')
    ap.add_argument('--dt', type=float, help='output time step [s] (default: the '
                                             'sampling interval of the training data)')
    ap.add_argument('--out', default='prediction.npy')
    ap.add_argument('--plot', help='prediction figure (default: --out with .png)')
    ap.add_argument('--no-mask', action='store_true', help='use T-CNN only')
    args = ap.parse_args()
    from_params = args.velocity is not None or args.spot
    interactive = not (args.run or args.config or from_params)
    args.model = args.model or latest_model()
    if args.model is None:
        raise SystemExit(f"No trained model found in {HERE/'Results'}, "
                         f"run TrainSims.py first")
    args.cache = Path(args.cache) if args.cache else model_cache(args.model)
    print(f'model: {args.model}\ndata : {args.cache}')

    if args.run:
        res = evaluate(args.model, args.run, args.cache, masked=not args.no_mask)
        print(json.dumps(res, indent=1))
        print(f'figures saved in {args.model}')
    if args.config or from_params or interactive:
        sur = Surrogate(args.model, masked=not args.no_mask)
        n = sur.norm['n_spots']
        if args.config:
            params = parse_config(args.config)
            check_config_settings(params['fixed'], load_meta(args.cache))
            params['heating_time'] = args.heating_time or params['fixed']['heating_time']
            params['total_time'] = args.total_time or params['fixed']['total_time']
            name = Path(args.config).name
        elif interactive:
            print('No options given: interactive input (see --help for all options)\n')
            params = ask_params(sur.norm)
            name = 'input'
        else:
            if args.velocity is None or len(args.spot or []) != n:
                raise SystemExit(f'Give --velocity and {n} --spot options '
                                 f'(got {len(args.spot or [])} spots)')
            if args.heating_time is None or args.total_time is None:
                raise SystemExit(f"Give --heating-time and --total-time [s] (training "
                                 f"data: heating {sur.norm['train_heating_times']} s, "
                                 f"total up to {sur.norm['time_scale']:g} s)")
            params = params_from_user(args.velocity, args.spot,
                                      args.heating_time, args.total_time)
            name = 'input'
        check_inputs(params, sur.norm, training_velocities(args.model, args.cache))
        title = (f"{name}  v={params['velocity']*1e3:.3f} mm/s  "
                 f"P={[round(s[3], 1) for s in params['spots']]} W  "
                 f"heating {params['heating_time']:g} of {params['total_time']:g} s  "
                 f"(prediction)")
        predict_and_save(sur, params, sur.norm, title, args.out,
                         args.plot or str(Path(args.out).with_suffix('.png')),
                         output_times(params['total_time'], args.dt or sur.norm['dt']))


if __name__ == '__main__':
    main()
