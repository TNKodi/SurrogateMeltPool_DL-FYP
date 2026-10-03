# -*- coding: utf-8 -*-
"""
Trains the melt-pool surrogate on the 2D multi-spot laser simulations,
following Train.py / GenClass.py:
  1) T-CNN   : temperature field from (process parameters, t)
  2) M-CNN   : masker, initialized from the T-CNN (transfer learning)
  3) MT-CNN  : new T-CNN trained with the masker's output applied

    python prepare_sims.py                  # once, builds Datasets/sims_cache
    python TrainSims.py --epochs 100
"""
import argparse
import json
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from Model2D import Generator2d, UP_TYPES
from SimDataset import (SimDataset, latest_cache, load_meta, n_inputs,
                        run_timing, time_scale)
from predict_sims import evaluate

Device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HERE = Path(__file__).resolve().parent  # defaults work from any working directory


def get_train_val(runs, val_frac, seed=0, val_runs=None):
    runs = sorted(runs)
    if val_runs:
        val = [r for r in runs if r in val_runs]
    else:
        rng = np.random.default_rng(seed)  # reproducible split
        n_val = max(1, int(round(val_frac*len(runs))))
        val = sorted(rng.choice(runs, n_val, replace=False).tolist())
    return [r for r in runs if r not in val], val


def stage_loss(stage, net, x, T, masker, mask_thr, criterion=nn.MSELoss()):
    if stage == 'mcnn':
        return criterion(net(x, mask=True), (T > mask_thr).float())
    T_pred = net(x)
    if stage == 'mtcnn':
        with torch.no_grad():
            mask = masker(x, mask=True) < 0.5
        T_pred = T_pred.masked_fill(mask, 0)
    return criterion(T_pred, T)


def train_stage(stage, net, loaders, args, ckpt_extra, out_dir, masker=None):
    print(f'\n{"="*60}\nTraining {stage.upper()}\n{"="*60}')
    opt = optim.Adam(net.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.2, patience=3)
    hist = {'train': [], 'val': [], 'lr': []}
    best_val, best_state, since_best = np.inf, None, 0

    for epoch in range(args.epochs):
        t0 = time.time()
        net.train()
        losses = []
        for x, T in tqdm(loaders['train'], desc=f'{stage} {epoch+1}/{args.epochs}',
                         leave=False, mininterval=2):
            x, T = x.to(Device, non_blocking=True), T.to(Device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = stage_loss(stage, net, x, T, masker, args.mask_thr_norm)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        train_loss = float(np.mean(losses))
        scheduler.step(train_loss)

        net.eval()
        with torch.no_grad():
            val_loss = float(np.mean([
                stage_loss(stage, net, x.to(Device), T.to(Device), masker,
                           args.mask_thr_norm).item()
                for x, T in loaders['val']]))
        hist['train'].append(train_loss)
        hist['val'].append(val_loss)
        hist['lr'].append(opt.param_groups[0]['lr'])

        improved = val_loss < best_val
        if improved:
            best_val, best_state, since_best = val_loss, deepcopy(net.state_dict()), 0
            torch.save({'stage': stage, 'epoch': epoch+1, 'val_loss': val_loss,
                        'state_dict': best_state, **ckpt_extra}, out_dir/f'{stage}.pt')
        else:
            since_best += 1
        print(f'{stage} epoch {epoch+1:3d}/{args.epochs} | train {train_loss:.3e} | '
              f'val {val_loss:.3e}{" *" if improved else "  "} | '
              f'lr {hist["lr"][-1]:.1e} | {time.time()-t0:.0f}s', flush=True)
        with open(out_dir/f'history_{stage}.json', 'w') as f:
            json.dump(hist, f)
        if args.early_stop and since_best >= args.early_stop:
            print(f'early stop: no val improvement for {args.early_stop} epochs')
            break

    net.load_state_dict(best_state)  # continue with the best-validation weights
    plot_history(hist, stage, out_dir/f'loss_{stage}.png')
    return net


def plot_history(hist, stage, save):
    plt.figure(figsize=(6, 4))
    plt.semilogy(range(1, len(hist['train'])+1), hist['train'], label='train')
    plt.semilogy(range(1, len(hist['val'])+1), hist['val'], label='val')
    plt.xlabel('epoch')
    plt.ylabel('MSE (normalized)')
    plt.title(stage.upper())
    plt.grid(linestyle='--')
    plt.legend()
    plt.savefig(save, dpi=120, bbox_inches='tight')
    plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', help='prepared data (default: the most recent '
                                    'Datasets/*_cache from prepare_sims.py)')
    ap.add_argument('--out', default=None, help='default: Results/sims/<model name>')
    ap.add_argument('--epochs', type=int, default=100, help='per stage')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--up', choices=list(UP_TYPES), default='bilinear',
                    help='bilinear (paper default) | 4x4 or 2x2 transposed conv')
    ap.add_argument('--channels', type=int, nargs='+', default=[128, 64, 32, 16, 8, 4])
    ap.add_argument('--fc-hiddens', type=int, nargs='*', default=[])
    ap.add_argument('--stages', nargs='+', default=['tcnn', 'mcnn', 'mtcnn'],
                    choices=['tcnn', 'mcnn', 'mtcnn'])
    ap.add_argument('--mask-thr', type=float, default=1.0,
                    help='M-CNN target: T > ambient + this [K]')
    ap.add_argument('--val-frac', type=float, default=0.2)
    ap.add_argument('--val-runs', nargs='*', help='explicit validation runs')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--t-stride', type=int, default=1,
                    help='use every n-th frame for training (faster epochs)')
    ap.add_argument('--early-stop', type=int, default=15,
                    help='stop a stage after this many epochs without val '
                         'improvement (0 = off)')
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    args.cache = Path(args.cache) if args.cache else latest_cache()
    if args.cache is None:
        raise SystemExit('No prepared data found, run prepare_sims.py first')
    meta = load_meta(args.cache)
    scale = meta['T_max'] - meta['ambient']
    args.mask_thr_norm = args.mask_thr / scale

    name = (f"FC{args.fc_hiddens}_CNN{args.channels}_{args.up}"
            .replace(' ', '').replace(',', '-'))
    out_dir = Path(args.out or HERE/'Results'/meta.get('dataset', 'sims')/name)
    if args.out is None and any(out_dir.glob('*.pt')):
        # keep the earlier trained model, write this run to a new folder
        out_dir = out_dir.with_name(f"{name}_{time.strftime('%Y%m%d_%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    test_runs = []
    if 'split' in meta and not args.val_runs:
        # fixed train / val / test split from make_split.py
        train_runs, val_runs, test_runs = (meta['split'][s] for s in ('train', 'val', 'test'))
    else:
        train_runs, val_runs = get_train_val(list(meta['runs']), args.val_frac,
                                             args.seed, args.val_runs)
    train_ds = SimDataset(args.cache, meta, train_runs, args.t_stride)
    val_ds = SimDataset(args.cache, meta, val_runs)
    kw = dict(batch_size=args.batch_size, num_workers=args.workers,
              pin_memory=Device.type == 'cuda',
              persistent_workers=args.workers > 0)
    loaders = {'train': DataLoader(train_ds, shuffle=True, drop_last=True, **kw),
               'val': DataLoader(val_ds, shuffle=False, **kw)}

    vel = lambda rs: sorted({round(meta['runs'][r]['params']['velocity']*1e3, 3) for r in rs})
    heat = lambda rs: sorted({round(run_timing(meta, r)[1], 4) for r in rs})
    print(f'Device: {Device} | data: {args.cache} | output: {out_dir}')
    print(f'train: {len(train_runs)} runs, {len(train_ds)} frames, '
          f'v={vel(train_runs)} mm/s, heating={heat(train_runs)} s')
    print(f'val  : {len(val_runs)} runs, {len(val_ds)} frames, '
          f'v={vel(val_runs)} mm/s, heating={heat(val_runs)} s')
    if test_runs:
        print(f'test : {len(test_runs)} runs (held out, evaluated only at the end)')
    print(f"grid: {meta['shape']} | batch size {args.batch_size}")

    model_kwargs = dict(in_features=n_inputs(meta['n_spots']),
                        out_shape=tuple(meta['shape']),
                        fc_hiddens=args.fc_hiddens, channels=args.channels,
                        up=args.up)
    timings = [run_timing(meta, r) for r in train_runs]
    norm = {**{k: meta[k] for k in ('ambient', 'T_max', 'feature_ranges', 'n_spots',
                                    'shape', 'melt_pool_temp', 'dx', 'dy')},
            'dz': meta.get('dz'),
            # time inputs: t, laser on, time since off (laser on from t = 0)
            'time_encoding': 'seconds', 'time_scale': time_scale(meta),
            'train_heating_times': sorted({h for _, h, _ in timings}),
            'train_total_times': sorted({t for _, _, t in timings}),
            'train_max_cooling': max(t - h for _, h, t in timings),
            'dt': Counter(si for si, _, _ in timings).most_common(1)[0][0]}
    extra = {'model_kwargs': model_kwargs, 'norm': norm}
    cfg = {**{k: v for k, v in vars(args).items()}, 'train_runs': train_runs,
           'val_runs': val_runs, 'test_runs': test_runs,
           'model_kwargs': model_kwargs, 'norm': norm}
    with open(out_dir/'train_config.json', 'w') as f:
        json.dump(cfg, f, indent=1, default=str)

    model = Generator2d(**model_kwargs).to(Device)
    print(f'parameters: {sum(p.numel() for p in model.parameters()):,}')
    masker = None
    if 'tcnn' in args.stages:
        model = train_stage('tcnn', model, loaders, args, extra, out_dir)
    if 'mcnn' in args.stages:
        if 'tcnn' not in args.stages:
            model.load_state_dict(torch.load(out_dir/'tcnn.pt')['state_dict'])
        masker = train_stage('mcnn', deepcopy(model), loaders, args, extra, out_dir)
    if 'mtcnn' in args.stages:
        if masker is None:
            masker = Generator2d(**model_kwargs).to(Device)
            masker.load_state_dict(torch.load(out_dir/'mcnn.pt')['state_dict'])
        masker.requires_grad_(False).eval()
        train_stage('mtcnn', Generator2d(**model_kwargs).to(Device), loaders,
                    args, extra, out_dir, masker=masker)

    # evaluation of the saved checkpoints on the validation (and test) runs
    masked = (out_dir/'mtcnn.pt').exists()
    for name, runs in (('val', val_runs), ('test', test_runs)):
        if not runs:
            continue
        print(f'\n{name} metrics ({"MT-CNN" if masked else "T-CNN"}):')
        res = evaluate(out_dir, runs, args.cache, masked=masked,
                       fig_dir=out_dir/f'figures_{name}')
        for run, s in res.items():
            print(f"{run}: RMSE {s['rmse_K']:.1f} K | RMSE(hot) "
                  f"{s['rmse_hot_K'] or float('nan'):.1f} K | peak-T err "
                  f"{s['peak_T_err_K']:.1f} K | max err {s['max_abs_err_K']:.0f} K")
        keys = ('rmse_K', 'rmse_hot_K', 'peak_T_err_K')
        mean = {k: float(np.mean([s[k] for s in res.values() if s[k] is not None]))
                for k in keys}
        print(f"{name} mean: " + ' | '.join(f'{k} {v:.1f}' for k, v in mean.items()))
        with open(out_dir/f'{name}_metrics.json', 'w') as f:
            json.dump({'mean': mean, 'runs': res}, f, indent=1)
    print(f'\nSaved checkpoints, curves and comparison figures in {out_dir}')


if __name__ == '__main__':
    main()
