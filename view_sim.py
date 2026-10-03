# -*- coding: utf-8 -*-
"""
Visualize one simulation run (temperature_history.zarr + its config).

  python view_sim.py run_20260922_152537_0030            # searched in ../datasets/*
  python view_sim.py ../datasets/FYP_Simulations/run_20260922_152537_0030
  python view_sim.py run_20260922_152537_0030 --times 0.1 0.5 1.0 1.6
  python view_sim.py run_20260922_152537_0030 --video    # also an .mp4 of the run
  python view_sim.py run_20260922_152537_0030 --show     # open the figure window

The figure shows temperature maps (laser spots drawn as circles while the laser
is on, melt-pool boundary in white) and the peak temperature / melted area over
time. Output goes to Results/sim_views/ unless --out is given.
"""
import argparse
from pathlib import Path

import matplotlib
import numpy as np

from SimDataset import find_used_config, parse_config
from prepare_sims import read_frames, read_zarr_meta

HERE = Path(__file__).resolve().parent


def find_run(run):
    p = Path(run)
    if p.is_dir():
        return p
    hits = sorted((HERE.parent/'datasets').glob(f'*/{run}'))
    if not hits:
        raise SystemExit(f'Run "{run}" not found (give its folder path, or a name '
                         f'inside {HERE.parent/"datasets"})')
    return hits[0]


def load_run(run_dir):
    z = run_dir/'results'/'temperature_history.zarr'
    zm = read_zarr_meta(z)
    if zm is None:  # broken metadata: borrow it from another run of the dataset
        for other in run_dir.parent.glob('run_*/results/temperature_history.zarr'):
            zm = read_zarr_meta(other)
            if zm is not None:
                print(f'note: {z}/.zarray is empty, using the metadata of {other.parent.parent.name}')
                break
        else:
            raise SystemExit(f'{z}: no readable .zarray')
    T, valid = read_frames(z, zm)
    cfg = find_used_config(run_dir)
    return T, valid, (parse_config(cfg) if cfg else None), cfg


def ffmpeg_works():
    # matplotlib only checks that ffmpeg exists; a broken install fails when run
    import subprocess
    try:
        return subprocess.run([matplotlib.rcParams['animation.ffmpeg_path'], '-version'],
                              capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def spot_positions(p, t):
    """laser spot centres [m] at time t (the spot pattern moves with the scan speed)"""
    f = p['fixed']
    a = np.deg2rad(f['direction'])
    s = p['velocity']*min(t, f['heating_time'])
    return [(f['x0'] + x + s*np.cos(a), f['y0'] + y + s*np.sin(a), r) for x, y, r, _ in p['spots']]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('run', help='run folder, or run name inside ../datasets/*')
    ap.add_argument('--times', type=float, nargs='+', help='times to show [s]')
    ap.add_argument('--out', help='figure path (default Results/sim_views/<run>.png)')
    ap.add_argument('--video', nargs='?', const='', default=None,
                    help='also save an animation (.mp4, or .gif if ffmpeg is missing); '
                         'optional path')
    ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--show', action='store_true', help='open the figure window')
    args = ap.parse_args()
    if not args.show:
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.patches import Circle

    run_dir = find_run(args.run)
    T, valid, p, cfg = load_run(run_dir)
    nt, ny, nx = T.shape
    name = run_dir.name
    print(f'run: {run_dir}\nconfig: {cfg.name if cfg else "NONE"} | frames: {valid.sum()}/{nt} valid')
    if not valid.any():
        raise SystemExit('No readable frames in this run')
    if not valid.all():
        print(f'WARNING: {nt - valid.sum()} frames are missing or corrupt (shown as gaps)')

    if p:
        f = p['fixed']
        si, he, melt, amb = f['sampling_interval'], f['heating_time'], f['melt_pool_temp'], f['ambient_temp']
        dx, dy = f['dx']*1e3, f['dy']*1e3  # mm
        unit, tunit = 'mm', 's'
        title = (f"{name}\nv = {p['velocity']*1e3:.3f} mm/s | "
                 f"P = {[round(s[3]) for s in p['spots']]} W | "
                 f"r0 = {[round(s[2]*1e6) for s in p['spots']]} µm | "
                 f"heating {he:g} s of {f['total_time']:g} s")
    else:  # no config: plot in frames and grid cells
        si, he, melt, amb, dx, dy = 1, None, None, float(np.nanmin(T)), 1, 1
        unit, tunit = 'cells', 'frame'
        title = f'{name}\n(no config file: laser parameters unknown)'
    times = np.arange(nt)*si
    ext = [0, nx*dx, 0, ny*dy]

    # frames to show
    if args.times:
        wanted = args.times
    elif he:
        total = times[-1]
        wanted = [he/6, he/2, 5*he/6, he, he + (total - he)/4, total]
    else:
        wanted = np.linspace(0, times[-1], 6)
    vi = np.flatnonzero(valid)
    idx = sorted({int(vi[np.argmin(np.abs(times[vi] - w))]) for w in wanted})

    vmax = float(np.nanmax(T))
    imkw = dict(origin='lower', extent=ext, cmap='jet', vmin=amb, vmax=max(vmax, amb + 1))

    def draw_frame(ax, i):
        im = ax.imshow(T[i], **imkw)
        if melt and np.nanmax(T[i]) > melt:
            ax.contour(T[i], levels=[melt], colors='white', linewidths=0.8,
                       origin='lower', extent=ext)
        if p and times[i] <= he:
            for x, y, r in spot_positions(p, times[i]):
                ax.add_patch(Circle((x*1e3, y*1e3), r*1e3, fill=False, ec='white',
                                    lw=0.8, ls='--'))
        return im

    # %% figure: temperature maps + time curves
    n = len(idx)
    cols = min(n, 3)
    rows = int(np.ceil(n/cols))
    fig = plt.figure(figsize=(5.2*cols, 2.3*rows + 3.2))
    gs = fig.add_gridspec(rows + 1, cols, height_ratios=[1]*rows + [1.25])
    for k, i in enumerate(idx):
        ax = fig.add_subplot(gs[k//cols, k % cols])
        im = draw_frame(ax, i)
        state = 'laser on' if (he is not None and times[i] <= he) else ('cooling' if he else '')
        ax.set_title(f't = {times[i]:g} {tunit}  {state}   max {np.nanmax(T[i]):.0f} K', fontsize=9)
        ax.set_xlabel(f'x [{unit}]', fontsize=8)
        ax.set_ylabel(f'y [{unit}]', fontsize=8)
        ax.tick_params(labelsize=7)
    fig.colorbar(im, ax=fig.axes, label='T [K]', fraction=0.015, pad=0.01)

    ax = fig.add_subplot(gs[rows, :])
    peak = np.where(valid, np.nanmax(T.reshape(nt, -1), 1), np.nan)
    ax.plot(times, peak, color='tab:red', lw=1.6, label='peak temperature')
    if melt:
        ax.axhline(melt, color='tab:red', ls=':', lw=1, label=f'melt temperature {melt:g} K')
    if he:
        ax.axvspan(0, he, color='orange', alpha=0.12, label='laser on')
    for i in idx:
        ax.axvline(times[i], color='gray', lw=0.6, ls='--')
    ax.set_xlabel(f'time [{tunit}]')
    ax.set_ylabel('peak T [K]', color='tab:red')
    ax.set_xlim(times[0], times[-1])
    ax.grid(ls='--', alpha=0.5)
    if melt:
        area = np.where(valid, (T > melt).sum((1, 2))*dx*dy, np.nan)
        ax2 = ax.twinx()
        ax2.plot(times, area, color='tab:blue', lw=1.2, label='melted area')
        ax2.set_ylabel(f'melted area [{unit}²]', color='tab:blue')
        ax2.set_ylim(bottom=0)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=8, loc='upper right')
    else:
        ax.legend(fontsize=8, loc='upper right')
    fig.suptitle(title, fontsize=11)

    out = Path(args.out) if args.out else HERE/'Results'/'sim_views'/f'{name}.png'
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches='tight')
    print(f'figure: {out.resolve()}')
    print(f'peak temperature {np.nanmax(T):.0f} K at t = {times[np.nanargmax(peak)]:g} {tunit}'
          + (f' | melted at {int((peak > melt).sum())} of {int(valid.sum())} frames' if melt else ''))

    # %% optional animation
    if args.video is not None:
        use_ffmpeg = ffmpeg_works()
        vpath = Path(args.video) if args.video else out.with_suffix('.mp4' if use_ffmpeg else '.gif')
        if vpath.suffix == '.mp4' and not use_ffmpeg:
            vpath = vpath.with_suffix('.gif')
            print('ffmpeg is missing or does not run, writing a GIF instead')
        vfig, vax = plt.subplots(figsize=(8, 3.8))
        vim = draw_frame(vax, vi[0])
        vfig.colorbar(vim, ax=vax, label='T [K]')
        vax.set_xlabel(f'x [{unit}]')
        vax.set_ylabel(f'y [{unit}]')

        def update(i):
            for c in vax.collections + vax.patches:
                c.remove()
            vim.set_data(T[i])
            if melt and np.nanmax(T[i]) > melt:
                vax.contour(T[i], levels=[melt], colors='white', linewidths=0.8,
                            origin='lower', extent=ext)
            if p and times[i] <= he:
                for x, y, r in spot_positions(p, times[i]):
                    vax.add_patch(Circle((x*1e3, y*1e3), r*1e3, fill=False, ec='white',
                                         lw=0.8, ls='--'))
            state = 'laser on' if (he is not None and times[i] <= he) else ('cooling' if he else '')
            vax.set_title(f'{name}   t = {times[i]:.3f} {tunit}  {state}   '
                          f'max {np.nanmax(T[i]):.0f} K', fontsize=9)
            return [vim]

        writer = animation.FFMpegWriter(fps=args.fps) if vpath.suffix == '.mp4' \
            else animation.PillowWriter(fps=args.fps)
        animation.FuncAnimation(vfig, update, frames=vi, blit=False).save(vpath, writer=writer, dpi=110)
        plt.close(vfig)
        print(f'video: {vpath.resolve()} ({len(vi)} frames at {args.fps} fps)')

    if args.show:
        plt.show()
    plt.close('all')


if __name__ == '__main__':
    main()
