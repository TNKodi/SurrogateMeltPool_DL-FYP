# Project context for Claude Code

Final-year project (FYP): a CNN surrogate that predicts the temperature field of
multi-spot laser heating simulations. It adapts BaratiLab's SurrogateMeltPool_DL
(Hemmasian et al., Additive Manufacturing Letters 5, 2023: T-CNN, M-CNN masker,
MT-CNN) to the user's own simulator. The original paper code (`Train.py`,
`GenClass.py`, `Model.py`, `Dataset.py`, `utils.py`, `Main.ipynb`) is kept unchanged;
the `*sims*` files are ours. See `README_sims.md` for usage of the scripts.

Work so far was done on a Windows laptop (RTX 3060 6 GB, overheats and throttles).
Training is moving to a server because full-resolution 3D is too slow on the laptop.

## Repository map

| file | purpose |
|---|---|
| `make_split.py` | checks run folders (log complete, frame files non-empty, frame count) and makes a shuffled train/val/test split stratified by speed -> `splits/<dataset>_split.json/.csv` |
| `prepare_sims3d.py` | 3D cache from a split file: decodes every zarr frame, optional block-mean `--pool k`, writes `Datasets/<dataset>_3d_pool<k>_cache/<run>.npy` (float16 T - ambient) + `meta.json` |
| `prepare_sims.py` | same for the older 2D datasets (rejects z > 1) |
| `SimDataset.py` | YAML config parsing, input encoding, PyTorch dataset over a cache |
| `Model2D.py` | `Generator2d`: the paper's generator for 2D or 3D output (dims follow `out_shape`), `predict_fields` |
| `TrainSims.py` | trains T-CNN -> M-CNN -> MT-CNN, saves checkpoints/curves, evaluates val and test at the end |
| `predict_sims.py` | `Surrogate` class; predictions from typed-in settings / a config; `--run` compares with simulations |
| `view_sim.py` | figure/video of one 2D simulation run |

Defaults resolve relative to the script folder. `TrainSims.py` uses the newest
`Datasets/*_cache` unless `--cache` is given and never overwrites a trained model
(new timestamped folder). `predict_sims.py` uses the latest *completed* model in
`Results/*/*` (one with `val_metrics.json`). Large outputs (`Datasets/*_cache/`,
`Results/*/` except the paper's `Results/Ti64-*`) are git-ignored.

## Simulation data (facts learned the hard way)

- Run folder: `run_<date>_<time>_<idx>/{configs/*.yaml, logs/simulation.log, results/temperature_history.zarr, results/laser_simulation.mp4}`.
  Zarr v2, one chunk per frame, blosc/zstd, float32 Kelvin, shape `(time, z, y, x)`; **z = 0 is the top surface**.
- Grid 5 x 2 x 0.5 mm, 10 um cells -> `(50, 200, 500)`; ambient 300 K, melt temperature 1670 K.
- Config: `scan_length` (if set) gives heating time = scan_length / speed and `cooling_time` gives
  total = heating + cooling; `heating_time` / `total_time` are then ignored. `parse_config` handles this.
- Laser on from t = 0 until the heating time. 4 spots; `local_poss` are relative to `x0, y0` (1 mm, 1 mm);
  power P = i0 * pi * r0^2. PyYAML reads numbers like `6e-05` as strings (cast with float).
- Saved frames = ceil(total / sampling_interval) + 1; frame 0 is saved after the first time step
  (already slightly heated, up to ~395 K).
- If a log has several "Config archived" lines, the config of the last completed run is the right one
  (`find_used_config`).
- Copies from the simulation PC have been cut off several times (0-byte chunk files, empty `.zarray`).
  Always check data after copying; unfinished simulations have no "Simulation complete" in the log.

## Current dataset: `Dataset` (3D)

- 194 run folders. Only the 166 complete runs from 3 Oct (`run_20261003_010428_0000`..`0165`) are used:
  fast scans 121-382 mm/s (17 speeds), heating 8.4-26.5 ms, cooling 12 ms, frames every 0.5 ms
  (43-78 frames). `0166`-`0173` never finished. The 20 runs from 2 Oct use a different setup
  (0.69/0.85 mm/s, 1.5 s heating) and are deliberately excluded (time scales ~1000x apart).
- Peak temperature is 1707 K, only 37 K above melting: the melt pool is tiny (~50 voxels/frame at
  10 um). Block-averaging to 20 um (`--pool 2`) removes it completely (max 1634 K), which is why the
  user chose full 10 um resolution. Heat reaches almost the whole volume (every depth layer warms
  > 50 K), so cropping to a region of interest does not help.
- Split (`splits/Dataset_split.json`, seed 0, pattern `run_20261003_*`): 116 train / 25 val / 25 test,
  every speed in train. Keep the test runs for the final evaluation only.
- The split file stores the laptop path `G:\Test\Dataset` as `source`. On another machine regenerate it:
  `python make_split.py --src <path to Dataset> --pattern "run_20261003_*"`. With the same 166 runs
  present the result is identical (deterministic); check that the train/val/test lists match the
  committed file before training.

## Model

- 20 inputs, each scaled to about [0, 1] with ranges from the training runs: speed; x, y, r0, P for each
  of the 4 spots (sorted by x, then y); time t, laser on (1/0), time since laser off (times divided by
  the longest simulated time). Total time only sets the prediction range.
- Output: (T - 300 K) / (T_max - 300 K) on the whole grid; T_max = data max rounded up to 100 K.
- Paper architecture: FC layer -> (128 ch, coarse grid) -> 5 x (upsample x2 + conv), channels
  128-64-32-16-8-4; the grid is padded to multiples of 32 and cropped back (full res: 64 x 224 x 512).
  Valved LeakyReLU output; Adam 2e-4; MSE; ReduceLROnPlateau(0.2, 3) on the train loss.
- Checkpoints (`tcnn.pt`, `mcnn.pt`, `mtcnn.pt`) hold `state_dict`, `model_kwargs` and `norm`
  (all scaling constants), so `predict_sims.Surrogate(model_dir)` needs no cache. Models trained
  before heating time became an input (`time_encoding` missing) must be retrained.

## Status and next steps

Done: 2D models on earlier datasets (val RMSE ~40-70 K; peaks too low, but laser switch-off and
cooling are learned once laser-on / time-since-off are inputs). 3D at 20 um ran 2 epochs, then was
stopped in favour of 10 um. **Full 10 um resolution is not tested yet.**

On the server:
1. `pip install -r requirements_sims.txt` (tested with Python 3.13, torch 2.11 + CUDA, numpy 2.5).
2. Copy the 166 runs, regenerate and compare the split (above).
3. `python prepare_sims3d.py --pool 1` -> `Datasets/Dataset_3d_pool1_cache` (~86 GB float16; decodes
   every frame, so it also verifies the copy; unreadable runs are reported and skipped).
4. Smoke test: `python TrainSims.py --cache Datasets/Dataset_3d_pool1_cache --epochs 1 --t-stride 25 --batch-size 2 --out /tmp/smoke`.
   Find the largest batch size that fits; 20 um used ~0.2 GB/sample, full res is ~7x more.
5. Train: `python TrainSims.py --cache Datasets/Dataset_3d_pool1_cache --epochs 100 --early-stop 15 --t-stride 2 --batch-size <n> --workers 8`.
   Val and test metrics + top-surface and depth-section figures are written at the end.

Ideas not implemented: mixed precision (AMP) for speed; an extra output channel for melt fraction;
a laser-map image input with a U-Net (likely better generalisation than numbers -> field).

## Working with the user

- FYP student; prefers short, direct answers. For information questions, answer without running
  extra tools or making changes; offer follow-ups instead.
- Ask before deleting or moving data; when deleting was approved, the Recycle Bin was used on Windows.
- Git: `origin` = private repo TNKodi/SurrogateMeltPool_DL-FYP. On the laptop BaratiLab's repo is
  `upstream` with pushing disabled; never push to BaratiLab. The user reviews before commits.
