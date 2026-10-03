# Training on the 2D multi-spot laser simulations

The original code (`Train.py`, `GenClass.py`, `Model.py`) targets the 3D Flow-3D
datasets of the paper. These files adapt the same T-CNN → M-CNN → MT-CNN method
to the simulations in `../datasets/<dataset>` (e.g. `FYP_Simulations`):

| file | purpose |
|---|---|
| `prepare_sims.py` | validates every `run_*`, picks the config of the completed simulation, decodes the zarr frames, writes `Datasets/<dataset>_cache/` |
| `SimDataset.py` | config parsing, input encoding, PyTorch dataset over the cache |
| `Model2D.py` | `Generator2d`: same architecture as `Generator3d`, with 2D convolutions |
| `TrainSims.py` | trains the 3 stages, saves checkpoints, curves, validation metrics/figures |
| `predict_sims.py` | predicts from typed-in settings or a simulation YAML config, or compares against a run |
| `view_sim.py` | visualizes one simulation run: temperature maps with laser spots, peak T / melted area over time, optional video |

## Usage

```
python prepare_sims.py --src ../datasets/FYP_Simulations   # re-run whenever the data changes
python TrainSims.py --epochs 100          # -> Results/<dataset>/<model name>/
python predict_sims.py                    # asks for heating/total time, speed and spots
python predict_sims.py --heating-time 1.5 --total-time 1.7 --velocity 0.4 --spot 0.1 0.4 0.05 40 --spot 0.3 0.3 0.08 20 --spot 0.2 0.1 0.06 30 --spot 0.4 0.2 0.07 10
python predict_sims.py --config my.yaml --out pred.npy
python predict_sims.py --run run_20260922_152537_0030     # compare with a simulation
```

Typed-in units: heating and total time in s (laser on from t = 0 until the
heating time, then cooling until the total time); speed in mm/s; each `--spot`
is x, y [mm] (relative to the laser start point, like `local_poss`), beam
radius r0 [mm], power [W]. With `--config`, heating and total time are read
from the file. Predictions are saved as `prediction.npy` (temperature in K,
shape (time, y, x)) plus `prediction.png`; `--dt 0.001` changes the output
time step (default: the sampling interval of the training data).

Default paths are relative to this folder, so the scripts can be run from any
directory. `TrainSims.py` uses the most recently prepared cache and never
overwrites an earlier model; `predict_sims.py` uses the latest completed model
in `Results/` unless `--model` is given.

Useful `TrainSims.py` options: `--t-stride 4` (every 4th frame, faster),
`--up upconv4`, `--fc-hiddens 256 256`, `--val-runs <run> <run>`,
`--stages tcnn` (T-CNN only), `--batch-size 32` (less GPU memory).

## What the model sees

* **Input (20 values, each scaled to about [0, 1])**: scan velocity; for each of
  the 4 spots (sorted by x, then y) its position x, y, radius r0 and power
  P = i0·π·r0²; then time t, laser on (1/0) and time since the laser switched
  off, all derived from t and the heating time (times divided by the longest
  simulated time).
* **Output**: the 200 × 500 temperature field, normalized as
  (T − 300 K) / (T_max − 300 K) with T_max from the data (stored in `meta.json`
  and in every checkpoint).
* **M-CNN target**: pixels with T > ambient + `--mask-thr` (default 1 K).
  In the paper the mask was T > room temperature; here diffusion warms the whole
  plate slightly, so a small threshold is needed.

Runs may differ in heating time, total time and sampling interval. Other
settings (grid, material, ambient, laser direction, x0/y0) are not inputs:
`prepare_sims.py` keeps the most common setup and skips runs that differ.
The model is only reliable for heating times and cooling durations similar to
those in the training data; `predict_sims.py` warns otherwise.

Models trained before heating time became an input (`Results/sims`, the first
`Results/FYP_Simulations` model) must be retrained with this code.
