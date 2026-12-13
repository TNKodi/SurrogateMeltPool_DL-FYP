# Predicting Laser Heating with Deep Learning (Final-Year Project)

A neural network that predicts how metal heats up under **several laser spots at once**. It learns from physics simulations, and then gives the temperature field directly from the laser settings, without running a new simulation. This kind of fast replacement for a simulation is called a *surrogate model*.

This project builds on [SurrogateMeltPool_DL](https://github.com/BaratiLab/SurrogateMeltPool_DL) by AmirPouya Hemmasian and colleagues (BaratiLab). Their code is kept unchanged, and their README is [below](#original-project-surrogatemeltpool_dl).

```mermaid
flowchart LR
    A[Laser settings<br/>speed, 4 spots:<br/>position, size, power] --> C[CNN<br/>surrogate]
    B[Time and<br/>heating time] --> C
    C --> D[Temperature at<br/>every grid point]
```

## What this project adds

| | Original work | This project |
|---|---|---|
| Laser | One spot | Four spots, each with its own position, size and power |
| Simulations | Flow-3D | Our own laser heating simulations, 2D and 3D |
| Model inputs | Laser power, speed and time | 20 values: speed, the four spots, time, and laser on/off |

The model also predicts the cooling after the laser switches off.

**New files**

| File | Purpose |
|---|---|
| `prepare_sims.py`, `prepare_sims3d.py` | Check the simulation results and prepare them for training (2D and 3D) |
| `make_split.py` | Splits the simulations into training, validation and test sets |
| `SimDataset.py`, `Model2D.py` | Data loading, and the network for 2D or 3D output |
| `TrainSims.py` | Trains the model in three stages and saves scores and figures |
| `predict_sims.py` | Predicts from typed-in settings, or compares with a simulation |
| `view_sim.py` | Plots one simulation run |

**Current 3D dataset:** 166 simulations on a 50 x 200 x 500 grid, split into 116 for training, 25 for validation and 25 for testing.

**Status:** in progress. The simulation data is not in this repository.

## Run it

```bash
pip install -r requirements_sims.txt
python prepare_sims.py --src path/to/simulations
python TrainSims.py --epochs 100
python predict_sims.py
```

[README_sims.md](README_sims.md) explains every option and what the model sees.

**Author of the additions:** [Thisuka Kodithuwakku](https://github.com/TNKodi)

---

# Original project: SurrogateMeltPool_DL
Pytorch Implementation for Surrogate Modeling of Melt Pool Temperature Field using Deep Learning

## Installing
Clone the repository on your local machine
```
git clone https://github.com/BaratiLab/SurrogateMeltPool_DL.git
```
Install the required packages. It is recommended to proceed in a new environment first. You can do that using
```
conda create --name meltpool_dl python=3.7
conda activate meltpool_dl
pip install -r requirements.txt
```
## Datasets
The paper uses three datasets, one of which is publicly available as an example.
You can find the first dataset (Ti64-5 in the paper) [here](https://drive.google.com/file/d/1QkKCXeMPpXUZOrJnbJ-xTfV2oQFG_-y8/view?usp=share_link).
Please download the zip file and unzip in  the directory Datasets/Ti64-5_cropped/

## Using the trained model
Open the jupyter notebook Main.ipynb and follow the instructions. You can try the model for samples from the dataset (if you have already downloaded it) and also try the model for an arbitrary input.

## Training your own model
You can train a new model by running
```
python Train.py
```
and answering the prompts. Choose the first dataset as it is the only one available. A reasonable choice for the number of epochs would be 100.

## Reference
Please use the following reference in case you find this repository useful.

```
@article{hemmasian2023surrogate,
  title={Surrogate modeling of melt pool temperature field using deep learning},
  author={Hemmasian, AmirPouya and Ogoke, Francis and Akbari, Parand and Malen, Jonathan and Beuth, Jack and Farimani, Amir Barati},
  journal={Additive Manufacturing Letters},
  volume={5},
  pages={100123},
  year={2023},
  publisher={Elsevier}
}
```
