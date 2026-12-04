# Amortized Bayesian Inference for Multivariate Spatial Extremes

This repository contains the code and pretrained models for *Amortized Bayesian Inference for Multivariate Spatial Extremes* by N. Alotaibi, D. Leonte, M. Sainsbury-Dale and R. Huser. The paper uses [BayesFlow](https://github.com/bayesflow-org/bayesflow) to perform amortized Bayesian inference for the multivariate spatial extremes model of Gong and Huser (2022), and applies it to sea surface temperature (SST) data from the central Arabian Sea.

The repository includes:

- the code for the simulation studies (a bivariate Gaussian process benchmark and the spatial extremes model),
- pretrained neural posterior estimators, so that the inference and diagnostics can be reproduced without retraining,
- the preprocessed SST data and the code for the application.

The code is written in Python, using JAX, Keras 3 and BayesFlow 2. In the code and configuration files, `model_type: yan` refers to the spatial extremes model of Gong and Huser (2022), and `model_type: gp` to the Gaussian process benchmark.

## Installation

The SST data file is stored with [Git LFS](https://git-lfs.com), so Git LFS must be installed before cloning (files downloaded with GitHub's "Download ZIP" button do not include it).

```bash
git clone https://github.com/alotaibin/AmortizedMultivariateSpatialExtremes.git
cd AmortizedMultivariateSpatialExtremes
git lfs pull

conda env create -f environment.yml
conda activate amortized-extremes
```

`environment.yml` gives the software environment used for the paper (Linux with a CUDA 12 GPU). The results in the paper were obtained with BayesFlow 2.0.7; the environment file uses BayesFlow 2.0.8, because version 2.0.7 cannot be installed by pip together with JAX 0.8.1 (it requires NumPy < 2). The pretrained models give the same results with both versions.

Before running the application, unzip the two data files:

```bash
cd application/data
unzip Xreal_biweekly_gonghuser_pad3000_PIXEL_WISE.npy.zip
unzip Xreal_biweekly_gonghuser_pad3000_PIXEL_WISE_meta.npz.zip
cd ../..
```

## Hardware

The code is designed for a GPU; the experiments in the paper were run on an NVIDIA A100-SXM4-80GB GPU on the KAUST Ibex cluster. A GPU with a large memory is also recommended for the application script. The pretrained models avoid the cost of retraining.

## Repository structure

- `config_files/` – settings for training,
- `src/dataloaders/` – simulators for the two models,
- `src/model/` – the CNN–DeepSets summary network,
- `src/utils/` – parameter transformations, simulation for BayesFlow, evaluation and plotting,
- `application/` – the preprocessed SST data and the script for the application,
- `pretrained_models/` – the trained estimators for the Gaussian process benchmark and the spatial extremes model,
- `train.py` – training and evaluation of the neural posterior estimators.

## Reproducing the results

All commands are run from the root of the repository.

**SST application with the pretrained model.** The script loads the pretrained spatial extremes model, samples from the posterior distribution for each of the 88 tiles, and produces the summaries, parameter maps and extremal dependence diagnostics shown in the paper. Results are written to `application/outputs/`.

```bash
python -m application.inference_diagnostics
```

**Training from scratch.** `train.py` trains the estimators with online simulation, using the settings in `config_files/base_config.yaml`, for each configuration of the hyperparameter grid defined at the end of the script, and then evaluates each trained estimator on simulated test data. A subset of the grid can be run by giving the indices of the first and last configurations:

```bash
python train.py          # all configurations
python train.py 0 10     # configurations 0 to 10
```

Outputs are written to `new_output/`.

## Citation

If you use this code, please cite

> Alotaibi, N., Leonte, D., Sainsbury-Dale, M., and Huser, R. *Amortized Bayesian Inference for Multivariate Spatial Extremes.*

(The full reference will be added after publication.)

## Data

The SST data are derived from the ESA SST CCI and C3S Level-4 reprocessed SST product, distributed by the E.U. Copernicus Marine Service ([doi:10.48670/moi-00169](https://doi.org/10.48670/moi-00169)); see `application/data/README.md`.
