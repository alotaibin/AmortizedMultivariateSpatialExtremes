# Source code for *"Amortized Bayesian Inference for a Complex Multivariate Spatial Extremes Model using BayesFlow"*.

This repository contains the source code and replication files for *"Amortized Bayesian Inference for a Complex Multivariate Spatial Extremes Model using BayesFlow"*, including simulation studies based on the [BayesFlow](https://github.com/bayesflow-org/bayesflow) framework, pretrained neural posterior estimators for reproducing the experiments without retraining, and an application to Arabian Sea sea-surface temperature (SST) data.

The implementation is written in Python using JAX, Keras, and BayesFlow 2.

## Software dependencies



We recommend creating a dedicated Conda environment so that the dependencies required by this repository do not interfere with an existing Python installation.


The complete software environment used for the experiments reported in the manuscript is provided in `environment.yml`.



---



## Hardware requirements



The simulation and neural-network training code is designed to use GPU acceleration.



The experiments reported in the manuscript were performed on an NVIDIA A100-SXM4-80GB GPU on the KAUST Ibex cluster.



Although the code can be adapted to other hardware, a modern GPU is strongly recommended for training. Example pretrained models are provided so that posterior inference and diagnostics can be reproduced without retraining.



---



## Repository structure

The repository is organised into:

- `config_files/` – configuration files for the simulation and training experiments,
- `src/dataloaders/` – model simulators and data-generation routines,
- `src/model/` – neural-network architectures,
- `src/utils/` – utility functions for training, inference, and evaluation,
- `application/` – preprocessed SST data and code for posterior inference and diagnostics,
- `pretrained_models/` – pretrained models for the bivariate Gaussian-process benchmark and spatial extremes model,
- `train.py` – main script for training the neural posterior estimators.



---

## Reproducing the experiments

The repository supports two workflows:

- Using the provided pretrained models to reproduce the posterior inference, diagnostics, and real-data application.
- Training neural posterior estimators from scratch using online simulation.

The script `application/inference_diagnostics.py` illustrates how to load a pretrained model, generate posterior samples, and reproduce the SST application presented in the manuscript.


---



## Supporting and citing


If you use this repository in your research, please cite



> Alotaibi, N., Leonte, D., Sainsbury-Dale, M., and Huser, R.  

> *Efficient Approximate Bayesian Inference for Complex Multivariate Spatial Extremes Models using BayesFlow.*



(The bibliographic information will be updated after publication.)
