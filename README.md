# Source code for *"Efficient Approximate Bayesian Inference for a Complex Multivariate Spatial Extremes Model using BayesFlow"*.

This repository contains the source code and replication files for *"Efficient Approximate Bayesian Inference for a Complex Multivariate Spatial Extremes Model using BayesFlow"*, including simulation studies based on the [BayesFlow](https://github.com/bayesflow-org/bayesflow) framework, pretrained neural posterior estimators for reproducing the experiments without retraining, and an application to Arabian Sea sea-surface temperature (SST) data.

The implementation is written in Python using JAX, Keras, and BayesFlow 2.

## Software dependencies



We recommend creating a dedicated Conda environment so that the dependencies required by this repository do not interfere with an existing Python installation.



The complete software environment used for the experiments reported in the manuscript is provided in



```text

environment.yml

```



Create the environment with



```bash

conda env create -f environment.yml

```



and activate it using



```bash

conda activate new_jax_env

```



---



## Hardware requirements



The simulation and neural-network training code is designed to use GPU acceleration.



The experiments reported in the manuscript were performed on an NVIDIA A100-SXM4-80GB GPU on the KAUST Ibex cluster.



Although the code can be adapted to other hardware, a modern GPU is strongly recommended for training. Example pretrained models are provided so that posterior inference and diagnostics can be reproduced without retraining.



---



## Repository structure



```text

BayesFlowSpatialExtremes/

│

├── config_files/

│   └── base_config.yaml          Base configuration file

│

├── src/

│   ├── dataloaders/              Model simulators and data generation

│   ├── model/                    Neural-network architectures

│   └── utils/                    Utility functions

│

├── application/

│   ├── data/

│   │   ├── X_biweekly.npy

│   │   └── X_biweekly_meta.pkl

│   │

│   └── inference_diagnostics.py

│

├── pretrained_models/

│   ├── Bivariate_GP/

│   └── Spatial_Extremes/

│

├── figures/

│

├── train.py                      Main training script

│

├── environment.yml

├── LICENSE

└── README.md

```



---



## Getting started



The repository supports two workflows.



### Using a pretrained model



Example pretrained models are provided for both the bivariate Gaussian-process benchmark and the multivariate spatial extremes model.



The script



```text

application/inference_diagnostics.py

```



illustrates how to



- load a pretrained neural posterior estimator,

- generate posterior samples,

- reproduce the SST application, and

- generate the diagnostic plots reported in the manuscript,



without repeating the full neural-network training.



### Training from scratch



Training uses online simulation, where parameter–dataset pairs are generated on-the-fly during optimization rather than being stored in advance.



The supplied configuration file controls



- the statistical model,

- the parameters to estimate,

- the neural-network architecture,

- the simulation settings, and

- the training configuration.



The same training pipeline is used for both statistical models considered in the manuscript.



Training neural posterior estimators involves stochastic optimization together with GPU computations and JAX compilation. Consequently, small numerical differences between runs are expected, although these do not materially affect the qualitative conclusions reported in the manuscript.



---



## Supporting and citing



If you use this repository in your research, please cite



> Alotaibi, N., Leonte, D., Sainsbury-Dale, M., and Huser, R.  

> *Efficient Approximate Bayesian Inference for Complex Multivariate Spatial Extremes Models using BayesFlow.*



(The bibliographic information will be updated after publication.)



---



## License



This project is released under the MIT License.



See the `LICENSE` file for details.
