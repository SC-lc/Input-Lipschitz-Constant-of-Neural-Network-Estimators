# Input Lipschitz Constant of Neural-Network Estimators for Holder-smooth target functions in statistical models: Code Repository

## Overview

This repository contains the implementation and analysis code for studying how the input Lipschitz constant of neural-network estimators varies with training sample size. Experiments are organized by estimator. Each estimator folder contains scripts for training, computing empirical input-smoothness proxies, aggregating results, estimating sample-size scaling exponents via log--log regression, and generating figures. Selected estimators also include real-data experiments.


## Experimental environment

The experiments were run on Ubuntu 22.04 with Python 3.12, PyTorch 2.3.0, and CUDA 12.1.


## Estimators

The following estimator folders are included:

- `AdaptiveDNN`
- `BDD`
- `DFR`
- `DRRM`
- `EMDR`
- `FAST-NN`
- `Neural-x`
- `Q-Network`
- `RDNN`
- `ReQU`


Each estimator folder follows the same general structure.

## Directory Structure

Each estimator has its own directory. Run the scripts from the directory of the estimator you want to study.

```text
.
├── AdaptiveDNN/
├── BDD/
├── DFR/
├── DRRM/
├── EMDR/
├── FAST-NN/
├── Neural-x/
├── Q-Network/
├── RDNN/
├── ReQU/
│
└── <Estimator>/
    ├── train.py
    ├── holder.py
    ├── visualize.py
    ├── visualize-beta-holder.py
    ├── summary_test.py
    ├── summary_lip.py
    ├── ratio_test.py
    ├── ratio_lip.py
    ├── perf/              # per-repeat training/test errors and spectral-norm upper bounds
    ├── Holder/            # empirical smoothness metrics for different beta values
    ├── Summary/           # aggregated means and log--log regression exponents
    └── Real-data/         # real-world data experiments (if applicable)
```


## Scripts and outputs

| Script | Purpose | Output |
| --- | --- | --- |
| `train.py` | Train the model and record training error, test error, and the spectral-norm upper bound for each replication. | Per-replication results in `perf/` |
| `holder.py` | Compute the empirical input-smoothness proxy for each value of $\beta$. | Proxy values in `Holder/` |
| `summary_test.py` | Average the test error across replications at each sample size. | Mean test errors in `Summary/` |
| `summary_lip.py` | Average the spectral-norm upper bound across replications at each sample size. | Mean upper bounds in `Summary/` |
| `ratio_test.py` | Estimate the scaling exponent $\kappa_1$ for mean test error using log-log regression. | Regression results in `Summary/` |
| `ratio_lip.py` | Estimate the scaling exponent $\kappa_2$ for the mean empirical proxy at $\beta=1$ using log-log regression. | Regression results in `Summary/` |
| `visualize.py` | Plot training error, test error, and the spectral-norm upper bound against sample size. | Plots of all three quantities |
| `visualize-beta-holder.py` | Plot the empirical proxy against sample size for each value of $\beta$. | Curves comparing smoothness exponents |

Both `summary_lip.py` and `ratio_lip.py` use the empirical input-smoothness proxy computed by `holder.py` at $\beta=1$. The former reports the mean at each sample size, and the latter estimates how that mean scales with sample size.


## Interpreting the scaling exponents

Let $n$ denote the training sample size. At each $n$, let $\overline{E}_n$ be the mean test error and $\overline{S}_{1,n}$ the mean empirical input-smoothness proxy at $\beta=1$, both averaged across replications. The two regression scripts estimate the slopes in the following log-log relationships.

$$
\begin{aligned}
\log \overline{E}_n &\approx a_1 + \kappa_1 \log n, \\
\log \overline{S}_{1,n} &\approx a_2 + \kappa_2 \log n.
\end{aligned}
$$

- $\kappa_1 < 0$ indicates that mean test error tends to decrease as the training sample size increases.
- $\kappa_2 > 0$ indicates that the mean empirical proxy tends to increase over the same range.

These slopes describe trends over the observed sample sizes. Neither the empirical proxy nor the spectral-norm upper bound alone determines the asymptotic growth rate of the exact input Lipschitz constant.


## DRRM ablation studies (Case 1)

Under the Case 1 data-generating mechanism, three ablation studies examine how the DRRM results change with training sample size when different aspects of training are held fixed. Section 3.3 of the paper describes the settings for each experiment.

| Script in `DRRM/` | Training settings held fixed across sample sizes |
| --- | --- |
| `fixed-batch_size-lr.py` | Batch size of 64 and learning rate of 0.001 |
| `fixed-epoch.py` | 200 training epochs with early stopping disabled |
| `fixed-gradient-steps.py` | 5,000 gradient updates with validation every 100 updates |

All three experiments save their results in `DRRM/Ablation/`. The script `visualize-ablation.py` plots training error, test error, and the spectral-norm upper bound on the input Lipschitz constant against training sample size for each experiment.


## Real-world data

For estimators with a `Real-data/` directory, the scripts in that directory cover the real-world data analysis. Refer to those scripts for dataset paths, train-validation-test splits, and experiment settings.



