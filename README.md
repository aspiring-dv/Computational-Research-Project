# Computational Research Project – MAP552

Stochastic Calculus, École Polytechnique — Topic 3a.

This project studies [Nonparametric generative modeling for time series via Schrödinger bridge](https://www.jmlr.org/papers/volume27/23-1162/23-1162.pdf) by Hamdouche, Henry-Labordère and Pham (2026). We focus on the kernel estimation of the Schrödinger drift (Nadaraya–Watson regression) and its simulation by the Euler–Maruyama scheme.

## Repository structure

| File or directory | Purpose |
|---|---|
| `src/sbts/kernels.py` | Gaussian and quartic kernels, history weights |
| `src/sbts/drift.py` | Bridge factor and drift estimator |
| `src/sbts/simulation.py` | Euler–Maruyama and conditional generation |
| `src/sbts/models.py` | Synthetic reference models |
| `src/sbts/metrics.py` | Statistical evaluation |
| `src/sbts/validation.py` | Bandwidth selection |
| `experiments/` | Jupyter notebooks for AR, multivariate AR, GARCH, fBm and sensitivity studies |
| `results/` | Figures and tables |

The functions shared by the experiments are implemented in `src/sbts/`. Each notebook in `experiments/` runs the full experiment, from data generation to evaluation and plots, using these functions.

## Implementation conventions

### Data and time grid

We use the same notation as in the paper.

| Variable | Meaning |
|---|---|
| `M` | Number of training trajectories |
| `N` | Number of observations per trajectory, excluding time zero |
| `d` | Dimension of each observation |
| `N_pi` | Number of Euler steps between consecutive observation times |
| `h` | Kernel bandwidth (a positive scalar, or one value per observation) |

- `data` is a NumPy array of shape `(M, N, d)`, including when `d = 1`.
- `times` has shape `(N + 1,)`, with `times[0] = 0` and strictly increasing entries. The grid need not be uniform.
- The deterministic starting point is zero and is not stored in `data`. For trajectory `m`, `data[m, j - 1]` is the observation at time `times[j]`, for `j = 1, ..., N`.
- On interval `[times[i], times[i + 1])`, `history` has shape `(i, d)` and the current position `x` has shape `(d,)`. The history is fixed during the Euler steps. In particular, it is empty when `i = 0`.
- `data[m, :i]` is the observed history of trajectory `m`; `data[m, i]` is its next observation. Generated trajectories use the same array format as the training data.

### Drift and simulation

The drift estimator follows equation (4.1) of the paper. Use the observed history of each training trajectory in its bridge factor, and compare it to the generated history in the kernel.

For interval `i`, the Euler step is `dt = (times[i + 1] - times[i]) / N_pi`. Brownian increments have covariance `dt * I_d`. Evaluate the drift at the left endpoint of each Euler step, never at the right endpoint of the observation interval.

Use stable normalization of the weights. If a compact-support kernel gives zero weight to every trajectory, handle and record this case explicitly rather than dividing by zero.

### Experiments and reproducibility

- Pass a NumPy random generator to stochastic functions. Set and record seeds in the experiment scripts.
- Keep training, validation and test data separate. Select `h` on validation data, not on test data.
- Use the same preprocessing and observation grid when comparing data and SBTS samples.
- Record `M`, `N`, `d`, `h`, `N_pi`, the kernel and the seed for each run.
- Save generated figures and tables in `results/generated/`. Do not edit numerical results by hand.

We will assess both marginal distributions and temporal dependencies, using model-specific checks when the true conditional law or its moments are known.

## Setup

Install the dependencies once in your Python environment:

```bash
python -m pip install -r requirements.txt
```

Open the repository in VS Code, open one of the notebooks and select your Python environment as the kernel. The first cell adds `src/` to the import path, so there is no need to install the project as a package.

When the experiments are implemented, each notebook should reproduce its results using **Run All**.
