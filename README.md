# Computational Research Project

Computational research project for the Stochastic Calculus course: Nonparametric Generative Modeling for Time Series via Schrödinger Bridge.

**MAP552 – École Polytechnique | Topic 3a**

The project studies and reproduces the nonparametric Schrödinger bridge for time series (SBTS) methodology of [Hamdouche, Henry-Labordère and Pham (2026)](https://www.jmlr.org/papers/volume27/23-1162/23-1162.pdf). The numerical work focuses on the kernel-based drift estimator, Euler–Maruyama simulation, and validation on synthetic time series.

**Status:** repository scaffold only. The numerical methods, tests and experiments are not implemented yet.

## Project structure

```text
src/sbts/
    __init__.py          Python package
    kernels.py           Kernel functions and history weights
    drift.py             Bridge likelihood factors and drift estimation
    simulation.py        Euler–Maruyama and conditional generation
    models.py            Synthetic reference data generators
    metrics.py           Shared evaluation metrics
    validation.py        Bandwidth selection and held-out evaluation
experiments/
    ar_nonlinear.py      Nonlinear autoregressive model (Section 5.2)
    ar_multivariate.py   Multivariate Gaussian AR model (Section 5.3)
    garch.py             ARCH/GARCH and conditional volatility (Section 5.4)
    fractional_brownian.py  Fractional Brownian motion (Section 5.5)
    sensitivity.py       Sample size, history length, bandwidth and Euler steps
tests/                   Planned unit and numerical tests
results/                 Reproducible figures and tables
pyproject.toml           Package metadata and dependencies
```

## Numerical conventions

- Observations have shape `(M, N, d)`: number of trajectories, observation times, and state dimension. The deterministic initial state is handled separately.
- Use an explicit observation grid including time zero. Distinguish `N` (observations) from `N_pi` (Euler steps per interval).
- Keep kernel evaluation, drift estimation, simulation, model generation, and metrics independent; experiments should only orchestrate shared functions.
- Pass a NumPy random generator or an explicit seed rather than relying on global random state.
- Use separate training, validation and test sets. Record parameters, seeds and execution times, and write generated outputs under `results/generated/`.
- Compare conditional and joint structure, not only marginal distributions.

These conventions follow the notation and order of the reading notes: Section 3 (analytical drift), Section 4 (estimation and simulation), Section 5 (experiments).

## Development setup

Python 3.10 or later.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Use `pytest` for tests and `ruff check .` for linting as implementation progresses. Exact instructions to regenerate the reported figures and tables will be added once the experiment scripts are functional.

## Reference

M. Hamdouche, P. Henry-Labordère and H. Pham. *Nonparametric generative modeling for time series via Schrödinger bridge*. Journal of Machine Learning Research, 27 (2026), 1–23.
