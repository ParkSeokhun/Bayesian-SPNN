# Bayesian-SPNN

Implementation of **Bayesian-SPNN**, a Bayesian functional ANOVA model built from SPNN units.

The model is a functional ANOVA decomposition

`f(x) = b0 + sum_j f_j(x_j) + sum_{j<k} f_jk(x_j, x_k) + ...`

whose components are sums of SPNN units. The posterior over the number of units, their variable sets,
basis parameters and heights is sampled by MCMC, which gives

- predictions with credible / predictive intervals,
- posterior inclusion probabilities of each main effect and interaction,
- posterior draws of every component f_S, e.g. main-effect curves with credible bands.

## Installation

```bash
git clone https://github.com/ParkSeokhun/Bayesian-SPNN.git
cd Bayesian-SPNN
pip install -e .
```

Requirements: Python >= 3.9, numpy, scipy, scikit-learn (matplotlib and pandas for the examples).

## Quick start

```python
from bayesian_spnn import BayesianSPNNRegressor, BayesianSPNNClassifier

model = BayesianSPNNRegressor(n_units=100, max_depth=2, n_iter=4000, burn_in=2000, thin=10, random_state=0)
model.fit(X_train, y_train)

mean, std = model.predict(X_test, return_std=True)        # posterior predictive mean / std
lower, upper = model.predict_interval(X_test, level=0.95)  # 95% predictive interval

model.component_importance(X_train)        # [{'component': (0,), 'inclusion': 1.0, 'l2': ...}, ...]
grid, f0, lo, hi = model.main_effect(0, X_ref=X_train)      # main effect of x_0 with 95% band
draws = model.component_samples(X_test, (0, 2))            # posterior draws of the (x_0, x_2) interaction

clf = BayesianSPNNClassifier(n_units=100, max_depth=2).fit(X_train, y_train)   # binary labels
prob = clf.predict_proba(X_test)[:, 1]
```

## Examples

| notebook | content |
|---|---|
| [`examples/01_regression.ipynb`](examples/01_regression.ipynb) | synthetic data with known components: accuracy, interval coverage, component selection, main effects and interaction vs. truth |
| [`examples/02_classification.ipynb`](examples/02_classification.ipynb) | breast-cancer data: AUROC, uncertainty of predicted probabilities, selected components, main effects on the logit scale |

## Main arguments

| argument | default | meaning |
|---|---|---|
| `n_units` | 100 | maximum number of units K (the spike-and-slab prior selects the active ones) |
| `max_depth` | 3 | maximum interaction order of a unit |
| `n_iter`, `burn_in`, `thin` | 4000, 2000, 10 | MCMC length, burn-in, thinning of the kept draws |
| `scaler` | `"quantile"` | map each feature to [0, 1]: `"quantile"`, `"minmax"` or `"identity"` |
| `feature_weight` | `"uniform"` | variable proposal weights: `"uniform"`, `"gb"` (gradient-boosting importances) or an array |
| `random_state` | None | seed of the MCMC |

Other sampler hyper-parameters are passed as keyword arguments, e.g. `BayesianSPNNRegressor(var_height=0.5)`;
see `bayesian_spnn.default_config("reg")` for the full list. The main ones:

| key | default | meaning |
|---|---|---|
| `c_star` | 0.01 | sparsity of the spike-and-slab prior on the units (larger = fewer units) |
| `var_height` | 1.0 | scale of the prior on the unit heights |
| `height_prior` | `"laplace"` | `"laplace"` or `"normal"` prior on the unit heights |
| `measure` | `"uniform"` | centering measure of the basis functions on [0, 1] (`"uniform"` or `"empirical"`) |
| `b_gamma` | 1.0 | upper bound of the uniform prior on the basis bandwidths |

Inputs are mapped to [0, 1] with a quantile transform by default, so the estimated curves are
monotone reparametrisations of the curves in the original feature scale; use `scaler="minmax"`
or `scaler="identity"` when the original scale matters.

## Repository layout

```
bayesian_spnn/
  estimator.py   scikit-learn style interface (fit / predict / components)
  core/          MCMC sampler (SPNNS ensemble of SPNN units)
examples/        example notebooks
```

## Citation

Citation information will be added when the paper is available.
