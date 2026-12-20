<div align="center">

# Bayesian-SPNN

**Bayesian Smooth Tensor Product Neural Networks for Functional ANOVA Model**

[Seokhun Park](https://parkseokhun.github.io), Yongdai Kim

*Paper in preparation*

![Python](https://img.shields.io/badge/python-%E2%89%A53.9-3776ab.svg)
![scikit-learn API](https://img.shields.io/badge/API-scikit--learn-f7931e.svg)
![MCMC](https://img.shields.io/badge/inference-MCMC-6a5acd.svg)

<img src="assets/architecture.png" width="460" alt="Bayesian-SPNN: each SPNN unit uses a subset of the inputs; the output is a weighted sum of units">

</div>

---

Bayesian-SPNN is a **fully Bayesian, interpretable neural network** for tabular data. It splits a prediction
into main effects and interactions (a functional ANOVA decomposition)

$$f(\mathbf{x}) = \beta_0 + \sum_j f_j(x_j) + \sum_{j \lt k} f_{jk}(x_j, x_k) + \cdots$$

where every component is a sum of **smooth SPNN units**, and samples the whole structure by MCMC.

- 🧩 **Interpretable by construction**: every component $f_S$ can be plotted and read directly.
- 🌊 **Smooth components**: smooth basis functions centred under a measure on [0, 1], so the decomposition is identifiable and the curves are smooth.
- 🔍 **Automatic component selection**: posterior inclusion probabilities for each main effect and interaction.
- 📏 **Uncertainty everywhere**: predictive intervals for $y$ and credible bands for every component curve.
- 🛠️ **scikit-learn style API**: `fit`, `predict`, `predict_interval`, `main_effect`, `component_importance`.

## How it works

Each SPNN unit $\phi_k$ depends only on a subset $S_k$ of the inputs: a unit with one input is a main effect,
a unit with two inputs is a two-way interaction, and so on. The posterior over the number of units $K$,
their variable sets $S_k$, basis parameters and heights $\beta_k$ is explored by reversible-jump MCMC:
**birth / death** moves change $K$, and **adding / deleting / changing** moves change the inputs of a unit.

<p align="center">
  <img src="assets/mcmc_moves.png" width="720" alt="MCMC moves: birth and death of units, and adding, deleting or changing an input of a unit">
</p>

## Installation

```bash
git clone https://github.com/ParkSeokhun/Bayesian-SPNN.git
cd Bayesian-SPNN
pip install -e .            # or: pip install -e ".[examples]" for the notebooks
```

Requirements: Python ≥ 3.9, numpy, scipy, scikit-learn (matplotlib and pandas for the examples).

## Quick start

Run the bundled example on a CPU:

```bash
python examples/quickstart.py
```

It recovers the true components (x0, x1, x2 and the x0 × x2 interaction) and saves a plot of the main effects:

```text
test RMSE               : 0.528  (noise sd = 0.5)
95% interval coverage   : 0.940

component   inclusion probability
x0          1.00
x0 x x2     1.00
x1          1.00
x2          1.00
x1 x x2     0.42
x0 x x1     0.18
```

or use the estimator directly:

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

## Example results

> The paper is in preparation. The figures and numbers below come from the scripts and example notebooks in this
> repository on toy data; they illustrate the method and are not the paper's experiments.

**Recovering the true components.** On synthetic data with five relevant main effects and one interaction,
the posterior draws of every main effect lie on the truth, irrelevant features are estimated as zero,
and the $x_1 \times x_2$ interaction is recovered.

<p align="center"><img src="assets/synthetic_components.png" width="760" alt="Posterior draws of the main effects and the estimated interaction against the truth"></p>

**Synthetic regression** ([`examples/01_regression.ipynb`](examples/01_regression.ipynb)).
Six features, of which only $x_0, x_1, x_2$ matter, with an $x_0 \times x_2$ interaction:

<p align="center"><img src="assets/main_effects.png" width="900" alt="Estimated main effects with 95% credible bands against the true curves"></p>

<p align="center"><img src="assets/interaction.png" width="520" alt="Estimated x0-x2 interaction next to the true interaction"></p>

| metric | value |
|---|---|
| test RMSE (noise sd = 0.5) | 0.538 |
| RMSE to the true function | 0.157 |
| coverage of the 95% predictive interval | 0.900 |
| posterior mean of σ (true 0.5) | 0.508 |

**Breast-cancer classification** ([`examples/02_classification.ipynb`](examples/02_classification.ipynb)).
Test AUROC 0.991. The four most important main effects on the logit scale, with 95% credible bands:

<p align="center"><img src="assets/classification.png" width="900" alt="Main effects of the four most important features on the logit scale"></p>

## Examples

| file | content |
|---|---|
| [`examples/quickstart.py`](examples/quickstart.py) | short script: fit, test error, selected components, main-effect plot |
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
| `random_state` | None | random number generator of the MCMC |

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
examples/        quick-start script and example notebooks
assets/          figures used in this README
```

## Related

- [Bayesian-TPNN](https://github.com/ParkSeokhun/Bayesian-TPNN): Bayesian Neural Networks for Functional ANOVA Model (ICLR 2026).
- [ANOVA-TPNN](https://github.com/ParkSeokhun/ANOVA-TPNN): Tensor Product Neural Networks for Functional ANOVA Model (ICML 2025).
- [ANOVA-BART](https://github.com/ParkSeokhun/ANOVA-BART): Bayesian additive regression trees for the functional ANOVA model.

## Citation

Citation information will be added when the paper is available.
