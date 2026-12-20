"""scikit-learn style interface to Bayesian-SPNN.

The MCMC sampler lives in :mod:`bayesian_spnn.core` (``SPNNS``). This module only handles

* input scaling (every feature is mapped to [0, 1], quantile transform by default),
* standardising ``y`` and calibrating the inverse-gamma prior on sigma^2 (regression),
* running the chain in place and keeping thinned posterior draws,
* posterior summaries: predictions, credible intervals, functional components.
"""
import copy
import time
import warnings

import numpy as np
from scipy.special import expit, logit
from scipy.stats import invgamma
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, QuantileTransformer

from .core.model import SPNNS

__all__ = ["BayesianSPNNRegressor", "BayesianSPNNClassifier", "default_config"]


def default_config(task):
    """Default hyper-parameters of the sampler (keys are the ones used by ``core.model.SPNNS``)."""
    cfg = dict(
        # prior on the basis parameters: b ~ U(b_hyperparam1, b_hyperparam2), gamma ~ U(1/n, b_gamma)
        b_hyperparam1=0.0, b_hyperparam2=1.0, b_gamma=1.0,
        # centering measure of the basis functions on [0, 1]: "uniform" (Lebesgue) or "empirical"
        measure="uniform",
        # spike-and-slab prior on the units: P(z) ~ n^(-c_star * #active)
        c_star=0.01,
        # prior on the unit heights: Laplace(0, var_height) ("laplace") or N(0, var_height^2) ("normal")
        height_prior="laplace", var_height=1.0,
        # depth prior alpha * (1 + d)^(-beta), proposal probabilities of the structure moves
        alpha=0.95, beta=2.0, grow_prob=0.28, prune_prob=0.28, change_prob=0.44,
        # HMC/MALA step sizes
        step_size=0.005 if task == "reg" else 0.01, leapfrog_L=1, bg_step_size=0.01, bg_update=True,
        M=1.0, init_from_prior=False,
    )
    if task == "reg":
        cfg.update(y_dist="normal", nui=dict(sigma2=1.0, inv_gamma_nu=10.0, q_lambda=0.95))
    else:
        cfg.update(y_dist="ber", nui=0.0, const_var=10.0, const_step_size=0.001)
    return cfg


class _BaseBayesianSPNN:
    _task = None

    def __init__(self, n_units=100, max_depth=3, n_iter=4000, burn_in=2000, thin=10, scaler="quantile",
                 feature_weight="uniform", random_state=None, verbose=500, **config):
        self.n_units = n_units
        self.max_depth = max_depth
        self.n_iter = n_iter
        self.burn_in = burn_in
        self.thin = thin
        self.scaler = scaler
        self.feature_weight = feature_weight
        self.random_state = random_state
        self.verbose = verbose
        self.config = config

    # ------------------------------------------------------------------ setup
    def _make_scaler(self, n):
        if self.scaler == "quantile":
            return QuantileTransformer(n_quantiles=min(1000, n), output_distribution="uniform", random_state=0)
        if self.scaler == "minmax":
            return MinMaxScaler(clip=True)
        if self.scaler in (None, "identity"):
            return FunctionTransformer()         # inputs must already lie in [0, 1]
        return self.scaler                       # any fitted-on-the-fly sklearn transformer

    def _make_config(self, Z, y):
        p = Z.shape[1]
        cfg = default_config(self._task)
        for k, v in self.config.items():
            if k == "nui" and isinstance(v, dict) and isinstance(cfg["nui"], dict):
                cfg["nui"].update(v)
            else:
                cfg[k] = v
        cfg.update(T_max=int(self.n_units), max_depth=int(min(self.max_depth, p)),
                   num_samples=int(self.n_iter), data_driven_sparsity=False)
        cfg["feature_weight"] = self._feature_weight(Z, y)
        if self._task == "reg":
            # IG(nu/2, nu*lambda/2) prior on sigma^2: lambda such that P(sigma^2 < OLS residual variance) = q
            A = np.column_stack([np.ones(len(Z)), Z])
            coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            mse = float(np.sum((y - A @ coef) ** 2) / max(len(y) - A.shape[1], 1))
            mse = max(mse, 1e-4)
            nu, q = cfg["nui"]["inv_gamma_nu"], cfg["nui"]["q_lambda"]
            cfg["nui"]["inv_gamma_lambda"] = float(2 * mse / (invgamma.ppf(q, a=nu / 2, scale=1) * nu))
        return cfg

    def _feature_weight(self, Z, y):
        p = Z.shape[1]
        fw = self.feature_weight
        if isinstance(fw, str) and fw == "uniform":
            return np.ones(p)
        if isinstance(fw, str) and fw == "gb":      # gradient-boosting importances
            from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
            gb = (GradientBoostingRegressor if self._task == "reg" else GradientBoostingClassifier)(
                max_depth=5, random_state=0)
            imp = gb.fit(Z, y).feature_importances_
            return imp + 1e-3 * imp.max()          # keep every variable proposable
        fw = np.asarray(fw, dtype=float)
        assert fw.shape == (p,), "feature_weight must have one entry per feature"
        return fw.copy()

    # ------------------------------------------------------------------ fit
    def _fit(self, X, y_internal):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X must be a 2-d array")
        if self.burn_in >= self.n_iter:
            raise ValueError("burn_in must be smaller than n_iter")
        self.n_features_in_ = X.shape[1]
        self.scaler_ = self._make_scaler(X.shape[0])
        Z = self.scaler_.fit_transform(X)
        self.config_ = cfg = self._make_config(Z, y_internal)

        rng_state = np.random.get_state()
        t0 = time.time()
        if self.random_state is not None:
            np.random.seed(self.random_state)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)   # sigmoid/exp under- and overflow
                m = SPNNS(Z, copy.deepcopy(cfg))
                if self._task == "cls":
                    m.nui = float(logit(np.clip(y_internal.mean(), 1e-3, 1 - 1e-3)))   # intercept at the base rate
                self.draws_, self.trace_ = [], {"n_active": [], "sigma": [], "intercept": []}
                for it in range(self.n_iter):
                    m.spnns_update(Z, y_internal, cfg)
                    m.z_update(Z, y_internal, cfg)
                    m.nui_update(Z, y_internal, cfg)
                    self.trace_["n_active"].append(float(m.zs.sum()))
                    if self._task == "reg":
                        self.trace_["sigma"].append(float(np.sqrt(m.nui["sigma2"]) * self.y_std_))
                    else:
                        self.trace_["intercept"].append(float(m.nui))
                    if it >= self.burn_in and (it - self.burn_in) % self.thin == 0:
                        self.draws_.append(copy.deepcopy(m))
                    if self.verbose and (it + 1) % self.verbose == 0:
                        print(f"iter {it + 1:>6d}/{self.n_iter}  active units {m.zs.sum():.0f}  "
                              f"{time.time() - t0:.0f}s", flush=True)
        finally:
            if self.random_state is not None:
                np.random.set_state(rng_state)
        self.trace_ = {k: np.asarray(v) for k, v in self.trace_.items() if v}
        self.fit_time_ = time.time() - t0
        return self

    def _check_fitted(self):
        if not hasattr(self, "draws_"):
            raise RuntimeError("call fit() first")

    def _transform(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {X.shape[1]} features, the model was fitted with {self.n_features_in_}")
        return self.scaler_.transform(X)

    def _latent_samples(self, X):
        """Posterior draws of the latent function f(x) on the model scale, shape (n_draws, n)."""
        self._check_fitted()
        Z = self._transform(X)
        return np.stack([d.forward(Z, self.config_) for d in self.draws_])

    # ------------------------------------------------------------------ components
    @staticmethod
    def _key(unit):
        return tuple(sorted(int(a.variable) for a in unit.structure))

    def component_importance(self, X=None):
        """Posterior summary of the functional ANOVA components.

        Returns a list of dicts sorted by importance with keys
        ``component`` (tuple of feature indices), ``inclusion`` (posterior probability that the component
        is in the model) and, if ``X`` is given, ``l2`` (posterior mean of the RMS of the component on X,
        on the scale of y for regression and of the logit for classification).
        """
        self._check_fitted()
        Z = self._transform(X) if X is not None else None
        incl, l2 = {}, {}
        for d in self.draws_:
            acc = {}
            for u in d.model:
                if u.z and u.structure:
                    k = self._key(u)
                    acc[k] = acc.get(k, 0.0) + (u.forward(Z) if Z is not None else 0.0)
            for k, v in acc.items():
                incl[k] = incl.get(k, 0) + 1
                if Z is not None:
                    l2[k] = l2.get(k, 0.0) + np.sqrt(np.mean(v ** 2)) * self._y_scale
        n = len(self.draws_)
        out = []
        for k in incl:
            row = {"component": k, "inclusion": incl[k] / n}
            if Z is not None:
                row["l2"] = float(l2[k] / n)         # draws without the component contribute 0
            out.append(row)
        out.sort(key=lambda r: (r.get("l2", 0.0), r["inclusion"]), reverse=True)
        return out

    def component_samples(self, X, component):
        """Posterior draws of one functional component f_S evaluated on X, shape (n_draws, n).

        ``component`` is a feature index or a tuple of indices (e.g. ``(0, 3)`` for the x0-x3 interaction).
        On the scale of y for regression and of the logit for classification.
        """
        self._check_fitted()
        key = tuple(sorted([component] if np.isscalar(component) else component))
        Z = self._transform(X)
        out = np.zeros((len(self.draws_), Z.shape[0]))
        for i, d in enumerate(self.draws_):
            for u in d.model:
                if u.z and u.structure and self._key(u) == key:
                    out[i] += u.forward(Z)
        return out * self._y_scale

    def main_effect(self, feature, grid=None, n_grid=100, X_ref=None, level=0.95):
        """Posterior mean and credible band of the main effect f_j on a grid of x_j (original scale).

        Returns ``(grid, mean, lower, upper)``. ``X_ref`` (e.g. the training X) sets the grid range
        when ``grid`` is not given.
        """
        self._check_fitted()
        if grid is None:
            if X_ref is None:
                raise ValueError("give grid or X_ref")
            col = np.asarray(X_ref, dtype=float)[:, feature]
            grid = np.linspace(np.quantile(col, 0.01), np.quantile(col, 0.99), n_grid)
        grid = np.asarray(grid, dtype=float)
        base = np.zeros((1, self.n_features_in_)) if X_ref is None else np.median(np.asarray(X_ref, float), 0, keepdims=True)
        Xg = np.repeat(base, len(grid), axis=0)
        Xg[:, feature] = grid
        s = self.component_samples(Xg, feature)
        a = (1 - level) / 2
        return grid, s.mean(0), np.quantile(s, a, axis=0), np.quantile(s, 1 - a, axis=0)


class BayesianSPNNRegressor(_BaseBayesianSPNN):
    """Bayesian-SPNN for regression (Gaussian likelihood).

    Parameters
    ----------
    n_units : int
        Maximum number of SPNN units K (spike-and-slab selects how many are active).
    max_depth : int
        Maximum interaction order of a unit.
    n_iter, burn_in, thin : int
        MCMC length, burn-in and thinning of the stored posterior draws.
    scaler : {"quantile", "minmax", "identity"} or sklearn transformer
        Map every feature to [0, 1] before fitting.
    feature_weight : "uniform", "gb" or array of shape (p,)
        Proposal weights of the variables ("gb" = gradient-boosting importances).
    random_state : int or None
        Seed of the MCMC.
    verbose : int
        Print progress every ``verbose`` iterations (0 = silent).
    **config
        Overrides of :func:`default_config` (e.g. ``c_star=0.05``, ``var_height=0.5``).
    """
    _task = "reg"

    def fit(self, X, y):
        y = np.asarray(y, dtype=float).ravel()
        self.y_mean_, self.y_std_ = float(y.mean()), float(y.std() + 1e-12)
        self._y_scale = self.y_std_
        return self._fit(X, (y - self.y_mean_) / self.y_std_)

    def predict_samples(self, X):
        """Posterior draws of E[y | x], shape (n_draws, n)."""
        return self._latent_samples(X) * self.y_std_ + self.y_mean_

    def predict(self, X, return_std=False):
        """Posterior mean prediction; with ``return_std`` also the posterior predictive std (incl. noise)."""
        s = self.predict_samples(X)
        mu = s.mean(0)
        if not return_std:
            return mu
        sig2 = np.array([d.nui["sigma2"] for d in self.draws_]) * self.y_std_ ** 2
        return mu, np.sqrt(s.var(0) + sig2.mean())

    def predict_interval(self, X, level=0.95, kind="predictive"):
        """Equal-tailed credible interval: ``kind="mean"`` for E[y|x], ``"predictive"`` for a new y."""
        s = self.predict_samples(X)
        if kind == "predictive":
            sig = np.array([np.sqrt(d.nui["sigma2"]) for d in self.draws_]) * self.y_std_
            rng = np.random.default_rng(0)
            s = s + rng.standard_normal(s.shape) * sig[:, None]
        a = (1 - level) / 2
        return np.quantile(s, a, axis=0), np.quantile(s, 1 - a, axis=0)

    def score(self, X, y):
        """R^2 of the posterior mean prediction."""
        from sklearn.metrics import r2_score
        return r2_score(np.asarray(y).ravel(), self.predict(X))


class BayesianSPNNClassifier(_BaseBayesianSPNN):
    """Bayesian-SPNN for binary classification (Bernoulli likelihood, logit link).

    Same parameters as :class:`BayesianSPNNRegressor`.
    """
    _task = "cls"
    _y_scale = 1.0

    def fit(self, X, y):
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("only binary classification is supported")
        return self._fit(X, (y == self.classes_[1]).astype(float))

    def predict_samples(self, X):
        """Posterior draws of P(y = classes_[1] | x), shape (n_draws, n)."""
        return expit(self._latent_samples(X))

    def predict_proba(self, X):
        p1 = self.predict_samples(X).mean(0)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] > 0.5).astype(int)]

    def decision_function(self, X):
        """Posterior mean of the logit."""
        return self._latent_samples(X).mean(0)

    def score(self, X, y):
        """Accuracy."""
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))
