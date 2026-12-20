"""Quick start: fit BayesianSPNNRegressor on a small synthetic problem (about 1-2 minutes on a laptop CPU).

    python examples/quickstart.py

It prints the test error, the selected components with their posterior inclusion
probabilities, and saves the estimated main effects to examples/quickstart_main_effects.png.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))  # not needed after `pip install -e .`
from bayesian_spnn import BayesianSPNNRegressor  # noqa: E402

# ---------------------------------------------------------------- data
# y = 2 sin(2 pi x0) + 8 (x1 - 0.5)^2 + 2 x2 + 8 (x0 - 0.5)(x2 - 0.5) + noise; x3, x4 are irrelevant
rng = np.random.default_rng(0)
n, p = 600, 5
X = rng.uniform(size=(n, p))
f = (2 * np.sin(2 * np.pi * X[:, 0]) + 8 * (X[:, 1] - 0.5) ** 2 + 2 * X[:, 2]
     + 8 * (X[:, 0] - 0.5) * (X[:, 2] - 0.5))
y = f + rng.normal(scale=0.5, size=n)
X_train, X_test, y_train, y_test = X[:400], X[400:], y[:400], y[400:]

# ---------------------------------------------------------------- fit
model = BayesianSPNNRegressor(n_units=30, max_depth=2, n_iter=1000, burn_in=500, thin=10, random_state=0, verbose=250)
model.fit(X_train, y_train)

# ---------------------------------------------------------------- results
mean = model.predict(X_test)
lower, upper = model.predict_interval(X_test, level=0.95)
print(f"\ntest RMSE               : {np.sqrt(np.mean((mean - y_test) ** 2)):.3f}  (noise sd = 0.5)")
print(f"95% interval coverage   : {np.mean((y_test >= lower) & (y_test <= upper)):.3f}")

print("\ncomponent   inclusion probability")
for row in model.component_importance(X_train)[:6]:
    name = " x ".join(f"x{j}" for j in row["component"])
    print(f"{name:<10}  {row['inclusion']:.2f}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("\n(matplotlib not installed: skipping the plot)")

truth = [lambda t: 2 * np.sin(2 * np.pi * t), lambda t: 8 * (t - 0.5) ** 2, lambda t: 2 * t, lambda t: 0 * t]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.2))
for j, ax in enumerate(axes):
    grid, est, lo, hi = model.main_effect(j, X_ref=X_train)
    true = truth[j](grid)
    true -= true.mean()
    ax.fill_between(grid, lo, hi, alpha=0.3, label="95% credible band")
    ax.plot(grid, est, label="posterior mean")
    ax.plot(grid, true, "k--", label="truth (centred)")
    ax.set(title=f"f{j}(x{j})", xlabel=f"x{j}")
axes[0].legend(fontsize=8)
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "quickstart_main_effects.png")
fig.savefig(out, dpi=120)
print(f"\nsaved {out}")
