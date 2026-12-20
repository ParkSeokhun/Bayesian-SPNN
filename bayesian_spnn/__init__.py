"""Bayesian-SPNN: Bayesian functional ANOVA model with SPNN units."""
from .estimator import BayesianSPNNClassifier, BayesianSPNNRegressor, default_config

__version__ = "0.1.0"
__all__ = ["BayesianSPNNRegressor", "BayesianSPNNClassifier", "default_config"]
