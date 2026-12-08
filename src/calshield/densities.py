"""Class-conditional score models: the plug-in likelihoods p(score | predicate
true) and p(score | predicate false) that the sum-product posterior consumes.

Two families are used in the experiments:
  * Gaussian: scores follow class-conditional normal densities.
  * Laplace-smoothed histogram: fit log-densities on held-out
    positive/negative score pools, evaluate by bin lookup.

Validity of the certificate does not depend on this model being correct. The
model shapes the scalar score; calibration supplies the stated risk guarantee.
"""
from __future__ import annotations

import numpy as np

_LOG_SQRT_2PI = 0.9189385332046727


def gaussian_loglik(x, mu, sig):
    """Elementwise log N(x; mu, sig)."""
    x = np.asarray(x, np.float64)
    return -0.5 * ((x - mu) / sig) ** 2 - np.log(sig) - _LOG_SQRT_2PI


class HistogramDensity:
    """Laplace-smoothed histogram log-densities over [lo, hi] with `bins` bins.

    Fit two pools (positive = predicate-true scores, negative = predicate-false)
    and score a value by its bin log-likelihood. Used for real 7B-judge scores,
    which are bounded in [0, 1] and near-degenerate.
    """

    def __init__(self, bins: int = 20, lo: float = 0.0, hi: float = 1.0,
                 smoothing: float = 0.5):
        self.edges = np.linspace(lo, hi, bins + 1)
        self.smoothing = smoothing
        self.log_pos = None
        self.log_neg = None

    @staticmethod
    def _loghist(x, edges, s):
        counts = np.histogram(np.clip(x, edges[0], edges[-1]), bins=edges)[0] + s
        return np.log(counts / counts.sum())

    def fit(self, pos, neg):
        self.log_pos = self._loghist(np.asarray(pos), self.edges, self.smoothing)
        self.log_neg = self._loghist(np.asarray(neg), self.edges, self.smoothing)
        return self

    def _bin(self, x):
        return np.clip(np.digitize(np.clip(x, self.edges[0], self.edges[-1]),
                                   self.edges) - 1, 0, len(self.edges) - 2)

    def loglik_true(self, x):
        return self.log_pos[self._bin(np.asarray(x))]

    def loglik_false(self, x):
        return self.log_neg[self._bin(np.asarray(x))]

    def posterior_true(self, x, prior: float):
        """P(predicate true | score) under this two-class plug-in model."""
        wt = np.exp(self.loglik_true(x)) * prior
        wf = np.exp(self.loglik_false(x)) * (1 - prior)
        return wt / (wt + wf)
