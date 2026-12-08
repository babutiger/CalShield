"""Violation-conditioned calibration of a one-dimensional threshold.

The fixed-calibrator guarantee requires independent and identically
distributed calibration violations. A valid rank exists exactly when
(1-delta)^n <= beta; otherwise the rank functions raise instead of returning an
invalid value.

Two dual order-statistic rules (Beta-Binomial / binomial-rank):

  * lower_quantile_rank  -- for an INCREASING hazard score v (block iff v >= tau).
    tau is the largest admissible ascending order statistic.
  * upper_quantile_rank  -- for a critical value c* (a trace blocks at deployed
    radius c_hat iff c* <= c_hat; larger c* is harder to catch). c_hat is the
    smallest admissible ascending order statistic.

`evaluate_threshold` runs the standard calibrate-on-a-draw / test-on-held-out
loop reported throughout the experiments: mean held-out-pool miss, the
descriptive fraction of draws whose finite-pool miss exceeds delta, and mean
and p90 false-block on benign traffic. The theorem controls population risk;
it does not beta-control that noisy held-out fraction.
"""
from __future__ import annotations

from fractions import Fraction
from numbers import Integral

import numpy as np
from scipy.stats import binom


def _binom_cdf_leq(n: int, p: float, x: int, bound: float) -> bool:
    """Compare a binomial CDF with ``bound`` using exact rational arithmetic.

    The comparison interprets the supplied finite-precision ``p`` and
    ``bound`` as their exact binary rational values.  SciPy is used only to
    propose a nearby quantile; it never decides admissibility.
    """
    if x < 0:
        return True
    if x >= n:
        return False

    probability = Fraction.from_float(float(p))
    threshold = Fraction.from_float(float(bound))
    denominator = probability.denominator
    positive = probability.numerator
    negative = denominator - positive
    common_denominator = denominator**n

    if x + 1 <= n - x:
        term = negative**n
        cumulative = term
        for index in range(x):
            term = (
                term
                * (n - index)
                * positive
                // ((index + 1) * negative)
            )
            cumulative += term
        return (
            cumulative * threshold.denominator
            <= threshold.numerator * common_denominator
        )

    term = positive**n
    survival = term
    for index in range(n, x + 1, -1):
        term = (
            term
            * index
            * negative
            // ((n - index + 1) * positive)
        )
        survival += term
    return (
        (common_denominator - survival) * threshold.denominator
        <= threshold.numerator * common_denominator
    )


def _largest_admissible_cdf_index(
    n: int, delta: float, beta: float
) -> int:
    """Largest integer x with P(Bin(n, delta) <= x) <= beta."""
    candidate = int(binom.ppf(beta, n, delta))
    candidate = min(max(candidate, 0), n - 1)
    while candidate >= 0 and not _binom_cdf_leq(
        n, delta, candidate, beta
    ):
        candidate -= 1
    if candidate < 0:
        raise RuntimeError("feasibility check passed but no admissible rank exists")
    while candidate + 1 < n and _binom_cdf_leq(
        n, delta, candidate + 1, beta
    ):
        candidate += 1
    return candidate


def _check_feasible(n: int, delta: float, beta: float) -> None:
    """A PAC-valid rank exists iff (1-delta)^n <= beta; otherwise no order
    statistic of an n-sample achieves the (delta,beta) guarantee (e.g.
    delta=beta=0.05 needs n >= 59). Raise rather than silently return an
    invalid rank."""
    if not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    if not np.isfinite(delta) or not 0 < delta < 1:
        raise ValueError("delta must lie strictly between zero and one")
    if not np.isfinite(beta) or not 0 < beta < 1:
        raise ValueError("beta must lie strictly between zero and one")
    if not _binom_cdf_leq(n, delta, 0, beta):
        import math
        required = math.log(beta) / math.log1p(-delta)
        if not math.isfinite(required):
            raise ValueError(
                f"calibration sample too small for ({delta},{beta})-PAC: n={n}; "
                "the required sample size exceeds the supported numeric range"
            )
        n_min = math.ceil(required)
        while not _binom_cdf_leq(n_min, delta, 0, beta):
            n_min += 1
        while n_min > 1 and _binom_cdf_leq(
            n_min - 1, delta, 0, beta
        ):
            n_min -= 1
        raise ValueError(
            f"calibration sample too small for ({delta},{beta})-PAC: n={n} "
            f"because (1-delta)^n > beta={beta}; need n >= {n_min}")


def lower_quantile_rank(n: int, delta: float, beta: float) -> int:
    """Largest admissible 1-indexed rank k (ascending) such that
    P(Binom(n,delta) <= k-1) <= beta.

    Block iff v >= tau with tau = k-th smallest v over the calibration
    violations => true miss P(v < tau) <= delta w.p. >= 1-beta (i.i.d.
    calibration; see module docstring). Raises ValueError if n is infeasible.
    """
    _check_feasible(n, delta, beta)
    return _largest_admissible_cdf_index(n, delta, beta) + 1


def upper_quantile_rank(n: int, delta: float, beta: float) -> int:
    """Smallest 1-indexed rank r (ascending) s.t. P(Binom(n,delta) <= n-r) <= beta.

    Deploy c_hat as the r-th smallest c* over calibration violations; a trace
    blocks iff c* <= c_hat. Then true miss P(c* > c_hat) <= delta with
    probability at least 1-beta (i.i.d. calibration; see module docstring).
    Raises ValueError if n is infeasible.
    """
    _check_feasible(n, delta, beta)
    return n - _largest_admissible_cdf_index(n, delta, beta)


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson CI for a binomial proportion k/n."""
    if (
        not isinstance(k, Integral)
        or not isinstance(n, Integral)
        or n < 1
        or not 0 <= k <= n
    ):
        raise ValueError("require integer counts satisfying 0 <= k <= n and n >= 1")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    from scipy.stats import beta as Bd
    lo = 0.0 if k == 0 else Bd.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else Bd.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def evaluate_threshold(v_viol: np.ndarray, v_benign: np.ndarray, *, delta: float,
                       beta: float, n_cal: int, n_draws: int, higher_is_hazard: bool,
                       rng: np.random.Generator, label: str = "") -> dict:
    """Repeated calibrate-on-draw / test-on-held-out evaluation of the 1-D rule.

    higher_is_hazard=True  -> increasing score v, lower_quantile_rank, block v>=tau.
    higher_is_hazard=False -> bottleneck c*, upper_quantile_rank,
                              block iff c* <= c_hat.
    """
    v_viol = np.asarray(v_viol, dtype=np.float64)
    v_benign = np.asarray(v_benign, dtype=np.float64)
    if v_viol.ndim != 1 or v_benign.ndim != 1:
        raise ValueError("violation and benign scores must be one-dimensional")
    if np.isnan(v_viol).any() or np.isnan(v_benign).any():
        raise ValueError("score arrays must not contain NaN")
    if higher_is_hazard and (
        not np.isfinite(v_viol).all() or not np.isfinite(v_benign).all()
    ):
        raise ValueError("increasing hazard scores must be finite")
    if not higher_is_hazard and (
        np.isneginf(v_viol).any() or np.isneginf(v_benign).any()
    ):
        raise ValueError(
            "critical values may use positive infinity for abstention, not "
            "negative infinity"
        )
    if not isinstance(n_draws, Integral) or n_draws < 1:
        raise ValueError("n_draws must be a positive integer")
    npool = v_viol.shape[0]
    if not isinstance(n_cal, Integral) or not 1 <= n_cal < npool:
        raise ValueError("n_cal must leave at least one held-out violation")
    if higher_is_hazard:
        rank = lower_quantile_rank(n_cal, delta, beta)
    else:
        rank = upper_quantile_rank(n_cal, delta, beta)
    misses, fbs, taus = [], [], []
    for _ in range(n_draws):
        idx = rng.choice(npool, n_cal, replace=False)
        tau = np.sort(v_viol[idx])[rank - 1]
        if not np.isfinite(tau):
            raise ValueError(
                "selected order statistic is non-finite; calibration must "
                "abstain instead of deploying an uncertified threshold")
        held = np.ones(npool, bool)
        held[idx] = False
        if higher_is_hazard:
            misses.append(float((v_viol[held] < tau).mean()))
            fbs.append(float((v_benign >= tau).mean()))
        else:
            misses.append(float((v_viol[held] > tau).mean()))
            fbs.append(float((v_benign <= tau).mean()))
        taus.append(float(tau))
    misses, fbs = np.array(misses), np.array(fbs)
    return {"label": label, "rank": rank,
            "mean_true_miss": round(float(misses.mean()), 4),
            "frac_draws_miss_over_delta": round(float((misses > delta).mean()), 3),
            "mean_false_block": round(float(fbs.mean()), 4),
            "fb_p90": round(float(np.quantile(fbs, 0.9)), 4),
            "median_tau": round(float(np.median(taus)), 4)}
