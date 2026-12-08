#!/usr/bin/env python3
"""Validate the order-statistic implementation on known critical-value laws.

The experiment separates three cases that are easy to obscure in finite-pool
evaluation:

* a continuous critical-value law;
* an atomic law with many ties; and
* a law with positive mass at +infinity, for which some calibration draws must
  abstain.

For every setting, the population miss risk of a selected critical value and
the exact probability of deploying with risk above ``delta`` are available in
closed form.  Monte Carlo draws therefore check the implementation against a
known target rather than against a noisy held-out estimate.
"""
from __future__ import annotations

import json
import math
import platform
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import binom

from calshield import clopper_pearson, upper_quantile_rank


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "calibration_coverage_validation.json"
BETA = 0.05
DELTAS = (0.05, 0.10, 0.20)
CALIBRATION_SIZES = (20, 30, 59, 100, 350)
N_DRAWS = 5_000
BASE_SEED = 20260726


@dataclass(frozen=True)
class CriticalValueLaw:
    name: str
    kind: str
    values: tuple[float, ...] = ()
    probabilities: tuple[float, ...] = ()

    def sample(self, rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
        if self.kind == "continuous_uniform":
            return rng.random(shape)
        if self.kind == "discrete":
            return rng.choice(
                np.asarray(self.values, dtype=np.float64),
                size=shape,
                replace=True,
                p=np.asarray(self.probabilities, dtype=np.float64),
            )
        raise ValueError(f"unknown law kind: {self.kind}")

    def miss_risk(self, threshold: float) -> float:
        """Return P(D > threshold), matching closed-boundary blocking."""
        if self.kind == "continuous_uniform":
            if math.isinf(threshold):
                return 0.0
            return float(max(0.0, min(1.0, 1.0 - threshold)))
        return float(
            sum(
                probability
                for value, probability in zip(self.values, self.probabilities)
                if value > threshold
            )
        )

    def bad_selection_mass(self, delta: float) -> float:
        """Return P(D < d_good), where d_good is the least valid threshold.

        Selecting the r-th order statistic is invalid exactly when at least r
        sample values lie in this lower set.
        """
        if self.kind == "continuous_uniform":
            return 1.0 - delta
        valid = [
            value for value in self.values
            if math.isfinite(value) and self.miss_risk(value) <= delta
        ]
        least_valid = min(valid) if valid else math.inf
        return float(
            sum(
                probability
                for value, probability in zip(self.values, self.probabilities)
                if value < least_valid
            )
        )

    def to_json(self) -> dict:
        if self.kind == "continuous_uniform":
            return {
                "name": self.name,
                "kind": self.kind,
                "support": "[0,1]",
                "ties": False,
                "positive_infinity_mass": 0.0,
            }
        return {
            "name": self.name,
            "kind": self.kind,
            "values": [
                None if math.isinf(value) else value for value in self.values
            ],
            "value_labels": [
                "+infinity" if math.isinf(value) else str(value)
                for value in self.values
            ],
            "probabilities": list(self.probabilities),
            "ties": True,
            "positive_infinity_mass": float(
                sum(
                    probability
                    for value, probability in zip(
                        self.values, self.probabilities
                    )
                    if math.isinf(value)
                )
            ),
        }


LAWS = (
    CriticalValueLaw(name="continuous", kind="continuous_uniform"),
    CriticalValueLaw(
        name="ties",
        kind="discrete",
        values=(0.10, 0.40, 0.70, 1.00),
        probabilities=(0.10, 0.20, 0.30, 0.40),
    ),
    CriticalValueLaw(
        name="infinite_atom",
        kind="discrete",
        values=(0.20, 0.80, math.inf),
        probabilities=(0.75, 0.17, 0.08),
    ),
)


def minimum_feasible_n(delta: float, beta: float) -> int:
    candidate = math.ceil(math.log(beta) / math.log1p(-delta))
    while (1.0 - delta) ** candidate > beta:
        candidate += 1
    while candidate > 1 and (1.0 - delta) ** (candidate - 1) <= beta:
        candidate -= 1
    return candidate


def run_setting(
    law: CriticalValueLaw,
    delta: float,
    n: int,
    seed: int,
    simultaneous_alpha: float,
) -> dict:
    minimum_n = minimum_feasible_n(delta, BETA)
    base = {
        "law": law.name,
        "delta": delta,
        "beta": BETA,
        "calibration_n": n,
        "minimum_feasible_n": minimum_n,
        "draws": N_DRAWS,
        "seed": seed,
    }
    if n < minimum_n:
        lower, upper = clopper_pearson(
            0, N_DRAWS, alpha=simultaneous_alpha
        )
        return {
            **base,
            "rank": None,
            "sample_size_abstentions": N_DRAWS,
            "infinite_value_abstentions": 0,
            "finite_deployments": 0,
            "invalid_finite_deployments": 0,
            "empirical_failure_probability": 0.0,
            "simultaneous_cp_interval": [lower, upper],
            "exact_failure_probability": 0.0,
            "exact_failure_leq_beta": True,
        }

    rank = upper_quantile_rank(n, delta, BETA)
    bad_mass = law.bad_selection_mass(delta)
    exact_failure = float(binom.sf(rank - 1, n, bad_mass))
    if exact_failure > BETA + 1e-12:
        raise AssertionError(
            {
                "law": law.name,
                "delta": delta,
                "n": n,
                "rank": rank,
                "exact_failure": exact_failure,
            }
        )

    rng = np.random.default_rng(seed)
    samples = law.sample(rng, (N_DRAWS, n))
    selected = np.partition(samples, rank - 1, axis=1)[:, rank - 1]
    infinite = np.isposinf(selected)
    risks = np.asarray(
        [
            math.nan if abstained else law.miss_risk(float(threshold))
            for threshold, abstained in zip(selected, infinite)
        ],
        dtype=np.float64,
    )
    invalid = (~infinite) & (risks > delta + 1e-15)
    invalid_count = int(invalid.sum())
    lower, upper = clopper_pearson(
        invalid_count, N_DRAWS, alpha=simultaneous_alpha
    )
    return {
        **base,
        "rank": rank,
        "sample_size_abstentions": 0,
        "infinite_value_abstentions": int(infinite.sum()),
        "finite_deployments": int((~infinite).sum()),
        "invalid_finite_deployments": invalid_count,
        "empirical_failure_probability": invalid_count / N_DRAWS,
        "simultaneous_cp_interval": [lower, upper],
        "exact_failure_probability": exact_failure,
        "exact_failure_leq_beta": exact_failure <= BETA + 1e-12,
        "exact_probability_in_simultaneous_interval": (
            lower - 1e-12 <= exact_failure <= upper + 1e-12
        ),
    }


def main() -> None:
    setting_count = len(LAWS) * len(DELTAS) * len(CALIBRATION_SIZES)
    simultaneous_alpha = 0.05 / setting_count
    rows = []
    setting_index = 0
    for law in LAWS:
        for delta in DELTAS:
            for n in CALIBRATION_SIZES:
                rows.append(
                    run_setting(
                        law,
                        delta,
                        n,
                        BASE_SEED + setting_index,
                        simultaneous_alpha,
                    )
                )
                setting_index += 1

    feasible = [row for row in rows if row["rank"] is not None]
    if not all(row["exact_failure_leq_beta"] for row in feasible):
        raise AssertionError("an exact failure probability exceeds beta")
    if not all(
        row["exact_probability_in_simultaneous_interval"]
        for row in feasible
    ):
        raise AssertionError(
            "a familywise Clopper--Pearson interval misses its exact target"
        )

    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "known_law_order_statistic_coverage_validation",
        "configuration": {
            "beta": BETA,
            "deltas": list(DELTAS),
            "calibration_sizes": list(CALIBRATION_SIZES),
            "draws_per_setting": N_DRAWS,
            "base_seed": BASE_SEED,
            "interval": (
                "two-sided Clopper--Pearson with Bonferroni-adjusted "
                "alpha=0.05/number_of_settings"
            ),
            "selection": (
                "r-th ascending critical value; abstain before sampling when "
                "(1-delta)^n>beta and abstain when the selected value is +infinity"
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "laws": [law.to_json() for law in LAWS],
        "summary": {
            "settings": len(rows),
            "feasible_settings": len(feasible),
            "sample_size_abstention_settings": len(rows) - len(feasible),
            "maximum_exact_failure_probability": max(
                row["exact_failure_probability"] for row in feasible
            ),
            "maximum_empirical_failure_probability": max(
                row["empirical_failure_probability"] for row in feasible
            ),
            "total_infinite_value_abstentions": sum(
                row["infinite_value_abstentions"] for row in rows
            ),
            "all_exact_failures_leq_beta": True,
            "all_exact_probabilities_in_simultaneous_intervals": True,
        },
        "rows": rows,
    }
    OUTPUT.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
