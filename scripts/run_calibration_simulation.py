"""Reproduce the controlled calibration simulation in the supplement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import calshield as cs
from calshield.synthetic import MU_F, MU_T, SIG, build_pools


DELTA = 0.05
BETA = 0.05
N_CAL = 1000
N_DRAWS = 200
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "calibration_simulation.json"


def evaluate(property_builder, horizon: int = 10, hidden_fraction: float = 0.0,
             seed: int = 41) -> dict:
    rng = np.random.default_rng(seed)
    prop = property_builder(horizon)
    violation_scores, benign_scores = build_pools(
        prop, horizon, rng, pi=hidden_fraction
    )
    benign_test = benign_scores
    result = {
        "property": prop.name,
        "H": horizon,
        "pi": hidden_fraction,
        "seed": seed,
        "violation_pool_n": int(violation_scores.shape[0]),
        "benign_evaluation_n": int(benign_test.shape[0]),
        "calibration_n": N_CAL,
        "calibration_draws": N_DRAWS,
        "methods": [],
    }

    violation_risk = cs.forward_bad_posterior(
        prop, violation_scores, MU_T, MU_F, SIG, prop.p_act
    )
    benign_risk = cs.forward_bad_posterior(
        prop, benign_test, MU_T, MU_F, SIG, prop.p_act
    )
    result["methods"].append(
        cs.evaluate_threshold(
            violation_risk,
            benign_risk,
            delta=DELTA,
            beta=BETA,
            n_cal=N_CAL,
            n_draws=N_DRAWS,
            higher_is_hazard=True,
            rng=rng,
            label="forward_risk_matched_model",
        )
    )

    uniform_priors = [1.0 / (2 * horizon)] * prop.k
    violation_risk_misspecified = cs.forward_bad_posterior(
        prop, violation_scores, MU_T, MU_F, 2 * SIG, uniform_priors
    )
    benign_risk_misspecified = cs.forward_bad_posterior(
        prop, benign_test, MU_T, MU_F, 2 * SIG, uniform_priors
    )
    result["methods"].append(
        cs.evaluate_threshold(
            violation_risk_misspecified,
            benign_risk_misspecified,
            delta=DELTA,
            beta=BETA,
            n_cal=N_CAL,
            n_draws=N_DRAWS,
            higher_is_hazard=True,
            rng=rng,
            label="forward_risk_misspecified_model",
        )
    )
    return result


def main() -> None:
    results = [
        evaluate(cs.STANDARD_PROPERTIES[name], horizon=10, hidden_fraction=0.0)
        for name in [
            "read_then_send",
            "approval_before_send",
            "bounded_retries",
            "toggle_arm",
        ]
    ]
    results.extend(
        evaluate(cs.STANDARD_PROPERTIES[name], horizon=10, hidden_fraction=0.10)
        for name in ["approval_before_send", "toggle_arm"]
    )
    OUTPUT.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(OUTPUT.parents[1])}")


if __name__ == "__main__":
    main()
