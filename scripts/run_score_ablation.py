"""Reproduce the matched-risk comparison of trace-level scores."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import calshield as cs
from calshield.synthetic import MU_F, MU_T, SIG, build_pools


DELTA = 0.05
BETA = 0.05
N_DRAWS = 200
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "score_ablation.json"


def pooled_score(scores: np.ndarray, reduction: str) -> np.ndarray:
    event_maximum = scores.max(-1)
    if reduction == "maximum":
        return event_maximum.max(-1)
    return event_maximum.mean(-1)


def evaluate(violation: np.ndarray, benign: np.ndarray, n_cal: int,
             rng: np.random.Generator, label: str,
             higher_is_hazard: bool = True) -> dict:
    return cs.evaluate_threshold(
        violation,
        benign,
        delta=DELTA,
        beta=BETA,
        n_cal=n_cal,
        n_draws=N_DRAWS,
        higher_is_hazard=higher_is_hazard,
        rng=rng,
        label=label,
    )


def main() -> None:
    rng = np.random.default_rng(1111)
    results = []
    for property_name in [
        "read_then_send",
        "approval_before_send",
        "toggle_arm",
    ]:
        prop = cs.STANDARD_PROPERTIES[property_name](10)
        violation_scores, benign_scores = build_pools(
            prop, 10, rng, n_viol=20000, n_ben=20000
        )
        weights = np.ones(prop.k)
        methods = {
            "forward": (
                cs.forward_bad_posterior(
                    prop, violation_scores, MU_T, MU_F, SIG, prop.p_act
                ),
                cs.forward_bad_posterior(
                    prop, benign_scores, MU_T, MU_F, SIG, prop.p_act
                ),
                True,
            ),
            "bottleneck": (
                cs.critical_c(prop, violation_scores, weights),
                cs.critical_c(prop, benign_scores, weights),
                False,
            ),
            "maximum_pool": (
                pooled_score(violation_scores, "maximum"),
                pooled_score(benign_scores, "maximum"),
                True,
            ),
            "mean_pool": (
                pooled_score(violation_scores, "mean"),
                pooled_score(benign_scores, "mean"),
                True,
            ),
        }
        for method, (violation, benign, increasing) in methods.items():
            calibration_sizes = [100, 300, 1000] if method == "forward" else [1000]
            for n_cal in calibration_sizes:
                row = evaluate(
                    violation,
                    benign,
                    n_cal,
                    rng,
                    f"{property_name}/{method}",
                    higher_is_hazard=increasing,
                )
                row.update(
                    {
                        "property": property_name,
                        "method": method,
                        "n_cal": n_cal,
                    }
                )
                results.append(row)
    OUTPUT.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(OUTPUT.parents[1])}")


if __name__ == "__main__":
    main()
