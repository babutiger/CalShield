#!/usr/bin/env python3
"""Compare CalShield with naturally nested scalar monitor families.

The comparison uses the same generated traces, judge scores, calibration
indices, sample size, risk target, and confidence target for every method.
Forward risk receives the true synthetic class-conditional score model and
event priors, making it a deliberately strong plug-in baseline.  The
categorical bottleneck is a set-valued monitor that needs no score model.
Maximum and mean pooling are judge-only trajectory scores that ignore the DFA.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

import calshield as cs
from calshield.lattice import LatticeProperty, check_nesting, synthesize_roles
from calshield.synthetic import MU_F, MU_T, SIG, build_pools


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "monitor_family_comparison.json"
DELTA = 0.05
BETA = 0.05
N_CALIBRATION = 1000
N_DRAWS = 1000
N_VIOLATION_POOL = 20000
N_BENIGN_POOL = 20000
HORIZON = 10
POOL_SEEDS = {
    "read_then_send": 4101,
    "approval_before_send": 4102,
    "bounded_retries": 4103,
    "toggle_arm": 4104,
}
CALIBRATION_SEEDS = {
    "read_then_send": 5101,
    "approval_before_send": 5102,
    "bounded_retries": 5103,
    "toggle_arm": 5104,
}
ROLES = {
    "read_then_send": (+1, +1),
    "approval_before_send": (+1, +1, -1),
    "bounded_retries": (+1,),
}
WITHIN_EVENT_ORDER = {
    "approval_before_send": (2, 0, 1),
}


def point_blocks(prop, scores: np.ndarray, shift: float, roles, order) -> bool:
    state = prop.q0
    for event in scores:
        for predicate in order:
            if roles[predicate] == +1:
                fires = event[predicate] >= -shift
            else:
                fires = event[predicate] > shift
            if fires:
                state = prop.step(state, predicate)
                if state == prop.bad:
                    return True
    return state == prop.bad


def shared_critical_values(
    prop,
    scores: np.ndarray,
    roles: tuple[int, ...],
    order: tuple[int, ...],
) -> np.ndarray:
    """Least continuous nonnegative shift that blocks, or positive infinity."""

    critical = np.full(scores.shape[0], np.inf, dtype=np.float64)
    role_array = np.asarray(roles, dtype=np.int64)
    for trace_index, trace_scores in enumerate(scores):
        boundaries = [0.0]
        for predicate, role in enumerate(role_array):
            coordinate = trace_scores[:, predicate]
            if role == +1:
                boundaries.extend(np.maximum(0.0, -coordinate))
            else:
                boundaries.extend(np.maximum(0.0, coordinate))
        candidates = np.unique(np.asarray(boundaries, dtype=np.float64))
        if not point_blocks(
            prop, trace_scores, float(candidates[-1]), roles, order
        ):
            continue
        lower, upper = 0, len(candidates) - 1
        while lower < upper:
            midpoint = (lower + upper) // 2
            if point_blocks(
                prop,
                trace_scores,
                float(candidates[midpoint]),
                roles,
                order,
            ):
                upper = midpoint
            else:
                lower = midpoint + 1
        critical[trace_index] = candidates[lower]
    return critical


def pooled_score(scores: np.ndarray, reduction: str) -> np.ndarray:
    event_maximum = scores.max(-1)
    if reduction == "maximum":
        return event_maximum.max(-1)
    if reduction == "mean":
        return event_maximum.mean(-1)
    raise ValueError(reduction)


def summary(values: list[float]) -> dict | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p10": float(np.quantile(array, 0.10)),
        "p90": float(np.quantile(array, 0.90)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def paired_calibration(methods: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    method_draws = {name: [] for name in methods}
    violation_n = len(next(iter(methods.values()))["violation"])
    indices = [
        np.sort(
            rng.choice(violation_n, N_CALIBRATION, replace=False)
        )
        for _ in range(N_DRAWS)
    ]
    index_hashes = [
        hashlib.sha256(
            np.asarray(calibration_indices, dtype="<i8").tobytes()
        ).hexdigest()
        for calibration_indices in indices
    ]
    for name, method in methods.items():
        violation = np.asarray(method["violation"], dtype=np.float64)
        benign = np.asarray(method["benign"], dtype=np.float64)
        increasing = method["increasing"]
        rank = (
            cs.lower_quantile_rank(
                N_CALIBRATION, DELTA, BETA
            )
            if increasing
            else cs.upper_quantile_rank(
                N_CALIBRATION, DELTA, BETA
            )
        )
        for draw_index, calibration_indices in enumerate(indices):
            threshold = float(
                np.sort(violation[calibration_indices])[rank - 1]
            )
            if not np.isfinite(threshold):
                method_draws[name].append(
                    {
                        "draw": draw_index,
                        "deployed": False,
                        "threshold": None,
                    }
                )
                continue
            heldout = np.ones(violation_n, dtype=bool)
            heldout[calibration_indices] = False
            if increasing:
                misses = int((violation[heldout] < threshold).sum())
                false_blocks = int((benign >= threshold).sum())
            else:
                misses = int((violation[heldout] > threshold).sum())
                false_blocks = int((benign <= threshold).sum())
            method_draws[name].append(
                {
                    "draw": draw_index,
                    "deployed": True,
                    "threshold": threshold,
                    "heldout_misses": misses,
                    "heldout_n": int(heldout.sum()),
                    "benign_blocks": false_blocks,
                    "benign_n": len(benign),
                }
            )

    reports = {}
    for name, draws in method_draws.items():
        deployed = [draw for draw in draws if draw["deployed"]]
        miss_rates = [
            draw["heldout_misses"] / draw["heldout_n"] for draw in deployed
        ]
        false_block_rates = [
            draw["benign_blocks"] / draw["benign_n"] for draw in deployed
        ]
        reports[name] = {
            "rank": (
                cs.lower_quantile_rank(N_CALIBRATION, DELTA, BETA)
                if methods[name]["increasing"]
                else cs.upper_quantile_rank(N_CALIBRATION, DELTA, BETA)
            ),
            "direction": (
                "block above threshold"
                if methods[name]["increasing"]
                else "block below critical-value threshold"
            ),
            "draws": N_DRAWS,
            "deployed": len(deployed),
            "abstained": N_DRAWS - len(deployed),
            "heldout_miss_rate": summary(miss_rates),
            "false_block_rate": summary(false_block_rates),
            "fraction_deployed_miss_above_delta": (
                sum(value > DELTA for value in miss_rates) / len(miss_rates)
                if miss_rates
                else None
            ),
            "threshold": summary(
                [draw["threshold"] for draw in deployed]
            ),
        }

    paired = {}
    if "calshield_shared_threshold" in method_draws:
        shared = method_draws["calshield_shared_threshold"]
        for name, draws in method_draws.items():
            if name == "calshield_shared_threshold":
                continue
            differences = []
            for shared_draw, baseline_draw in zip(shared, draws):
                if shared_draw["deployed"] and baseline_draw["deployed"]:
                    differences.append(
                        (
                            baseline_draw["benign_blocks"]
                            / baseline_draw["benign_n"]
                        )
                        - (
                            shared_draw["benign_blocks"]
                            / shared_draw["benign_n"]
                        )
                    )
            paired[name] = {
                "paired_deployments": len(differences),
                "baseline_minus_calshield_false_block_rate": summary(
                    differences
                ),
                "calshield_lower_false_block_fraction": (
                    sum(value > 0 for value in differences)
                    / len(differences)
                    if differences
                    else None
                ),
            }
    return {
        "calibration_index_audit": {
            "seed": seed,
            "violation_pool": violation_n,
            "sample_size": N_CALIBRATION,
            "draws": N_DRAWS,
            "encoding": "sorted little-endian signed int64 indices",
            "draw_sha256": index_hashes,
        },
        "methods": reports,
        "paired_false_block": paired,
    }


def structural_status(prop, property_name: str) -> dict:
    order = WITHIN_EVENT_ORDER.get(
        property_name, tuple(range(prop.k))
    )
    lattice = LatticeProperty.from_property(prop, order=order)
    synthesis, admissible = synthesize_roles(lattice)
    if property_name in ROLES:
        roles = ROLES[property_name]
        passes, witness = check_nesting(
            lattice,
            {index: roles[index] for index in range(prop.k)},
        )
        if not passes or witness is not None:
            raise AssertionError(
                f"declared roles fail for {property_name}: {witness}"
            )
        eligible = True
    else:
        roles = None
        eligible = False
        if synthesis is not None:
            raise AssertionError(
                f"{property_name} unexpectedly has a global role assignment"
            )
    return {
        "eligible_for_shared_threshold": eligible,
        "declared_roles": list(roles) if roles is not None else None,
        "within_event_order": list(order),
        "synthesized_roles": synthesis,
        "admissible_role_counts": {
            str(index): len(values)
            for index, values in admissible.items()
        },
    }


def one_property(property_name: str) -> dict:
    prop = cs.STANDARD_PROPERTIES[property_name](HORIZON)
    pool_rng = np.random.default_rng(POOL_SEEDS[property_name])
    violation_scores, benign_scores = build_pools(
        prop,
        HORIZON,
        pool_rng,
        n_viol=N_VIOLATION_POOL,
        n_ben=N_BENIGN_POOL,
    )
    structure = structural_status(prop, property_name)
    weights = np.ones(prop.k)
    methods = {
        "forward_risk": {
            "violation": cs.forward_bad_posterior(
                prop, violation_scores, MU_T, MU_F, SIG, prop.p_act
            ),
            "benign": cs.forward_bad_posterior(
                prop, benign_scores, MU_T, MU_F, SIG, prop.p_act
            ),
            "increasing": True,
        },
        "categorical_set_valued": {
            "violation": cs.critical_c(
                prop, violation_scores, weights
            ),
            "benign": cs.critical_c(prop, benign_scores, weights),
            "increasing": False,
        },
        "maximum_pool": {
            "violation": pooled_score(violation_scores, "maximum"),
            "benign": pooled_score(benign_scores, "maximum"),
            "increasing": True,
        },
        "mean_pool": {
            "violation": pooled_score(violation_scores, "mean"),
            "benign": pooled_score(benign_scores, "mean"),
            "increasing": True,
        },
    }
    if structure["eligible_for_shared_threshold"]:
        roles = ROLES[property_name]
        order = tuple(structure["within_event_order"])
        methods["calshield_shared_threshold"] = {
            "violation": shared_critical_values(
                prop, violation_scores, roles, order
            ),
            "benign": shared_critical_values(
                prop, benign_scores, roles, order
            ),
            "increasing": False,
        }
    calibration = paired_calibration(
        methods, CALIBRATION_SEEDS[property_name]
    )
    return {
        "property": property_name,
        "predicates": prop.k,
        "states": prop.n_q,
        "structure": structure,
        **calibration,
    }


def main() -> None:
    properties = [
        one_property(name)
        for name in (
            "read_then_send",
            "approval_before_send",
            "bounded_retries",
            "toggle_arm",
        )
    ]
    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "matched_monitor_family_comparison",
        "configuration": {
            "horizon": HORIZON,
            "violation_pool": N_VIOLATION_POOL,
            "benign_pool": N_BENIGN_POOL,
            "calibration_n": N_CALIBRATION,
            "draws": N_DRAWS,
            "delta": DELTA,
            "beta": BETA,
            "pool_seeds": POOL_SEEDS,
            "calibration_seeds": CALIBRATION_SEEDS,
            "score_model": {
                "true_mean": MU_T,
                "false_mean": MU_F,
                "standard_deviation": SIG,
            },
            "matching": (
                "all methods share each property's traces, scores, and "
                "calibration indices"
            ),
        },
        "method_scope": {
            "calshield_shared_threshold": (
                "point-valued Boolean predicate thresholding followed by the "
                "original DFA; included only when fixed roles pass"
            ),
            "forward_risk": (
                "plug-in categorical forward model using the true synthetic "
                "score densities and event priors"
            ),
            "categorical_set_valued": (
                "model-free belief monitor over mutually exclusive labels"
            ),
            "maximum_pool": "judge-only maximum trajectory score",
            "mean_pool": "judge-only mean of eventwise maximum scores",
        },
        "properties": properties,
        "eligibility_counts": dict(
            Counter(
                "eligible"
                if row["structure"]["eligible_for_shared_threshold"]
                else "ineligible"
                for row in properties
            )
        ),
    }
    OUTPUT.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(OUTPUT),
                "properties": len(properties),
                "draws_per_method": N_DRAWS,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
