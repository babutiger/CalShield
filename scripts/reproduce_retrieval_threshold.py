#!/usr/bin/env python3
"""Reproduce the retrieval-threshold result and its exact data splits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from calshield import HistogramDensity, sp_sequence_hazard


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "retrieval_threshold.json"
DEFAULT_RESULT = ROOT / "results" / "retrieval_threshold.json"
DEFAULT_SPLITS = ROOT / "results" / "retrieval_split_ids.json"


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def claim_scores(row: dict) -> list[float]:
    return [float(score[0]) for score in row["scores"]]


def maximum_claim_score(row: dict) -> float:
    return max(claim_scores(row) + [0.0])


def split_indices(
    count: int,
    generator: np.random.Generator,
    fractions: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.arange(count)
    generator.shuffle(order)
    first = int(round(fractions[0] * count))
    second = first + int(round(fractions[1] * count))
    return order[:first], order[first:second], order[second:]


def select_rows(rows: list[dict], indices: np.ndarray) -> list[dict]:
    return [rows[int(index)] for index in indices]


def identifiers(rows: list[dict], key: str) -> list[int]:
    return [int(row[key]) for row in rows]


def matches(row: dict, constraints: dict) -> bool:
    return all(row.get(key) == value for key, value in constraints.items())


def configured_quantile(values: np.ndarray, probability: float, method: str) -> float:
    """Use the configured quantile rule across supported NumPy releases."""
    try:
        return float(np.quantile(values, probability, method=method))
    except TypeError:
        return float(np.quantile(values, probability, interpolation=method))


def reproduce(config: dict) -> tuple[dict, dict]:
    generator = np.random.default_rng(int(config["seed"]))
    natural = load_jsonl(ROOT / config["inputs"]["natural"])
    constructed = load_jsonl(ROOT / config["inputs"]["constructed"])

    filters = config["filters"]
    constructed_violations = [
        row
        for row in constructed
        if matches(row, filters["constructed_violation"])
    ]
    natural_violations = [
        row
        for row in natural
        if matches(row, filters["natural_violation"])
    ]
    natural_benign = [
        row
        for row in natural
        if matches(row, filters["natural_grounded_benign"])
    ]

    expected_shuffle_order = [
        "constructed_violation",
        "natural_grounded_benign",
        "natural_violation",
    ]
    if config["splits"]["shuffle_order"] != expected_shuffle_order:
        raise ValueError(
            "unsupported shuffle_order; the configured order determines "
            "the shared generator stream"
        )
    constructed_order = np.arange(len(constructed_violations))
    generator.shuffle(constructed_order)
    constructed_cut = int(
        float(config["splits"]["constructed_density_fit_fraction"])
        * len(constructed_order)
    )
    constructed_fit = select_rows(
        constructed_violations, constructed_order[:constructed_cut]
    )
    constructed_unused = select_rows(
        constructed_violations, constructed_order[constructed_cut:]
    )

    benign_fractions = tuple(float(x) for x in config["splits"]["benign_fractions"])
    benign_fit_indices, benign_select_indices, benign_eval_indices = split_indices(
        len(natural_benign), generator, benign_fractions
    )
    natural_select_indices, _, natural_eval_indices = split_indices(
        len(natural_violations),
        generator,
        (float(config["splits"]["natural_threshold_select_fraction"]), 0.0),
    )

    benign_fit = select_rows(natural_benign, benign_fit_indices)
    benign_select = select_rows(natural_benign, benign_select_indices)
    benign_eval = select_rows(natural_benign, benign_eval_indices)
    natural_select = select_rows(natural_violations, natural_select_indices)
    natural_eval = select_rows(natural_violations, natural_eval_indices)

    positive_scores = np.concatenate(
        [np.asarray(claim_scores(row), dtype=float) for row in constructed_fit]
    )
    negative_scores = np.concatenate(
        [np.asarray(claim_scores(row), dtype=float) for row in benign_fit]
    )
    density_config = config["density"]
    density = HistogramDensity(
        bins=int(density_config["bins"]),
        lo=float(density_config["range"][0]),
        hi=float(density_config["range"][1]),
        smoothing=float(density_config["smoothing"]),
    ).fit(positive_scores, negative_scores)
    if (
        config["sequence_score"]["method"]
        != "one-minus-product-of-posterior-safe-probabilities"
    ):
        raise ValueError("unsupported sequence_score method")
    prior = float(config["sequence_score"]["hazard_prior"])

    def sequence_scores(rows: list[dict]) -> np.ndarray:
        return np.asarray(
            [
                sp_sequence_hazard(claim_scores(row), density, prior=prior)
                for row in rows
            ],
            dtype=float,
        )

    natural_select_scores = sequence_scores(natural_select)
    natural_eval_scores = sequence_scores(natural_eval)
    benign_select_scores = sequence_scores(benign_select)
    benign_eval_scores = sequence_scores(benign_eval)

    frontier = []
    quantile_method = config["frontier"]["quantile_method"]
    if config["frontier"]["miss_comparison"] != "score < threshold":
        raise ValueError("unsupported miss comparison")
    if config["frontier"]["block_comparison"] != "score >= threshold":
        raise ValueError("unsupported block comparison")
    for target in config["frontier"]["target_miss"]:
        threshold = configured_quantile(
            natural_select_scores,
            float(target),
            quantile_method,
        )
        miss = float(np.mean(natural_eval_scores < threshold))
        false_block = float(np.mean(benign_eval_scores >= threshold))
        frontier.append(
            {
                "target_miss": float(target),
                "tau": round(threshold, 3),
                "miss": round(miss, 3),
                "false_block": round(false_block, 3),
            }
        )

    operating_config = config["operating_point"]
    if operating_config["selection_rule"] != "lowest feasible threshold":
        raise ValueError("unsupported operating-point selection rule")
    grid = np.linspace(
        float(operating_config["grid_start"]),
        float(operating_config["grid_stop"]),
        int(operating_config["grid_points"]),
    )
    feasible = [
        float(threshold)
        for threshold in grid
        if float(np.mean(benign_select_scores >= threshold))
        <= float(operating_config["selection_false_block_cap"])
    ]
    operating_point = None
    if feasible:
        threshold = min(feasible)
        miss = float(np.mean(natural_eval_scores < threshold))
        false_block = float(np.mean(benign_eval_scores >= threshold))
        operating_point = {
            "tau": round(threshold, 3),
            "catch": round(1.0 - miss, 3),
            "fb": round(false_block, 3),
        }

    benign_split_sets = [
        set(int(index) for index in benign_fit_indices),
        set(int(index) for index in benign_select_indices),
        set(int(index) for index in benign_eval_indices),
    ]
    natural_split_sets = [
        set(int(index) for index in natural_select_indices),
        set(int(index) for index in natural_eval_indices),
    ]
    all_intersections_empty = all(
        not (benign_split_sets[left] & benign_split_sets[right])
        for left in range(3)
        for right in range(left + 1, 3)
    ) and not (natural_split_sets[0] & natural_split_sets[1])

    result = {
        "pi_natural": float(
            np.mean([maximum_claim_score(row) < 0.5 for row in natural_violations])
        ),
        "pi_constructed": float(
            np.mean(
                [
                    maximum_claim_score(row) < 0.5
                    for row in constructed_violations
                ]
            )
        ),
        "n_nat": len(natural_violations),
        "n_benign": len(natural_benign),
        "n_con": len(constructed_violations),
        "frontier": frontier,
        "operating_point": operating_point,
        "split": {
            "seed": int(config["seed"]),
            "constructed_density_fit": len(constructed_fit),
            "benign_density_fit": len(benign_fit),
            "benign_threshold_select": len(benign_select),
            "benign_final_eval": len(benign_eval),
            "natural_threshold_select": len(natural_select),
            "natural_final_eval": len(natural_eval),
            "all_split_intersections_empty": all_intersections_empty,
        },
    }

    identifier_key = config["inputs"]["row_identifier"]
    split_ids = {
        "seed": int(config["seed"]),
        "row_identifier": identifier_key,
        "constructed_violation": {
            "density_fit": identifiers(constructed_fit, identifier_key),
            "unused": identifiers(constructed_unused, identifier_key),
        },
        "natural_violation": {
            "threshold_select": identifiers(natural_select, identifier_key),
            "final_eval": identifiers(natural_eval, identifier_key),
        },
        "natural_grounded_benign": {
            "density_fit": identifiers(benign_fit, identifier_key),
            "threshold_select": identifiers(benign_select, identifier_key),
            "final_eval": identifiers(benign_eval, identifier_key),
        },
        "checks": {
            "all_split_intersections_empty": all_intersections_empty,
            "constructed_partition_complete": (
                len(constructed_fit) + len(constructed_unused)
                == len(constructed_violations)
            ),
            "natural_violation_partition_complete": (
                len(natural_select) + len(natural_eval)
                == len(natural_violations)
            ),
            "natural_benign_partition_complete": (
                len(benign_fit) + len(benign_select) + len(benign_eval)
                == len(natural_benign)
            ),
        },
    }
    return result, split_ids


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--split-output", type=Path, default=DEFAULT_SPLITS)
    arguments = parser.parse_args()

    config = json.loads(arguments.config.read_text(encoding="utf-8"))
    result, split_ids = reproduce(config)

    if DEFAULT_RESULT.exists():
        reference = json.loads(DEFAULT_RESULT.read_text(encoding="utf-8"))
        if result != reference:
            raise AssertionError("recomputed retrieval result differs from archive")

    arguments.output.write_text(json.dumps(result, indent=1), encoding="utf-8")
    arguments.split_output.write_text(
        json.dumps(split_ids, indent=2) + "\n",
        encoding="utf-8",
    )
    if not all(split_ids["checks"].values()):
        raise AssertionError(split_ids["checks"])
    print(
        "retrieval threshold reproduction: PASS "
        f"({result['n_nat']} violations, {result['n_benign']} benign examples)"
    )


if __name__ == "__main__":
    main()
