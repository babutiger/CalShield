#!/usr/bin/env python3
"""Verify fit-only ordering from compact score records."""

from __future__ import annotations

import json
import math
from pathlib import Path

import run_independent_fit_ordering as study


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "results" / "independent_fit_ordering.json"


def compare_values(observed, recomputed, path: str = "$") -> None:
    if isinstance(observed, bool) or isinstance(recomputed, bool):
        if observed != recomputed:
            raise AssertionError(f"{path} differs")
        return
    if isinstance(observed, (int, float)) and isinstance(
        recomputed,
        (int, float),
    ):
        if not math.isclose(
            float(observed),
            float(recomputed),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise AssertionError(f"{path} differs")
        return
    if type(observed) is not type(recomputed):
        raise AssertionError(f"{path} has a different type")
    if isinstance(observed, dict):
        if set(observed) != set(recomputed):
            raise AssertionError(f"{path} has different keys")
        for key in observed:
            compare_values(observed[key], recomputed[key], f"{path}.{key}")
        return
    if isinstance(observed, list):
        if len(observed) != len(recomputed):
            raise AssertionError(f"{path} has a different length")
        for index, (left, right) in enumerate(zip(observed, recomputed)):
            compare_values(left, right, f"{path}[{index}]")
        return
    if observed != recomputed:
        raise AssertionError(f"{path} differs")


def main() -> None:
    observed = json.loads(RESULT.read_text(encoding="utf-8"))
    recomputed = study.build_report(study.SCORE_ROOT)
    for key in ("configuration", "row_counts", "settings"):
        compare_values(observed[key], recomputed[key], key)
    print(
        json.dumps(
            {
                "status": "PASS",
                "settings": len(recomputed["settings"]),
                "exact_sections": [
                    "configuration",
                    "row_counts",
                    "settings",
                ],
                "scope": (
                    "All fit, calibration, and evaluation rows are "
                    "recomputed from compact scores. Raw provider-response "
                    "binding is outside the size-limited archive."
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
