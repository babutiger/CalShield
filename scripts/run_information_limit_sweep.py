"""Reproduce the controlled total-variation lower-bound sweep."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


BOUNDARY = 0.9
N = 400_000
OUTPUT = Path(__file__).resolve().parents[1] / "results" / "information_limit_sweep.json"


def sample(rng: np.random.Generator, hidden_fraction: float, epsilon: float,
           n: int = N) -> tuple[np.ndarray, np.ndarray]:
    benign = rng.uniform(0, BOUNDARY, n)
    hidden = rng.uniform(size=n) < hidden_fraction
    violation = np.empty(n)
    n_hidden = int(hidden.sum())
    visible_leak = rng.uniform(size=n_hidden) < epsilon
    hidden_scores = np.where(
        visible_leak,
        rng.uniform(BOUNDARY, 1, n_hidden),
        rng.uniform(0, BOUNDARY, n_hidden),
    )
    violation[hidden] = hidden_scores
    violation[~hidden] = rng.uniform(BOUNDARY, 1, n - n_hidden)
    return benign, violation


def minimum_false_block(benign: np.ndarray, violation: np.ndarray,
                        delta: float) -> float:
    best = 1.0
    for threshold in np.linspace(0, 1, 2001):
        miss = float((violation < threshold).mean())
        if miss <= delta:
            best = min(best, float((benign >= threshold).mean()))
    return best


def main() -> None:
    rng = np.random.default_rng(49)
    rows = []
    for epsilon in [0.0, 0.05]:
        for delta in [0.05, 0.10, 0.20]:
            sample(rng, 0.5, epsilon)
            for hidden_fraction in [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]:
                benign, violation = sample(rng, hidden_fraction, epsilon)
                empirical = minimum_false_block(benign, violation, delta)
                unadjusted = (
                    max(0.0, 1 - delta / hidden_fraction)
                    if hidden_fraction > 0
                    else 0.0
                )
                adjusted = (
                    max(0.0, 1 - delta / hidden_fraction - epsilon)
                    if hidden_fraction > 0
                    else 0.0
                )
                rows.append(
                    {
                        "eps": epsilon,
                        "delta": delta,
                        "pi": hidden_fraction,
                        "emp_min_fpr": round(empirical, 4),
                        "bound_1_minus_d_over_pi": round(unadjusted, 4),
                        "bound_minus_eps": round(adjusted, 4),
                    }
                )
    OUTPUT.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUTPUT.relative_to(OUTPUT.parents[1])}")


if __name__ == "__main__":
    main()
