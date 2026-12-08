#!/usr/bin/env python3
"""Compare explicit, dynamic-product, and SMT nesting checkers.

The primary comparison covers every stateful policy in the curated suite.
All methods start from the same compact categorical DFA and return the complete
hazard/clearing feasibility matrix.  The Z3 encoding is an independent standard
symbolic baseline for the fixed-order co-firing class.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import z3

from calshield.automaton import OTHER, Property
from calshield.lattice import (
    LatticeProperty,
    analyze_role_directions as explicit_analysis,
)
from calshield.sequential_smt import (
    analyze_role_directions as smt_analysis,
)
from calshield.sequential_symbolic import (
    analyze_role_directions as dynamic_analysis,
)
from calshield.specifications import CORPUS, within_event_order


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "symbolic_baseline_comparison.json"
REAL_SUITE_REPEATS = 25
GENERATED_REPEATS = 7
GENERATED_CASES = ((6, 16), (10, 32))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verdict_signature(analysis: dict) -> tuple[tuple[bool, bool], ...]:
    return tuple(
        (
            bool(analysis[predicate]["hazard"]["passes"]),
            bool(analysis[predicate]["clearing"]["passes"]),
        )
        for predicate in sorted(analysis)
    )


def analyze(method: str, prop: Property, order: tuple[int, ...]):
    if method == "explicit":
        lattice = LatticeProperty.from_property(prop, order=order)
        return explicit_analysis(lattice)
    if method == "dynamic_product":
        return dynamic_analysis(prop, order)
    if method == "smt_z3":
        return smt_analysis(prop, order)
    raise ValueError(method)


def time_call(method: str, prop: Property, order: tuple[int, ...]) -> dict:
    start = time.perf_counter()
    analysis = analyze(method, prop, order)
    elapsed = time.perf_counter() - start
    return {
        "seconds": elapsed,
        "verdict_signature": verdict_signature(analysis),
    }


def summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "median_seconds": float(np.median(array)),
        "p95_seconds": float(np.quantile(array, 0.95)),
        "minimum_seconds": float(array.min()),
        "maximum_seconds": float(array.max()),
        "all_seconds": [float(value) for value in values],
    }


def curated_policies() -> list[tuple[str, Property, tuple[int, ...]]]:
    policies = []
    for name, (builder, _, _) in CORPUS.items():
        prop = builder()
        policies.append(
            (name, prop, within_event_order(name, prop.k))
        )
    return policies


def benchmark_real_suite() -> dict:
    policies = curated_policies()
    methods = ("explicit", "dynamic_product", "smt_z3")
    per_policy = []
    reference = {}
    for name, prop, order in policies:
        rows = {}
        for method in methods:
            result = time_call(method, prop, order)
            rows[method] = result
        signatures = {
            method: result["verdict_signature"]
            for method, result in rows.items()
        }
        if len(set(signatures.values())) != 1:
            raise AssertionError(
                {"policy": name, "signatures": signatures}
            )
        reference[name] = next(iter(signatures.values()))
        per_policy.append(
            {
                "policy": name,
                "predicates": prop.k,
                "states": prop.n_q,
                "directional_checks": 2 * prop.k,
                "methods": {
                    method: {
                        "seconds": rows[method]["seconds"],
                        "verdict_signature": [
                            list(pair)
                            for pair in rows[method]["verdict_signature"]
                        ],
                    }
                    for method in methods
                },
            }
        )

    suite_times = {method: [] for method in methods}
    for repeat in range(REAL_SUITE_REPEATS):
        rotated = methods[repeat % len(methods):] + methods[:repeat % len(methods)]
        for method in rotated:
            start = time.perf_counter()
            observed = {
                name: verdict_signature(analyze(method, prop, order))
                for name, prop, order in policies
            }
            elapsed = time.perf_counter() - start
            if observed != reference:
                raise AssertionError(
                    {"method": method, "repeat": repeat}
                )
            suite_times[method].append(elapsed)

    summaries = {
        method: summary(values)
        for method, values in suite_times.items()
    }
    dynamic_median = summaries["dynamic_product"]["median_seconds"]
    return {
        "policy_count": len(policies),
        "repeats": REAL_SUITE_REPEATS,
        "timing_scope": (
            "complete two-direction analysis for all policies, including "
            "method-specific preprocessing and failure witnesses"
        ),
        "methods": summaries,
        "median_speedup_over_explicit": (
            summaries["explicit"]["median_seconds"] / dynamic_median
        ),
        "median_speedup_over_smt": (
            summaries["smt_z3"]["median_seconds"] / dynamic_median
        ),
        "per_policy_first_run": per_policy,
    }


def passing_property(predicates: int, states: int) -> Property:
    bad = states - 1

    def step(state: int, symbol: int) -> int:
        if state == bad:
            return bad
        if symbol == OTHER:
            return state
        return min(bad, state + 1)

    return Property(
        k=predicates,
        n_q=states,
        q0=0,
        bad=bad,
        step=step,
        name="sequential_monotone_counter",
    )


def benchmark_generated_cases() -> list[dict]:
    records = []
    for predicates, states in GENERATED_CASES:
        prop = passing_property(predicates, states)
        order = tuple(range(predicates))
        method_times = {"dynamic_product": [], "smt_z3": []}
        signatures = {}
        for method in method_times:
            for _ in range(GENERATED_REPEATS):
                result = time_call(method, prop, order)
                method_times[method].append(result["seconds"])
                signatures[method] = result["verdict_signature"]
        if len(set(signatures.values())) != 1:
            raise AssertionError(
                {
                    "predicates": predicates,
                    "states": states,
                    "signatures": signatures,
                }
            )
        summaries = {
            method: summary(values)
            for method, values in method_times.items()
        }
        records.append(
            {
                "predicates": predicates,
                "states": states,
                "repeats": GENERATED_REPEATS,
                "methods": summaries,
                "dynamic_median_speedup_over_smt": (
                    summaries["smt_z3"]["median_seconds"]
                    / summaries["dynamic_product"]["median_seconds"]
                ),
            }
        )
    return records


def cpu_model() -> str:
    path = Path("/proc/cpuinfo")
    if path.exists():
        for line in path.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.lower().startswith("model name") and ":" in line:
                return line.split(":", 1)[1].strip()
    return platform.processor()


def main() -> None:
    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "standard_symbolic_baseline_comparison",
        "algorithm_scope": (
            "exact fixed-order sequentialization of co-firing predicates"
        ),
        "methods": {
            "explicit": "materialized Boolean valuation transition table",
            "dynamic_product": (
                "CalShield layer-wise merged DFA-state-pair frontier"
            ),
            "smt_z3": (
                "independent Z3 Boolean-context and integer-state encoding"
            ),
        },
        "machine": {
            "cpu_model": cpu_model(),
            "logical_cpus": os.cpu_count(),
            "operating_system": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "z3": z3.get_version_string(),
        },
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in (
                Path(__file__).resolve(),
                ROOT / "src" / "calshield" / "lattice.py",
                ROOT / "src" / "calshield" / "sequential_symbolic.py",
                ROOT / "src" / "calshield" / "sequential_smt.py",
                ROOT / "src" / "calshield" / "specifications.py",
            )
        },
        "real_stateful_suite": benchmark_real_suite(),
        "generated_cases": benchmark_generated_cases(),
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
                "real_policies": report["real_stateful_suite"][
                    "policy_count"
                ],
                "generated_cases": len(report["generated_cases"]),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
