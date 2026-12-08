#!/usr/bin/env python3
"""Systematic scaling study for the sequential symbolic checker."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from calshield.automaton import OTHER, Property
from calshield.nesting import (
    _reachable_from_table,
    _transition_table,
    reaching_prefix,
    state_preorder,
    witness_suffix,
)
from calshield.sequential_symbolic import (
    SymbolicStatistics,
    _check_direction,
    _recover_context,
)
from artifact_integrity import atomic_write_json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "confirmatory_symbolic_stress.json"
PREDICATE_SIZES = (10, 20, 50, 100)
STATE_SIZES = (32, 64, 128, 256)
GRAPH_MODES = ("sparse", "dense")
FAMILIES = ("pass", "fail")
SENSITIVITY_REACHABLE_FRACTIONS = (0.25, 0.50, 1.00)
SENSITIVITY_ORDERS = ("ascending", "reverse")
TIMEOUT_SECONDS = 180


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def reachable_count(states: int, fraction: float) -> int:
    return min(states, max(4, int(round(states * fraction))))


def benchmark_property(
    family: str,
    graph_mode: str,
    predicates: int,
    states: int,
    reachable_fraction: float,
) -> Property:
    active_states = reachable_count(states, reachable_fraction)
    bad = active_states - 1

    def monotone_step(state: int, symbol: int) -> int:
        if state >= active_states or state == bad or symbol == OTHER:
            return state
        if (
            graph_mode == "sparse"
            or symbol == 0
            or (family == "fail" and symbol == 2)
        ):
            jump = 1
        else:
            jump = 1 + (37 * symbol) % max(1, active_states - 1)
        return min(bad, state + jump)

    if family == "pass":
        step = monotone_step
    elif family == "fail":
        def step(state: int, symbol: int) -> int:
            if state >= active_states or state == bad or symbol == OTHER:
                return state
            if symbol == 0:
                if state == 0:
                    return 1
                if state == 1:
                    return 0
                return state
            if symbol == 1:
                if state == 1:
                    return bad
                if state == 0:
                    return 2
            return monotone_step(state, symbol)
    else:
        raise ValueError(f"unknown family: {family}")

    return Property(
        k=predicates,
        n_q=states,
        q0=0,
        bad=bad,
        step=step,
        name=f"{family}_{graph_mode}",
    )


def peak_rss_mib() -> float:
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    observed = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (
        observed / (1024 * 1024)
        if sys.platform == "darwin"
        else observed / 1024
    )


def graph_statistics(
    prop: Property,
    transitions: dict[tuple[int, int], int],
) -> dict:
    alphabet = list(range(prop.k)) + [OTHER]
    edges = {
        (state, transitions[(state, symbol)])
        for state in range(prop.n_q)
        for symbol in alphabet
    }
    nonself = {edge for edge in edges if edge[0] != edge[1]}
    denominator = prop.n_q * max(1, prop.n_q - 1)
    return {
        "transition_entries": prop.n_q * len(alphabet),
        "distinct_directed_edges": len(edges),
        "distinct_nonself_edges": len(nonself),
        "nonself_graph_density": len(nonself) / denominator,
    }


def one_profile(
    prop: Property,
    order: tuple[int, ...],
) -> tuple[dict, dict]:
    phases = {}
    started = time.perf_counter()

    phase_start = time.perf_counter()
    transitions = _transition_table(prop)
    phases["transition_table"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    reachable = _reachable_from_table(prop, transitions)
    phases["reachable_states"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    preorder = state_preorder(prop, transitions)
    phases["state_preorder"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    statistics = SymbolicStatistics()
    results = {}
    first_failure = None
    for predicate in range(prop.k):
        results[predicate] = {}
        for role, role_name in ((+1, "hazard"), (-1, "clearing")):
            passes, record = _check_direction(
                prop,
                predicate,
                role,
                order,
                transitions,
                preorder,
                reachable,
                False,
                statistics,
            )
            results[predicate][role_name] = passes
            if not passes and first_failure is None:
                first_failure = (predicate, role, record)
    phases["directional_role_checks"] = (
        time.perf_counter() - phase_start
    )

    witness = None
    phase_start = time.perf_counter()
    if first_failure is not None:
        predicate, role, failure = first_failure
        if failure is None:
            raise AssertionError("failed direction lacks a failure record")
        context = (
            tuple(failure["context"])
            if "context" in failure
            else _recover_context(
                failure["q"],
                predicate,
                role,
                order,
                transitions,
                (
                    failure["delta_qa"],
                    failure["delta_qb"],
                    True,
                ),
            )
        )
        prefix = reaching_prefix(prop, failure["q"])
        suffix = witness_suffix(
            prop,
            failure["delta_qa"],
            failure["delta_qb"],
        )
        if prefix is None or suffix is None:
            raise AssertionError("failed direction did not yield a witness")
        witness = {
            "predicate": predicate,
            "role": "hazard" if role == +1 else "clearing",
            "prefix": prefix,
            "context": context,
            "u": suffix,
        }
    phases["witness_recovery"] = time.perf_counter() - phase_start
    total = time.perf_counter() - started

    hazard_pass = all(
        results[predicate]["hazard"]
        for predicate in range(prop.k)
    )
    record = {
        "logical_result_all_hazard": "PASS" if hazard_pass else "FAIL",
        "admissible_direction_count": sum(
            results[predicate][role_name]
            for predicate in range(prop.k)
            for role_name in ("hazard", "clearing")
        ),
        "failed_direction_count": sum(
            not results[predicate][role_name]
            for predicate in range(prop.k)
            for role_name in ("hazard", "clearing")
        ),
        "reachable_states": len(reachable),
        "statistics": statistics.to_json(),
        "witness": (
            None
            if witness is None
            else {
                "predicate": witness["predicate"],
                "role": witness["role"],
                "prefix_length": len(witness["prefix"]),
                "context_size": len(witness["context"]),
                "suffix_length": len(witness["u"]),
            }
        ),
        "graph": graph_statistics(prop, transitions),
    }
    return record, {**phases, "total": total}


def numeric_summary(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "values_seconds": [float(value) for value in array],
        "minimum_seconds": float(array.min()),
        "median_seconds": float(np.median(array)),
        "maximum_seconds": float(array.max()),
    }


def worker(
    family: str,
    graph_mode: str,
    predicates: int,
    states: int,
    reachable_fraction: float,
    order_name: str,
    repeats: int,
) -> None:
    construction_start = time.perf_counter()
    prop = benchmark_property(
        family,
        graph_mode,
        predicates,
        states,
        reachable_fraction,
    )
    property_construction_seconds = (
        time.perf_counter() - construction_start
    )
    order = (
        tuple(range(predicates))
        if order_name == "ascending"
        else tuple(reversed(range(predicates)))
    )
    profiles = []
    phase_values: dict[str, list[float]] = {}
    for _ in range(repeats):
        profile, phases = one_profile(prop, order)
        profiles.append(profile)
        for name, value in phases.items():
            phase_values.setdefault(name, []).append(value)

    first = profiles[0]
    stable_keys = (
        "logical_result_all_hazard",
        "admissible_direction_count",
        "failed_direction_count",
        "reachable_states",
        "statistics",
        "witness",
        "graph",
    )
    if any(
        any(profile[key] != first[key] for key in stable_keys)
        for profile in profiles[1:]
    ):
        raise AssertionError("logical or operation-count result changed")
    if family == "pass" and first["logical_result_all_hazard"] != "PASS":
        raise AssertionError("passing family failed")
    if (
        family == "fail"
        and order_name == "ascending"
        and first["logical_result_all_hazard"] != "FAIL"
    ):
        raise AssertionError("failing family passed in its primary order")

    report = {
        "family": family,
        "graph_mode": graph_mode,
        "predicates": predicates,
        "states": states,
        "reachable_fraction_requested": reachable_fraction,
        "order": order_name,
        "repeats": repeats,
        "property_construction_seconds": property_construction_seconds,
        "peak_process_rss_mib": peak_rss_mib(),
        **first,
        "phase_timing": {
            name: numeric_summary(values)
            for name, values in phase_values.items()
        },
    }
    print(json.dumps(report, sort_keys=True))


def run_case(case: dict) -> dict:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--family",
        case["family"],
        "--graph-mode",
        case["graph_mode"],
        "--predicates",
        str(case["predicates"]),
        "--states",
        str(case["states"]),
        "--reachable-fraction",
        str(case["reachable_fraction"]),
        "--order",
        case["order"],
        "--repeats",
        str(case["repeats"]),
    ]
    case_start = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            env=os.environ.copy(),
        )
    except subprocess.TimeoutExpired:
        return {
            **case,
            "status": "TIMEOUT",
            "timeout_seconds": TIMEOUT_SECONDS,
            "case_wall_seconds": time.perf_counter() - case_start,
        }
    if completed.returncode != 0:
        return {
            **case,
            "status": "ERROR",
            "returncode": completed.returncode,
            "stderr": completed.stderr[-4000:],
            "stdout": completed.stdout[-4000:],
            "case_wall_seconds": time.perf_counter() - case_start,
        }
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        return {
            **case,
            "status": "ERROR",
            "stderr": "worker did not emit exactly one JSON line",
            "stdout": completed.stdout[-4000:],
            "case_wall_seconds": time.perf_counter() - case_start,
        }
    return {
        "status": "COMPLETED",
        **case,
        **json.loads(lines[0]),
        "case_wall_seconds": time.perf_counter() - case_start,
    }


def repeats_for(predicates: int, states: int) -> int:
    return 3 if predicates <= 20 and states <= 64 else 1


def case_key(case: dict) -> tuple:
    return (
        case["family"],
        case["graph_mode"],
        case["predicates"],
        case["states"],
        case["reachable_fraction"],
        case["order"],
    )


def declared_cases() -> list[dict]:
    cases = {}
    for predicates in PREDICATE_SIZES:
        for states in STATE_SIZES:
            for family in FAMILIES:
                for graph_mode in GRAPH_MODES:
                    case = {
                        "family": family,
                        "graph_mode": graph_mode,
                        "predicates": predicates,
                        "states": states,
                        "reachable_fraction": 1.0,
                        "order": "ascending",
                        "repeats": repeats_for(predicates, states),
                        "design_slice": ["main_grid"],
                    }
                    cases[case_key(case)] = case

    for reachable_fraction in SENSITIVITY_REACHABLE_FRACTIONS:
        for order in SENSITIVITY_ORDERS:
            for family in FAMILIES:
                for graph_mode in GRAPH_MODES:
                    case = {
                        "family": family,
                        "graph_mode": graph_mode,
                        "predicates": 50,
                        "states": 128,
                        "reachable_fraction": reachable_fraction,
                        "order": order,
                        "repeats": 1,
                        "design_slice": ["sensitivity"],
                    }
                    key = case_key(case)
                    if key in cases:
                        cases[key]["design_slice"].append("sensitivity")
                    else:
                        cases[key] = case
    return [cases[key] for key in sorted(cases)]


def machine_description() -> dict:
    cpu_model = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.lower().startswith("model name") and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
    return {
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "operating_system": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def controller(output: Path) -> None:
    cases = declared_cases()
    results = [run_case(case) for case in cases]
    errors = [row for row in results if row["status"] == "ERROR"]
    timeouts = [
        row for row in results if row["status"] == "TIMEOUT"
    ]
    report = {
        "schema_version": 1,
        "status": (
            "ERROR"
            if errors
            else "PASS_WITH_TIMEOUTS"
            if timeouts
            else "PASS"
        ),
        "experiment": "sequential_symbolic_checker_systematic_scaling",
        "configuration": {
            "predicate_sizes": list(PREDICATE_SIZES),
            "state_sizes": list(STATE_SIZES),
            "families": list(FAMILIES),
            "graph_modes": list(GRAPH_MODES),
            "sensitivity_predicates": 50,
            "sensitivity_states": 128,
            "sensitivity_reachable_fractions": list(
                SENSITIVITY_REACHABLE_FRACTIONS
            ),
            "sensitivity_orders": list(SENSITIVITY_ORDERS),
            "timeout_seconds_per_case": TIMEOUT_SECONDS,
            "repeat_rule": (
                "three for P<=20 and Q<=64; one otherwise"
            ),
            "family_semantics": {
                "pass": (
                    "the prespecified all-hazard role assignment passes"
                ),
                "fail": (
                    "the prespecified all-hazard role assignment fails "
                    "in the ascending-order primary condition"
                ),
            },
            "measurement_semantics": {
                "phase_timing": (
                    "timed checker phases only; excludes property "
                    "construction and process startup"
                ),
                "property_construction_seconds": (
                    "property construction inside the isolated worker"
                ),
                "case_wall_seconds": (
                    "controller wall time including process startup, "
                    "property construction, checker repeats, and JSON "
                    "serialization"
                ),
                "peak_process_rss_mib": (
                    "absolute maximum resident set size of the isolated "
                    "worker, not incremental checker memory"
                ),
            },
        },
        "machine": machine_description(),
        "input_sha256": {
            "scripts/benchmark_symbolic_stress.py": sha256(
                Path(__file__).resolve()
            ),
            "scripts/artifact_integrity.py": sha256(
                ROOT / "scripts" / "artifact_integrity.py"
            ),
            "src/calshield/nesting.py": sha256(
                ROOT / "src" / "calshield" / "nesting.py"
            ),
            "src/calshield/sequential_symbolic.py": sha256(
                ROOT / "src" / "calshield" / "sequential_symbolic.py"
            ),
            "src/calshield/automaton.py": sha256(
                ROOT / "src" / "calshield" / "automaton.py"
            ),
        },
        "declared_case_count": len(cases),
        "completed_case_count": sum(
            row["status"] == "COMPLETED" for row in results
        ),
        "timeout_case_count": sum(
            row["status"] == "TIMEOUT" for row in results
        ),
        "error_case_count": len(errors),
        "cases": results,
    }
    atomic_write_json(output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(output),
                "declared": len(cases),
                "completed": report["completed_case_count"],
                "timeouts": report["timeout_case_count"],
                "errors": report["error_case_count"],
            },
            sort_keys=True,
        )
    )
    if errors:
        raise RuntimeError("one or more scaling workers failed")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--graph-mode", choices=GRAPH_MODES)
    parser.add_argument("--predicates", type=int)
    parser.add_argument("--states", type=int)
    parser.add_argument("--reachable-fraction", type=float)
    parser.add_argument(
        "--order", choices=SENSITIVITY_ORDERS
    )
    parser.add_argument("--repeats", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.worker:
        required = (
            args.family,
            args.graph_mode,
            args.predicates,
            args.states,
            args.reachable_fraction,
            args.order,
            args.repeats,
        )
        if any(value is None for value in required):
            raise ValueError("worker mode requires every case argument")
        worker(
            args.family,
            args.graph_mode,
            args.predicates,
            args.states,
            args.reachable_fraction,
            args.order,
            args.repeats,
        )
    else:
        controller(args.output)


if __name__ == "__main__":
    main()
