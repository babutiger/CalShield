#!/usr/bin/env python3
"""Benchmark the exact symbolic checker for sequentialized event valuations."""
from __future__ import annotations

import argparse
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
from calshield.lattice import LatticeProperty, check_nesting as explicit_check
from calshield.sequential_symbolic import check_nesting as symbolic_check


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "symbolic_checker_scaling.json"
PREDICATE_SIZES = (3, 6, 10, 14, 18, 22)
STATE_SIZES = (8, 32, 64)
EXPLICIT_MAX_PREDICATES = 14
TIMEOUT_SECONDS = 120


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


def worker(mode: str, predicates: int, states: int) -> None:
    prop = passing_property(predicates, states)
    roles = {predicate: +1 for predicate in range(predicates)}
    order = tuple(range(predicates))
    if mode == "symbolic":
        start = time.perf_counter()
        passes, witness, statistics = symbolic_check(
            prop, roles, order, with_statistics=True
        )
        elapsed = time.perf_counter() - start
        construction = None
    elif mode == "explicit":
        construction_start = time.perf_counter()
        lattice = LatticeProperty.from_property(prop, order=order)
        construction = time.perf_counter() - construction_start
        start = time.perf_counter()
        passes, witness = explicit_check(lattice, roles)
        elapsed = time.perf_counter() - start
        statistics = None
    else:
        raise ValueError(mode)
    if not passes or witness is not None:
        raise AssertionError("passing benchmark family failed")
    report = {
        "mode": mode,
        "predicates": predicates,
        "states": states,
        "reachable_states": len(prop.reachable()),
        "categorical_transition_entries": states * (predicates + 1),
        "explicit_valuation_alphabet": 2**predicates,
        "logical_cover_contexts": (
            len(prop.reachable()) * predicates * 2 ** (predicates - 1)
        ),
        "construction_seconds": construction,
        "check_seconds": elapsed,
        "total_seconds": elapsed + (construction or 0.0),
        "peak_process_rss_mib": peak_rss_mib(),
        "symbolic_statistics": statistics,
        "logical_result": "PASS",
    }
    print(json.dumps(report, sort_keys=True))


def run_worker(mode: str, predicates: int, states: int) -> dict:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--mode",
        mode,
        "--predicates",
        str(predicates),
        "--states",
        str(states),
    ]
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
            "mode": mode,
            "predicates": predicates,
            "states": states,
            "status": "TIMEOUT",
            "timeout_seconds": TIMEOUT_SECONDS,
        }
    if completed.returncode != 0:
        return {
            "mode": mode,
            "predicates": predicates,
            "states": states,
            "status": "ERROR",
            "returncode": completed.returncode,
            "stderr": completed.stderr[-4000:],
        }
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        raise AssertionError({"command": command, "stdout": completed.stdout})
    result = json.loads(lines[0])
    result["status"] = "PASS"
    return result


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


def main() -> None:
    results = []
    for states in STATE_SIZES:
        for predicates in PREDICATE_SIZES:
            results.append(run_worker("symbolic", predicates, states))
            if predicates <= EXPLICIT_MAX_PREDICATES:
                results.append(run_worker("explicit", predicates, states))
            else:
                results.append(
                    {
                        "mode": "explicit",
                        "predicates": predicates,
                        "states": states,
                        "status": "NOT_RUN",
                        "reason": (
                            "outside declared explicit-checker benchmark scope"
                        ),
                    }
                )

    paired = []
    for states in STATE_SIZES:
        for predicates in PREDICATE_SIZES:
            symbolic = next(
                row
                for row in results
                if row["mode"] == "symbolic"
                and row["predicates"] == predicates
                and row["states"] == states
            )
            explicit = next(
                row
                for row in results
                if row["mode"] == "explicit"
                and row["predicates"] == predicates
                and row["states"] == states
            )
            if symbolic["status"] != "PASS":
                raise AssertionError(
                    f"symbolic case failed: {symbolic}"
                )
            if explicit["status"] == "PASS":
                if (
                    symbolic["logical_result"]
                    != explicit["logical_result"]
                ):
                    raise AssertionError("logical results disagree")
                paired.append(
                    {
                        "predicates": predicates,
                        "states": states,
                        "explicit_seconds": explicit["total_seconds"],
                        "symbolic_seconds": symbolic["total_seconds"],
                        "speedup": (
                            explicit["total_seconds"]
                            / symbolic["total_seconds"]
                        ),
                        "explicit_peak_rss_mib": explicit[
                            "peak_process_rss_mib"
                        ],
                        "symbolic_peak_rss_mib": symbolic[
                            "peak_process_rss_mib"
                        ],
                    }
                )
    report = {
        "schema_version": 1,
        "status": "PASS",
        "experiment": "sequentialized_symbolic_checker_scaling",
        "algorithm_scope": (
            "exact for Boolean valuations obtained by applying co-firing "
            "categorical predicates in a fixed order; arbitrary Boolean "
            "transition functions still use the explicit checker"
        ),
        "configuration": {
            "predicate_sizes": list(PREDICATE_SIZES),
            "state_sizes": list(STATE_SIZES),
            "explicit_max_predicates": EXPLICIT_MAX_PREDICATES,
            "worker_timeout_seconds": TIMEOUT_SECONDS,
            "timing": (
                "fresh process; explicit total includes valuation-DFA "
                "construction; symbolic total includes compact preprocessing"
            ),
        },
        "machine": machine_description(),
        "results": results,
        "paired_comparisons": paired,
        "summary": {
            "symbolic_cases": len(
                [row for row in results if row["mode"] == "symbolic"]
            ),
            "symbolic_passes": len(
                [
                    row
                    for row in results
                    if row["mode"] == "symbolic"
                    and row["status"] == "PASS"
                ]
            ),
            "explicit_completed": len(paired),
            "maximum_predicates_symbolic": max(PREDICATE_SIZES),
            "maximum_states_symbolic": max(STATE_SIZES),
            "maximum_observed_speedup": max(
                row["speedup"] for row in paired
            ),
        },
    }
    OUTPUT.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--mode", choices=("symbolic", "explicit"))
    parser.add_argument("--predicates", type=int)
    parser.add_argument("--states", type=int)
    arguments = parser.parse_args()
    if arguments.worker:
        worker(arguments.mode, arguments.predicates, arguments.states)
    else:
        main()
