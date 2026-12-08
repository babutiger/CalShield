#!/usr/bin/env python3
"""Measure fixed-role checking and factorized role construction on explicit DFAs."""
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

from calshield.lattice import (
    LatticeProperty,
    _analyze_role_directions_cached,
    _compact_roles_from_analysis,
    _materialize_direction_witness_cached,
    _reachable_from_table,
    check_nesting,
    state_preorder,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "checker_scaling.json"
TIMEOUT_SECONDS = 45
CHECK_REPEATS = 7
SYNTHESIS_REPEATS = 5
PREDICATE_CHECK_SIZES = tuple(range(2, 15))
PREDICATE_SYNTHESIS_SIZES = tuple(range(2, 15))
STATE_SIZES = (4, 8, 16, 32, 48, 64)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def passing_property(predicate_count: int, state_count: int) -> LatticeProperty:
    """Every nonempty valuation moves one state closer to bad."""

    bad = state_count - 1

    def transition(state: int, valuation: frozenset) -> int:
        if state == bad:
            return bad
        return min(bad, state + 1) if valuation else state

    return LatticeProperty.from_transition(
        k=predicate_count,
        n_q=state_count,
        q0=0,
        bad=bad,
        transition=transition,
        name="monotone_counter",
    )


def failing_property(predicate_count: int, state_count: int) -> LatticeProperty:
    """A reachable toggle makes predicate zero incompatible with either role."""

    bad = state_count - 1

    def apply_predicate(state: int, predicate: int) -> int:
        if state == bad:
            return bad
        if predicate == 0:
            if state == 0:
                return 1
            if state == 1:
                return 0
            return state
        if predicate == 1:
            if state == 1:
                return bad
            if state == 0:
                return 2 if state_count > 3 else 0
            if 2 <= state < bad:
                return min(bad, state + 1)
        return state

    def transition(state: int, valuation: frozenset) -> int:
        for predicate in sorted(valuation):
            state = apply_predicate(state, predicate)
        return state

    return LatticeProperty.from_transition(
        k=predicate_count,
        n_q=state_count,
        q0=0,
        bad=bad,
        transition=transition,
        name="role_conflict_toggle",
    )


def percentile_summary(durations: list[float]) -> dict:
    values = np.asarray(durations, dtype=np.float64)
    return {
        "durations_seconds": [float(value) for value in values],
        "minimum_seconds": float(values.min()),
        "median_seconds": float(np.median(values)),
        "p95_seconds": float(np.quantile(values, 0.95)),
        "maximum_seconds": float(values.max()),
    }


def factorized_synthesis_profile(prop: LatticeProperty) -> tuple[dict, dict]:
    """Run and time each phase of complete compact role construction."""
    phase_seconds = {}

    start = time.perf_counter()
    transitions = prop.transition_table()
    phase_seconds["transition_table"] = time.perf_counter() - start

    start = time.perf_counter()
    reachable = _reachable_from_table(prop, transitions)
    phase_seconds["reachable_states"] = time.perf_counter() - start

    start = time.perf_counter()
    preorder = state_preorder(prop, transitions)
    phase_seconds["state_preorder"] = time.perf_counter() - start

    start = time.perf_counter()
    analysis = _analyze_role_directions_cached(
        prop,
        transitions,
        preorder,
        reachable,
        include_witness=False,
    )
    phase_seconds["directional_edge_checks"] = time.perf_counter() - start

    start = time.perf_counter()
    witnesses = []
    for predicate in range(prop.k):
        for role_name in ("hazard", "clearing"):
            result = analysis[predicate][role_name]
            if not result["passes"]:
                witness = _materialize_direction_witness_cached(
                    prop, result["witness"], transitions
                )
                witnesses.append(witness)
    phase_seconds["witness_extraction"] = time.perf_counter() - start

    start = time.perf_counter()
    assignment, admissible = _compact_roles_from_analysis(analysis)
    phase_seconds["compact_role_construction"] = time.perf_counter() - start

    represented_assignment_count = 0
    if assignment is not None:
        represented_assignment_count = int(
            np.prod([len(admissible[p]) for p in range(prop.k)])
        )
    outcome = {
        "assignment": assignment,
        "admissible_roles": {
            str(predicate): sorted(admissible[predicate])
            for predicate in range(prop.k)
        },
        "represented_passing_assignments": represented_assignment_count,
        "failed_directions_with_witnesses": len(witnesses),
        "witness_lengths": [
            {
                "predicate": int(witness["predicate"]),
                "role": witness["role"],
                "prefix": len(witness["prefix"]),
                "suffix": len(witness["u"]),
            }
            for witness in witnesses
        ],
    }
    return outcome, phase_seconds


def worker(mode: str, family: str, predicates: int, states: int, repeats: int) -> None:
    if predicates < 2 or states < 3 or repeats < 1:
        raise ValueError("worker sizes and repeats are outside the benchmark domain")
    builder = passing_property if family == "pass" else failing_property
    construction_start = time.perf_counter()
    prop = builder(predicates, states)
    construction_seconds = time.perf_counter() - construction_start
    reachable_states = len(prop.reachable())
    roles = {predicate: +1 for predicate in range(predicates)}

    durations = []
    phase_durations = {}
    output_status = None
    witness_lengths = None
    represented_passing_assignments = None
    failed_directions_with_witnesses = None
    for _ in range(repeats):
        start = time.perf_counter()
        if mode == "check":
            passed, witness = check_nesting(prop, roles)
            output_status = "PASS" if passed else "FAIL"
            if family == "pass" and not passed:
                raise AssertionError("passing benchmark family failed the checker")
            if family == "fail" and (passed or witness is None):
                raise AssertionError("failing benchmark family lacked a witness")
            if witness is not None:
                witness_lengths = {
                    "prefix": len(witness["prefix"]),
                    "suffix": len(witness["u"]),
                }
        elif mode == "synthesis":
            outcome, phases = factorized_synthesis_profile(prop)
            assignment = outcome["assignment"]
            output_status = "FOUND" if assignment is not None else "NONE"
            if family == "pass" and assignment is None:
                raise AssertionError("passing benchmark family lacked a role assignment")
            if family == "fail" and assignment is not None:
                raise AssertionError("role-conflict family unexpectedly synthesized")
            represented_passing_assignments = outcome[
                "represented_passing_assignments"
            ]
            failed_directions_with_witnesses = outcome[
                "failed_directions_with_witnesses"
            ]
            witness_lengths = outcome["witness_lengths"]
            for phase_name, duration in phases.items():
                phase_durations.setdefault(phase_name, []).append(duration)
        else:
            raise ValueError("unknown benchmark mode")
        durations.append(time.perf_counter() - start)

    rss_mebibytes = None
    process_status = Path("/proc/self/status")
    if process_status.exists():
        for line in process_status.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines():
            if line.startswith("VmHWM:"):
                rss_mebibytes = int(line.split()[1]) / 1024
                break
    if rss_mebibytes is None:
        maximum_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_mebibytes = (
            maximum_rss / (1024 * 1024)
            if sys.platform == "darwin"
            else maximum_rss / 1024
        )
    report = {
        "mode": mode,
        "family": family,
        "predicates": predicates,
        "states": states,
        "alphabet_size": 2**predicates,
        "lattice_cover_count": predicates * 2 ** (predicates - 1),
        "possible_fixed_role_assignments": 2**predicates,
        "assignments_enumerated": 0 if mode == "synthesis" else None,
        "directional_edge_count": (
            predicates * 2**predicates if mode == "synthesis" else None
        ),
        "reachable_states": reachable_states,
        "repeats": repeats,
        "construction_seconds": construction_seconds,
        "timing": percentile_summary(durations),
        "peak_process_rss_mib": float(rss_mebibytes),
        "logical_result": output_status,
        "witness_lengths": witness_lengths,
        "represented_passing_assignments": represented_passing_assignments,
        "failed_directions_with_witnesses": failed_directions_with_witnesses,
        "phase_timing": {
            phase_name: percentile_summary(values)
            for phase_name, values in phase_durations.items()
        } if phase_durations else None,
    }
    print(json.dumps(report, sort_keys=True))


def machine_description() -> dict:
    cpu_model = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name") and ":" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break
    total_memory_mib = None
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("MemTotal:"):
                total_memory_mib = int(line.split()[1]) / 1024
                break
    return {
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "total_memory_mib": total_memory_mib,
        "operating_system": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def run_case(
    mode: str,
    family: str,
    predicates: int,
    states: int,
    repeats: int,
) -> dict:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--mode",
        mode,
        "--family",
        family,
        "--predicates",
        str(predicates),
        "--states",
        str(states),
        "--repeats",
        str(repeats),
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
            "family": family,
            "predicates": predicates,
            "states": states,
            "repeats": repeats,
            "status": "TIMEOUT",
            "timeout_seconds": TIMEOUT_SECONDS,
        }
    if completed.returncode != 0:
        return {
            "mode": mode,
            "family": family,
            "predicates": predicates,
            "states": states,
            "repeats": repeats,
            "status": "ERROR",
            "returncode": completed.returncode,
            "stderr": completed.stderr[-4000:],
        }
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        return {
            "mode": mode,
            "family": family,
            "predicates": predicates,
            "states": states,
            "repeats": repeats,
            "status": "ERROR",
            "returncode": completed.returncode,
            "stderr": "worker did not emit exactly one JSON line",
            "stdout": completed.stdout[-4000:],
        }
    result = json.loads(lines[0])
    result["status"] = "COMPLETED"
    return result


def controller() -> None:
    cases = []
    for family in ("pass", "fail"):
        for predicates in PREDICATE_CHECK_SIZES:
            cases.append(
                run_case("check", family, predicates, 8, CHECK_REPEATS)
            )
        for predicates in PREDICATE_SYNTHESIS_SIZES:
            cases.append(
                run_case(
                    "synthesis",
                    family,
                    predicates,
                    8,
                    SYNTHESIS_REPEATS,
                )
            )
        for states in STATE_SIZES:
            cases.append(
                run_case("check", family, 3, states, CHECK_REPEATS)
            )
            cases.append(
                run_case(
                    "synthesis",
                    family,
                    3,
                    states,
                    SYNTHESIS_REPEATS,
                )
            )

    errors = [case for case in cases if case["status"] == "ERROR"]
    if errors:
        raise RuntimeError(errors)
    completed = [case for case in cases if case["status"] == "COMPLETED"]
    timeouts = [case for case in cases if case["status"] == "TIMEOUT"]
    report = {
        "schema_version": 3,
        "status": "PASS",
        "experiment": "explicit_dfa_checker_scaling",
        "configuration": {
            "timeout_seconds_per_case": TIMEOUT_SECONDS,
            "checker_repeats": CHECK_REPEATS,
            "synthesis_repeats": SYNTHESIS_REPEATS,
            "predicate_check_sizes": list(PREDICATE_CHECK_SIZES),
            "predicate_synthesis_sizes": list(PREDICATE_SYNTHESIS_SIZES),
            "state_sizes": list(STATE_SIZES),
            "timed_region": (
                "fixed-role checker or complete factorized role construction; "
                "the latter separately reports transition materialization, "
                "reachability, state preorder, directional edge checks, "
                "witness extraction, and compact role construction; "
                "input-object construction is reported separately"
            ),
            "memory_measure": (
                "maximum resident set size of a fresh worker process, "
                "including the Python runtime"
            ),
        },
        "machine": machine_description(),
        "input_sha256": {
            "scripts/benchmark_checker_scaling.py": sha256(Path(__file__)),
            "src/calshield/lattice.py": sha256(
                ROOT / "src" / "calshield" / "lattice.py"
            ),
        },
        "completed_case_count": len(completed),
        "timeout_case_count": len(timeouts),
        "cases": cases,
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
                "completed": len(completed),
                "timeouts": len(timeouts),
            },
            sort_keys=True,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--mode", choices=("check", "synthesis"))
    parser.add_argument("--family", choices=("pass", "fail"))
    parser.add_argument("--predicates", type=int)
    parser.add_argument("--states", type=int)
    parser.add_argument("--repeats", type=int)
    return parser.parse_args()


def main() -> None:
    arguments = parse_args()
    if arguments.worker:
        if None in (
            arguments.mode,
            arguments.family,
            arguments.predicates,
            arguments.states,
            arguments.repeats,
        ):
            raise ValueError("worker mode requires all case arguments")
        worker(
            arguments.mode,
            arguments.family,
            arguments.predicates,
            arguments.states,
            arguments.repeats,
        )
    else:
        controller()


if __name__ == "__main__":
    main()
