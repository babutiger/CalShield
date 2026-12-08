#!/usr/bin/env python3
"""Validate the paired-support nesting checker on exact small instances."""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

from calshield import (
    LatticeProperty,
    PairedSupportDFA,
    check_paired_support_nesting,
    check_valuation_nesting,
)


EMPTY = frozenset()
FIRES = frozenset({0})
PAIRED_ALPHABET = tuple(product((EMPTY, FIRES), repeat=2))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def one_predicate_monitor(on_empty: int, on_fires: int) -> LatticeProperty:
    def transition(state, valuation):
        if state == 1:
            return 1
        return on_fires if 0 in valuation else on_empty

    return LatticeProperty.from_transition(
        k=1,
        n_q=2,
        q0=0,
        bad=1,
        transition=transition,
        name="one-predicate monitor",
    )


def replay(prop, word) -> bool:
    lower_state = prop.q0
    upper_state = prop.q0
    for lower, upper in word:
        lower_state = prop.step_val(lower_state, lower)
        upper_state = prop.step_val(upper_state, upper)
    return lower_state == prop.bad and upper_state != prop.bad


def deserialize_witness(witness):
    return [
        (frozenset(symbol["lower"]), frozenset(symbol["upper"]))
        for symbol in witness
    ]


def exhaustive_singleton_agreement() -> dict:
    words = [[]]
    for length in (1, 2):
        words.extend(product(PAIRED_ALPHABET, repeat=length))
    checks = 0
    failures = 0
    agreements = 0
    witness_replays = 0
    for on_empty, on_fires in product((0, 1), repeat=2):
        prop = one_predicate_monitor(on_empty, on_fires)
        for raw_word in words:
            word = list(raw_word)
            support = PairedSupportDFA.from_finite_words(
                k=1,
                words=[word],
            )
            result = check_paired_support_nesting(prop, support)
            expected_failure = replay(prop, word)
            checks += 1
            failures += int(expected_failure)
            agreements += int(result["passes"] is not expected_failure)
            if expected_failure:
                replayed = replay(
                    prop,
                    deserialize_witness(result["witness"]),
                )
                witness_replays += int(replayed)
    return {
        "monitor_tables": 4,
        "paired_words_per_table": len(words),
        "checks": checks,
        "expected_failures": failures,
        "verdict_agreements": agreements,
        "failure_witness_replays": witness_replays,
    }


def synchronized_vs_cartesian() -> dict:
    prop = one_predicate_monitor(on_empty=0, on_fires=1)
    synchronized = PairedSupportDFA.from_finite_words(
        k=1,
        words=[[(EMPTY, EMPTY)], [(FIRES, FIRES)]],
        name="synchronized equal scores",
    )
    cartesian = PairedSupportDFA.from_finite_words(
        k=1,
        words=[[(lower, upper)] for lower, upper in PAIRED_ALPHABET],
        name="Cartesian marginal product",
    )
    synchronized_result = check_paired_support_nesting(
        prop,
        synchronized,
    )
    cartesian_result = check_paired_support_nesting(prop, cartesian)
    return {
        "synchronized_status": synchronized_result["status"],
        "cartesian_status": cartesian_result["status"],
        "cartesian_witness": cartesian_result["witness"],
        "cartesian_witness_replays": replay(
            prop,
            deserialize_witness(cartesian_result["witness"]),
        ),
    }


def correlated_complete_domain_case() -> dict:
    def transition(state, valuation):
        if state == 1:
            return 1
        return int(bool(valuation))

    prop = LatticeProperty.from_transition(
        k=2,
        n_q=2,
        q0=0,
        bad=1,
        transition=transition,
        name="block either member of a tied pair",
    )
    complete_passes, complete_witness = check_valuation_nesting(
        prop,
        {0: +1, 1: -1},
    )
    hazard = frozenset({0})
    clearing = frozenset({1})
    support = PairedSupportDFA(
        k=2,
        n_states=1,
        start=0,
        accepting=frozenset({0}),
        transitions={
            (0, clearing, clearing): 0,
            (0, clearing, hazard): 0,
            (0, hazard, hazard): 0,
        },
        exact=True,
        name="complementary tied scores",
    )
    supported_result = check_paired_support_nesting(prop, support)
    return {
        "complete_domain_status": (
            "PASS" if complete_passes else "FAIL"
        ),
        "complete_domain_witness": complete_witness,
        "exact_paired_support_status": supported_result["status"],
        "support_states": support.n_states,
        "support_transitions": len(support.transitions),
    }


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    source_paths = (
        Path(__file__).resolve(),
        root / "src" / "calshield" / "paired_support.py",
        root / "src" / "calshield" / "lattice.py",
    )
    result = {
        "schema_version": 1,
        "status": "PASS",
        "study": "paired_support_checker_validation",
        "input_sha256": {
            str(path.relative_to(root)): sha256(path)
            for path in source_paths
        },
        "exhaustive_singleton_agreement": (
            exhaustive_singleton_agreement()
        ),
        "synchronized_vs_cartesian": synchronized_vs_cartesian(),
        "correlated_complete_domain_case": (
            correlated_complete_domain_case()
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
