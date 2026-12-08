#!/usr/bin/env python3
"""Fail-closed verifier for the witness-guided role-repair result.

Verification rebuilds the complete deterministic report from the immutable
protocol, source tree, trace corpus, and archived score material, then performs
a type-sensitive recursive comparison.  Any missing field, extra field,
changed value, input drift, source drift, or absent Z3 backend is a failure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import run_witness_guided_role_repair as study


DEFAULT_RESULT = study.DEFAULT_OUTPUT


class VerificationError(RuntimeError):
    """Raised when a result is not exactly reproducible."""


def compare_exact(observed: Any, expected: Any, path: str = "$") -> None:
    """Compare JSON-like values recursively without numeric coercion."""

    if type(observed) is not type(expected):
        raise VerificationError(
            f"{path}: type mismatch: "
            f"{type(observed).__name__} != {type(expected).__name__}"
        )
    if isinstance(expected, dict):
        observed_keys = set(observed)
        expected_keys = set(expected)
        missing = sorted(expected_keys - observed_keys)
        extra = sorted(observed_keys - expected_keys)
        if missing or extra:
            raise VerificationError(
                f"{path}: key mismatch; missing={missing}, extra={extra}"
            )
        for key in sorted(expected):
            compare_exact(observed[key], expected[key], f"{path}.{key}")
        return
    if isinstance(expected, list):
        if len(observed) != len(expected):
            raise VerificationError(
                f"{path}: length mismatch: {len(observed)} != {len(expected)}"
            )
        for index, (observed_item, expected_item) in enumerate(
            zip(observed, expected)
        ):
            compare_exact(observed_item, expected_item, f"{path}[{index}]")
        return
    if observed != expected:
        raise VerificationError(
            f"{path}: value mismatch: {observed!r} != {expected!r}"
        )


def verify_result(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise VerificationError(f"result is missing: {path}")
    try:
        observed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VerificationError(f"cannot read result: {path}: {exc}") from exc
    if not isinstance(observed, dict):
        raise VerificationError("result root must be a JSON object")

    expected = study.build_report()
    compare_exact(observed, expected)
    return {
        "status": "PASS",
        "result": str(path.resolve()),
        "result_sha256": study.sha256_file(path),
        "protocol_sha256": expected["protocol"]["sha256"],
        "input_file_count": len(expected["input_sha256"]),
        "judges": list(study.JUDGES),
        "post_repair_reversal_count": {
            judge: expected["archived_score_reversal_replay"]["judges"][judge][
                "post_repair"
            ]["aggregate"]["reversal_count"]
            for judge in study.JUDGES
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result",
        type=Path,
        default=DEFAULT_RESULT,
        help="role-repair result to verify",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = verify_result(args.result.resolve())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
