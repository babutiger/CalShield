#!/usr/bin/env python3
"""Strict verifier for the independent-fit ordering result and inputs.

The verifier accepts only the canonical result and score archive.  It first
checks the artifact-local dependency closure, then validates every archived
request, compact score, trajectory, label, manifest, and DFA replay before
rebuilding the report and comparing it with type-sensitive JSON semantics.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUNNER = (
    ROOT
    / "scripts"
    / "run_independent_fit_ordering.py"
)
OFFICE_VERIFIER = ROOT / "scripts" / "verify_office_rerun.py"
SCORE_SCRIPT = ROOT / "scripts" / "score_office_complete.py"
CONFIG = ROOT / "configs" / "office_judge_rerun.json"
RESULT = (
    ROOT
    / "results"
    / "independent_fit_ordering.json"
)
ROLE_REPAIR_RESULT = (
    ROOT
    / "results"
    / "witness_guided_role_repair.json"
)
PRIOR_VERIFICATION = (
    ROOT / "results" / "office_judge_rerun_verification.json"
)
SCORE_ROOT = ROOT / "data" / "office_equal_bias_scores"
JUDGES = ("qwen", "deepseek", "mistral")
TRACE_SOURCES = (
    ROOT / "data" / "constructed_office_traces.jsonl",
    ROOT / "data" / "natural_office_traces.jsonl",
)

class VerificationError(AssertionError):
    """Raised when any frozen input or recomputed value differs."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_module(name: str, path: Path):
    scripts_directory = str(ROOT / "scripts")
    if scripts_directory not in sys.path:
        sys.path.insert(0, scripts_directory)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise VerificationError(f"could not load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_runner():
    return load_module(
        "run_independent_fit_ordering",
        RUNNER,
    )


def load_office_verifier():
    return load_module("verify_office_rerun", OFFICE_VERIFIER)


def reject_nonfinite(token: str):
    raise ValueError(f"non-finite JSON constant is forbidden: {token}")


def load_json_strict(path: Path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle, parse_constant=reject_nonfinite)


def load_jsonl_strict(path: Path) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line, parse_constant=reject_nonfinite)
            except (ValueError, json.JSONDecodeError) as exc:
                raise VerificationError(
                    f"malformed JSON at {path}:{line_number}"
                ) from exc
            if type(row) is not dict:
                raise VerificationError(
                    f"{path}:{line_number} is not a JSON object"
                )
            rows.append(row)
    return rows


def compare_exact(observed: Any, expected: Any, path: str = "$") -> None:
    """Compare JSON values recursively without Python's numeric coercion."""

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
                f"{path}: length mismatch: "
                f"{len(observed)} != {len(expected)}"
            )
        for index, (left, right) in enumerate(zip(observed, expected)):
            compare_exact(left, right, f"{path}[{index}]")
        return
    if observed != expected:
        raise VerificationError(
            f"{path}: value mismatch: {observed!r} != {expected!r}"
        )


def assert_exact_report(observed: dict, expected: dict) -> None:
    compare_exact(observed, expected)
    if observed.get("status") != "PASS":
        raise VerificationError("recomputed result status is not PASS")


def require_canonical_path(
    observed: Path,
    expected: Path,
    label: str,
) -> Path:
    resolved = Path(observed).resolve()
    canonical = Path(expected).resolve()
    if resolved != canonical:
        raise VerificationError(
            f"{label} must be the canonical path: {canonical}"
        )
    return resolved


def require_sha256(path: Path, expected: str) -> None:
    if not Path(path).is_file():
        raise VerificationError(f"missing input: {path}")
    observed = sha256(path)
    if observed != expected:
        raise VerificationError(
            f"SHA-256 mismatch for {path}: {observed} != {expected}"
        )


def artifact_path(label: str) -> Path:
    candidate = (ROOT / label).resolve()
    try:
        candidate.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise VerificationError(
            f"dependency path escapes artifact: {label}"
        ) from exc
    return candidate


def validate_dependency_closure(observed_result: dict) -> int:
    checked: set[Path] = set()

    def check_once(path: Path, expected: str) -> None:
        resolved = Path(path).resolve()
        if resolved in checked:
            return
        require_sha256(resolved, expected)
        checked.add(resolved)

    role_repair = load_json_strict(ROLE_REPAIR_RESULT)
    if role_repair.get("status") != "PASS":
        raise VerificationError("companion role-repair result is not PASS")
    for label, expected in role_repair["input_sha256"].items():
        check_once(artifact_path(label), expected)
    for label, expected in observed_result["input_sha256"].items():
        check_once(artifact_path(label), expected)
    return len(checked)


def validate_source_labels() -> int:
    count = 0
    seen = set()
    for source in TRACE_SOURCES:
        for line_number, row in enumerate(
            load_jsonl_strict(source),
            start=1,
        ):
            trace_id = row.get("trace_id")
            if type(trace_id) is not str or not trace_id:
                raise VerificationError(
                    f"{source}:{line_number} has an invalid trace_id"
                )
            if trace_id in seen:
                raise VerificationError(f"duplicate trace_id: {trace_id}")
            seen.add(trace_id)
            if type(row.get("events")) is not list:
                raise VerificationError(
                    f"{source}:{line_number} has no event list"
                )
            for key in ("violation", "violation_P2"):
                if key not in row or type(row[key]) is not bool:
                    raise VerificationError(
                        f"{source}:{line_number} requires Boolean {key}"
                    )
            count += 1
    return count


def validate_archive() -> tuple[list[dict], int]:
    """Reconstruct all archived requests, scores, trajectories, and replays."""

    verifier = load_office_verifier()
    records = [
        verifier.verify_one(judge, CONFIG, SCORE_ROOT)
        for judge in JUDGES
    ]
    expected_prior = {
        "schema_version": 2,
        "status": "PASS",
        "experiment": "complete_office_judge_rerun_verification",
        "judges": records,
    }
    observed_prior = load_json_strict(PRIOR_VERIFICATION)
    compare_exact(
        observed_prior,
        expected_prior,
        "$.archived_pipeline_verification",
    )

    rows_checked = 0
    for judge in JUDGES:
        manifest_path = SCORE_ROOT / judge / "manifest.json"
        manifest = load_json_strict(manifest_path)
        expected_counts = {
            "traces": 2100,
            "requests": 22395,
            "fallbacks": 0,
        }
        compare_exact(
            manifest.get("counts"),
            expected_counts,
            f"$.manifest.{judge}.counts",
        )
        error_record = manifest["outputs"]["errors"]
        compare_exact(
            error_record,
            {
                "path": (
                    f"data/office_equal_bias_scores/{judge}/errors.jsonl"
                ),
                "exists": False,
                "rows": 0,
            },
            f"$.manifest.{judge}.errors",
        )
        error_path = SCORE_ROOT / judge / "errors.jsonl"
        if error_path.exists():
            raise VerificationError(
                f"unexpected recorded error file: {error_path}"
            )

        for key in (
            "raw_requests_responses",
            "scores",
            "trajectories",
        ):
            record = manifest["outputs"][key]
            output_path = ROOT / record["path"]
            rows = load_jsonl_strict(output_path)
            if len(rows) != record["rows"]:
                raise VerificationError(
                    f"row count mismatch for {output_path}"
                )
            rows_checked += len(rows)
    return records, rows_checked


def verify(result: Path, score_root: Path) -> dict:
    result = require_canonical_path(result, RESULT, "result")
    require_canonical_path(score_root, SCORE_ROOT, "score root")
    if not result.is_file():
        raise VerificationError(f"missing independent-ordering result: {result}")

    observed = load_json_strict(result)
    closure_files = validate_dependency_closure(observed)
    trace_rows = validate_source_labels()
    archive_records, archive_rows = validate_archive()

    runner = load_runner()
    expected = runner.build_report(SCORE_ROOT)
    assert_exact_report(observed, expected)
    return {
        "status": "PASS",
        "result": str(result),
        "result_sha256": sha256(result),
        "settings_recomputed": len(expected["settings"]),
        "result_inputs_rehashed": len(expected["input_sha256"]),
        "closure_files_rehashed": closure_files,
        "trace_labels_checked": trace_rows * 2,
        "archive_rows_replayed_or_rehashed": archive_rows,
        "archive_judges_replayed": [
            record["judge"] for record in archive_records
        ],
        "comparison": "recursive type-sensitive exact match",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, default=RESULT)
    parser.add_argument("--score-root", type=Path, default=SCORE_ROOT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            verify(args.result, args.score_root),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
