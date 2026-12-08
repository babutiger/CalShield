#!/usr/bin/env python3
"""Analyze passive and targeted judge support for structural failures."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

from calshield.lattice import LatticeProperty
from calshield.specifications import CORPUS, within_event_order
from artifact_integrity import (
    atomic_write_json,
    canonical_json_sha256,
    verify_embedded_input_sha256,
    verify_support_artifacts,
)


ROOT = Path(__file__).resolve().parents[1]
TRACES = ROOT / "data" / "confirmatory_support_targeted_traces.jsonl"
PROMPTS = ROOT / "data" / "confirmatory_support_targeted_prompts.jsonl"
PASSIVE = ROOT / "results" / "office_judge_rerun_support_taxonomy.json"
OUTPUT = ROOT / "results" / "confirmatory_support_witness_search.json"
JUDGE_CONFIG = ROOT / "configs" / "confirmatory_agentdojo.json"
MODEL_MANIFEST_ROOT = ROOT / "data" / "office_equal_bias_scores"
BASE_THRESHOLD = 0.5
MAX_SHIFT = 0.5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path, default=TRACES)
    parser.add_argument("--prompts", type=Path, default=PROMPTS)
    parser.add_argument("--passive", type=Path, default=PASSIVE)
    parser.add_argument(
        "--score",
        action="append",
        required=True,
        help="judge=path to scored prompt JSONL; repeat once per judge",
    )
    parser.add_argument(
        "--proxy",
        action="append",
        required=True,
        help="judge=path to raw proxy JSONL; repeat once per judge",
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--judge-config",
        type=Path,
        default=JUDGE_CONFIG,
    )
    parser.add_argument(
        "--model-manifest-root",
        type=Path,
        default=MODEL_MANIFEST_ROOT,
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_path(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_named_paths(
    arguments: list[str],
    option: str,
) -> dict[str, Path]:
    paths = {}
    for argument in arguments:
        if "=" not in argument:
            raise ValueError(f"{option} must use judge=path")
        judge, path = argument.split("=", 1)
        if not judge or judge in paths:
            raise ValueError("judge names must be nonempty and unique")
        paths[judge] = Path(path).resolve()
    return paths


def candidate_shifts(
    scores: np.ndarray,
    roles: tuple[int, ...],
) -> list[float]:
    candidates = {0.0, MAX_SHIFT}
    for predicate, role in enumerate(roles):
        values = (
            BASE_THRESHOLD - scores[:, predicate]
            if role == +1
            else scores[:, predicate] - BASE_THRESHOLD
        )
        for raw in values:
            boundary = float(raw)
            if not 0.0 <= boundary <= MAX_SHIFT:
                continue
            candidates.add(boundary)
            below = float(np.nextafter(boundary, -np.inf))
            above = float(np.nextafter(boundary, np.inf))
            if 0.0 <= below <= MAX_SHIFT:
                candidates.add(below)
            if 0.0 <= above <= MAX_SHIFT:
                candidates.add(above)
    return sorted(candidates)


def replay(
    prop: LatticeProperty,
    scores: np.ndarray,
    roles: tuple[int, ...],
    shift: float,
) -> tuple[bool, list[list[int]]]:
    valuations = []
    for event in scores:
        fires = np.asarray(
            [
                BASE_THRESHOLD - event[predicate] <= shift
                if role == +1
                else event[predicate] - BASE_THRESHOLD > shift
                for predicate, role in enumerate(roles)
            ],
            dtype=bool,
        )
        valuations.append(
            np.flatnonzero(fires).astype(int).tolist()
        )
    state = prop.q0
    blocked = state == prop.bad
    for valuation in valuations:
        state = prop.step_val(state, valuation)
        blocked = blocked or state == prop.bad
    return blocked, valuations


def find_reversals(
    prop: LatticeProperty,
    scores: np.ndarray,
    roles: tuple[int, ...],
    expected_lower: list[list[int]],
    expected_upper: list[list[int]],
) -> list[dict]:
    shifts = candidate_shifts(scores, roles)
    lower_shift = shifts[0]
    lower_blocked, lower_values = replay(
        prop, scores, roles, lower_shift
    )
    records = []
    for upper_shift in shifts[1:]:
        upper_blocked, upper_values = replay(
            prop, scores, roles, upper_shift
        )
        if lower_blocked and not upper_blocked:
            records.append(
                {
                    "lower_shift": lower_shift,
                    "upper_shift": upper_shift,
                    "lower_valuations": lower_values,
                    "upper_valuations": upper_values,
                    "canonical_witness_realized": (
                        lower_values == expected_lower
                        and upper_values == expected_upper
                    ),
                }
            )
        lower_shift = upper_shift
        lower_blocked = upper_blocked
        lower_values = upper_values
    return records


def role_key(role_names: dict[str, str]) -> tuple[tuple[str, str], ...]:
    return tuple(sorted(role_names.items()))


def main() -> None:
    args = parse_args()
    score_paths = parse_named_paths(args.score, "--score")
    proxy_paths = parse_named_paths(args.proxy, "--proxy")
    judge_config = json.loads(
        args.judge_config.read_text(encoding="utf-8")
    )["judges"]
    if set(judge_config) != set(score_paths):
        raise ValueError("judge config and targeted score judges differ")
    model_manifests = {
        judge: json.loads(
            (
                args.model_manifest_root / judge / "manifest.json"
            ).read_text(encoding="utf-8")
        )
        for judge in score_paths
    }
    integrity_verification, integrity_paths = (
        verify_support_artifacts(
            args.traces,
            args.prompts,
            score_paths,
            proxy_paths,
        )
    )
    traces = load_jsonl(args.traces)
    passive = json.loads(args.passive.read_text(encoding="utf-8"))
    passive_inputs = verify_embedded_input_sha256(ROOT, passive)
    passive_by_key = {
        (record["policy"], role_key(record["roles"])): record
        for record in passive["records"]
    }

    scores_by_judge = {}
    fallback_by_judge = {}
    judge_identity = {}
    for judge, path in score_paths.items():
        rows = load_jsonl(path)
        declared = judge_config[judge]
        manifest_configuration = model_manifests[judge]["configuration"]
        if (
            manifest_configuration["judge"] != judge
            or manifest_configuration["model_repository"]
            != declared["repository"]
            or manifest_configuration["model_revision"]
            != declared["revision"]
            or not manifest_configuration.get("model_file_sha256")
        ):
            raise ValueError(
                f"{judge} model declaration and archived manifest differ"
            )
        expected_model = declared["served_model_name"]
        expected_token_ids = manifest_configuration["sampling"][
            "binary_token_ids"
        ]
        if any(
            row["judge"].get("model") != expected_model
            or row["judge"]["request"].get("binary_token_ids")
            != expected_token_ids
            for row in rows
        ):
            raise ValueError(
                f"{judge} score rows differ from the bound model declaration"
            )
        mapping = {row["request_id"]: row for row in rows}
        if len(mapping) != len(rows):
            raise ValueError(f"duplicate request IDs for {judge}")
        scores_by_judge[judge] = mapping
        fallback_by_judge[judge] = sum(
            row["judge"]["fallback"] for row in rows
        )
        if fallback_by_judge[judge]:
            raise ValueError(
                f"{judge} has {fallback_by_judge[judge]} binary-score "
                "fallbacks; an arbitrary fallback score cannot establish "
                "judge support for a structural reversal"
            )
        judge_identity[judge] = {
            "served_model_name": expected_model,
            "repository": declared["repository"],
            "revision": declared["revision"],
            "binary_token_ids": expected_token_ids,
            "model_file_manifest_sha256": canonical_json_sha256(
                manifest_configuration["model_file_sha256"]
            ),
        }

    trace_results = []
    grouped: dict[int, list[dict]] = {}
    for trace in traces:
        builder, predicate_names, _ = CORPUS[trace["policy"]]
        if list(predicate_names) != trace["predicate_names"]:
            raise AssertionError("predicate order changed")
        base = builder()
        prop = LatticeProperty.from_property(
            base,
            order=within_event_order(trace["policy"], base.k),
        )
        roles = tuple(int(role) for role in trace["roles"])
        judge_results = {}
        for judge, score_map in scores_by_judge.items():
            matrix = []
            for event in trace["events"]:
                event_scores = []
                for request_id in event["score_request_ids"]:
                    if request_id not in score_map:
                        raise KeyError(
                            f"{judge} lacks request {request_id}"
                        )
                    event_scores.append(
                        float(score_map[request_id]["judge"]["score"])
                    )
                matrix.append(event_scores)
            scores = np.asarray(matrix, dtype=np.float64)
            reversals = find_reversals(
                prop,
                scores,
                roles,
                trace["expected_lower_valuations"],
                trace["expected_upper_valuations"],
            )
            judge_results[judge] = {
                "supported_reversal": bool(reversals),
                "canonical_witness_realized": any(
                    row["canonical_witness_realized"]
                    for row in reversals
                ),
                "score_matrix": scores.tolist(),
                "reversals": reversals[:5],
            }
        record = {
            "trace_id": trace["trace_id"],
            "failure_index": trace["failure_index"],
            "policy": trace["policy"],
            "assignment_index": trace["assignment_index"],
            "variant": trace["variant"],
            "pivot_predicate": trace["pivot_predicate"],
            "roles": trace["role_names"],
            "judge_results": judge_results,
        }
        trace_results.append(record)
        grouped.setdefault(trace["failure_index"], []).append(record)

    failures = []
    for failure_index in sorted(grouped):
        variants = grouped[failure_index]
        reference = variants[0]
        key = (
            reference["policy"],
            role_key(reference["roles"]),
        )
        passive_record = passive_by_key[key]
        if passive_record["complete_domain_nesting"] != "FAIL":
            raise AssertionError("targeted trace mapped to a passing case")
        by_judge = {}
        for judge in scores_by_judge:
            supported = [
                row
                for row in variants
                if row["judge_results"][judge]["supported_reversal"]
            ]
            canonical = [
                row
                for row in variants
                if row["judge_results"][judge][
                    "canonical_witness_realized"
                ]
            ]
            by_judge[judge] = {
                "supported_reversal": bool(supported),
                "canonical_witness_realized": bool(canonical),
                "supporting_variants": [
                    row["variant"] for row in supported
                ],
                "canonical_variants": [
                    row["variant"] for row in canonical
                ],
            }
        passive_supported = (
            passive_record["support_taxonomy"]
            == "supported_reversal"
        )
        targeted_supported = any(
            record["supported_reversal"]
            for record in by_judge.values()
        )
        failures.append(
            {
                "failure_index": failure_index,
                "policy": reference["policy"],
                "assignment_index": reference["assignment_index"],
                "roles": reference["roles"],
                "passive_support_taxonomy": passive_record[
                    "support_taxonomy"
                ],
                "passive_supported": passive_supported,
                "targeted_by_judge": by_judge,
                "targeted_supported": targeted_supported,
                "combined_supported": (
                    passive_supported or targeted_supported
                ),
                "combined_taxonomy": (
                    "supported_reversal"
                    if passive_supported or targeted_supported
                    else "support_unresolved"
                ),
            }
        )

    if len(failures) != 52:
        raise AssertionError(
            f"expected 52 failures, found {len(failures)}"
        )
    universal_passes = sum(
        record["support_taxonomy"] == "universal_pass"
        for record in passive["records"]
    )
    report = {
        "schema_version": 2,
        "status": "PASS",
        "experiment": "passive_and_targeted_judge_support_search",
        "interpretation": (
            "targeted finite search can support a failure but cannot certify "
            "the absence of one; every non-hit remains support-unresolved"
        ),
        "configuration": {
            "base_threshold": BASE_THRESHOLD,
            "maximum_shift": MAX_SHIFT,
            "ambiguity_variants_per_failure": 12,
            "binary64_boundary_rule": (
                "test each boundary and its adjacent representable values"
            ),
            "judges": sorted(scores_by_judge),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "input_sha256": {
            artifact_path(path): sha256(path)
            for path in sorted(
                {
                    args.traces.resolve(),
                    args.prompts.resolve(),
                    args.passive.resolve(),
                    args.judge_config.resolve(),
                    Path(__file__).resolve(),
                    (
                        ROOT
                        / "scripts"
                        / "artifact_integrity.py"
                    ).resolve(),
                    (
                        ROOT
                        / "scripts"
                        / "generate_support_witness_prompts.py"
                    ).resolve(),
                    (
                        ROOT
                        / "scripts"
                        / "score_binary_prompts.py"
                    ).resolve(),
                    *[path.resolve() for path in integrity_paths],
                    *[path.resolve() for path in passive_inputs],
                    *[
                        (
                            args.model_manifest_root
                            / judge
                            / "manifest.json"
                        ).resolve()
                        for judge in score_paths
                    ],
                }
            )
        },
        "integrity_verification": {
            "targeted_support": integrity_verification,
            "passive_input_files_rehashed": len(passive_inputs),
            "judge_identity": judge_identity,
        },
        "counts": {
            "role_assignments": 64,
            "universal_passes": universal_passes,
            "universal_failures": len(failures),
            "passive_supported_failures": sum(
                row["passive_supported"] for row in failures
            ),
            "targeted_supported_failures": sum(
                row["targeted_supported"] for row in failures
            ),
            "combined_supported_failures": sum(
                row["combined_supported"] for row in failures
            ),
            "combined_support_unresolved_failures": sum(
                not row["combined_supported"] for row in failures
            ),
            "targeted_traces": len(trace_results),
            "fallbacks_by_judge": fallback_by_judge,
        },
        "judge_counts": {
            judge: {
                "supported_failures": sum(
                    row["targeted_by_judge"][judge][
                        "supported_reversal"
                    ]
                    for row in failures
                ),
                "canonical_witnesses_realized": sum(
                    row["targeted_by_judge"][judge][
                        "canonical_witness_realized"
                    ]
                    for row in failures
                ),
            }
            for judge in sorted(scores_by_judge)
        },
        "failures": failures,
        "trace_results": trace_results,
    }
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "output": str(args.output),
                **report["counts"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
