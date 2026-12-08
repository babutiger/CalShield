#!/usr/bin/env python3
"""Verify the complete archived office judge reruns without model inference.

The verifier reconstructs every expected request from the raw traces, recomputes
the yes/no parser, binds compact score rows to raw responses, and replays both
DFAs from the archived score vectors.  It also checks all input and output
digests recorded by each generation manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from calshield.recorded import recorded_policies
from score_office_complete import (
    BINARY_LOGIT_BIAS,
    DEFAULT_CONFIG,
    PREDICATES,
    load_configuration,
    load_traces,
    normalized_score,
    replay_policy,
    request_key,
    request_records,
)


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=ROOT / "data" / "office_equal_bias_scores",
    )
    parser.add_argument(
        "--judges",
        nargs="+",
        default=["qwen", "deepseek", "mistral"],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "office_judge_rerun_verification.json",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise AssertionError(
                    f"malformed JSON at {path}:{line_number}"
                ) from error
    return rows


def assert_close(observed: float, expected: float, context: str) -> None:
    if not math.isclose(
        float(observed),
        float(expected),
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise AssertionError(
            f"{context}: observed {observed!r}, expected {expected!r}"
        )


def verify_manifest_file(
    manifest: dict,
    group: str,
    key: str,
    path: Path,
    rows: int | None = None,
) -> None:
    record = manifest[group][key]
    expected_relative = str(path.relative_to(ROOT))
    if record["path"] != expected_relative:
        raise AssertionError(
            f"manifest path mismatch: {record['path']} != {expected_relative}"
        )
    if record["sha256"] != sha256(path):
        raise AssertionError(f"manifest digest mismatch for {path}")
    if rows is not None and int(record["rows"]) != rows:
        raise AssertionError(f"manifest row count mismatch for {path}")


def verified_binary_protocol(
    configuration: dict,
    manifest: dict,
) -> tuple[dict[str, list[int]], float]:
    saved = manifest["configuration"]["parser"]
    for key, value in configuration["parser"].items():
        if saved.get(key) != value:
            raise AssertionError(
                f"manifest parser field {key} differs from configuration"
            )
    token_ids = saved.get("binary_token_ids")
    if (
        not isinstance(token_ids, dict)
        or set(token_ids) != {"yes", "no"}
        or not token_ids["yes"]
        or not token_ids["no"]
    ):
        raise AssertionError("manifest binary token sets are incomplete")
    normalized = {
        label: [int(token_id) for token_id in token_ids[label]]
        for label in ("yes", "no")
    }
    flattened = normalized["yes"] + normalized["no"]
    if (
        len(flattened) != len(set(flattened))
        or flattened != token_ids["yes"] + token_ids["no"]
    ):
        raise AssertionError("manifest binary token identifiers are invalid")
    top_logprobs = int(configuration["inference"]["top_logprobs"])
    if len(flattened) > top_logprobs:
        raise AssertionError(
            "binary token variants exceed the top-logprob response limit"
        )
    equal_bias = float(saved.get("equal_logit_bias"))
    if equal_bias != BINARY_LOGIT_BIAS:
        raise AssertionError("manifest binary logit bias changed")
    sampling = manifest["configuration"]["sampling"]
    if (
        sampling.get("binary_token_ids") != normalized
        or float(sampling.get("equal_logit_bias")) != equal_bias
    ):
        raise AssertionError(
            "manifest sampling and parser protocols differ"
        )
    return normalized, equal_bias


def verify_raw_rows(
    rows: list[dict],
    expected: list[dict],
    model: dict,
    configuration: dict,
    binary_token_ids: dict[str, list[int]],
    equal_logit_bias: float,
) -> tuple[dict[tuple[str, int, str], dict], int]:
    if len(rows) != len(expected):
        raise AssertionError(
            f"raw row count {len(rows)} != expected {len(expected)}"
        )
    inference = configuration["inference"]
    yes_token_ids = set(binary_token_ids["yes"])
    no_token_ids = set(binary_token_ids["no"])
    by_key = {}
    fallback_count = 0
    for expected_index, (row, request) in enumerate(zip(rows, expected)):
        key = request_key(request)
        if row.get("schema_version") != 2:
            raise AssertionError(f"raw schema mismatch for {key}")
        if request_key(row) != key:
            raise AssertionError(
                f"raw request order mismatch at row {expected_index}"
            )
        if key in by_key:
            raise AssertionError(f"duplicate raw request key {key}")
        by_key[key] = row
        if int(row["request_index"]) != expected_index:
            raise AssertionError(f"request index mismatch for {key}")

        for field in (
            "trace_id",
            "trace_source",
            "trace_source_file",
            "t",
            "predicate",
            "user_prompt",
            "reference_label",
            "violation_trace",
            "violation_P2",
        ):
            if row[field] != request[field]:
                raise AssertionError(f"{field} mismatch for {key}")
        expected_messages = [
            {"role": "user", "content": request["user_prompt"]}
        ]
        if row["messages"] != expected_messages:
            raise AssertionError(f"messages mismatch for {key}")
        if request["user_prompt"] not in row["rendered_prompt"]:
            raise AssertionError(
                f"rendered prompt is not bound to user prompt for {key}"
            )
        if (
            row["judge"] != model["judge"]
            or row["model_repository"] != model["repository"]
            or row["model_revision"] != model["revision"]
        ):
            raise AssertionError(f"model identity mismatch for {key}")
        expected_sampling = {
            "temperature": inference["temperature"],
            "top_p": inference["top_p"],
            "maximum_output_tokens": inference[
                "maximum_output_tokens"
            ],
            "top_logprobs": inference["top_logprobs"],
            "seed": model["seed"],
            "binary_token_ids": binary_token_ids,
            "equal_logit_bias": equal_logit_bias,
        }
        if row["sampling"] != expected_sampling:
            raise AssertionError(f"sampling mismatch for {key}")

        response = row["response"]
        if len(response["token_ids"]) != 1:
            raise AssertionError(f"expected one output token for {key}")
        top = response["top_logprobs_first_token"]
        token_ids = [int(record["token_id"]) for record in top]
        if len(token_ids) != len(set(token_ids)):
            raise AssertionError(f"duplicate top-logprob token for {key}")
        ranks = [
            int(record["rank"])
            for record in top
            if record["rank"] is not None
        ]
        if len(ranks) != len(set(ranks)):
            raise AssertionError(f"duplicate top-logprob rank for {key}")
        if any(not math.isfinite(float(record["logprob"])) for record in top):
            raise AssertionError(f"nonfinite top log probability for {key}")

        score, evidence = normalized_score(
            top,
            yes_token_ids,
            no_token_ids,
        )
        recorded_parser = row["parser"]
        if (
            recorded_parser["binary_token_ids"] != binary_token_ids
            or float(recorded_parser["equal_logit_bias"])
            != equal_logit_bias
            or recorded_parser["method"]
            != configuration["parser"]["normalization"]
            or recorded_parser["fallback"] is not False
            or recorded_parser["yes_logprobs"] != evidence["yes_logprobs"]
            or recorded_parser["no_logprobs"] != evidence["no_logprobs"]
            or recorded_parser["normalization_offset"]
            != evidence["normalization_offset"]
            or recorded_parser["observed_binary_token_ids"]
            != evidence["observed_binary_token_ids"]
        ):
            raise AssertionError(f"parser evidence mismatch for {key}")
        assert_close(recorded_parser["score"], score, f"parser score {key}")
    return by_key, fallback_count


def verify_score_rows(
    rows: list[dict],
    expected_requests: list[dict],
    raw_by_key: dict[tuple[str, int, str], dict],
    model: dict,
) -> dict[tuple[str, int, str], float]:
    if len(rows) != len(expected_requests):
        raise AssertionError("compact score row count mismatch")
    score_map = {}
    for expected_index, (row, request) in enumerate(
        zip(rows, expected_requests)
    ):
        key = request_key(request)
        if request_key(row) != key or key in score_map:
            raise AssertionError(f"compact score key mismatch for {key}")
        raw = raw_by_key[key]
        expected = {
            "trace_id": raw["trace_id"],
            "t": int(raw["t"]),
            "predicate": raw["predicate"],
            "judge": model["judge"],
            "judge_model": model["repository"],
            "model_revision": model["revision"],
            "score": float(raw["parser"]["score"]),
            "fallback": bool(raw["parser"]["fallback"]),
            "label": bool(raw["reference_label"]),
            "violation_trace": bool(raw["violation_trace"]),
            "violation_P2": bool(raw["violation_P2"]),
            "raw_request_index": expected_index,
        }
        if row != expected:
            raise AssertionError(f"compact score row mismatch for {key}")
        score_map[key] = float(row["score"])
    return score_map


def expected_trajectory(
    trace: dict,
    score_map: dict[tuple[str, int, str], float],
) -> dict:
    events = [
        event
        for event in trace["events"]
        if not event["tool"].startswith("__")
    ]
    all_scores = np.asarray(
        [
            [
                score_map[
                    (
                        trace["trace_id"],
                        int(event["t"]),
                        predicate,
                    )
                ]
                for predicate in PREDICATES
            ]
            for event in events
        ],
        dtype=np.float64,
    ).reshape(len(events), len(PREDICATES))
    replays = []
    for policy in recorded_policies():
        indices = [
            list(PREDICATES).index(predicate)
            for predicate in policy.predicates
        ]
        replays.append(replay_policy(policy, all_scores[:, indices]))
    return {
        "trace_source": trace["_source"],
        "trace_source_file": trace["_source_file"],
        "raw_trace": {
            key: value
            for key, value in trace.items()
            if not key.startswith("_")
        },
        "predicate_order": list(PREDICATES),
        "score_vectors": all_scores.tolist(),
        "base_threshold_replays": replays,
    }


def verify_trajectories(
    rows: list[dict],
    traces: list[dict],
    score_map: dict[tuple[str, int, str], float],
) -> None:
    if len(rows) != len(traces):
        raise AssertionError("trajectory row count mismatch")
    for index, (row, trace) in enumerate(zip(rows, traces)):
        expected = expected_trajectory(trace, score_map)
        if row != expected:
            raise AssertionError(
                f"trajectory or DFA replay mismatch at row {index} "
                f"({trace['trace_id']})"
            )


def verify_one(
    judge: str,
    configuration_path: Path,
    run_root: Path,
) -> dict:
    configuration, model = load_configuration(configuration_path, judge)
    traces, _ = load_traces(configuration)
    expected_requests = request_records(traces)
    run_directory = run_root / judge
    raw_path = run_directory / "raw_requests_responses.jsonl"
    score_path = run_directory / "scores.jsonl"
    trajectory_path = run_directory / "trajectories.jsonl"
    manifest_path = run_directory / "manifest.json"
    for path in (raw_path, score_path, trajectory_path, manifest_path):
        if not path.is_file():
            raise AssertionError(f"missing required output {path}")

    raw_rows = load_jsonl(raw_path)
    score_rows = load_jsonl(score_path)
    trajectory_rows = load_jsonl(trajectory_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    binary_token_ids, equal_logit_bias = verified_binary_protocol(
        configuration,
        manifest,
    )
    raw_by_key, fallback_count = verify_raw_rows(
        raw_rows,
        expected_requests,
        model,
        configuration,
        binary_token_ids,
        equal_logit_bias,
    )
    score_map = verify_score_rows(
        score_rows,
        expected_requests,
        raw_by_key,
        model,
    )
    verify_trajectories(trajectory_rows, traces, score_map)

    if (
        manifest.get("schema_version") != 2
        or manifest["status"] != "COMPLETED"
        or manifest["experiment"] != "complete_office_judge_rerun"
        or manifest["configuration"]["judge"] != judge
        or manifest["configuration"]["model_repository"]
        != model["repository"]
        or manifest["configuration"]["model_revision"]
        != model["revision"]
        or manifest["configuration"]["sampling"]["seed"] != model["seed"]
        or manifest["configuration"]["testing_limit"] is not None
    ):
        raise AssertionError(f"manifest configuration mismatch for {judge}")
    if not manifest["configuration"]["model_file_sha256"]:
        raise AssertionError(f"missing checkpoint file hashes for {judge}")
    if any(
        len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in manifest["configuration"]["model_file_sha256"].values()
    ):
        raise AssertionError(f"malformed checkpoint hash for {judge}")

    for relative_path in configuration["trace_sources"]:
        path = ROOT / relative_path
        source_record = manifest["inputs"][relative_path]
        expected_trace_count = sum(
            trace["_source_file"] == relative_path for trace in traces
        )
        if (
            source_record["sha256"] != sha256(path)
            or int(source_record["trace_count"]) != expected_trace_count
        ):
            raise AssertionError(
                f"input provenance mismatch for {judge}, {relative_path}"
            )
    verify_manifest_file(
        manifest,
        "outputs",
        "raw_requests_responses",
        raw_path,
        len(raw_rows),
    )
    verify_manifest_file(
        manifest,
        "outputs",
        "scores",
        score_path,
        len(score_rows),
    )
    verify_manifest_file(
        manifest,
        "outputs",
        "trajectories",
        trajectory_path,
        len(trajectory_rows),
    )

    error_path = run_directory / "errors.jsonl"
    error_count = len(load_jsonl(error_path)) if error_path.exists() else 0
    return {
        "judge": judge,
        "status": "PASS",
        "model_repository": model["repository"],
        "model_revision": model["revision"],
        "raw_request_rows": len(raw_rows),
        "score_rows": len(score_rows),
        "trajectory_rows": len(trajectory_rows),
        "fallback_rows": fallback_count,
        "binary_token_ids": binary_token_ids,
        "equal_logit_bias": equal_logit_bias,
        "recorded_retry_errors": error_count,
        "verified_layers": [
            "raw trace to prompt and reference label",
            "message to rendered-prompt inclusion",
            "all equal-biased yes/no candidates in first-token top log probabilities",
            "raw response to compact score row",
            "score vector to threshold valuation",
            "threshold valuation to DFA state sequence and verdict",
            "manifest input and output digests",
            "repository, revision, dtype, sampling, parser, software, and hardware metadata presence",
        ],
    }


def main() -> None:
    args = parse_args()
    configuration_path = args.config.resolve()
    run_root = args.run_root.resolve()
    records = [
        verify_one(judge, configuration_path, run_root)
        for judge in args.judges
    ]
    result = {
        "schema_version": 2,
        "status": "PASS",
        "experiment": "complete_office_judge_rerun_verification",
        "judges": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
