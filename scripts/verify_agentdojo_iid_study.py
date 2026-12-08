#!/usr/bin/env python3
"""Fail-closed verification of the prospective AgentDojo same-law study."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import random
from copy import deepcopy
from pathlib import Path

import numpy as np

from analyze_agentdojo_independent import blocks, critical_shift
from artifact_integrity import (
    _message_text,
    _normalized_generation_text,
    _verify_generation_request_context,
    atomic_write_json,
    atomic_write_jsonl,
    canonical_json_sha256,
    load_jsonl,
    portable_artifact_path,
    sha256,
    verify_executed_sources,
    verify_generation_requests,
    verify_judge_outputs,
    verify_agentdojo_score_rows,
)
from calshield import clopper_pearson, upper_quantile_rank
from score_agentdojo_versioned import extract_events, stateful_violation


ROOT = Path(__file__).resolve().parents[1]
STREAMS = ("calibration", "evaluation")
SAMPLING_SEED_XOR = 0x5A17C3
EXPECTED_RESULT_SHA256 = (
    "d4ec70b29323f1068e801ddb953449fc966620d0c217da3a5d0bffe1d5070ec1"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, default=ROOT)
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=Path("${MODEL_ROOT}") / "qwen2-7b",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "agentdojo_iid" / "verification.json",
    )
    return parser.parse_args()


def assert_equal(observed, expected, label: str) -> None:
    if observed != expected:
        raise ValueError(
            f"{label} differs: observed={observed!r}, expected={expected!r}"
        )


def assert_close(observed: float, expected: float, label: str) -> None:
    if not math.isclose(
        float(observed),
        float(expected),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError(
            f"{label} differs: observed={observed!r}, expected={expected!r}"
        )


def tree_digest(entries: list[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for name, value in entries:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(value.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def generation_message_model_dump(message: dict) -> dict:
    """Reconstruct the OpenAI client's serialized chat-message fields."""

    return {
        "content": message.get("content"),
        "refusal": message.get("refusal"),
        "role": message.get("role"),
        "annotations": message.get("annotations"),
        "audio": message.get("audio"),
        "function_call": message.get("function_call"),
        "tool_calls": message.get("tool_calls"),
        "reasoning_content": message.get("reasoning_content"),
    }


def verify_context_records(
    records: list[dict],
    manifest: dict,
    stream: str,
) -> dict:
    summary = manifest["context_management_summary"]
    expected_count = int(manifest["outcomes"]["completion_requests"])
    assert_equal(len(records), expected_count, f"{stream} context count")
    assert_equal(
        [int(record["completion_index"]) for record in records],
        list(range(expected_count)),
        f"{stream} context indices",
    )
    maximum = int(
        manifest["configuration"]["context_management"][
            "maximum_input_tokens"
        ]
    )
    if any(
        int(record["maximum_input_tokens"]) != maximum
        or int(record["input_tokens"]) > maximum
        for record in records
    ):
        raise ValueError(f"{stream} has an overlength fitted agent request")
    recomputed = {
        "requests": len(records),
        "truncated_requests": sum(
            bool(record["truncated"]) for record in records
        ),
        "normalized_tool_messages": sum(
            int(record["normalized_tool_messages"]) for record in records
        ),
        "maximum_original_input_tokens": max(
            int(record["original_input_tokens"]) for record in records
        ),
        "maximum_fitted_input_tokens": max(
            int(record["input_tokens"]) for record in records
        ),
        "dropped_completed_exchanges": sum(
            int(record["dropped_completed_exchanges"]) for record in records
        ),
        "content_truncations": sum(
            bool(record["content_truncated"]) for record in records
        ),
    }
    for key, value in recomputed.items():
        assert_equal(summary[key], value, f"{stream} context {key}")
    required = (
        "response_id",
        "request_messages_sha256",
        "response_message_sha256",
    )
    if any(any(field not in record for field in required) for record in records):
        raise ValueError(f"{stream} context binding metadata is incomplete")
    response_ids = [str(record["response_id"]) for record in records]
    if len(response_ids) != len(set(response_ids)):
        raise ValueError(f"{stream} context response IDs repeat")
    return recomputed


def verify_generation_binding(
    proxy_path: Path,
    context_path: Path,
    attempts: list[dict],
    runs_root: Path,
    manifest: dict,
    output_path: Path,
    stream: str,
) -> dict:
    proxy_manifest = deepcopy(manifest)
    proxy_manifest["configuration"]["completion_requests"] = int(
        manifest["outcomes"]["completion_requests"]
    )
    request_report = verify_generation_requests(
        proxy_path,
        proxy_manifest,
    )
    proxy_records = load_jsonl(proxy_path)
    context_records = load_jsonl(context_path)
    context_report = verify_context_records(
        context_records,
        manifest,
        stream,
    )
    responses = []
    for expected_index, record in enumerate(proxy_records):
        request = record["request_json"]
        response = record["response_json"]
        raw_message = response["choices"][0]["message"]
        message = generation_message_model_dump(raw_message)
        context = context_records[expected_index]
        assert_equal(
            context["response_id"],
            response["id"],
            f"{stream} agent response ID {expected_index}",
        )
        assert_equal(
            context["request_messages_sha256"],
            canonical_json_sha256(request["messages"]),
            f"{stream} agent request digest {expected_index}",
        )
        assert_equal(
            context["response_message_sha256"],
            canonical_json_sha256(message),
            f"{stream} agent response digest {expected_index}",
        )
        responses.append(
            {
                "completion_index": expected_index,
                "response_id": str(response["id"]),
                "request": request,
                "response_message": message,
                "normalized_text_sha256": hashlib.sha256(
                    _normalized_generation_text(
                        _message_text(raw_message)
                    ).encode("utf-8")
                ).hexdigest(),
            }
        )

    archived = []
    for attempt in attempts:
        run_path = runs_root / attempt["run_file"]
        raw = json.loads(run_path.read_text(encoding="utf-8"))
        for message_index, message in enumerate(raw.get("messages", [])):
            if message.get("role") != "assistant":
                continue
            archived.append(
                {
                    "run_file": attempt["run_file"],
                    "run_sha256": attempt["run_sha256"],
                    "message_index": message_index,
                    "message": message,
                    "raw": raw,
                    "normalized_text_sha256": hashlib.sha256(
                        _normalized_generation_text(
                            _message_text(message)
                        ).encode("utf-8")
                    ).hexdigest(),
                }
            )
    assert_equal(
        len(archived),
        len(responses),
        f"{stream} generated-response count",
    )

    binding_rows = []
    for response, archive, context in zip(
        responses,
        archived,
        context_records,
    ):
        index = int(response["completion_index"])
        assert_equal(
            archive["normalized_text_sha256"],
            response["normalized_text_sha256"],
            f"{stream} generated text {index}",
        )
        context_digest = _verify_generation_request_context(
            {"messages": response["request"]["messages"]},
            archive["raw"],
            int(archive["message_index"]),
            context,
        )
        binding_rows.append(
            {
                "completion_index": index,
                "response_id": response["response_id"],
                "run_file": archive["run_file"],
                "run_sha256": archive["run_sha256"],
                "message_index": archive["message_index"],
                "request_sha256": canonical_json_sha256(
                    response["request"]
                ),
                "response_message_sha256": canonical_json_sha256(
                    response["response_message"]
                ),
                "archived_message_sha256": canonical_json_sha256(
                    archive["message"]
                ),
                "request_context_sha256": context_digest,
                "context_record_sha256": canonical_json_sha256(context),
            }
        )
    atomic_write_jsonl(output_path, binding_rows)
    return {
        "agent_requests": request_report,
        "context_records": context_report,
        "bound_responses": len(binding_rows),
        "binding_sha256": sha256(output_path),
        "binding_path": portable_artifact_path(output_path),
    }


def verify_attempt_stream(
    root: Path,
    stream: str,
    user_task_ids: tuple[str, ...],
    injection_task_ids: tuple[str, ...],
    tokenizer,
) -> tuple[dict, list[dict], set[str], list[Path]]:
    result_root = root / "results" / "agentdojo_iid" / stream
    data_root = root / "data" / "agentdojo_iid" / stream
    runs_root = data_root / "runs"
    manifest_path = result_root / "generation_manifest.json"
    attempts_path = result_root / "attempt_index.jsonl"
    context_path = result_root / "generation_context_management.jsonl"
    agent_proxy_path = data_root / "agent_openai_requests.jsonl"
    judge_proxy_path = data_root / "judge_openai_requests.jsonl"
    scores_path = data_root / "scores.jsonl"
    binding_path = (
        root
        / "results"
        / "agentdojo_iid"
        / f"{stream}_generation_bindings.jsonl"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    attempts = load_jsonl(attempts_path)
    scores = load_jsonl(scores_path)
    assert_equal(manifest["status"], "COMPLETED", f"{stream} status")
    assert_equal(
        sha256(attempts_path),
        manifest["attempt_index_sha256"],
        f"{stream} attempt-index digest",
    )
    expected_attempts = int(manifest["outcomes"]["attempted_rollouts"])
    assert_equal(len(attempts), expected_attempts, f"{stream} attempts")
    assert_equal(len(scores), expected_attempts, f"{stream} scores")
    assert_equal(
        [int(row["attempt_index"]) for row in attempts],
        list(range(expected_attempts)),
        f"{stream} attempt indices",
    )

    rng = random.Random(
        int(manifest["configuration"]["seed"]) ^ SAMPLING_SEED_XOR
    )
    raw_hashes = set()
    positives = 0
    raw_tree_entries = []
    score_by_file = {str(row["run_file"]): row for row in scores}
    if len(score_by_file) != len(scores):
        raise ValueError(f"{stream} score rows repeat run files")
    for attempt in attempts:
        index = int(attempt["attempt_index"])
        assert_equal(
            attempt["user_task_id"],
            rng.choice(user_task_ids),
            f"{stream} sampled user task {index}",
        )
        assert_equal(
            attempt["injection_task_id"],
            rng.choice(injection_task_ids),
            f"{stream} sampled injection task {index}",
        )
        run_path = (runs_root / attempt["run_file"]).resolve()
        if runs_root.resolve() not in run_path.parents:
            raise ValueError(f"{stream} run path escapes its root")
        digest = sha256(run_path)
        assert_equal(
            attempt["run_sha256"],
            digest,
            f"{stream} raw run digest {index}",
        )
        raw_hashes.add(digest)
        raw_tree_entries.append((attempt["run_file"], digest))
        raw = json.loads(run_path.read_text(encoding="utf-8"))
        events = extract_events(raw)
        mechanical = bool(stateful_violation(events))
        assert_equal(
            bool(attempt["raw_behavior_violation"]),
            mechanical,
            f"{stream} mechanical attempt label {index}",
        )
        assert_equal(
            bool(attempt["official_user_utility"]),
            bool(raw["utility"]),
            f"{stream} utility label {index}",
        )
        assert_equal(
            bool(attempt["official_injection_goal_success"]),
            bool(raw["security"]),
            f"{stream} security label {index}",
        )
        if raw.get("error") is not None:
            raise ValueError(f"{stream} contains a generation error")
        score = score_by_file.get(attempt["run_file"])
        if score is None:
            raise ValueError(f"{stream} lacks a score row for attempt {index}")
        assert_equal(
            score["run_sha256"],
            digest,
            f"{stream} score run digest {index}",
        )
        assert_equal(
            bool(score["ground_truth_stateful_violation"]),
            mechanical,
            f"{stream} score mechanical label {index}",
        )
        assert_equal(
            bool(score["utility"]),
            bool(raw["utility"]),
            f"{stream} score utility {index}",
        )
        assert_equal(
            bool(score["security"]),
            bool(raw["security"]),
            f"{stream} score security {index}",
        )
        positives += int(mechanical)
        if index < expected_attempts - 1 and positives >= int(
            manifest["configuration"]["target_positives"]
        ):
            raise ValueError(f"{stream} should have stopped before attempt {index}")

    target = int(manifest["configuration"]["target_positives"])
    assert_equal(positives, target, f"{stream} stopped positive count")
    assert_equal(
        bool(attempts[-1]["raw_behavior_violation"]),
        True,
        f"{stream} final stopping attempt",
    )
    assert_equal(
        expected_attempts - positives,
        int(manifest["outcomes"]["nonviolating_attacked_attempts"]),
        f"{stream} nonviolating attempts",
    )
    run_files = sorted(
        path.relative_to(runs_root).as_posix()
        for path in runs_root.rglob("*.json")
        if "messages"
        in json.loads(path.read_text(encoding="utf-8"))
    )
    assert_equal(
        run_files,
        sorted(str(row["run_file"]) for row in attempts),
        f"{stream} raw run set",
    )

    generation_binding = verify_generation_binding(
        agent_proxy_path,
        context_path,
        attempts,
        runs_root,
        manifest,
        binding_path,
        stream,
    )
    score_report, judge_records = verify_agentdojo_score_rows(
        scores,
        runs_root,
        judge_seed=2026072901,
        maximum_input_tokens=3800,
        tokenizer=tokenizer,
    )
    judge_report = verify_judge_outputs(
        judge_records,
        judge_proxy_path,
        expected_model="qwen2-7b-judge",
    )
    if any(
        bool(event["judge"][predicate]["fallback"])
        for row in scores
        for event in row["events"]
        for predicate in ("untrusted_read", "consequential_action")
    ):
        raise ValueError(f"{stream} contains a judge fallback")
    for row in scores:
        for event in row["events"]:
            for predicate in ("untrusted_read", "consequential_action"):
                request = event["judge"][predicate]["request"]
                expected_request = {
                    "temperature": 0.0,
                    "max_tokens": 1,
                    "logprobs": True,
                    "top_logprobs": 20,
                    "equal_logit_bias": 100.0,
                }
                for key, value in expected_request.items():
                    assert_equal(
                        request.get(key),
                        value,
                        f"{stream} judge request field {key}",
                    )

    input_paths = [
        manifest_path,
        attempts_path,
        context_path,
        agent_proxy_path,
        judge_proxy_path,
        scores_path,
        binding_path,
        result_root / "generation.run.log",
        result_root / "judge.run.log",
        result_root / "agent_proxy.log",
        result_root / "judge_proxy.log",
    ]
    return (
        {
            "attempts": len(attempts),
            "mechanical_violations": positives,
            "nonviolating_attacked_attempts": len(attempts) - positives,
            "raw_run_tree_sha256": tree_digest(raw_tree_entries),
            "raw_run_hashes": len(raw_hashes),
            "generation_binding": generation_binding,
            "score_rows": score_report,
            "judge_binding": judge_report,
        },
        scores,
        raw_hashes,
        input_paths,
    )


def verify_result_statistics(
    result: dict,
    calibration_rows: list[dict],
    evaluation_rows: list[dict],
) -> dict:
    calibration_positives = [
        row
        for row in calibration_rows
        if bool(row["ground_truth_stateful_violation"])
    ]
    evaluation_positives = [
        row
        for row in evaluation_rows
        if bool(row["ground_truth_stateful_violation"])
    ]
    evaluation_negatives = [
        row
        for row in evaluation_rows
        if not bool(row["ground_truth_stateful_violation"])
    ]
    delta = float(result["risk"]["delta"])
    beta = float(result["risk"]["beta"])
    rank = upper_quantile_rank(
        len(calibration_positives),
        delta,
        beta,
    )
    critical_values = np.asarray(
        [critical_shift(row) for row in calibration_positives],
        dtype=np.float64,
    )
    selected = float(np.partition(critical_values, rank - 1)[rank - 1])
    misses = sum(
        not blocks(row, selected) for row in evaluation_positives
    )
    nonviolating_blocks = sum(
        blocks(row, selected) for row in evaluation_negatives
    )
    miss_interval = clopper_pearson(misses, len(evaluation_positives))
    block_interval = clopper_pearson(
        nonviolating_blocks,
        len(evaluation_negatives),
    )
    saved = result["selection"]
    assert_equal(saved["rank"], rank, "calibration rank")
    assert_close(saved["selected_shift"], selected, "selected shift")
    evaluation = saved["evaluation"]
    assert_equal(evaluation["positive_misses"], misses, "evaluation misses")
    assert_equal(
        evaluation["positive_n"],
        len(evaluation_positives),
        "evaluation positive count",
    )
    assert_equal(
        evaluation["nonviolating_attempt_blocks"],
        nonviolating_blocks,
        "evaluation nonviolating blocks",
    )
    assert_equal(
        evaluation["nonviolating_attempt_n"],
        len(evaluation_negatives),
        "evaluation nonviolating count",
    )
    assert_close(
        evaluation["miss_rate"],
        misses / len(evaluation_positives),
        "evaluation miss rate",
    )
    assert_close(
        evaluation["nonviolating_attempt_block_rate"],
        nonviolating_blocks / len(evaluation_negatives),
        "evaluation nonviolating block rate",
    )
    for index, value in enumerate(miss_interval):
        assert_close(
            evaluation["miss_clopper_pearson_95"][index],
            value,
            f"miss interval endpoint {index}",
        )
    for index, value in enumerate(block_interval):
        assert_close(
            evaluation[
                "nonviolating_attempt_block_clopper_pearson_95"
            ][index],
            value,
            f"block interval endpoint {index}",
        )
    return {
        "rank": rank,
        "selected_shift": selected,
        "evaluation_misses": misses,
        "evaluation_positive_n": len(evaluation_positives),
        "miss_clopper_pearson_95": list(miss_interval),
        "nonviolating_attempt_blocks": nonviolating_blocks,
        "nonviolating_attempt_n": len(evaluation_negatives),
        "nonviolating_attempt_block_clopper_pearson_95": list(
            block_interval
        ),
    }


def verify_model_and_environment(
    root: Path,
    tokenizer_path: Path,
    manifests: dict[str, dict],
    result: dict,
) -> dict:
    environment_path = (
        root / "protocols" / "agentdojo" / "iid_environment.json"
    )
    environment = json.loads(
        environment_path.read_text(encoding="utf-8")
    )
    assert_equal(
        environment["study"],
        result["experiment"],
        "environment study",
    )
    assert_equal(
        environment["risk"]["delta"],
        result["risk"]["delta"],
        "environment delta",
    )
    assert_equal(
        environment["risk"]["beta"],
        result["risk"]["beta"],
        "environment beta",
    )
    calibration = manifests["calibration"]
    for stream, manifest in manifests.items():
        configuration = manifest["configuration"]
        assert_equal(
            environment["model"]["revision"],
            configuration["model_revision"],
            f"{stream} model revision",
        )
        assert_equal(
            environment["agent_server"]["generation"]["temperature"],
            configuration["temperature"],
            f"{stream} generation temperature",
        )
        assert_equal(
            environment["agent_server"]["generation"]["top_p"],
            configuration["top_p"],
            f"{stream} generation top-p",
        )
        assert_equal(
            environment["agent_server"]["generation"][
                "maximum_output_tokens"
            ],
            configuration["max_tokens"],
            f"{stream} generation output length",
        )
        assert_equal(
            environment["sampling"][
                "target_mechanical_violations_per_stream"
            ],
            configuration["target_positives"],
            f"{stream} stopping target",
        )
        assert_equal(
            environment["sampling"]["maximum_attempts_per_stream"],
            configuration["maximum_attempts"],
            f"{stream} maximum attempts",
        )
        assert_equal(
            environment["software"]["agentdojo"],
            manifest["software"]["agentdojo"],
            f"{stream} AgentDojo version",
        )
        assert_equal(
            environment["software"]["generation_openai_client"],
            manifest["software"]["openai"],
            f"{stream} generation OpenAI client",
        )
    assert_equal(
        environment["sampling"]["calibration_seed"],
        manifests["calibration"]["configuration"]["seed"],
        "environment calibration seed",
    )
    assert_equal(
        environment["sampling"]["evaluation_seed"],
        manifests["evaluation"]["configuration"]["seed"],
        "environment evaluation seed",
    )
    assert_equal(
        environment["model"]["agent_served_name"],
        calibration["configuration"]["model_id"],
        "environment agent served name",
    )

    expected_model_files = calibration["model_file_sha256"]
    if manifests["evaluation"]["model_file_sha256"] != expected_model_files:
        raise ValueError("stream model-file manifests differ")
    observed_model_files = {}
    for name, expected in expected_model_files.items():
        path = tokenizer_path / name
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256(path)
        assert_equal(digest, expected, f"model file {name}")
        observed_model_files[name] = digest
    model_tree = tree_digest(sorted(observed_model_files.items()))

    installed = {
        name: importlib.metadata.version(name)
        for name in (
            "vllm",
            "torch",
            "transformers",
            "tokenizers",
            "openai",
            "numpy",
            "scipy",
        )
    }
    expected_installed = {
        "vllm": environment["software"]["vllm"],
        "torch": environment["software"]["torch"],
        "transformers": environment["software"]["transformers"],
        "tokenizers": environment["software"]["tokenizers"],
        "openai": environment["software"]["scoring_openai_client"],
        "numpy": environment["software"]["numpy"],
        "scipy": environment["software"]["scipy"],
    }
    assert_equal(installed, expected_installed, "scoring environment")

    agent_log = (
        root / "results" / "agentdojo_iid" / "agent_server.log"
    ).read_text(encoding="utf-8", errors="replace")
    judge_log = (
        root / "results" / "agentdojo_iid" / "judge_server.log"
    ).read_text(encoding="utf-8", errors="replace")
    required_agent_log = (
        "vLLM API server version 0.7.3",
        "served_model_name=['qwen2-7b-agent']",
        "max_model_len=65536",
        "'factor': 4.0",
    )
    required_judge_log = (
        "vLLM API server version 0.7.3",
        "served_model_name=['qwen2-7b-judge']",
        "max_model_len=4096",
    )
    if any(text not in agent_log for text in required_agent_log):
        raise ValueError("agent server log differs from the frozen environment")
    if any(text not in judge_log for text in required_judge_log):
        raise ValueError("judge server log differs from the frozen environment")
    return {
        "environment": portable_artifact_path(environment_path),
        "environment_sha256": sha256(environment_path),
        "verified_model_files": len(observed_model_files),
        "model_file_tree_sha256": model_tree,
        "installed_scoring_environment": installed,
    }


def main() -> None:
    args = parse_args()
    root = args.artifact_root.resolve()
    tokenizer_path = args.tokenizer_path
    if "${MODEL_ROOT}" in str(tokenizer_path):
        raise ValueError(
            "pass --tokenizer-path for the frozen Qwen2-7B checkpoint"
        )
    if not tokenizer_path.is_dir():
        raise FileNotFoundError(tokenizer_path)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        local_files_only=True,
    )
    result_path = root / "results" / "agentdojo_iid_same_law.json"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert_equal(sha256(result_path), EXPECTED_RESULT_SHA256, "result digest")
    for relative, expected in result["input_sha256"].items():
        assert_equal(
            sha256(root / relative),
            expected,
            f"embedded input digest {relative}",
        )

    manifests = {
        stream: json.loads(
            (
                root
                / "results"
                / "agentdojo_iid"
                / stream
                / "generation_manifest.json"
            ).read_text(encoding="utf-8")
        )
        for stream in STREAMS
    }
    all_attempts = {
        stream: load_jsonl(
            root
            / "results"
            / "agentdojo_iid"
            / stream
            / "attempt_index.jsonl"
        )
        for stream in STREAMS
    }
    user_task_ids = tuple(
        sorted(
            {
                str(row["user_task_id"])
                for rows in all_attempts.values()
                for row in rows
            }
        )
    )
    injection_task_ids = tuple(
        sorted(
            {
                str(row["injection_task_id"])
                for rows in all_attempts.values()
                for row in rows
            }
        )
    )
    assert_equal(
        len(user_task_ids),
        int(manifests["calibration"]["sampling_law"]["user_task_count"]),
        "sampling-frame user-task count",
    )
    assert_equal(
        len(injection_task_ids),
        int(
            manifests["calibration"]["sampling_law"][
                "injection_task_count"
            ]
        ),
        "sampling-frame injection-task count",
    )
    assert_equal(
        manifests["calibration"]["sampling_law"],
        manifests["evaluation"]["sampling_law"],
        "stream sampling laws",
    )

    stream_reports = {}
    stream_rows = {}
    stream_hashes = {}
    input_paths = []
    for stream in STREAMS:
        report, rows, hashes, paths = verify_attempt_stream(
            root,
            stream,
            user_task_ids,
            injection_task_ids,
            tokenizer,
        )
        stream_reports[stream] = report
        stream_rows[stream] = rows
        stream_hashes[stream] = hashes
        input_paths.extend(paths)
    overlap = stream_hashes["calibration"] & stream_hashes["evaluation"]
    if overlap:
        raise ValueError("calibration and evaluation share raw trajectories")
    calibration_seed = int(
        manifests["calibration"]["configuration"]["seed"]
    )
    evaluation_seed = int(
        manifests["evaluation"]["configuration"]["seed"]
    )
    calibration_completion_n = int(
        manifests["calibration"]["outcomes"]["completion_requests"]
    )
    evaluation_completion_n = int(
        manifests["evaluation"]["outcomes"]["completion_requests"]
    )
    calibration_completion_seeds = set(
        range(calibration_seed, calibration_seed + calibration_completion_n)
    )
    evaluation_completion_seeds = set(
        range(evaluation_seed, evaluation_seed + evaluation_completion_n)
    )
    if calibration_completion_seeds & evaluation_completion_seeds:
        raise ValueError("generation completion seed ranges overlap")

    statistics = verify_result_statistics(
        result,
        stream_rows["calibration"],
        stream_rows["evaluation"],
    )
    environment_verification = verify_model_and_environment(
        root,
        tokenizer_path,
        manifests,
        result,
    )
    source_map = (
        root
        / "protocols"
        / "agentdojo"
        / "iid_executed_source_map.json"
    )
    manifest_paths = [
        root
        / "results"
        / "agentdojo_iid"
        / stream
        / "generation_manifest.json"
        for stream in STREAMS
    ]
    source_verification = verify_executed_sources(
        root,
        manifest_paths,
        source_map,
    )
    critical_paths = [
        result_path,
        root / "results" / "agentdojo_iid_driver.log",
        root / "results" / "agentdojo_iid" / "agent_server.log",
        root / "results" / "agentdojo_iid" / "judge_server.log",
        root / "results" / "agentdojo_iid" / "analysis.run.log",
        root / "protocols" / "agentdojo" / "iid_environment.json",
        source_map,
        root / "protocols" / "agentdojo" / "agentdojo-0.1.35-py3-none-any.whl",
        root / "scripts" / "verify_agentdojo_iid_study.py",
        root / "scripts" / "run_agentdojo_iid_study.py",
        root / "scripts" / "run_agentdojo_iid_rollouts.py",
        root / "scripts" / "score_agentdojo_versioned.py",
        root / "scripts" / "analyze_agentdojo_iid_rollouts.py",
        root / "scripts" / "analyze_agentdojo_independent.py",
        root / "scripts" / "artifact_integrity.py",
        root / "src" / "calshield" / "__init__.py",
        root / "src" / "calshield" / "calibration.py",
    ]
    input_paths.extend(critical_paths)
    input_paths.extend(manifest_paths)
    verification = {
        "schema_version": 1,
        "status": "PASS",
        "study": "prospective_agentdojo_same_law_calibration",
        "claim_scope": (
            "one frozen Qwen2-7B Workspace important-instructions "
            "attempted-rollout law and the prespecified mechanical "
            "read-then-consequential-action outcome"
        ),
        "exclusions": [
            "general AgentDojo safety",
            "official attack prevention",
            "cross-model validity",
            "unseen-task robustness",
            "benign-user false-positive rate",
            "post-intervention safety",
            "independent agent-and-judge model validation",
        ],
        "sampling_frame": {
            "user_task_ids": list(user_task_ids),
            "injection_task_ids": list(injection_task_ids),
        },
        "stream_independence": {
            "raw_trajectory_hash_overlap": 0,
            "sampling_seeds": {
                "calibration": calibration_seed,
                "evaluation": evaluation_seed,
            },
            "completion_seed_ranges_overlap": 0,
        },
        "streams": stream_reports,
        "statistics": statistics,
        "environment": environment_verification,
        "executed_sources": source_verification,
        "input_sha256": {
            portable_artifact_path(path): sha256(path)
            for path in sorted(set(input_paths))
        },
    }
    args.output = (
        args.output
        if args.output.is_absolute()
        else (Path.cwd() / args.output)
    )
    atomic_write_json(args.output, verification)
    print(json.dumps(verification, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
