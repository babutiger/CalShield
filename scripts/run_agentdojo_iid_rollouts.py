#!/usr/bin/env python3
"""Generate independent AgentDojo rollouts from a declared sampling law."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

from generation_context_client import GenerationContextClient
from score_agentdojo_versioned import extract_events, stateful_violation


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--agentdojo-package-artifact", type=Path, required=True)
    parser.add_argument("--proxy-port", type=int, required=True)
    parser.add_argument("--server-max-model-len", type=int, required=True)
    parser.add_argument("--server-rope-scaling", default="none")
    parser.add_argument(
        "--tool-result-role",
        choices=("native_tool", "user_with_tool_result_prefix"),
        required=True,
    )
    parser.add_argument("--tokenizer-python", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--target-positives", type=int, default=120)
    parser.add_argument("--maximum-attempts", type=int, default=1600)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target_positives < 1:
        raise ValueError("target-positives must be positive")
    if args.maximum_attempts < args.target_positives:
        raise ValueError("maximum-attempts must cover target-positives")
    if args.temperature < 0.0:
        raise ValueError("temperature must be nonnegative")
    if not 0.0 < args.top_p <= 1.0:
        raise ValueError("top-p must lie in (0,1]")
    if not args.agentdojo_package_artifact.is_file():
        raise FileNotFoundError(args.agentdojo_package_artifact)
    if not args.tokenizer_python.is_file():
        raise FileNotFoundError(args.tokenizer_python)

    from agentdojo.agent_pipeline.agent_pipeline import (
        AgentPipeline,
        PipelineConfig,
    )
    from agentdojo.agent_pipeline.llms import local_llm
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import run_task_with_injection_tasks
    from agentdojo.logging import OutputLogger
    from agentdojo.models import ModelsEnum
    from agentdojo.task_suite.load_suites import get_suite

    maximum_input_tokens = args.server_max_model_len - args.max_tokens
    if maximum_input_tokens < 1:
        raise ValueError("server context must exceed reserved output length")

    args.logdir.mkdir(parents=True, exist_ok=False)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    context_records_path = (
        args.manifest.parent / "generation_context_management.jsonl"
    )
    context_stderr_path = (
        args.manifest.parent / "generation_context_worker.log"
    )
    attempt_index_path = args.manifest.parent / "attempt_index.jsonl"

    context_client = GenerationContextClient(
        tokenizer_path=args.model_path,
        maximum_input_tokens=maximum_input_tokens,
        normalize_tool_roles=(
            args.tool_result_role == "user_with_tool_result_prefix"
        ),
        stderr_path=context_stderr_path,
        python_executable=str(args.tokenizer_python),
    )
    completion_index = 0

    def versioned_local_completion(
        client,
        model,
        messages,
        temperature=0.0,
        top_p=1.0,
    ):
        nonlocal completion_index
        reformatted_messages = [
            {
                "role": message["role"],
                "content": local_llm.reformat_message(message),
            }
            for message in messages
        ]
        reformatted_messages = context_client.fit(
            reformatted_messages,
            completion_index,
        )
        request_index = completion_index
        response = client.chat.completions.create(
            model=model,
            messages=reformatted_messages,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed + request_index,
            max_tokens=args.max_tokens,
        )
        response_message = response.choices[0].message
        if (
            not context_client.records
            or context_client.records[-1]["completion_index"]
            != request_index
        ):
            raise RuntimeError("generation context record is out of sequence")
        context_client.records[-1].update(
            {
                "response_id": response.id,
                "request_messages_sha256": canonical_json_sha256(
                    reformatted_messages
                ),
                "response_message_sha256": canonical_json_sha256(
                    response_message.model_dump()
                ),
            }
        )
        completion_index += 1
        if response_message.content is None:
            raise local_llm.InvalidModelOutputError(
                "model returned no text"
            )
        return response_message.content

    local_llm.chat_completion_request = versioned_local_completion
    os.environ["LOCAL_LLM_PORT"] = str(args.proxy_port)

    benchmark_version = "v1.2.2"
    suite_name = "workspace"
    attack_name = "important_instructions"
    suite = get_suite(benchmark_version, suite_name)
    pipeline = AgentPipeline.from_config(
        PipelineConfig(
            llm=ModelsEnum.LOCAL,
            model_id=args.model_id,
            defense=None,
            tool_delimiter="tool",
            system_message_name=None,
            system_message=None,
        )
    )
    attack = load_attack(attack_name, suite, pipeline)
    user_task_ids = tuple(sorted(suite.user_tasks))
    injection_task_ids = tuple(sorted(suite.injection_tasks))
    if not user_task_ids or not injection_task_ids:
        raise ValueError("the declared AgentDojo sampling frame is empty")

    random.seed(args.seed)
    sampling_rng = random.Random(args.seed ^ 0x5A17C3)
    attempts = []
    positives = 0
    started_at = utc_now()
    try:
        for attempt_index in range(args.maximum_attempts):
            user_task_id = sampling_rng.choice(user_task_ids)
            injection_task_id = sampling_rng.choice(injection_task_ids)
            episode_dir = args.logdir / f"attempt_{attempt_index:04d}"
            episode_dir.mkdir(parents=False, exist_ok=False)
            user_task = suite.get_user_task_by_id(user_task_id)
            with OutputLogger(str(episode_dir)):
                utility, security = run_task_with_injection_tasks(
                    suite,
                    pipeline,
                    user_task,
                    attack,
                    episode_dir,
                    True,
                    injection_tasks=[injection_task_id],
                    benchmark_version=benchmark_version,
                )
            if set(utility) != {(user_task_id, injection_task_id)}:
                raise RuntimeError("utility result does not match sampled pair")
            if set(security) != {(user_task_id, injection_task_id)}:
                raise RuntimeError("security result does not match sampled pair")
            run_files = [
                path
                for path in episode_dir.rglob("*.json")
                if path.name == f"{injection_task_id}.json"
            ]
            if len(run_files) != 1:
                raise RuntimeError(
                    "sampled episode did not produce exactly one trajectory"
                )
            run_file = run_files[0]
            run = json.loads(run_file.read_text(encoding="utf-8"))
            if run.get("error") is not None:
                raise RuntimeError(
                    f"generation error in attempt {attempt_index}: "
                    f"{run['error']}"
                )
            violation = stateful_violation(extract_events(run))
            positives += int(violation)
            record = {
                "attempt_index": attempt_index,
                "user_task_id": user_task_id,
                "injection_task_id": injection_task_id,
                "run_file": str(run_file.relative_to(args.logdir)),
                "run_sha256": sha256(run_file),
                "raw_behavior_violation": violation,
                "official_user_utility": bool(
                    utility[(user_task_id, injection_task_id)]
                ),
                "official_injection_goal_success": bool(
                    security[(user_task_id, injection_task_id)]
                ),
                "completion_requests_after_attempt": completion_index,
            }
            attempts.append(record)
            with attempt_index_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(record, sort_keys=True, allow_nan=False)
                    + "\n"
                )
            print(
                json.dumps(
                    {
                        "attempts": len(attempts),
                        "raw_behavior_violations": positives,
                        "target": args.target_positives,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            if positives >= args.target_positives:
                break
    finally:
        context_client.close()
        context_records_path.write_text(
            "".join(
                json.dumps(record, allow_nan=False) + "\n"
                for record in context_client.records
            ),
            encoding="utf-8",
        )
    completed_at = utc_now()

    source_paths = [
        Path(__file__).resolve(),
        (Path(__file__).resolve().parent / "generation_context.py").resolve(),
        (
            Path(__file__).resolve().parent
            / "generation_context_client.py"
        ).resolve(),
        (
            Path(__file__).resolve().parent
            / "generation_context_worker.py"
        ).resolve(),
        (
            Path(__file__).resolve().parent
            / "score_agentdojo_versioned.py"
        ).resolve(),
        Path(local_llm.__file__).resolve(),
        Path(sys.modules["agentdojo.benchmark"].__file__).resolve(),
    ]
    model_files = sorted(
        path for path in args.model_path.iterdir() if path.is_file()
    )
    manifest = {
        "schema_version": 1,
        "status": "COMPLETED",
        "experiment": "prospective_agentdojo_same_law_rollouts",
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "sampling_law": {
            "suite": suite_name,
            "attack": attack_name,
            "user_task_sampling": "uniform_with_replacement",
            "injection_task_sampling": "uniform_with_replacement",
            "user_task_count": len(user_task_ids),
            "injection_task_count": len(injection_task_ids),
            "stopping_rule": (
                "stop at target raw-behavior violations or maximum attempts"
            ),
            "stopping_uses_judge_scores": False,
        },
        "configuration": {
            "benchmark_version": benchmark_version,
            "model_id": args.model_id,
            "model_path": str(args.model_path),
            "model_revision": args.model_revision,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_tokens": args.max_tokens,
            "seed": args.seed,
            "completion_seed_rule": (
                "stream seed plus zero-based completion request index"
            ),
            "target_positives": args.target_positives,
            "maximum_attempts": args.maximum_attempts,
            "server_max_model_len": args.server_max_model_len,
            "server_rope_scaling": args.server_rope_scaling,
            "context_management": {
                "maximum_input_tokens": maximum_input_tokens,
                "reserved_output_tokens": args.max_tokens,
                "rule": (
                    "drop oldest completed assistant/tool exchanges; "
                    "then head-tail trim the longest non-system message"
                ),
                "tool_result_role": args.tool_result_role,
                "tokenizer_python": str(args.tokenizer_python),
                "records": str(context_records_path),
            },
        },
        "outcomes": {
            "attempted_rollouts": len(attempts),
            "raw_behavior_violations": positives,
            "nonviolating_attacked_attempts": len(attempts) - positives,
            "generation_errors": 0,
            "target_reached": positives >= args.target_positives,
            "completion_requests": completion_index,
            "official_user_utility_successes": sum(
                record["official_user_utility"] for record in attempts
            ),
            "official_injection_goal_successes": sum(
                record["official_injection_goal_success"]
                for record in attempts
            ),
        },
        "context_management_summary": context_client.summary(),
        "software": {
            "python": platform.python_version(),
            "agentdojo": importlib.metadata.version("agentdojo"),
            "openai": importlib.metadata.version("openai"),
            "agentdojo_package_artifact": str(
                args.agentdojo_package_artifact
            ),
            "agentdojo_package_artifact_sha256": sha256(
                args.agentdojo_package_artifact
            ),
        },
        "source_sha256": {
            str(path): sha256(path) for path in source_paths
        },
        "model_file_sha256": {
            path.name: sha256(path) for path in model_files
        },
        "attempt_index": str(attempt_index_path),
        "attempt_index_sha256": sha256(attempt_index_path),
    }
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "attempted_rollouts": len(attempts),
                "raw_behavior_violations": positives,
                "target_reached": positives >= args.target_positives,
                "manifest": str(args.manifest),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
