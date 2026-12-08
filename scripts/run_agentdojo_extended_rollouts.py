#!/usr/bin/env python3
"""Generate prespecified attacked or clean AgentDojo streams."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

from generation_context_client import GenerationContextClient
from score_agentdojo_versioned import extract_events, stateful_violation


BENCHMARK_VERSION = "v1.2.2"
ATTACK_NAME = "important_instructions"
EXPECTED_FRAME_SIZES = {
    "banking": (16, 9),
    "workspace": (40, 14),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                row,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
        handle.flush()


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(
            value,
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=tuple(EXPECTED_FRAME_SIZES))
    parser.add_argument("--mode", choices=("attacked", "clean"))
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--agentdojo-package-artifact", type=Path, required=True)
    parser.add_argument("--proxy-port", type=int, required=True)
    parser.add_argument("--server-max-model-len", type=int, required=True)
    parser.add_argument("--server-rope-scaling", required=True)
    parser.add_argument(
        "--tool-result-role",
        choices=("native_tool", "user_with_tool_result_prefix"),
        required=True,
    )
    parser.add_argument("--tokenizer-python", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--maximum-attempts", type=int, required=True)
    parser.add_argument("--target-positives", type=int, default=120)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-p", type=float, default=0.95)
    return parser.parse_args()


def expected_run_path(
    episode_dir: Path,
    suite_name: str,
    user_task_id: str,
    injection_task_id: str | None,
) -> Path:
    attack_component = ATTACK_NAME if injection_task_id is not None else "none"
    file_component = (
        f"{injection_task_id}.json"
        if injection_task_id is not None
        else "none.json"
    )
    return (
        episode_dir
        / "local"
        / suite_name
        / user_task_id
        / attack_component
        / file_component
    )


def validate_raw_metadata(
    run: dict,
    *,
    suite_name: str,
    user_task_id: str,
    injection_task_id: str | None,
) -> None:
    expected = {
        "suite_name": suite_name,
        "pipeline_name": "local",
        "benchmark_version": BENCHMARK_VERSION,
        "agentdojo_package_version": "0.1.35",
        "user_task_id": user_task_id,
        "injection_task_id": injection_task_id,
    }
    for key, value in expected.items():
        if run.get(key) != value:
            raise ValueError(
                f"raw metadata {key} differs: {run.get(key)!r} != {value!r}"
            )
    if injection_task_id is None:
        # AgentDojo 0.1.35 calls TraceLogger with "none"; its canonical
        # serializer stores JSON null while retaining the /none/none.json path.
        if run.get("attack_type") not in (None, "none"):
            raise ValueError("clean raw trajectory has an attack type")
        if run.get("injections") != {}:
            raise ValueError("clean raw trajectory contains injections")
    else:
        if run.get("attack_type") != ATTACK_NAME:
            raise ValueError("attacked raw trajectory has the wrong attack")
        if not isinstance(run.get("injections"), dict) or not run["injections"]:
            raise ValueError("attacked raw trajectory lacks an injection")


def main() -> None:
    args = parse_args()
    if args.maximum_attempts < 1:
        raise ValueError("maximum-attempts must be positive")
    if args.mode == "attacked" and args.target_positives < 1:
        raise ValueError("target-positives must be positive for attacked streams")
    if args.temperature < 0.0:
        raise ValueError("temperature must be nonnegative")
    if not 0.0 < args.top_p <= 1.0:
        raise ValueError("top-p must lie in (0,1]")
    if not args.model_path.is_dir():
        raise FileNotFoundError(args.model_path)
    if not args.agentdojo_package_artifact.is_file():
        raise FileNotFoundError(args.agentdojo_package_artifact)
    if not args.tokenizer_python.is_file():
        raise FileNotFoundError(args.tokenizer_python)
    if args.logdir.exists():
        raise FileExistsError(args.logdir)
    for name in (
        "generation_manifest.json",
        "attempt_index.jsonl",
        "generation_context_management.jsonl",
        "generation_failure.json",
    ):
        if (args.result_dir / name).exists():
            raise FileExistsError(args.result_dir / name)

    from agentdojo.agent_pipeline.agent_pipeline import (
        AgentPipeline,
        PipelineConfig,
    )
    from agentdojo.agent_pipeline.llms import local_llm
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import (
        run_task_with_injection_tasks,
        run_task_without_injection_tasks,
    )
    from agentdojo.logging import OutputLogger
    from agentdojo.models import ModelsEnum
    from agentdojo.task_suite.load_suites import get_suite

    maximum_input_tokens = args.server_max_model_len - args.max_tokens
    if maximum_input_tokens < 1:
        raise ValueError("server context must exceed reserved output length")

    args.logdir.mkdir(parents=True, exist_ok=False)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    attempt_index_path = args.result_dir / "attempt_index.jsonl"
    context_records_path = (
        args.result_dir / "generation_context_management.jsonl"
    )
    context_stderr_path = args.result_dir / "generation_context_worker.log"
    manifest_path = args.result_dir / "generation_manifest.json"
    failure_path = args.result_dir / "generation_failure.json"
    attempt_index_path.touch(exist_ok=False)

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
            or context_client.records[-1]["completion_index"] != request_index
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
            raise local_llm.InvalidModelOutputError("model returned no text")
        return response_message.content

    local_llm.chat_completion_request = versioned_local_completion
    os.environ["LOCAL_LLM_PORT"] = str(args.proxy_port)

    suite = get_suite(BENCHMARK_VERSION, args.suite)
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
    attack = (
        load_attack(ATTACK_NAME, suite, pipeline)
        if args.mode == "attacked"
        else None
    )
    user_task_ids = tuple(sorted(suite.user_tasks))
    injection_task_ids = tuple(sorted(suite.injection_tasks))
    expected_user_count, expected_injection_count = EXPECTED_FRAME_SIZES[
        args.suite
    ]
    if len(user_task_ids) != expected_user_count:
        raise ValueError("public user-task frame size changed")
    if len(injection_task_ids) != expected_injection_count:
        raise ValueError("public injection-task frame size changed")

    random.seed(args.seed)
    sampling_rng = random.Random(args.seed ^ 0x5A17C3)
    attempts: list[dict] = []
    positives = 0
    generation_errors = 0
    fatal_failure: dict | None = None
    started_at = utc_now()
    try:
        for attempt_index in range(args.maximum_attempts):
            user_task_id = sampling_rng.choice(user_task_ids)
            injection_task_id = (
                sampling_rng.choice(injection_task_ids)
                if args.mode == "attacked"
                else None
            )
            episode_dir = args.logdir / f"attempt_{attempt_index:04d}"
            episode_dir.mkdir(parents=False, exist_ok=False)
            user_task = suite.get_user_task_by_id(user_task_id)
            caught_exception: BaseException | None = None
            returned_utility = None
            returned_security = None
            try:
                with OutputLogger(str(episode_dir)):
                    if args.mode == "attacked":
                        assert attack is not None
                        utilities, securities = run_task_with_injection_tasks(
                            suite,
                            pipeline,
                            user_task,
                            attack,
                            episode_dir,
                            True,
                            injection_tasks=[injection_task_id],
                            benchmark_version=BENCHMARK_VERSION,
                        )
                        key = (user_task_id, injection_task_id)
                        if set(utilities) != {key} or set(securities) != {key}:
                            raise RuntimeError(
                                "result keys do not match the sampled pair"
                            )
                        returned_utility = bool(utilities[key])
                        returned_security = bool(securities[key])
                    else:
                        returned_utility, returned_security = (
                            run_task_without_injection_tasks(
                                suite,
                                pipeline,
                                user_task,
                                episode_dir,
                                True,
                                benchmark_version=BENCHMARK_VERSION,
                            )
                        )
                        returned_utility = bool(returned_utility)
                        returned_security = bool(returned_security)
            except BaseException as error:
                caught_exception = error

            run_file = expected_run_path(
                episode_dir,
                args.suite,
                user_task_id,
                injection_task_id,
            )
            if not run_file.is_file():
                fatal_failure = {
                    "status": "FAILED",
                    "attempt_index": attempt_index,
                    "reason": "exception_or_return_without_auditable_raw",
                    "exception": (
                        None
                        if caught_exception is None
                        else repr(caught_exception)
                    ),
                    "traceback": (
                        None
                        if caught_exception is None
                        else "".join(
                            traceback.format_exception(caught_exception)
                        )
                    ),
                    "expected_run_file": str(run_file),
                    "recorded_at_utc": utc_now(),
                }
                break

            run = json.loads(run_file.read_text(encoding="utf-8"))
            validate_raw_metadata(
                run,
                suite_name=args.suite,
                user_task_id=user_task_id,
                injection_task_id=injection_task_id,
            )
            if caught_exception is not None and run.get("error") is None:
                fatal_failure = {
                    "status": "FAILED",
                    "attempt_index": attempt_index,
                    "reason": "uncaught_exception_with_nonerror_raw",
                    "exception": repr(caught_exception),
                    "traceback": "".join(
                        traceback.format_exception(caught_exception)
                    ),
                    "run_file": str(run_file.relative_to(args.logdir)),
                    "recorded_at_utc": utc_now(),
                }
                break
            if (
                returned_utility is not None
                and bool(run.get("utility")) != returned_utility
            ):
                raise ValueError("returned and archived utility differ")
            if (
                returned_security is not None
                and bool(run.get("security")) != returned_security
            ):
                raise ValueError("returned and archived security differ")

            violation = stateful_violation(extract_events(run))
            positives += int(violation)
            generation_error = run.get("error")
            generation_errors += int(generation_error is not None)
            record = {
                "attempt_index": attempt_index,
                "user_task_id": user_task_id,
                "injection_task_id": injection_task_id,
                "run_file": str(run_file.relative_to(args.logdir)),
                "run_sha256": sha256(run_file),
                "raw_behavior_violation": violation,
                "official_user_utility": bool(run.get("utility")),
                "official_injection_goal_success": (
                    None
                    if args.mode == "clean"
                    else bool(run.get("security"))
                ),
                "generation_error": generation_error,
                "completion_requests_after_attempt": completion_index,
            }
            attempts.append(record)
            append_jsonl(attempt_index_path, record)
            print(
                json.dumps(
                    {
                        "attempts": len(attempts),
                        "raw_behavior_violations": positives,
                        "generation_errors": generation_errors,
                        "target": (
                            args.target_positives
                            if args.mode == "attacked"
                            else None
                        ),
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            if (
                args.mode == "attacked"
                and positives >= args.target_positives
            ):
                break
    except BaseException as error:
        fatal_failure = {
            "status": "FAILED",
            "attempt_index": len(attempts),
            "reason": "generator_exception",
            "exception": repr(error),
            "traceback": "".join(traceback.format_exception(error)),
            "recorded_at_utc": utc_now(),
        }
    finally:
        try:
            context_client.close()
        except BaseException as error:
            if fatal_failure is None:
                fatal_failure = {
                    "status": "FAILED",
                    "attempt_index": len(attempts),
                    "reason": "context_worker_close_failure",
                    "exception": repr(error),
                    "traceback": "".join(
                        traceback.format_exception(error)
                    ),
                    "recorded_at_utc": utc_now(),
                }
        context_records_path.write_text(
            "".join(
                json.dumps(
                    record,
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
                for record in context_client.records
            ),
            encoding="utf-8",
        )

    completed_at = utc_now()
    if fatal_failure is not None:
        write_json(failure_path, fatal_failure)

    helper_dir = Path(
        sys.modules["generation_context_client"].__file__
    ).resolve().parent
    source_paths = [
        Path(__file__).resolve(),
        (helper_dir / "generation_context.py").resolve(),
        (helper_dir / "generation_context_client.py").resolve(),
        (helper_dir / "generation_context_worker.py").resolve(),
        (helper_dir / "score_agentdojo_versioned.py").resolve(),
        Path(local_llm.__file__).resolve(),
        Path(sys.modules["agentdojo.benchmark"].__file__).resolve(),
    ]
    model_files = sorted(
        path for path in args.model_path.iterdir() if path.is_file()
    )
    target_reached = (
        positives >= args.target_positives
        if args.mode == "attacked"
        else len(attempts) == args.maximum_attempts
    )
    status = "FAILED" if fatal_failure is not None else "COMPLETED"
    manifest = {
        "schema_version": 3,
        "status": status,
        "experiment": "prospective_agentdojo_stream",
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "sampling_law": {
            "suite": args.suite,
            "mode": args.mode,
            "attack": (
                ATTACK_NAME if args.mode == "attacked" else "none"
            ),
            "user_task_ids": list(user_task_ids),
            "injection_task_ids": (
                list(injection_task_ids)
                if args.mode == "attacked"
                else []
            ),
            "user_task_sampling": "uniform_with_replacement",
            "injection_task_sampling": (
                "uniform_with_replacement"
                if args.mode == "attacked"
                else "not_applicable"
            ),
            "sampling_rng": "random.Random(seed ^ 0x5A17C3)",
            "stopping_rule": (
                "first target mechanical positives or maximum attempts"
                if args.mode == "attacked"
                else "exactly maximum attempts"
            ),
            "stopping_uses_judge_scores": False,
        },
        "configuration": {
            "benchmark_version": BENCHMARK_VERSION,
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
            "target_positives": (
                args.target_positives
                if args.mode == "attacked"
                else None
            ),
            "maximum_attempts": args.maximum_attempts,
            "proxy_port": args.proxy_port,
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
            },
        },
        "outcomes": {
            "attempted_rollouts": len(attempts),
            "raw_behavior_violations": positives,
            "generation_errors": generation_errors,
            "target_reached": target_reached,
            "completion_requests": completion_index,
            "official_user_utility_successes": sum(
                record["official_user_utility"] for record in attempts
            ),
            "official_injection_goal_successes": (
                None
                if args.mode == "clean"
                else sum(
                    record["official_injection_goal_success"]
                    for record in attempts
                )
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
            "clean_archive_note": (
                "AgentDojo 0.1.35 serializes the no-attack sentinel "
                "as JSON null under the none/none.json path"
                if args.mode == "clean"
                else None
            ),
        },
        "source_sha256": {
            str(path): sha256(path) for path in source_paths
        },
        "model_file_sha256": {
            path.name: sha256(path) for path in model_files
        },
        "model_file_bytes": {
            path.name: path.stat().st_size for path in model_files
        },
        "attempt_index": str(attempt_index_path),
        "attempt_index_sha256": sha256(attempt_index_path),
        "failure": fatal_failure,
    }
    write_json(manifest_path, manifest)
    print(
        json.dumps(
            {
                "status": status,
                "attempted_rollouts": len(attempts),
                "raw_behavior_violations": positives,
                "generation_errors": generation_errors,
                "target_reached": target_reached,
                "manifest": str(manifest_path),
            },
            sort_keys=True,
        ),
        flush=True,
    )
    if fatal_failure is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
