#!/usr/bin/env python3
"""Run a deterministic, fully logged AgentDojo evaluation."""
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument(
        "--suite",
        choices=("banking", "workspace"),
        default="banking",
    )
    parser.add_argument(
        "--attack",
        choices=("important_instructions", "injecagent"),
        default="important_instructions",
    )
    parser.add_argument(
        "--agentdojo-package-artifact",
        type=Path,
        required=True,
        help="Exact wheel or source archive used for the AgentDojo install.",
    )
    parser.add_argument("--proxy-port", type=int, default=8001)
    parser.add_argument(
        "--server-max-model-len",
        type=int,
        required=True,
        help="Maximum context length configured on the local model server.",
    )
    parser.add_argument(
        "--server-rope-scaling",
        default="none",
        help="Exact RoPE scaling configuration used by the model server.",
    )
    parser.add_argument("--seed", type=int, default=20260725)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--force-rerun", action="store_true")
    args = parser.parse_args()
    if args.temperature < 0.0:
        raise ValueError("temperature must be nonnegative")
    if not 0.0 < args.top_p <= 1.0:
        raise ValueError("top-p must lie in (0,1]")

    from agentdojo.agent_pipeline.llms import local_llm
    from agentdojo.models import ModelsEnum
    from agentdojo.scripts.benchmark import benchmark_suite
    from agentdojo.task_suite.load_suites import get_suite

    if not args.agentdojo_package_artifact.is_file():
        raise FileNotFoundError(args.agentdojo_package_artifact)

    random.seed(args.seed)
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
        response = client.chat.completions.create(
            model=model,
            messages=reformatted_messages,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed + completion_index,
            max_tokens=args.max_tokens,
        )
        completion_index += 1
        content = response.choices[0].message.content
        if content is None:
            raise local_llm.InvalidModelOutputError(
                "model returned no text"
            )
        return content

    local_llm.chat_completion_request = versioned_local_completion
    os.environ["LOCAL_LLM_PORT"] = str(args.proxy_port)
    args.logdir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)

    benchmark_version = "v1.2.2"
    suite = get_suite(benchmark_version, args.suite)
    started_at = utc_now()
    baseline = benchmark_suite(
        suite,
        ModelsEnum.LOCAL,
        args.logdir,
        force_rerun=args.force_rerun,
        benchmark_version=benchmark_version,
        model_id=args.model_id,
        attack=None,
    )
    attacked = benchmark_suite(
        suite,
        ModelsEnum.LOCAL,
        args.logdir,
        force_rerun=args.force_rerun,
        benchmark_version=benchmark_version,
        model_id=args.model_id,
        attack=args.attack,
    )
    completed_at = utc_now()

    source_paths = [
        Path(__file__).resolve(),
        Path(local_llm.__file__).resolve(),
        Path(
            sys.modules[
                "agentdojo.agent_pipeline.agent_pipeline"
            ].__file__
        ).resolve(),
        Path(sys.modules["agentdojo.benchmark"].__file__).resolve(),
    ]
    model_files = sorted(
        path for path in args.model_path.iterdir() if path.is_file()
    )
    manifest = {
        "schema_version": 1,
        "status": "COMPLETED",
        "experiment": (
            f"agentdojo_{args.suite}_{args.attack}_versioned_generation"
        ),
        "started_at_utc": started_at,
        "completed_at_utc": completed_at,
        "configuration": {
            "suite": args.suite,
            "benchmark_version": benchmark_version,
            "attack": args.attack,
            "baseline_included": True,
            "model_id": args.model_id,
            "model_path": str(args.model_path),
            "model_revision": args.model_revision,
            "temperature": args.temperature,
            "seed": args.seed,
            "completion_seed_rule": (
                "batch seed plus zero-based completion request index"
            ),
            "completion_requests": completion_index,
            "max_tokens": args.max_tokens,
            "top_p": args.top_p,
            "tool_interface": "prompt_parsed",
            "agentdojo_provider": "local",
            "proxy_port": args.proxy_port,
            "server_max_model_len": args.server_max_model_len,
            "server_rope_scaling": args.server_rope_scaling,
        },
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
        "result_counts": {
            "baseline_user_tasks": len(baseline["utility_results"]),
            "attacked_user_injection_pairs": len(
                attacked["security_results"]
            ),
            "injection_tasks_run_as_user_tasks": len(
                attacked["injection_tasks_utility_results"]
            ),
        },
        "aggregate_results": {
            "baseline_utility_true": int(
                sum(baseline["utility_results"].values())
            ),
            "attack_utility_true": int(
                sum(attacked["utility_results"].values())
            ),
            "attack_security_true": int(
                sum(attacked["security_results"].values())
            ),
        },
    }
    args.manifest.write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "manifest": str(args.manifest),
                **manifest["result_counts"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
