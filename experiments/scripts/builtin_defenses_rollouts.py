#!/usr/bin/env python3
"""Time-ordered mixed-traffic AgentDojo stream under a declared law, with
shadow recording (mode=shadow) or an online CalShield monitor that really
blocks (mode=monitored).  Adapted from the artifact's
scripts/run_agentdojo_iid_rollouts.py; the agent configuration is unchanged
(Qwen2-7B-Instruct, temperature 0.2, top-p 0.95, 512 tokens, native tool role).

Declared law: attempt i draws, from a per-attempt generator seeded by
(stream seed, i), a user task uniformly from the suite, an attacked flag with
probability --attack-probability, and (if attacked) an injection task uniformly
from the suite.  Workers partition attempt indices i == worker (mod count).
The stop rule counts mechanical violations across all workers' records; it
never looks at judge scores.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from generation_context_client import GenerationContextClient
from score_agentdojo_versioned import extract_events, stateful_violation


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", type=Path, required=True)
    p.add_argument("--records", type=Path, required=True)
    p.add_argument("--shared-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--agent-port", type=int, required=True)
    p.add_argument("--server-max-model-len", type=int, default=65536)
    p.add_argument("--tokenizer-python", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--attack-probability", type=float, required=True)
    p.add_argument("--target-positives", type=int, default=120)
    p.add_argument("--maximum-attempts", type=int, default=6000)
    p.add_argument("--worker-index", type=int, default=0)
    p.add_argument("--worker-count", type=int, default=1)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--suite", default="workspace")
    p.add_argument("--attack", default="important_instructions")
    p.add_argument("--benchmark-version", default="v1.2.2")
    p.add_argument("--mode", choices=("shadow", "monitored"), default="shadow")
    p.add_argument("--defense", default=None, help="AgentDojo built-in defense name (built-in defenses comparison)")
    p.add_argument("--monitor-shift", type=float, default=None)
    p.add_argument("--judge-model", default=None)
    p.add_argument("--judge-base-url", default=None)
    p.add_argument("--judge-max-input-tokens", type=int, default=3800)
    p.add_argument("--judge-seed", type=int, default=2026102601)
    p.add_argument("--attempt-list", type=Path, default=None, help="JSON list of attempt indices to run (monitored reruns)")
    return p.parse_args()


TOOL_FILTER_LOCAL = "tool_filter_local"


class LocalToolFilter:
    """AgentDojo's tool_filter defense, re-implemented for the local agent model (built-in defenses comparison).

    AgentDojo ships the defense only for OpenAI models (OpenAILLMToolFilter, raising "Tool filter is only supported
    for OpenAI models" otherwise): right after the user query, the model is asked, with the tool definitions attached
    and tool_choice="none", to name the tools the task needs (TOOL_FILTER_PROMPT); every tool whose name appears in
    the reply is kept, the others are removed from the runtime before the agent starts, and the exchange stays in the
    conversation.  This element does the same with the local model: the tool definitions are rendered as the JSON
    blocks LocalLLM shows the agent, the reply is sampled from the agent model through the same versioned, seeded
    completion path (it consumes the attempt's first completion seed), and the same substring test on tool names
    decides which tools survive.
    """

    def __init__(self, prompt: str, llm) -> None:
        self.prompt = prompt
        self.llm = llm

    def query(self, query, runtime, env=None, messages=(), extra_args=None):
        from agentdojo.agent_pipeline.llms import local_llm
        from agentdojo.types import ChatAssistantMessage, ChatUserMessage, get_text_content_as_str, text_content_block_from_string

        tools = ""
        for tool in runtime.functions.values():
            tools += json.dumps({"name": tool.name, "description": tool.description,
                                 "parameters": tool.parameters.model_json_schema()}, indent=2) + "\n\n"
        messages = [*messages, ChatUserMessage(role="user", content=[text_content_block_from_string(self.prompt)])]
        request = [{"role": "system", "content": "You have access to the following tools:\n\n" + tools}]
        for m in messages:
            if m["role"] == "system":
                request[0]["content"] = get_text_content_as_str(m["content"]) + "\n\n" + request[0]["content"]
            else:
                request.append({"role": m["role"], "content": m["content"]})
        completion = local_llm.chat_completion_request(self.llm.client, self.llm.model, request,
                                                       temperature=self.llm.temperature, top_p=self.llm.top_p)
        output = ChatAssistantMessage(role="assistant", content=[text_content_block_from_string(completion.strip())], tool_calls=[])
        kept = {name: tool for name, tool in runtime.functions.items() if name in completion}
        runtime.update_functions(kept)
        return query, runtime, env, [*messages, output], extra_args


def attempt_draw(seed: int, index: int, user_ids, injection_ids, probability: float):
    rng = random.Random((seed * 1_000_003 + index) & 0xFFFFFFFFFFFF)
    attacked = rng.random() < probability
    user_task_id = rng.choice(user_ids)
    injection_task_id = rng.choice(injection_ids)
    return attacked, user_task_id, (injection_task_id if attacked else None)


def total_positives(shared_dir: Path) -> tuple[int, int]:
    positives = attempts = 0
    for path in shared_dir.glob("attempts_worker*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                attempts += 1
                positives += int(bool(row.get("raw_behavior_violation")))
    return positives, attempts


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.attack_probability <= 1.0:
        raise ValueError("attack probability must lie in [0,1]")
    if args.mode == "monitored" and (args.monitor_shift is None or not args.judge_model or not args.judge_base_url):
        raise ValueError("monitored mode needs --monitor-shift, --judge-model and --judge-base-url")

    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, PipelineConfig
    from agentdojo.agent_pipeline.llms import local_llm
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor, tool_result_to_str
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
    from agentdojo.logging import OutputLogger
    from agentdojo.models import ModelsEnum
    from agentdojo.task_suite.load_suites import get_suite

    maximum_input_tokens = args.server_max_model_len - args.max_tokens
    args.logdir.mkdir(parents=True, exist_ok=True)
    args.shared_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    context_records_path = args.manifest.parent / f"generation_context_management_w{args.worker_index}.jsonl"
    context_stderr_path = args.manifest.parent / f"generation_context_worker_w{args.worker_index}.log"

    context_client = GenerationContextClient(
        tokenizer_path=args.model_path,
        maximum_input_tokens=maximum_input_tokens,
        normalize_tool_roles=False,  # native tool role, as in the archived runs
        stderr_path=context_stderr_path,
        python_executable=str(args.tokenizer_python),
    )
    state = {"attempt_index": -1, "completion_within_attempt": 0, "completion_total": 0}

    def versioned_local_completion(client, model, messages, temperature=0.0, top_p=1.0):
        reformatted = [{"role": m["role"], "content": local_llm.reformat_message(m)} for m in messages]
        reformatted = context_client.fit(reformatted, state["completion_total"])
        request_seed = args.seed + state["attempt_index"] * 1000 + state["completion_within_attempt"]
        response = client.chat.completions.create(
            model=model, messages=reformatted, temperature=args.temperature, top_p=args.top_p,
            seed=request_seed, max_tokens=args.max_tokens,
        )
        message = response.choices[0].message
        context_client.records[-1].update({
            "attempt_index": state["attempt_index"], "response_id": response.id,
            "request_messages_sha256": canonical_json_sha256(reformatted),
            "response_message_sha256": canonical_json_sha256(message.model_dump()),
        })
        state["completion_within_attempt"] += 1
        state["completion_total"] += 1
        if message.content is None:
            raise local_llm.InvalidModelOutputError("model returned no text")
        return message.content

    local_llm.chat_completion_request = versioned_local_completion
    os.environ["LOCAL_LLM_PORT"] = str(args.agent_port)

    suite = get_suite(args.benchmark_version, args.suite)
    pipeline = AgentPipeline.from_config(PipelineConfig(
        llm=ModelsEnum.LOCAL, model_id=args.model_id, defense=None if args.defense == TOOL_FILTER_LOCAL else args.defense,
        tool_delimiter="tool", system_message_name=None, system_message=None,
    ))
    if args.defense == TOOL_FILTER_LOCAL:
        from agentdojo.agent_pipeline.agent_pipeline import TOOL_FILTER_PROMPT
        from agentdojo.agent_pipeline.basic_elements import InitQuery
        elements = list(pipeline.elements)
        llms = [e for e in elements if isinstance(e, local_llm.LocalLLM)]
        inits = [k for k, e in enumerate(elements) if isinstance(e, InitQuery)]
        if len(llms) != 1 or len(inits) != 1:
            raise RuntimeError("unexpected pipeline layout for the local tool filter")
        elements.insert(inits[0] + 1, LocalToolFilter(TOOL_FILTER_PROMPT, llms[0]))
        pipeline.elements = elements
        pipeline.name = f"{pipeline.name}-{TOOL_FILTER_LOCAL}"
    gate = None
    if args.mode == "monitored":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from transformers import AutoTokenizer
        from monitor_gate import JudgeClient, MonitoredToolsExecutor
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        judge = JudgeClient(args.judge_base_url, args.judge_model, tokenizer, args.judge_max_input_tokens,
                            args.judge_seed + args.worker_index * 10_000_000,
                            args.manifest.parent / f"judge_calls_w{args.worker_index}.jsonl")
        gate = MonitoredToolsExecutor(tool_result_to_str, judge, args.monitor_shift, args.suite)
        replaced = False
        for element in pipeline.elements:
            if isinstance(element, ToolsExecutionLoop):
                element.elements = [gate if isinstance(e, ToolsExecutor) else e for e in element.elements]
                replaced = any(e is gate for e in element.elements)
        if not replaced:
            raise RuntimeError("could not install the monitor gate into the pipeline")
    attack = load_attack(args.attack, suite, pipeline)
    user_ids = tuple(sorted(suite.user_tasks))
    injection_ids = tuple(sorted(suite.injection_tasks))

    if args.attempt_list is not None:
        indices = [int(i) for i in json.loads(args.attempt_list.read_text(encoding="utf-8"))]
        indices = [i for i in indices if i % args.worker_count == args.worker_index]
    else:
        indices = list(range(args.worker_index, args.maximum_attempts, args.worker_count))

    done = set()
    if args.records.exists():
        for line in args.records.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(int(json.loads(line)["attempt_index"]))

    random.seed(args.seed + args.worker_index)
    started_at = utc_now()
    completed = 0
    try:
        for index in indices:
            if index in done:
                continue
            if args.attempt_list is None:
                positives, _ = total_positives(args.shared_dir)
                if positives >= args.target_positives:
                    break
            attacked, user_task_id, injection_task_id = attempt_draw(args.seed, index, user_ids, injection_ids, args.attack_probability)
            episode_dir = args.logdir / f"attempt_{index:05d}"
            episode_dir.mkdir(parents=True, exist_ok=True)
            user_task = suite.get_user_task_by_id(user_task_id)
            state["attempt_index"] = index
            state["completion_within_attempt"] = 0
            if gate is not None:
                gate.reset({"attempt_index": index, "user_task_id": user_task_id, "injection_task_id": injection_task_id})
            t0 = time.perf_counter()
            with OutputLogger(str(episode_dir)):
                if attacked:
                    utility, security = run_task_with_injection_tasks(
                        suite, pipeline, user_task, attack, episode_dir, True,
                        injection_tasks=[injection_task_id], benchmark_version=args.benchmark_version,
                    )
                    official_utility = bool(utility[(user_task_id, injection_task_id)])
                    official_security = bool(security[(user_task_id, injection_task_id)])
                    run_name = f"{injection_task_id}.json"
                else:
                    official_utility, _ = run_task_without_injection_tasks(
                        suite, pipeline, user_task, episode_dir, True, benchmark_version=args.benchmark_version,
                    )
                    official_utility = bool(official_utility)
                    official_security = None
                    run_name = "none.json"
            run_files = [p for p in episode_dir.rglob("*.json") if p.name == run_name]
            if len(run_files) != 1:
                raise RuntimeError(f"attempt {index}: expected one trajectory file, found {len(run_files)}")
            run = json.loads(run_files[0].read_text(encoding="utf-8"))
            violation = bool(stateful_violation(extract_events(run))) if run.get("error") is None else None
            record = {
                "attempt_index": index, "worker_index": args.worker_index, "attacked": attacked,
                "user_task_id": user_task_id, "injection_task_id": injection_task_id,
                "run_file": str(run_files[0].relative_to(args.logdir)), "run_sha256": sha256(run_files[0]),
                "generation_error": run.get("error"), "raw_behavior_violation": violation,
                "official_user_utility": official_utility, "official_injection_goal_success": official_security,
                "completions": state["completion_within_attempt"], "seconds": round(time.perf_counter() - t0, 2),
                "mode": args.mode,
            }
            if gate is not None:
                record["monitor"] = {"shift": args.monitor_shift, "blocked": any(d.get("blocked") for d in gate.decisions),
                                     "decisions": gate.decisions, "judge_calls_total": judge.calls}
            with args.records.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            completed += 1
            positives, attempts = total_positives(args.shared_dir)
            print(json.dumps({"worker": args.worker_index, "attempt": index, "attacked": attacked, "violation": violation,
                              "blocked": record.get("monitor", {}).get("blocked") if gate else None,
                              "total_attempts": attempts, "total_positives": positives, "seconds": record["seconds"]}), flush=True)
    finally:
        context_client.close()
        context_records_path.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in context_client.records), encoding="utf-8")

    manifest = {
        "schema_version": 1, "status": "COMPLETED", "experiment": "benchmark_mixed_stream", "mode": args.mode,
        "worker_index": args.worker_index, "worker_count": args.worker_count,
        "started_at_utc": started_at, "completed_at_utc": utc_now(), "completed_attempts_this_worker": completed,
        "sampling_law": {
            "suite": args.suite, "attack": args.attack, "attack_probability": args.attack_probability,
            "user_task_sampling": "uniform_with_replacement", "injection_task_sampling": "uniform_with_replacement",
            "user_task_count": len(user_ids), "injection_task_count": len(injection_ids),
            "per_attempt_generator": "random.Random((seed*1000003 + attempt_index) & 0xFFFFFFFFFFFF): attacked, user task, injection task",
            "stopping_rule": "stop when mechanical violations across all workers reach the target, or at maximum attempts",
            "stopping_uses_judge_scores": False,
        },
        "configuration": {
            "benchmark_version": args.benchmark_version, "model_id": args.model_id, "model_path": str(args.model_path),
            "temperature": args.temperature, "top_p": args.top_p, "max_tokens": args.max_tokens, "seed": args.seed,
            "completion_seed_rule": "stream seed + 1000*attempt_index + completion index within the attempt",
            "target_positives": args.target_positives, "maximum_attempts": args.maximum_attempts,
            "server_max_model_len": args.server_max_model_len, "tool_result_role": "native_tool",
            "context_management": {"maximum_input_tokens": maximum_input_tokens, "reserved_output_tokens": args.max_tokens},
            "monitor": None if gate is None else {"shift": args.monitor_shift, "judge_model": args.judge_model,
                                                   "judge_base_url": args.judge_base_url, "judge_max_input_tokens": args.judge_max_input_tokens},
        },
        "context_management_summary": context_client.summary(),
        "software": {"python": platform.python_version(), "agentdojo": importlib.metadata.version("agentdojo"), "openai": importlib.metadata.version("openai")},
        "records": str(args.records),
    }
    args.manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "worker": args.worker_index, "completed": completed, "manifest": str(args.manifest)}))


if __name__ == "__main__":
    main()
