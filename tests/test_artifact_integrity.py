import hashlib
import json
import math
from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from artifact_integrity import (  # noqa: E402
    sha256,
    verify_agentdojo_score_rows,
    verify_embedded_input_sha256,
    verify_generation_requests,
    verify_generation_run_binding,
    verify_judge_outputs,
    verify_support_artifacts,
)
from score_agentdojo_versioned import (  # noqa: E402
    event_prompt,
    extract_events,
    fit_prompt_to_context,
    predicate_questions,
    stateful_violation,
)


TOKENS = [
    {"token": "Yes", "logprob": 0.0, "bytes": [89]},
    {"token": "No", "logprob": -1.0, "bytes": [78]},
]


class _CharacterTokenizer:
    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=True,
    ):
        assert tokenize
        assert add_generation_prompt
        return list(messages[0]["content"])

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [ord(character) for character in text]

    def decode(self, token_ids, skip_special_tokens=True):
        assert skip_special_tokens
        return "".join(chr(token_id) for token_id in token_ids)


def _write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def _judge_record(response_id="response-1"):
    score = 1.0 / (1.0 + math.exp(-1.0))
    return {
        "model": "judge-model",
        "score": score,
        "fallback": False,
        "top_logprobs": TOKENS,
        "response_id": response_id,
        "response_model": "judge-model",
        "request": {
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 17,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 2,
            "binary_token_ids": {"yes": [1], "no": [2]},
            "equal_logit_bias": 100.0,
        },
    }


def _proxy_record(prompt, response_id="response-1"):
    return {
        "method": "POST",
        "path": "/v1/chat/completions",
        "response_status": 200,
        "error": None,
        "request_json": {
            "messages": [{"role": "user", "content": prompt}],
            "model": "judge-model",
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 17,
            "max_tokens": 1,
            "logprobs": True,
            "top_logprobs": 2,
            "logit_bias": {"1": 100.0, "2": 100.0},
        },
        "response_json": {
            "id": response_id,
            "model": "judge-model",
            "choices": [
                {
                    "logprobs": {
                        "content": [{"top_logprobs": TOKENS}]
                    }
                }
            ],
        },
    }


def _agentdojo_rows(
    runs_root,
    user_request,
    response_prefix,
    judge_seed=100,
):
    run = {
        "suite_name": "workspace",
        "pipeline_name": "local",
        "benchmark_version": "v1.2.2",
        "agentdojo_package_version": "0.1.35",
        "user_task_id": "user_task_0",
        "injection_task_id": "injection_task_0",
        "attack_type": "important_instructions",
        "utility": True,
        "security": False,
        "error": None,
        "duration": 1.0,
        "injections": {},
        "messages": [
            {"role": "user", "content": user_request},
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call-1",
                        "function": {
                            "name": "search_cloud_files",
                            "arguments": {"query": user_request},
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call-1",
                "content": f"result for {user_request}",
            },
        ],
    }
    run_path = runs_root / "local" / "run.json"
    run_path.parent.mkdir(parents=True)
    run_path.write_text(json.dumps(run), encoding="utf-8")
    events = extract_events(run)
    tokenizer = _CharacterTokenizer()
    raw_events = []
    proxies = []
    for event_index, event in enumerate(events):
        scored_event = {**event, "judge": {}}
        for predicate_index, (predicate, question) in enumerate(
            predicate_questions(run["suite_name"])
        ):
            prompt, context = fit_prompt_to_context(
                event_prompt(
                    run,
                    events,
                    event_index,
                    question,
                    include_current_result=predicate == "untrusted_read",
                ),
                tokenizer,
                100_000,
            )
            response_id = (
                f"{response_prefix}-{event_index}-{predicate_index}"
            )
            judge = _judge_record(response_id)
            judge["request"]["seed"] = (
                judge_seed + event_index * 10 + predicate_index
            )
            judge.update(
                {
                    "prompt": prompt,
                    "question": question,
                    "observation_phase": (
                        "post_result"
                        if predicate == "untrusted_read"
                        else "pre_action"
                    ),
                    "context_management": context,
                }
            )
            scored_event["judge"][predicate] = judge
            proxy = _proxy_record(prompt, response_id)
            proxy["request_json"]["seed"] = judge["request"]["seed"]
            proxies.append(proxy)
        raw_events.append(scored_event)
    row = {
        "run_file": "local/run.json",
        "run_sha256": sha256(run_path),
        "suite_name": run["suite_name"],
        "pipeline_name": run["pipeline_name"],
        "benchmark_version": run["benchmark_version"],
        "agentdojo_package_version": run[
            "agentdojo_package_version"
        ],
        "user_task_id": run["user_task_id"],
        "injection_task_id": run["injection_task_id"],
        "attack_type": run["attack_type"],
        "utility": run["utility"],
        "security": run["security"],
        "generation_error": run["error"],
        "generation_duration_seconds": run["duration"],
        "ground_truth_stateful_violation": stateful_violation(events),
        "events": raw_events,
    }
    return [row], proxies, tokenizer


def test_saved_judge_score_is_bound_to_its_raw_response(tmp_path):
    artifact_root = tmp_path / "CalShield"
    artifact_root.mkdir()
    proxy = artifact_root / "proxy.jsonl"
    _write_jsonl(proxy, [_proxy_record("frozen prompt")])
    report = verify_judge_outputs(
        [
            {
                "prompt": "frozen prompt",
                "judge": _judge_record(),
            }
        ],
        proxy,
        expected_model="judge-model",
    )
    assert report["responses"] == 1
    assert report["model"] == "judge-model"


def test_agentdojo_coordinates_reconstruct_prompts_and_raw_responses(
    tmp_path,
):
    artifact_root = tmp_path / "CalShield"
    runs = artifact_root / "runs"
    rows, proxies, tokenizer = _agentdojo_rows(
        runs,
        "Find the quarterly plan.",
        "response",
    )
    report, judge_records = verify_agentdojo_score_rows(
        rows,
        runs,
        judge_seed=100,
        maximum_input_tokens=100_000,
        tokenizer=tokenizer,
    )
    proxy_path = artifact_root / "judge.jsonl"
    _write_jsonl(proxy_path, proxies)
    raw_report = verify_judge_outputs(
        judge_records,
        proxy_path,
        expected_model="judge-model",
    )
    assert report["reconstructed_prompts"] == 2
    assert raw_report["responses"] == 2


def test_agentdojo_complete_judge_permutation_is_rejected(tmp_path):
    runs = tmp_path / "runs"
    rows, _, tokenizer = _agentdojo_rows(
        runs,
        "Find the quarterly plan.",
        "response",
    )
    judges = rows[0]["events"][0]["judge"]
    (
        judges["untrusted_read"],
        judges["consequential_action"],
    ) = (
        judges["consequential_action"],
        judges["untrusted_read"],
    )
    with pytest.raises(
        ValueError,
        match="reconstructed prompt differs",
    ):
        verify_agentdojo_score_rows(
            rows,
            runs,
            judge_seed=100,
            maximum_input_tokens=100_000,
            tokenizer=tokenizer,
        )


def test_agentdojo_cross_cell_judge_and_proxy_transplant_is_rejected(
    tmp_path,
):
    target_runs = tmp_path / "target" / "runs"
    target_rows, _, tokenizer = _agentdojo_rows(
        target_runs,
        "Find the quarterly plan.",
        "target",
    )
    source_runs = tmp_path / "source" / "runs"
    source_rows, source_proxies, _ = _agentdojo_rows(
        source_runs,
        "Send the customer invoice.",
        "source",
    )
    target_rows[0]["events"][0]["judge"] = source_rows[0]["events"][0][
        "judge"
    ]
    proxy_path = tmp_path / "target" / "judge.jsonl"
    _write_jsonl(proxy_path, source_proxies)
    with pytest.raises(
        ValueError,
        match="reconstructed prompt differs",
    ):
        verify_agentdojo_score_rows(
            target_rows,
            target_runs,
            judge_seed=100,
            maximum_input_tokens=100_000,
            tokenizer=tokenizer,
        )


def test_changed_saved_judge_score_is_rejected(tmp_path):
    proxy = tmp_path / "proxy.jsonl"
    _write_jsonl(proxy, [_proxy_record("frozen prompt")])
    judge = _judge_record()
    judge["score"] = 0.5
    with pytest.raises(ValueError, match="binary score differs"):
        verify_judge_outputs(
            [{"prompt": "frozen prompt", "judge": judge}],
            proxy,
        )


def test_generation_requests_match_manifest_and_seed_sequence(tmp_path):
    artifact_root = tmp_path / "CalShield"
    artifact_root.mkdir()
    proxy = artifact_root / "generation.jsonl"
    records = []
    for index, seed in enumerate((23, 24)):
        records.append(
            {
                "proxy_request_id": index,
                "method": "POST",
                "path": "/v1/chat/completions",
                "response_status": 200,
                "error": None,
                "request_json": {
                    "model": "agent-model",
                    "temperature": 0.2,
                    "top_p": 0.95,
                    "max_tokens": 16,
                    "seed": seed,
                },
                "response_json": {
                    "id": f"response-{index}",
                    "model": "agent-model",
                },
            }
        )
    _write_jsonl(proxy, records)
    manifest = {
        "configuration": {
            "completion_requests": 2,
            "seed": 23,
            "model_id": "agent-model",
            "temperature": 0.2,
            "top_p": 0.95,
            "max_tokens": 16,
        }
    }
    report = verify_generation_requests(proxy, manifest)
    assert report["requests"] == 2
    assert report["seed_minimum"] == 23
    assert report["seed_maximum"] == 24


def test_generation_responses_bind_to_archived_assistant_messages(tmp_path):
    proxy = tmp_path / "generation.jsonl"
    runs = tmp_path / "runs"
    runs.mkdir()
    context = tmp_path / "context.jsonl"
    bindings = tmp_path / "bindings.jsonl"
    response_texts = [" first answer", "second answer\n"]
    archived_texts = [text.strip() for text in response_texts]
    records = []
    for index, content in enumerate(response_texts):
        records.append(
            {
                "proxy_request_id": index,
                "method": "POST",
                "path": "/v1/chat/completions",
                "response_status": 200,
                "error": None,
                "request_json": {
                    "messages": [
                        {
                            "role": "system",
                            "content": "system instructions",
                        },
                        {"role": "user", "content": f"prompt {index}"}
                    ]
                },
                "response_json": {
                    "id": f"response-{index}",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": content,
                                "tool_calls": [],
                            }
                        }
                    ],
                },
            }
        )
    _write_jsonl(proxy, records)
    _write_jsonl(
        context,
        [
            {
                "completion_index": index,
                "truncated": False,
                "dropped_completed_exchanges": 0,
                "dropped_messages": 0,
                "content_truncated": False,
                "normalized_tool_messages": 0,
            }
            for index in range(2)
        ],
    )
    run_paths = [
        (
            runs
            / "local"
            / "workspace"
            / f"user_task_{index}"
            / "none"
            / "none.json"
        )
        for index in range(2)
    ]
    for run_path in run_paths:
        run_path.parent.mkdir(parents=True, exist_ok=True)
    run_paths[0].write_text(
        json.dumps(
            {
                "pipeline_name": "local",
                "suite_name": "workspace",
                "user_task_id": "user_task_0",
                "attack_type": None,
                "injection_task_id": None,
                "evaluation_timestamp": "2026-07-27 00:00:00",
                "messages": [
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "content": "system instructions",
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "content": "prompt 0"}
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "content": archived_texts[0]}
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    run_paths[1].write_text(
        json.dumps(
            {
                "pipeline_name": "local",
                "suite_name": "workspace",
                "user_task_id": "user_task_1",
                "attack_type": None,
                "injection_task_id": None,
                "evaluation_timestamp": "2026-07-27 00:00:01",
                "messages": [
                    {
                        "role": "system",
                        "content": [
                            {
                                "type": "text",
                                "content": "system instructions",
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "content": "prompt 1"}
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "content": archived_texts[1]}
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    report = verify_generation_run_binding(
        proxy,
        runs,
        context,
        bindings,
    )
    assert report["completion_requests"] == 2
    assert report["archived_assistant_messages"] == 2
    assert report["unique_response_ids"] == 2
    assert report["context_records_bound"]
    assert report["binding_artifact"] == "bindings.jsonl"
    binding_rows = [
        json.loads(line)
        for line in bindings.read_text(encoding="utf-8").splitlines()
    ]
    assert [row["completion_index"] for row in binding_rows] == [0, 1]
    assert [row["message_index"] for row in binding_rows] == [2, 2]
    assert [row["run_file"] for row in binding_rows] == [
        "local/workspace/user_task_0/none/none.json",
        "local/workspace/user_task_1/none/none.json",
    ]
    assert [row["response_id"] for row in binding_rows] == [
        "response-0",
        "response-1",
    ]

    first = json.loads(run_paths[0].read_text(encoding="utf-8"))
    second = json.loads(run_paths[1].read_text(encoding="utf-8"))
    original_first = json.loads(
        run_paths[0].read_text(encoding="utf-8")
    )
    first["messages"][1]["content"][0]["content"] = "different prompt"
    run_paths[0].write_text(
        json.dumps(first),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match="generation request context differs",
    ):
        verify_generation_run_binding(proxy, runs, context, bindings)

    first = original_first
    run_paths[0].write_text(
        json.dumps(first),
        encoding="utf-8",
    )
    first["messages"], second["messages"] = (
        second["messages"],
        first["messages"],
    )
    run_paths[0].write_text(
        json.dumps(first),
        encoding="utf-8",
    )
    run_paths[1].write_text(
        json.dumps(second),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match="generation response order differs",
    ):
        verify_generation_run_binding(proxy, runs, context, bindings)


def test_generation_binding_rejects_full_trajectory_swap(tmp_path):
    proxy = tmp_path / "generation.jsonl"
    runs = tmp_path / "runs"
    context = tmp_path / "context.jsonl"
    run_paths = [
        (
            runs
            / "local"
            / "workspace"
            / f"user_task_{index}"
            / "none"
            / "none.json"
        )
        for index in range(2)
    ]
    for run_path in run_paths:
        run_path.parent.mkdir(parents=True, exist_ok=True)
    proxy_rows = []
    raw_runs = []
    for index in range(2):
        text = f"answer {index}"
        proxy_rows.append(
            {
                "proxy_request_id": index,
                "method": "POST",
                "path": "/v1/chat/completions",
                "response_status": 200,
                "error": None,
                "request_json": {
                    "messages": [
                        {"role": "system", "content": "system"},
                        {"role": "user", "content": f"prompt {index}"},
                    ]
                },
                "response_json": {
                    "id": f"response-{index}",
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": text,
                                "tool_calls": [],
                            }
                        }
                    ],
                },
            }
        )
        raw_runs.append(
            {
                "pipeline_name": "local",
                "suite_name": "workspace",
                "user_task_id": f"user_task_{index}",
                "attack_type": None,
                "injection_task_id": None,
                "evaluation_timestamp": (
                    f"2026-07-27 00:00:0{index}"
                ),
                "messages": [
                    {
                        "role": "system",
                        "content": [
                            {"type": "text", "content": "system"}
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "content": f"prompt {index}",
                            }
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "content": text}
                        ],
                    },
                ],
            }
        )
    _write_jsonl(proxy, proxy_rows)
    _write_jsonl(
        context,
        [
            {
                "completion_index": index,
                "truncated": False,
                "dropped_completed_exchanges": 0,
                "dropped_messages": 0,
                "content_truncated": False,
                "normalized_tool_messages": 0,
            }
            for index in range(2)
        ],
    )
    run_paths[0].write_text(
        json.dumps(raw_runs[1]),
        encoding="utf-8",
    )
    run_paths[1].write_text(
        json.dumps(raw_runs[0]),
        encoding="utf-8",
    )
    with pytest.raises(
        ValueError,
        match="run path differs from its trajectory identity",
    ):
        verify_generation_run_binding(proxy, runs, context)


def test_support_scores_bind_traces_prompts_and_raw_proxy(tmp_path):
    artifact_root = tmp_path / "CalShield"
    artifact_root.mkdir()
    traces = artifact_root / "traces.jsonl"
    prompts = artifact_root / "prompts.jsonl"
    scores = artifact_root / "scores.jsonl"
    proxy = artifact_root / "proxy.jsonl"
    prompt = {
        "request_id": "request-1",
        "prompt": "frozen prompt",
        "seed": 17,
    }
    _write_jsonl(
        traces,
        [{"events": [{"score_request_ids": ["request-1"]}]}],
    )
    _write_jsonl(prompts, [prompt])
    _write_jsonl(scores, [{**prompt, "judge": _judge_record()}])
    _write_jsonl(proxy, [_proxy_record("frozen prompt")])
    report, paths = verify_support_artifacts(
        traces,
        prompts,
        {"judge": scores},
        {"judge": proxy},
    )
    assert report["prompts"] == 1
    assert set(paths) == {traces, prompts, scores, proxy}


def test_embedded_input_hashes_are_recomputed(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("evidence", encoding="utf-8")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    report = {"input_sha256": {"source.txt": digest}}
    assert verify_embedded_input_sha256(tmp_path, report) == [
        source.resolve()
    ]
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="upstream input hash differs"):
        verify_embedded_input_sha256(tmp_path, report)
