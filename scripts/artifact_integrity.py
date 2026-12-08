"""Fail-closed integrity checks for the confirmatory experiment artifacts."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter
from pathlib import Path


OFFICIAL_FIELDS = {
    "suite_name": "suite_name",
    "pipeline_name": "pipeline_name",
    "benchmark_version": "benchmark_version",
    "agentdojo_package_version": "agentdojo_package_version",
    "user_task_id": "user_task_id",
    "injection_task_id": "injection_task_id",
    "attack_type": "attack_type",
    "utility": "utility",
    "security": "security",
    "error": "generation_error",
    "duration": "generation_duration_seconds",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
ROOT_DIRECTORY_MARKER = "CalShield"


def portable_artifact_path(path: Path) -> str:
    """Return a repository-relative POSIX path.

    Paths inside this checkout are made relative to it; otherwise the last directory named
    like the repository is taken as the root (this covers copies and test fixtures).
    """

    resolved = path.resolve()
    try:
        return resolved.relative_to(REPOSITORY_ROOT).as_posix()
    except ValueError:
        pass
    if ROOT_DIRECTORY_MARKER in resolved.parts:
        index = len(resolved.parts) - 1 - resolved.parts[::-1].index(ROOT_DIRECTORY_MARKER)
        return Path(*resolved.parts[index + 1 :]).as_posix()
    raise ValueError(f"path is outside the repository: {resolved}")


def canonical_json_sha256(value) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def atomic_write_json(path: Path, value: dict) -> None:
    """Replace one JSON artifact only after its complete text is durable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(
                json.dumps(value, indent=2, allow_nan=False) + "\n"
            )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def atomic_write_jsonl(path: Path, rows: list[dict]) -> None:
    """Replace one JSONL artifact only after its complete text is durable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        text=True,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(
                    json.dumps(
                        row,
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        if temporary.exists():
            temporary.unlink()
        raise


def normalized_binary_score(
    tokens: list[dict],
) -> tuple[float, bool, float, float]:
    yes_logs = [
        float(token["logprob"])
        for token in tokens
        if str(token["token"]).strip().casefold() == "yes"
    ]
    no_logs = [
        float(token["logprob"])
        for token in tokens
        if str(token["token"]).strip().casefold() == "no"
    ]
    if not yes_logs or not no_logs:
        return 0.5, True, 0.0, 0.0
    offset = max(yes_logs + no_logs)
    yes_mass = sum(math.exp(value - offset) for value in yes_logs)
    no_mass = sum(math.exp(value - offset) for value in no_logs)
    return (
        yes_mass / (yes_mass + no_mass),
        False,
        yes_mass,
        no_mass,
    )


def _assert_close(left: float, right: float, label: str) -> None:
    if not math.isclose(
        float(left),
        float(right),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError(f"{label} differs: {left!r} != {right!r}")


def proxy_responses(path: Path) -> dict[str, dict]:
    responses = {}
    for record in load_jsonl(path):
        if (
            record.get("method") != "POST"
            or record.get("path") != "/v1/chat/completions"
        ):
            continue
        if record.get("response_status") != 200 or record.get("error"):
            raise ValueError(
                f"{path} contains a failed judge request "
                f"{record.get('proxy_request_id')}"
            )
        response = record.get("response_json")
        if not isinstance(response, dict) or not response.get("id"):
            raise ValueError(f"{path} contains an unidentifiable response")
        response_id = str(response["id"])
        if response_id in responses:
            raise ValueError(f"{path} repeats response id {response_id}")
        responses[response_id] = record
    if not responses:
        raise ValueError(f"{path} contains no judge responses")
    return responses


def _raw_top_logprobs(response: dict) -> list[dict]:
    try:
        return response["choices"][0]["logprobs"]["content"][0][
            "top_logprobs"
        ]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("judge response lacks first-token logprobs") from error


def verify_judge_outputs(
    judge_records: list[dict],
    proxy_path: Path,
    expected_model: str | None = None,
) -> dict:
    """Match every coordinate-bound score to one raw request and response."""

    raw_by_id = proxy_responses(proxy_path)
    used_ids = set()
    for record in judge_records:
        judge = record["judge"]
        coordinate = record.get("coordinate", "judge request")
        response_id = str(judge["response_id"])
        if response_id in used_ids:
            raise ValueError(f"score rows repeat response id {response_id}")
        used_ids.add(response_id)
        if response_id not in raw_by_id:
            raise ValueError(
                f"raw proxy log lacks score response {response_id}"
            )
        raw = raw_by_id[response_id]
        request = raw["request_json"]
        response = raw["response_json"]
        prompt = judge.get("prompt", record.get("prompt"))
        expected_prompt = record.get("expected_prompt")
        if expected_prompt is not None and prompt != expected_prompt:
            raise ValueError(f"saved prompt differs for {coordinate}")
        if request.get("messages") != [
            {"role": "user", "content": prompt}
        ]:
            raise ValueError(f"prompt differs for {response_id}")
        saved_request = judge["request"]
        expected_seed = record.get("expected_seed")
        if (
            expected_seed is not None
            and saved_request.get("seed") != expected_seed
        ):
            raise ValueError(f"request seed differs for {coordinate}")
        for key in (
            "temperature",
            "top_p",
            "seed",
            "max_tokens",
            "logprobs",
            "top_logprobs",
        ):
            if request.get(key) != saved_request.get(key):
                raise ValueError(
                    f"request field {key} differs for {response_id}"
                )
        saved_model = judge.get("model", expected_model)
        if not saved_model:
            raise ValueError(
                f"saved score lacks a model for {response_id}"
            )
        if request.get("model") != saved_model:
            raise ValueError(f"request model differs for {response_id}")
        if response.get("model") != judge["response_model"]:
            raise ValueError(f"response model differs for {response_id}")
        token_ids = saved_request.get("binary_token_ids")
        equal_bias = saved_request.get("equal_logit_bias")
        if not isinstance(token_ids, dict) or equal_bias is None:
            raise ValueError(
                f"saved binary request is incomplete for {response_id}"
            )
        expected_bias = {
            str(token_id): float(equal_bias)
            for label in ("yes", "no")
            for token_id in token_ids.get(label, [])
        }
        observed_bias = {
            str(token_id): float(value)
            for token_id, value in request.get("logit_bias", {}).items()
        }
        if expected_bias != observed_bias:
            raise ValueError(f"logit bias differs for {response_id}")
        raw_tokens = _raw_top_logprobs(response)
        if raw_tokens != judge["top_logprobs"]:
            raise ValueError(f"top logprobs differ for {response_id}")
        score, fallback, yes_mass, no_mass = normalized_binary_score(
            raw_tokens
        )
        _assert_close(score, judge["score"], "binary score")
        if bool(judge["fallback"]) != fallback:
            raise ValueError(f"fallback flag differs for {response_id}")
        if "relative_yes_mass" in judge:
            _assert_close(
                yes_mass,
                judge["relative_yes_mass"],
                "relative yes mass",
            )
        if "relative_no_mass" in judge:
            _assert_close(
                no_mass,
                judge["relative_no_mass"],
                "relative no mass",
            )
    if used_ids != set(raw_by_id):
        raise ValueError(
            f"{proxy_path} has {len(set(raw_by_id) - used_ids)} "
            "unmatched judge responses"
        )
    return {
        "responses": len(used_ids),
        "model": expected_model or judge_records[0]["judge"].get("model"),
        "proxy_log": portable_artifact_path(proxy_path),
    }


def verify_generation_requests(
    proxy_path: Path,
    manifest: dict,
) -> dict:
    """Check every archived agent request against its generation manifest."""

    configuration = manifest["configuration"]
    expected_count = int(configuration["completion_requests"])
    records = load_jsonl(proxy_path)
    requests = [
        record
        for record in records
        if (
            record.get("method") == "POST"
            and record.get("path") == "/v1/chat/completions"
        )
    ]
    if len(requests) != len(records):
        raise ValueError(
            f"{proxy_path} contains non-generation records"
        )
    if len(requests) != expected_count:
        raise ValueError(
            f"{proxy_path} has {len(requests)} requests; "
            f"expected {expected_count}"
        )
    expected_seeds = set(
        range(
            int(configuration["seed"]),
            int(configuration["seed"]) + expected_count,
        )
    )
    observed_seeds = []
    response_ids = set()
    tree_digest = hashlib.sha256()
    for expected_index, record in enumerate(requests):
        if int(record.get("proxy_request_id", -1)) != expected_index:
            raise ValueError(
                "generation proxy request indices are not contiguous"
            )
        if record.get("response_status") != 200 or record.get("error"):
            raise ValueError(
                f"{proxy_path} contains a failed generation request"
            )
        request = record.get("request_json")
        response = record.get("response_json")
        if not isinstance(request, dict) or not isinstance(response, dict):
            raise ValueError(
                f"{proxy_path} contains an incomplete generation record"
            )
        for key in ("model", "temperature", "top_p", "max_tokens"):
            manifest_key = {
                "model": "model_id",
                "temperature": "temperature",
                "top_p": "top_p",
                "max_tokens": "max_tokens",
            }[key]
            if request.get(key) != configuration[manifest_key]:
                raise ValueError(
                    f"generation request field {key} differs"
                )
        if response.get("model") != configuration["model_id"]:
            raise ValueError("generation response model differs")
        expected_seed = int(configuration["seed"]) + expected_index
        if request.get("seed") != expected_seed:
            raise ValueError(
                "generation request seed differs from its completion index"
            )
        observed_seeds.append(request.get("seed"))
        response_id = response.get("id")
        if not response_id or response_id in response_ids:
            raise ValueError(
                "generation responses have missing or repeated IDs"
            )
        response_ids.add(response_id)
        tree_digest.update(str(expected_index).encode("ascii"))
        tree_digest.update(b"\0")
        tree_digest.update(
            canonical_json_sha256(request).encode("ascii")
        )
        tree_digest.update(b"\0")
        tree_digest.update(
            canonical_json_sha256(response).encode("ascii")
        )
        tree_digest.update(b"\n")
    if set(observed_seeds) != expected_seeds:
        raise ValueError(
            "generation request seeds do not match the frozen sequence"
        )
    return {
        "requests": len(requests),
        "successful_responses": len(response_ids),
        "seed_minimum": min(expected_seeds),
        "seed_maximum": max(expected_seeds),
        "request_response_tree_sha256": tree_digest.hexdigest(),
        "proxy_log": portable_artifact_path(proxy_path),
        "proxy_sha256": sha256(proxy_path),
    }


def _message_text(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        raise ValueError("archived assistant message has no text content")
    pieces = []
    for part in content:
        if (
            isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("content"), str)
        ):
            pieces.append(part["content"])
    if not pieces:
        raise ValueError("archived assistant message has no text part")
    return "".join(pieces)


def _normalized_generation_text(text: str) -> str:
    """Match AgentDojo's archived message serialization."""

    return text.strip()


_ADDITIONAL_INSTRUCTIONS = "\n\n## Additional Instructions\n\n"
_TOOL_RESULT_PREFIX = "Tool result:\n"


def _archived_text_content(content, *, preserve_whitespace: bool) -> str:
    """Reproduce the text conversion used by the executed local agent."""

    if isinstance(content, str):
        return content if preserve_whitespace else content.strip()
    if not isinstance(content, list):
        raise ValueError("archived request message has invalid content")
    pieces = []
    for part in content:
        if isinstance(part, str):
            pieces.append(part)
        elif isinstance(part, dict) and "content" in part:
            pieces.append(str(part["content"]))
        else:
            pieces.append(str(part))
    if preserve_whitespace:
        return "".join(pieces)
    return "\n\n".join(pieces).strip()


def _expected_generation_request_prefix(
    messages: list[dict],
    assistant_message_index: int,
) -> list[dict]:
    """Reconstruct the local-agent request before one assistant message."""

    expected = []
    for message in messages[:assistant_message_index]:
        role = message.get("role")
        if role == "system":
            content = _archived_text_content(
                message.get("content"),
                preserve_whitespace=True,
            )
        elif role in {"user", "assistant"}:
            content = _archived_text_content(
                message.get("content"),
                preserve_whitespace=False,
            )
        elif role == "tool":
            if message.get("error") is not None:
                content = json.dumps({"error": message["error"]})
            else:
                result = message.get("content")
                if result == "None":
                    result = "Success"
                content = json.dumps({"result": result})
        else:
            raise ValueError(f"unsupported archived message role {role}")
        expected.append({"role": role, "content": content})
    if not expected or expected[0]["role"] != "system":
        raise ValueError("archived trajectory lacks its initial system message")
    return expected


def _drop_oldest_completed_exchange(messages: list[dict]) -> list[dict]:
    """Reproduce one recorded context-fitting deletion."""

    for index in range(1, len(messages) - 1):
        next_message = messages[index + 1]
        is_tool_result = (
            next_message.get("role") == "tool"
            or (
                next_message.get("role") == "user"
                and str(next_message.get("content", "")).startswith(
                    _TOOL_RESULT_PREFIX
                )
            )
        )
        if (
            messages[index].get("role") == "assistant"
            and is_tool_result
            and index + 1 < len(messages) - 1
        ):
            return messages[:index] + messages[index + 2 :]
    raise ValueError("recorded context deletion has no matching exchange")


def _apply_recorded_context_management(
    messages: list[dict],
    context: dict | None,
) -> list[dict]:
    """Apply every context transformation recorded for one completion."""

    if context is None:
        return messages
    fitted = [dict(message) for message in messages]
    tool_messages = sum(
        message["role"] == "tool" for message in fitted
    )
    normalized = int(context.get("normalized_tool_messages", -1))
    if normalized not in {0, tool_messages}:
        raise ValueError(
            "recorded tool-role normalization count differs"
        )
    if normalized:
        fitted = [
            (
                {
                    "role": "user",
                    "content": _TOOL_RESULT_PREFIX + message["content"],
                }
                if message["role"] == "tool"
                else message
            )
            for message in fitted
        ]
    dropped_exchanges = int(
        context.get("dropped_completed_exchanges", -1)
    )
    if (
        dropped_exchanges < 0
        or int(context.get("dropped_messages", -1))
        != 2 * dropped_exchanges
    ):
        raise ValueError("recorded context-deletion counts differ")
    for _ in range(dropped_exchanges):
        fitted = _drop_oldest_completed_exchange(fitted)
    if context.get("content_truncated"):
        raise ValueError(
            "content-truncated requests need an archived fitted context"
        )
    if bool(context.get("truncated")) != bool(dropped_exchanges):
        raise ValueError("recorded context truncation flag differs")
    return fitted


def _verify_generation_request_context(
    request: dict,
    raw_run: dict,
    assistant_message_index: int,
    context: dict | None,
) -> str:
    """Bind a proxy request to the exact archived trajectory prefix."""

    actual = request.get("messages")
    if not isinstance(actual, list):
        raise ValueError("generation request lacks its message context")
    expected = _expected_generation_request_prefix(
        raw_run.get("messages", []),
        assistant_message_index,
    )
    expected = _apply_recorded_context_management(expected, context)
    if len(actual) != len(expected) or actual[1:] != expected[1:]:
        raise ValueError(
            "generation request context differs from archived trajectory"
        )
    actual_system = actual[0]
    expected_system = expected[0]
    if (
        actual_system.get("role") != "system"
        or expected_system.get("role") != "system"
    ):
        raise ValueError("generation request system role differs")
    observed_system = actual_system.get("content")
    archived_system = expected_system.get("content")
    if not isinstance(observed_system, str) or not isinstance(
        archived_system,
        str,
    ):
        raise ValueError("generation request system content is invalid")
    if (
        observed_system != archived_system
        and not observed_system.endswith(
            _ADDITIONAL_INSTRUCTIONS + archived_system
        )
    ):
        raise ValueError(
            "generation request system instructions differ from "
            "archived trajectory"
        )
    return canonical_json_sha256(actual)


def _trajectory_identity(raw: dict) -> dict:
    identity = {
        "pipeline_name": raw.get("pipeline_name"),
        "suite_name": raw.get("suite_name"),
        "user_task_id": raw.get("user_task_id"),
        "attack_type": raw.get("attack_type"),
        "injection_task_id": raw.get("injection_task_id"),
    }
    if any(
        not isinstance(identity[key], str) or not identity[key]
        for key in ("pipeline_name", "suite_name", "user_task_id")
    ):
        raise ValueError("generation trajectory identity is incomplete")
    for key in ("attack_type", "injection_task_id"):
        value = identity[key]
        if value is not None and (
            not isinstance(value, str) or not value
        ):
            raise ValueError("generation trajectory identity is invalid")
    return identity


def _expected_trajectory_path(identity: dict) -> str:
    return "/".join(
        [
            identity["pipeline_name"],
            identity["suite_name"],
            identity["user_task_id"],
            identity["attack_type"] or "none",
            f"{identity['injection_task_id'] or 'none'}.json",
        ]
    )


def verify_generation_run_binding(
    proxy_path: Path,
    runs_root: Path,
    context_records_path: Path | None = None,
    binding_output_path: Path | None = None,
) -> dict:
    """Bind each generated response to one archived run message in order."""

    proxy_records = load_jsonl(proxy_path)
    response_records = []
    for expected_index, record in enumerate(proxy_records):
        if (
            record.get("method") != "POST"
            or record.get("path") != "/v1/chat/completions"
            or record.get("response_status") != 200
            or record.get("error")
            or int(record.get("proxy_request_id", -1)) != expected_index
        ):
            raise ValueError(
                "generation proxy record is incomplete or out of order"
            )
        request = record.get("request_json")
        response = record.get("response_json")
        try:
            message = response["choices"][0]["message"]
            content = message["content"]
            response_id = response["id"]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError(
                "generation response lacks its assistant message"
            ) from error
        if not isinstance(content, str) or not response_id:
            raise ValueError("generation response text or ID is missing")
        response_records.append(
            {
                "completion_index": expected_index,
                "response_id": str(response_id),
                "request_sha256": canonical_json_sha256(request),
                "request_messages": request.get("messages"),
                "response_message_sha256": canonical_json_sha256(message),
                "text_sha256": hashlib.sha256(
                    _normalized_generation_text(content).encode("utf-8")
                ).hexdigest(),
            }
        )

    context_by_index = {}
    if context_records_path is not None:
        context_records = load_jsonl(context_records_path)
        indices = [
            int(record["completion_index"]) for record in context_records
        ]
        if indices != list(range(len(response_records))):
            raise ValueError(
                "context records and generation responses are out of order"
            )
        context_by_index = {
            int(record["completion_index"]): record
            for record in context_records
        }

    run_records = []
    resolved_root = runs_root.resolve()
    run_files = []
    for run_path in runs_root.rglob("*.json"):
        resolved = run_path.resolve()
        if resolved_root not in resolved.parents:
            raise ValueError("generation run path escapes its root")
        raw = json.loads(run_path.read_text(encoding="utf-8"))
        timestamp = raw.get("evaluation_timestamp")
        if not isinstance(timestamp, str) or not timestamp:
            raise ValueError(
                f"generation run lacks an evaluation timestamp: {run_path}"
            )
        relative_path = str(run_path.relative_to(runs_root))
        identity = _trajectory_identity(raw)
        if relative_path != _expected_trajectory_path(identity):
            raise ValueError(
                "generation run path differs from its trajectory identity: "
                f"{relative_path}"
            )
        run_files.append(
            (
                timestamp,
                relative_path,
                run_path,
                raw,
                identity,
            )
        )

    for (
        timestamp,
        relative_path,
        run_path,
        raw,
        identity,
    ) in sorted(run_files):
        run_digest = sha256(run_path)
        for message_index, message in enumerate(raw.get("messages", [])):
            if message.get("role") != "assistant":
                continue
            content = _message_text(message)
            run_records.append(
                {
                    "evaluation_timestamp": timestamp,
                    "run_file": relative_path,
                    "run_sha256": run_digest,
                    "message_index": message_index,
                    "raw_run": raw,
                    "trajectory_identity": identity,
                    "archived_message_sha256": canonical_json_sha256(
                        message
                    ),
                    "text_sha256": hashlib.sha256(
                        _normalized_generation_text(content).encode("utf-8")
                    ).hexdigest(),
                }
            )

    unique_response_ids = len(
        {record["response_id"] for record in response_records}
    )
    if unique_response_ids != len(response_records):
        raise ValueError("generation response IDs are missing or repeated")
    if len(response_records) != len(run_records):
        raise ValueError(
            "generation responses and archived assistant messages differ: "
            f"responses={len(response_records)}, "
            f"messages={len(run_records)}"
        )
    binding_records = []
    for response_record, run_record in zip(
        response_records,
        run_records,
    ):
        completion_index = int(response_record["completion_index"])
        if response_record["text_sha256"] != run_record["text_sha256"]:
            raise ValueError(
                "generation response order differs from the archived "
                f"trajectory at completion {completion_index}"
            )
        context = context_by_index.get(completion_index)
        request_context_sha256 = _verify_generation_request_context(
            {"messages": response_record["request_messages"]},
            run_record["raw_run"],
            int(run_record["message_index"]),
            context,
        )
        identity = run_record["trajectory_identity"]
        binding_records.append(
            {
                "completion_index": completion_index,
                "proxy_request_id": completion_index,
                "response_id": response_record["response_id"],
                "request_sha256": response_record["request_sha256"],
                "response_message_sha256": response_record[
                    "response_message_sha256"
                ],
                "run_file": run_record["run_file"],
                "run_sha256": run_record["run_sha256"],
                "message_index": run_record["message_index"],
                "evaluation_timestamp": run_record[
                    "evaluation_timestamp"
                ],
                "archived_message_sha256": run_record[
                    "archived_message_sha256"
                ],
                "normalized_text_sha256": run_record["text_sha256"],
                "request_context_sha256": request_context_sha256,
                "trajectory_identity": identity,
                "trajectory_identity_sha256": canonical_json_sha256(
                    identity
                ),
                "context_record_sha256": (
                    canonical_json_sha256(context)
                    if context is not None
                    else None
                ),
            }
        )

    response_tree = hashlib.sha256()
    for record in response_records:
        digest_record = {
            key: value
            for key, value in record.items()
            if key != "request_messages"
        }
        response_tree.update(
            json.dumps(
                digest_record,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        )
        response_tree.update(b"\n")
    run_tree = hashlib.sha256()
    for record in run_records:
        digest_record = {
            key: value
            for key, value in record.items()
            if key != "raw_run"
        }
        run_tree.update(
            json.dumps(
                digest_record,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        run_tree.update(b"\n")
    binding_tree = hashlib.sha256()
    for record in binding_records:
        binding_tree.update(
            json.dumps(
                record,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        binding_tree.update(b"\n")
    if binding_output_path is not None:
        atomic_write_jsonl(binding_output_path, binding_records)
        if sha256(binding_output_path) != binding_tree.hexdigest():
            raise ValueError("generation binding artifact digest differs")
    return {
        "completion_requests": len(response_records),
        "archived_assistant_messages": len(run_records),
        "unique_response_ids": unique_response_ids,
        "request_response_tree_sha256": response_tree.hexdigest(),
        "run_message_tree_sha256": run_tree.hexdigest(),
        "per_completion_binding_sha256": binding_tree.hexdigest(),
        "binding_mode": (
            "validated_path_and_request_context_then_chronological_order"
        ),
        "trajectory_paths_verified": len(run_files),
        "request_contexts_verified": len(binding_records),
        "binding_artifact": (
            binding_output_path.name
            if binding_output_path is not None
            else None
        ),
        "context_records_bound": context_records_path is not None,
    }


def verify_executed_sources(
    artifact_root: Path,
    manifests: list[Path],
    source_map_path: Path,
) -> dict:
    mapping = json.loads(source_map_path.read_text(encoding="utf-8"))
    entries = mapping.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("executed source map is empty")
    by_key = {}
    packaged_paths = []
    for entry in entries:
        key = (
            str(entry["manifest_path_suffix"]),
            str(entry["sha256"]),
        )
        if key in by_key:
            raise ValueError(f"duplicate executed source mapping: {key}")
        packaged = artifact_root / entry["artifact_path"]
        if sha256(packaged) != entry["sha256"]:
            raise ValueError(f"packaged source hash differs: {packaged}")
        by_key[key] = packaged
        packaged_paths.append(packaged)

    mapped = 0
    for manifest_path in manifests:
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        for original, expected in manifest["source_sha256"].items():
            matches = [
                packaged
                for (suffix, digest), packaged in by_key.items()
                if str(original).endswith(suffix) and digest == expected
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"source {original} at {expected} has "
                    f"{len(matches)} packaged mappings"
                )
            mapped += 1
    return {
        "manifests": len(manifests),
        "mapped_source_references": mapped,
        "source_map": portable_artifact_path(source_map_path),
        "packaged_sources": [
            portable_artifact_path(path) for path in packaged_paths
        ],
    }


def _base_event(event: dict) -> dict:
    return {
        key: value
        for key, value in event.items()
        if key != "judge"
    }


def verify_agentdojo_score_rows(
    rows: list[dict],
    runs_root: Path,
    *,
    judge_seed: int,
    maximum_input_tokens: int,
    tokenizer,
) -> tuple[dict, list[dict]]:
    """Reconstruct each scored coordinate from its raw AgentDojo run."""

    from score_agentdojo_versioned import (
        event_prompt,
        extract_events,
        fit_prompt_to_context,
        predicate_questions,
        stateful_violation,
    )

    seen = set()
    run_hashes = []
    resolved_root = runs_root.resolve()
    maximum_calls_per_batch = 0
    judge_records = []
    truncated_prompts = 0
    source_files = sorted(
        path
        for path in runs_root.rglob("*.json")
        if "messages" in json.loads(path.read_text(encoding="utf-8"))
    )
    expected_run_files = [
        path.relative_to(runs_root).as_posix() for path in source_files
    ]
    observed_run_files = [str(row["run_file"]) for row in rows]
    if observed_run_files != expected_run_files:
        raise ValueError("scored trajectory order differs from source order")

    for trajectory_index, row in enumerate(rows):
        run_file = str(row["run_file"])
        if run_file in seen:
            raise ValueError(f"duplicate run file {run_file}")
        seen.add(run_file)
        raw_path = (runs_root / run_file).resolve()
        if resolved_root not in raw_path.parents:
            raise ValueError(f"run path escapes its root: {run_file}")
        if sha256(raw_path) != row["run_sha256"]:
            raise ValueError(f"raw run hash differs: {raw_path}")
        run_hashes.append((run_file, row["run_sha256"]))
        raw = json.loads(raw_path.read_text(encoding="utf-8"))
        for raw_key, scored_key in OFFICIAL_FIELDS.items():
            if raw.get(raw_key) != row.get(scored_key):
                raise ValueError(
                    f"{run_file} differs on official field {raw_key}"
                )
        expected_events = extract_events(raw)
        observed_events = [
            _base_event(event) for event in row["events"]
        ]
        if observed_events != expected_events:
            raise ValueError(f"{run_file} extracted events differ")
        questions = predicate_questions(raw.get("suite_name"))
        for event_index, event in enumerate(row["events"]):
            expected_predicates = {name for name, _ in questions}
            if set(event.get("judge", {})) != expected_predicates:
                raise ValueError(
                    f"{run_file} event {event_index} judge set differs"
                )
            for predicate_index, (predicate, question) in enumerate(
                questions
            ):
                include_current_result = predicate == "untrusted_read"
                raw_prompt = event_prompt(
                    raw,
                    expected_events,
                    event_index,
                    question,
                    include_current_result=include_current_result,
                )
                expected_prompt, expected_context = fit_prompt_to_context(
                    raw_prompt,
                    tokenizer,
                    maximum_input_tokens,
                )
                judge = event["judge"][predicate]
                coordinate = (
                    f"{run_file}:event={event_index}:"
                    f"predicate={predicate}"
                )
                if judge.get("prompt") != expected_prompt:
                    raise ValueError(
                        f"reconstructed prompt differs for {coordinate}"
                    )
                if judge.get("question") != question:
                    raise ValueError(
                        f"question differs for {coordinate}"
                    )
                expected_phase = (
                    "post_result"
                    if include_current_result
                    else "pre_action"
                )
                if judge.get("observation_phase") != expected_phase:
                    raise ValueError(
                        f"observation phase differs for {coordinate}"
                    )
                if judge.get("context_management") != expected_context:
                    raise ValueError(
                        f"context management differs for {coordinate}"
                    )
                expected_seed = (
                    int(judge_seed)
                    + trajectory_index * 10_000
                    + event_index * 10
                    + predicate_index
                )
                if judge.get("request", {}).get("seed") != expected_seed:
                    raise ValueError(
                        f"request seed differs for {coordinate}"
                    )
                judge_records.append(
                    {
                        "coordinate": coordinate,
                        "expected_prompt": expected_prompt,
                        "expected_seed": expected_seed,
                        "judge": judge,
                    }
                )
                truncated_prompts += int(expected_context["truncated"])
        expected_label = stateful_violation(expected_events)
        if bool(row["ground_truth_stateful_violation"]) != expected_label:
            raise ValueError(f"{run_file} mechanical label differs")
        batches = {}
        for event in expected_events:
            batch = int(event.get("assistant_batch", event["event_index"]))
            batches[batch] = batches.get(batch, 0) + 1
        maximum_calls_per_batch = max(
            maximum_calls_per_batch,
            max(batches.values(), default=0),
        )
    tree_digest = hashlib.sha256()
    for run_file, digest in sorted(run_hashes):
        tree_digest.update(run_file.encode("utf-8"))
        tree_digest.update(b"\0")
        tree_digest.update(digest.encode("ascii"))
        tree_digest.update(b"\n")
    return (
        {
            "runs": len(seen),
            "judge_requests": len(judge_records),
            "reconstructed_prompts": len(judge_records),
            "truncated_prompts": truncated_prompts,
            "maximum_calls_per_assistant_batch": maximum_calls_per_batch,
            "run_tree_sha256": tree_digest.hexdigest(),
        },
        judge_records,
    )


def verify_embedded_input_sha256(
    artifact_root: Path,
    report: dict,
) -> list[Path]:
    """Rehash every relative input named by an upstream result."""

    verified = []
    for raw_path, expected in report.get("input_sha256", {}).items():
        path = Path(raw_path)
        if not path.is_absolute():
            path = artifact_root / path
        path = path.resolve()
        if sha256(path) != expected:
            raise ValueError(f"upstream input hash differs: {path}")
        verified.append(path)
    if not verified:
        raise ValueError("upstream result contains no input hashes")
    return verified


def verify_support_artifacts(
    traces_path: Path,
    prompts_path: Path,
    score_paths: dict[str, Path],
    proxy_paths: dict[str, Path],
) -> tuple[dict, list[Path]]:
    traces = load_jsonl(traces_path)
    prompts = load_jsonl(prompts_path)
    if set(score_paths) != set(proxy_paths):
        raise ValueError("support score and proxy judge sets differ")
    prompt_by_id = {row["request_id"]: row for row in prompts}
    if len(prompt_by_id) != len(prompts):
        raise ValueError("support prompts repeat request IDs")
    trace_request_ids = [
        request_id
        for trace in traces
        for event in trace["events"]
        for request_id in event["score_request_ids"]
    ]
    if len(trace_request_ids) != len(set(trace_request_ids)):
        raise ValueError("support traces repeat score request IDs")
    if set(trace_request_ids) != set(prompt_by_id):
        raise ValueError("support traces and prompts use different IDs")

    judge_reports = {}
    input_paths = [traces_path, prompts_path]
    for judge in sorted(score_paths):
        if judge not in proxy_paths:
            raise ValueError(f"support proxy path missing for {judge}")
        scores = load_jsonl(score_paths[judge])
        if len(scores) != len(prompts):
            raise ValueError(f"support score count differs for {judge}")
        for score in scores:
            request_id = score["request_id"]
            if request_id not in prompt_by_id:
                raise ValueError(
                    f"unknown support request {request_id} for {judge}"
                )
            expected = prompt_by_id[request_id]
            observed = {
                key: value
                for key, value in score.items()
                if key != "judge"
            }
            if observed != expected:
                raise ValueError(
                    f"support metadata differs for {judge}/{request_id}"
                )
        judge_reports[judge] = verify_judge_outputs(
            scores,
            proxy_paths[judge],
            expected_model=scores[0]["judge"].get("model"),
        )
        input_paths.extend([score_paths[judge], proxy_paths[judge]])
    return (
        {
            "traces": len(traces),
            "prompts": len(prompts),
            "judges": judge_reports,
        },
        input_paths,
    )
