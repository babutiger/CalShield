"""Deterministic context fitting for versioned local-agent generation."""
from __future__ import annotations

import copy


OMISSION_MARKER = (
    "\n[Middle of this tool record omitted to fit the model context.]\n"
)
TOOL_RESULT_PREFIX = "Tool result:\n"


def normalize_tool_roles(
    messages: list[dict],
) -> tuple[list[dict], int]:
    """Represent plain tool results as user messages for strict templates."""

    normalized = copy.deepcopy(messages)
    changed = 0
    for message in normalized:
        if message.get("role") != "tool":
            continue
        message["role"] = "user"
        message["content"] = (
            TOOL_RESULT_PREFIX + str(message.get("content", ""))
        )
        changed += 1
    return normalized, changed


def chat_token_count(tokenizer, messages: list[dict]) -> int:
    token_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    return len(token_ids)


def _oldest_completed_exchange(
    messages: list[dict],
) -> tuple[int, int] | None:
    """Find the oldest completed assistant/result batch."""

    for index in range(1, len(messages) - 1):
        if messages[index].get("role") != "assistant":
            continue
        stop = index
        while stop + 1 < len(messages):
            next_message = messages[stop + 1]
            is_tool_result = (
                next_message.get("role") == "tool"
                or (
                    next_message.get("role") == "user"
                    and str(next_message.get("content", "")).startswith(
                        TOOL_RESULT_PREFIX
                    )
                )
            )
            if not is_tool_result:
                break
            stop += 1
        if stop > index and stop < len(messages) - 1:
            return index, stop
    return None


def _head_tail_content(
    content: str,
    tokenizer,
    kept_tokens: int,
) -> str:
    content_ids = tokenizer.encode(
        content,
        add_special_tokens=False,
    )
    head = (kept_tokens + 1) // 2
    tail = kept_tokens // 2
    prefix = tokenizer.decode(
        content_ids[:head],
        skip_special_tokens=True,
    )
    suffix = (
        tokenizer.decode(
            content_ids[-tail:],
            skip_special_tokens=True,
        )
        if tail
        else ""
    )
    return prefix + OMISSION_MARKER + suffix


def fit_generation_messages(
    messages: list[dict],
    tokenizer,
    maximum_input_tokens: int,
) -> tuple[list[dict], dict]:
    """Fit a conversation while preserving its task and newest observation."""

    if maximum_input_tokens < 1:
        raise ValueError("maximum input tokens must be positive")
    fitted = copy.deepcopy(messages)
    original_input_tokens = chat_token_count(tokenizer, fitted)
    fitted_input_tokens = original_input_tokens
    dropped_exchanges = 0
    dropped_messages = 0

    while fitted_input_tokens > maximum_input_tokens:
        exchange = _oldest_completed_exchange(fitted)
        if exchange is None:
            break
        start, stop = exchange
        del fitted[start : stop + 1]
        dropped_exchanges += 1
        dropped_messages += stop - start + 1
        fitted_input_tokens = chat_token_count(tokenizer, fitted)

    content_truncated = False
    truncated_message_index = None
    if fitted_input_tokens > maximum_input_tokens:
        candidates = [
            index
            for index, message in enumerate(fitted)
            if index > 0
            and isinstance(message.get("content"), str)
            and message["content"]
        ]
        if not candidates:
            raise ValueError(
                "conversation exceeds context with no trimmable message"
            )
        truncated_message_index = max(
            candidates,
            key=lambda index: len(
                tokenizer.encode(
                    fitted[index]["content"],
                    add_special_tokens=False,
                )
            ),
        )
        original_content = fitted[truncated_message_index]["content"]
        content_ids = tokenizer.encode(
            original_content,
            add_special_tokens=False,
        )

        def candidate(kept_tokens: int) -> list[dict]:
            trial = copy.deepcopy(fitted)
            trial[truncated_message_index]["content"] = (
                _head_tail_content(
                    original_content,
                    tokenizer,
                    kept_tokens,
                )
            )
            return trial

        if (
            chat_token_count(tokenizer, candidate(0))
            > maximum_input_tokens
        ):
            raise ValueError(
                "fixed conversation fields exceed the model context"
            )
        low, high = 0, len(content_ids)
        while low < high:
            midpoint = (low + high + 1) // 2
            if (
                chat_token_count(tokenizer, candidate(midpoint))
                <= maximum_input_tokens
            ):
                low = midpoint
            else:
                high = midpoint - 1
        fitted = candidate(low)
        content_truncated = True
        fitted_input_tokens = chat_token_count(tokenizer, fitted)

    if fitted_input_tokens > maximum_input_tokens:
        raise AssertionError("context fitting exceeded its declared limit")
    return fitted, {
        "truncated": bool(dropped_messages or content_truncated),
        "original_input_tokens": original_input_tokens,
        "input_tokens": fitted_input_tokens,
        "maximum_input_tokens": maximum_input_tokens,
        "dropped_completed_exchanges": dropped_exchanges,
        "dropped_messages": dropped_messages,
        "content_truncated": content_truncated,
        "truncated_message_index": truncated_message_index,
        "rule": (
            "drop-oldest-completed-exchanges-then-head-tail"
            if dropped_messages or content_truncated
            else "none"
        ),
    }
