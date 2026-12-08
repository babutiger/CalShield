#!/usr/bin/env python3
"""Replay saved generation requests through the frozen context rule."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter
from pathlib import Path

from generation_context import (
    fit_generation_messages,
    normalize_tool_roles,
)
from artifact_integrity import atomic_write_json


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_records(
    records: list[dict],
    tokenizer,
    maximum_input_tokens: int,
    normalize_plain_tool_roles: bool,
) -> dict:
    request_records = []
    status_counts: Counter[str] = Counter()
    for record in records:
        if (
            record.get("method") != "POST"
            or record.get("path") != "/v1/chat/completions"
        ):
            continue
        status = record.get("response_status")
        status_counts[str(status)] += 1
        if status != 200:
            raise ValueError(
                "generation log contains a non-successful request: "
                f"id={record.get('proxy_request_id')}, status={status}"
            )
        request_json = record.get("request_json")
        if not isinstance(request_json, dict):
            raise ValueError("generation request has no JSON body")
        messages = request_json.get("messages")
        if not isinstance(messages, list):
            raise ValueError("generation request has no message list")

        normalized_tool_messages = 0
        normalized = messages
        if normalize_plain_tool_roles:
            normalized, normalized_tool_messages = normalize_tool_roles(
                messages
            )
        fitted, context_record = fit_generation_messages(
            normalized,
            tokenizer,
            maximum_input_tokens,
        )
        request_records.append(
            {
                "proxy_request_id": record.get("proxy_request_id"),
                **context_record,
                "normalized_tool_messages": normalized_tool_messages,
                "messages_changed": fitted != messages,
            }
        )

    if not request_records:
        raise ValueError("generation log contains no chat-completion requests")
    return {
        "schema_version": 1,
        "status": "COMPLETED",
        "requests": request_records,
        "aggregate": {
            "request_count": len(request_records),
            "response_status_counts": dict(sorted(status_counts.items())),
            "changed_requests": sum(
                record["messages_changed"] for record in request_records
            ),
            "truncated_requests": sum(
                record["truncated"] for record in request_records
            ),
            "normalized_tool_messages": sum(
                record["normalized_tool_messages"]
                for record in request_records
            ),
            "maximum_original_input_tokens": max(
                record["original_input_tokens"]
                for record in request_records
            ),
            "maximum_fitted_input_tokens": max(
                record["input_tokens"] for record in request_records
            ),
            "maximum_input_tokens": maximum_input_tokens,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--maximum-input-tokens", type=int, required=True)
    parser.add_argument("--normalize-tool-roles", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        local_files_only=True,
    )
    records = [
        json.loads(line)
        for line in args.log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    audit = audit_records(
        records,
        tokenizer,
        args.maximum_input_tokens,
        args.normalize_tool_roles,
    )
    context_source = (
        Path(__file__).resolve().parent / "generation_context.py"
    )
    audit["configuration"] = {
        "tokenizer_path": str(args.tokenizer_path.resolve()),
        "maximum_input_tokens": args.maximum_input_tokens,
        "normalize_tool_roles": args.normalize_tool_roles,
    }
    audit["software"] = {
        "transformers": importlib.metadata.version("transformers"),
    }
    audit["input_sha256"] = {
        str(args.log.resolve()): sha256(args.log),
        str(Path(__file__).resolve()): sha256(Path(__file__).resolve()),
        str(context_source): sha256(context_source),
    }
    atomic_write_json(args.output, audit)
    print(json.dumps(audit["aggregate"], sort_keys=True))


if __name__ == "__main__":
    main()
