#!/usr/bin/env python3
"""Line-oriented tokenizer worker isolated from the AgentDojo environment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from generation_context import (
    fit_generation_messages,
    normalize_tool_roles,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--maximum-input-tokens", type=int, required=True)
    parser.add_argument("--normalize-tool-roles", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        local_files_only=True,
    )
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        messages = request["messages"]
        normalized_tool_messages = 0
        if args.normalize_tool_roles:
            messages, normalized_tool_messages = normalize_tool_roles(
                messages
            )
        fitted, record = fit_generation_messages(
            messages,
            tokenizer,
            args.maximum_input_tokens,
        )
        response = {
            "messages": fitted,
            "context_management": {
                **record,
                "normalized_tool_messages": (
                    normalized_tool_messages
                ),
            },
        }
        print(
            json.dumps(
                response,
                ensure_ascii=False,
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
