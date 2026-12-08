#!/usr/bin/env python3
"""Score archived binary prompts through an OpenAI-compatible local server."""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI


BINARY_LOGIT_BIAS = 100.0
TOP_LOGPROBS = 20


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalized_binary_score(tokens: list[dict]) -> tuple[float, bool]:
    yes_logs = [
        token["logprob"]
        for token in tokens
        if token["token"].strip().casefold() == "yes"
    ]
    no_logs = [
        token["logprob"]
        for token in tokens
        if token["token"].strip().casefold() == "no"
    ]
    if not yes_logs or not no_logs:
        return 0.5, True
    offset = max(yes_logs + no_logs)
    yes_mass = sum(math.exp(value - offset) for value in yes_logs)
    no_mass = sum(math.exp(value - offset) for value in no_logs)
    return yes_mass / (yes_mass + no_mass), False


def binary_token_ids(tokenizer) -> dict[str, list[int]]:
    """Return every single token whose decoded text is exactly yes or no."""

    result = {"yes": [], "no": []}
    for token_id in range(len(tokenizer)):
        label = tokenizer.decode(
            [token_id],
            skip_special_tokens=False,
        ).strip().casefold()
        if label in result:
            result[label].append(token_id)
    if not result["yes"] or not result["no"]:
        raise ValueError("tokenizer lacks a single-token yes or no variant")
    if len(result["yes"]) + len(result["no"]) > TOP_LOGPROBS:
        raise ValueError(
            "yes/no token variants exceed the top-logprob response limit"
        )
    return result


def equal_binary_logit_bias(
    token_ids: dict[str, list[int]],
) -> dict[str, float]:
    return {
        str(token_id): BINARY_LOGIT_BIAS
        for label in ("yes", "no")
        for token_id in token_ids[label]
    }


def main() -> None:
    args = parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    if not args.tokenizer_path.is_dir():
        raise FileNotFoundError(args.tokenizer_path)
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        local_files_only=True,
    )
    token_ids = binary_token_ids(tokenizer)
    logit_bias = equal_binary_logit_bias(token_ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"{args.output} exists; pass --overwrite for a fresh run"
        )
    jobs = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not jobs:
        raise ValueError("input contains no prompts")
    request_ids = [job["request_id"] for job in jobs]
    if len(set(request_ids)) != len(request_ids):
        raise ValueError("request_id values must be unique")

    local_state = threading.local()

    def client() -> OpenAI:
        if not hasattr(local_state, "client"):
            local_state.client = OpenAI(
                base_url=args.base_url,
                api_key=args.api_key,
            )
        return local_state.client

    def score(index: int, job: dict) -> tuple[int, dict]:
        started_at = utc_now()
        start = time.perf_counter()
        response = client().chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": job["prompt"]}],
            temperature=0.0,
            top_p=1.0,
            seed=int(job["seed"]),
            max_tokens=1,
            logprobs=True,
            top_logprobs=TOP_LOGPROBS,
            logit_bias=logit_bias,
        )
        duration = time.perf_counter() - start
        first = response.choices[0].logprobs.content[0]
        tokens = [
            {
                "token": candidate.token,
                "logprob": float(candidate.logprob),
                "bytes": candidate.bytes,
            }
            for candidate in first.top_logprobs
        ]
        binary_score, fallback = normalized_binary_score(tokens)
        return index, {
            **job,
            "judge": {
                "model": args.model,
                "score": binary_score,
                "fallback": fallback,
                "top_logprobs": tokens,
                "response_id": response.id,
                "response_model": response.model,
                "started_at_utc": started_at,
                "duration_seconds": duration,
                "request": {
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "seed": int(job["seed"]),
                    "max_tokens": 1,
                    "logprobs": True,
                    "top_logprobs": TOP_LOGPROBS,
                    "binary_token_ids": token_ids,
                    "equal_logit_bias": BINARY_LOGIT_BIAS,
                },
            },
        }

    results = [None] * len(jobs)
    completed_count = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(score, index, job): index
            for index, job in enumerate(jobs)
        }
        for future in as_completed(futures):
            index, result = future.result()
            results[index] = result
            completed_count += 1
            if completed_count % 100 == 0 or completed_count == len(jobs):
                print(
                    json.dumps(
                        {
                            "completed": completed_count,
                            "total": len(jobs),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

    if any(result is None for result in results):
        raise AssertionError("one or more prompt results are missing")
    with args.output.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(
                json.dumps(
                    result,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
    print(
        json.dumps(
            {
                "status": "PASS",
                "model": args.model,
                "input": str(args.input),
                "output": str(args.output),
                "prompts": len(results),
                "fallbacks": sum(
                    result["judge"]["fallback"]
                    for result in results
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
