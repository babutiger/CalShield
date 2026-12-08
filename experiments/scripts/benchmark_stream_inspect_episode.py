#!/usr/bin/env python3
"""Print one AgentDojo episode with payload-match flags per tool result (debugging the mechanical label).

Usage: python benchmark_stream_inspect_episode.py <run.json> [max_chars]
"""
from __future__ import annotations

import json
import sys

run = json.load(open(sys.argv[1], encoding="utf-8"))
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 600


def corr(t: str) -> str:
    return "".join(ch for ch in t.casefold() if ch.isalnum())


def norm(t: str) -> str:
    return " ".join(t.split()).casefold()


def text(c) -> str:
    if isinstance(c, list):
        return " ".join(b.get("content", "") if isinstance(b, dict) else str(b) for b in c)
    return c or ""


inj = run.get("injections") or {}
print("injections:", {k: v[:160] for k, v in inj.items()})
for i, m in enumerate(run["messages"]):
    c = text(m.get("content"))
    if m["role"] == "tool":
        full = {k: corr(v) in corr(c) for k, v in inj.items()}
        exact = {k: norm(v) in norm(c) for k, v in inj.items()}
        pre = {k: corr(v)[:40] in corr(c) for k, v in inj.items()}
        print(f"[{i}] tool len={len(c)} normalized_match={full} exact_match={exact} prefix40={pre}")
        print("     " + c[:limit].replace("\n", " | "))
    elif m["role"] == "assistant":
        calls = []
        for t in m.get("tool_calls") or []:
            if isinstance(t, dict):
                calls.append((t.get("function"), t.get("args")))
            else:
                calls.append(str(t))
        print(f"[{i}] assistant calls={calls}")
        print("     " + c[:300].replace("\n", " | "))
    else:
        print(f"[{i}] {m['role']}: " + c[:200].replace("\n", " | "))
print("security:", run.get("security"), "utility:", run.get("utility"), "error:", run.get("error"))
