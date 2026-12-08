#!/usr/bin/env python3
"""Recompute targeted structural support in a relocated artifact."""

from __future__ import annotations

from pathlib import Path
import sys

import analyze_support_witness_search as analysis
import artifact_integrity


ROOT = Path(__file__).resolve().parents[1]


def artifact_relative(path: Path) -> str:
    return Path(path).resolve().relative_to(ROOT.resolve()).as_posix()


def main() -> None:
    artifact_integrity.portable_artifact_path = artifact_relative
    sys.argv = [
        str(Path(__file__).name),
        "--score",
        "qwen=data/confirmatory_support_scores_qwen.jsonl",
        "--score",
        "deepseek=data/confirmatory_support_scores_deepseek.jsonl",
        "--score",
        "mistral=data/confirmatory_support_scores_mistral.jsonl",
        "--proxy",
        "qwen=data/confirmatory_support_qwen_requests.jsonl",
        "--proxy",
        "deepseek=data/confirmatory_support_deepseek_requests.jsonl",
        "--proxy",
        "mistral=data/confirmatory_support_mistral_requests.jsonl",
        "--output",
        "results/confirmatory_support_witness_search.json",
    ]
    analysis.main()


if __name__ == "__main__":
    main()
