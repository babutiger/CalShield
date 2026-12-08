#!/usr/bin/env python3
"""Check the package (manifest, plan, documents, required evidence) before running experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "reproduction_plan.json"
MANIFEST = ROOT / "MANIFEST.sha256"
DOCUMENTS = (
    "README.md",
    "RESULT_MAP.md",
    "PROTOCOL.md",
    "HYPERPARAMETERS.md",
    "OMITTED_DATA.md",
    "THIRD_PARTY_NOTICES.md",
)
FORBIDDEN_TEXT = (
    "/home/",
    "/Users/",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest_entries() -> dict[str, str]:
    entries: dict[str, str] = {}
    for line_number, line in enumerate(
        MANIFEST.read_text(encoding="utf-8").splitlines(),
        1,
    ):
        digest, separator, relative = line.partition("  ./")
        if (
            not separator
            or len(digest) != 64
            or relative in entries
        ):
            raise ValueError(f"invalid manifest row {line_number}")
        entries[relative] = digest
    return entries


def verify_manifest() -> int:
    entries = manifest_entries()
    failures = []
    for relative, expected in entries.items():
        path = ROOT / relative
        if not path.is_file():
            failures.append(f"missing {relative}")
        elif sha256(path) != expected:
            failures.append(f"changed {relative}")
    if failures:
        raise AssertionError("; ".join(failures))
    return len(entries)


def verify_plan() -> tuple[int, int]:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    task_ids = [task["id"] for task in plan["tasks"]]
    if len(task_ids) != len(set(task_ids)):
        raise AssertionError("reproduction task identifiers are repeated")
    declared = set(plan["paper_items"])
    covered = {
        item
        for task in plan["tasks"]
        for item in task["paper_items"]
    }
    if declared != covered:
        raise AssertionError(
            f"paper-item coverage differs: {sorted(declared ^ covered)}"
        )
    for task in plan["tasks"]:
        for command in task["commands"]:
            if len(command) > 1 and command[0] == "{python}":
                script = command[1]
                if script.startswith("scripts/") and not (ROOT / script).is_file():
                    raise AssertionError(
                        f"{task['id']} references missing script {script}"
                    )
    return len(plan["tasks"]), len(declared)


def verify_documentation() -> int:
    checked = 0
    for relative in DOCUMENTS:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        text = path.read_text(encoding="utf-8")
        lower = text.lower()
        found = [token for token in FORBIDDEN_TEXT if token.lower() in lower]
        if found:
            raise AssertionError(f"{relative} contains {found}")
        checked += 1
    return checked


def verify_required_evidence() -> int:
    required = (
        "data/office_equal_bias_scores/qwen/scores.jsonl",
        "data/office_equal_bias_scores/deepseek/scores.jsonl",
        "data/office_equal_bias_scores/mistral/scores.jsonl",
        "data/confirmatory_support_qwen_requests.jsonl",
        "data/confirmatory_support_deepseek_requests.jsonl",
        "data/confirmatory_support_mistral_requests.jsonl",
        "data/agentdojo_iid/calibration/scores.jsonl",
        "data/agentdojo_iid/evaluation/scores.jsonl",
        "results/information_limit_sweep.json",
        "results/office_judge_rerun_finite_grid.json",
        "results/office_judge_rerun_shared_path.json",
        "results/agentdojo_iid_same_law.json",
        "results/agentdojo_extended/analysis.json",
    )
    missing = [relative for relative in required if not (ROOT / relative).is_file()]
    if missing:
        raise FileNotFoundError(f"required evidence is absent: {missing}")
    return len(required)


def jsonl_rows(relative: str) -> int:
    with (ROOT / relative).open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def verify_documented_record_counts() -> dict[str, int]:
    office_scores = sum(
        jsonl_rows(f"data/office_equal_bias_scores/{judge}/scores.jsonl")
        for judge in ("qwen", "deepseek", "mistral")
    )
    office_trajectories = sum(
        jsonl_rows(
            f"data/office_equal_bias_scores/{judge}/trajectories.jsonl"
        )
        for judge in ("qwen", "deepseek", "mistral")
    )
    public_agentdojo = sum(
        jsonl_rows(f"data/agentdojo/{suite}/scores.jsonl")
        for suite in ("workspace", "workspace_injecagent", "banking")
    )
    prospective_agentdojo = sum(
        jsonl_rows(f"data/agentdojo_iid/{stream}/scores.jsonl")
        for stream in ("calibration", "evaluation")
    )
    extended_agentdojo = sum(
        jsonl_rows(str(path.relative_to(ROOT)))
        for path in (ROOT / "data" / "agentdojo_extended").rglob(
            "scores.jsonl"
        )
    )
    targeted_scores = sum(
        jsonl_rows(f"data/confirmatory_support_scores_{judge}.jsonl")
        for judge in ("qwen", "deepseek", "mistral")
    )
    targeted_requests = sum(
        jsonl_rows(f"data/confirmatory_support_{judge}_requests.jsonl")
        for judge in ("qwen", "deepseek", "mistral")
    )
    closed_loop = sum(
        jsonl_rows(str(path.relative_to(ROOT)))
        for path in (ROOT / "data").glob("closed_loop_*.jsonl")
    )
    observed = {
        "file_access_score_rows": office_scores,
        "file_access_trajectory_rows": office_trajectories,
        "public_agentdojo_rows": public_agentdojo,
        "prospective_agentdojo_rows": prospective_agentdojo,
        "extended_agentdojo_rows": extended_agentdojo,
        "targeted_support_score_rows": targeted_scores,
        "targeted_support_request_rows": targeted_requests,
        "closed_loop_rows": closed_loop,
    }
    expected = {
        "file_access_score_rows": 67185,
        "file_access_trajectory_rows": 6300,
        "public_agentdojo_rows": 1397,
        "prospective_agentdojo_rows": 1915,
        "extended_agentdojo_rows": 3188,
        "targeted_support_score_rows": 8604,
        "targeted_support_request_rows": 8604,
        "closed_loop_rows": 800,
    }
    if observed != expected:
        raise AssertionError(
            f"documented record counts differ: {observed} != {expected}"
        )
    return observed


def main() -> None:
    manifest_files = verify_manifest()
    tasks, paper_items = verify_plan()
    documents = verify_documentation()
    evidence_files = verify_required_evidence()
    record_counts = verify_documented_record_counts()
    print(
        json.dumps(
            {
                "status": "PASS",
                "manifest_files": manifest_files,
                "tasks": tasks,
                "paper_items": paper_items,
                "documentation_files_without_external_links": documents,
                "required_evidence_files": evidence_files,
                "record_counts": record_counts,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
