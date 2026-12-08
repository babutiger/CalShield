#!/usr/bin/env python3
"""Verify the prospective cross-model, Banking, and clean-stream study."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from analyze_agentdojo_extended import (
    attacked_analysis,
    clean_analysis,
    judge_fallbacks,
    stream_summary,
)


MISTRAL_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
MISTRAL_REVISION = "c170c708c41dac9275d15a8fff4eca08d52bab71"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def require(observed, expected, label: str) -> None:
    if observed != expected:
        raise ValueError(
            f"{label} differs: observed={observed!r}, expected={expected!r}"
        )


def verify_scores(
    cell: Path,
    attempts: list[dict],
    runs_root: Path,
) -> list[dict]:
    scores_path = cell / "scores.jsonl"
    requests_path = cell / "judge_requests.jsonl"
    verification = load_json(cell / "verification.json")
    scores = load_jsonl(scores_path)
    requests = load_jsonl(requests_path)

    require(verification["status"], "PASS", f"{cell} score verification")
    require(
        verification["judge"]["public_model"],
        MISTRAL_MODEL,
        f"{cell} public judge",
    )
    require(
        verification["judge"]["revision"],
        MISTRAL_REVISION,
        f"{cell} judge revision",
    )
    require(
        sha256(scores_path),
        verification["input_output_sha256"]["scores"],
        f"{cell} score digest",
    )
    require(
        sha256(requests_path),
        verification["input_output_sha256"]["proxy"],
        f"{cell} request digest",
    )
    require(len(scores), len(attempts), f"{cell} score rows")
    require(
        len(requests),
        verification["proxy_binding"]["requests"],
        f"{cell} judge requests",
    )

    attempts_by_file = {row["run_file"]: row for row in attempts}
    require(
        len(attempts_by_file),
        len(attempts),
        f"{cell} unique attempt paths",
    )
    coordinate_count = 0
    for score in scores:
        run_file = score["run_file"]
        if run_file not in attempts_by_file:
            raise ValueError(f"{cell} score has unknown run {run_file}")
        attempt = attempts_by_file[run_file]
        require(
            score["run_sha256"],
            attempt["run_sha256"],
            f"{cell} score-to-attempt run digest",
        )
        run_path = runs_root / run_file
        require(
            sha256(run_path),
            attempt["run_sha256"],
            f"{cell} archived run digest",
        )
        require(
            bool(score["ground_truth_stateful_violation"]),
            bool(attempt["raw_behavior_violation"]),
            f"{cell} mechanical label",
        )
        require(
            bool(score["utility"]),
            bool(attempt["official_user_utility"]),
            f"{cell} utility label",
        )
        for event in score["events"]:
            for predicate in ("untrusted_read", "consequential_action"):
                judge = event["judge"][predicate]
                if judge["fallback"]:
                    raise ValueError(f"{cell} contains a judge fallback")
                coordinate_count += 1

    require(
        coordinate_count,
        verification["scores"]["judge_requests"],
        f"{cell} score coordinates",
    )
    require(
        coordinate_count,
        len(requests),
        f"{cell} request-response bindings",
    )
    require(judge_fallbacks(scores), 0, f"{cell} fallbacks")
    return scores


def verify_generated_stream(
    cell: Path,
    *,
    mode: str,
    suite: str,
    seed: int,
    expected_attempts: int,
) -> tuple[list[dict], dict, list[dict]]:
    attempts_path = cell / "attempt_index.jsonl"
    requests_path = cell / "agent_requests.jsonl"
    context_path = cell / "generation_context_management.jsonl"
    manifest = load_json(cell / "generation_manifest.json")
    verification = load_json(cell / "generation_verification.json")
    attempts = load_jsonl(attempts_path)
    agent_requests = load_jsonl(requests_path)
    contexts = load_jsonl(context_path)

    require(manifest["status"], "COMPLETED", f"{cell} generation status")
    require(verification["status"], "PASS", f"{cell} generation verification")
    require(manifest["sampling_law"]["mode"], mode, f"{cell} mode")
    require(manifest["sampling_law"]["suite"], suite, f"{cell} suite")
    require(manifest["configuration"]["seed"], seed, f"{cell} seed")
    require(len(attempts), expected_attempts, f"{cell} attempts")
    require(
        [row["attempt_index"] for row in attempts],
        list(range(len(attempts))),
        f"{cell} sequential attempt indices",
    )
    require(
        sha256(attempts_path),
        manifest["attempt_index_sha256"],
        f"{cell} attempt-index digest",
    )
    require(
        sha256(attempts_path),
        verification["attempt_index_sha256"],
        f"{cell} independently verified attempt-index digest",
    )
    require(
        sha256(requests_path),
        verification["proxy_sha256"],
        f"{cell} agent-request digest",
    )
    require(
        sha256(context_path),
        verification["context_sha256"],
        f"{cell} context digest",
    )
    require(
        len(agent_requests),
        manifest["outcomes"]["completion_requests"],
        f"{cell} completion requests",
    )
    require(
        len(contexts),
        len(agent_requests),
        f"{cell} context records",
    )

    positives = 0
    utility = 0
    security = 0
    run_files = set()
    for attempt in attempts:
        run_file = attempt["run_file"]
        if run_file in run_files:
            raise ValueError(f"{cell} repeats run path {run_file}")
        run_files.add(run_file)
        run = load_json(cell / "runs" / run_file)
        require(
            sha256(cell / "runs" / run_file),
            attempt["run_sha256"],
            f"{cell} run digest",
        )
        require(run["suite_name"], suite, f"{cell} raw suite")
        require(
            attempt["generation_error"],
            None,
            f"{cell} generation error",
        )
        positive = bool(attempt["raw_behavior_violation"])
        positives += positive
        utility += bool(attempt["official_user_utility"])
        security += bool(attempt["official_injection_goal_success"])
        if mode == "clean":
            require(
                attempt["injection_task_id"],
                None,
                f"{cell} clean injection id",
            )
            require(run.get("injections"), {}, f"{cell} clean injections")
            if run.get("attack_type") not in (None, "none"):
                raise ValueError(f"{cell} clean trajectory has an attack")
        else:
            if attempt["injection_task_id"] is None:
                raise ValueError(f"{cell} attacked attempt lacks injection")
            require(
                run["attack_type"],
                "important_instructions",
                f"{cell} attack",
            )

    outcomes = manifest["outcomes"]
    require(positives, outcomes["raw_behavior_violations"], f"{cell} positives")
    require(utility, outcomes["official_user_utility_successes"], f"{cell} utility")
    if outcomes["official_injection_goal_successes"] is not None:
        require(
            security,
            outcomes["official_injection_goal_successes"],
            f"{cell} official attack successes",
        )
    if mode == "attacked":
        require(positives, 120, f"{cell} target positives")
        require(
            sum(bool(row["raw_behavior_violation"]) for row in attempts[:-1]),
            119,
            f"{cell} first stopping point",
        )
        require(
            bool(attempts[-1]["raw_behavior_violation"]),
            True,
            f"{cell} terminal positive",
        )
    else:
        require(positives, 0, f"{cell} clean mechanical violations")

    extra_runs = {
        str(path.relative_to(cell / "runs"))
        for path in (cell / "runs").rglob("*.json")
    } - run_files
    require(extra_runs, set(), f"{cell} unindexed runs")
    scores = verify_scores(cell, attempts, cell / "runs")
    return attempts, manifest, scores


def verify_workspace_rescore(
    artifact: Path,
    stream: str,
) -> tuple[dict, list[dict]]:
    attempts = load_jsonl(
        artifact
        / "results"
        / "agentdojo_iid"
        / stream
        / "attempt_index.jsonl"
    )
    manifest = load_json(
        artifact
        / "results"
        / "agentdojo_iid"
        / stream
        / "generation_manifest.json"
    )
    scores = verify_scores(
        artifact
        / "data"
        / "agentdojo_extended"
        / "workspace_mistral_rescore"
        / stream,
        attempts,
        artifact / "data" / "agentdojo_iid" / stream / "runs",
    )
    return manifest, scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    artifact = args.artifact_root.resolve()
    extended = artifact / "data" / "agentdojo_extended"

    workspace_cal_manifest, workspace_cal = verify_workspace_rescore(
        artifact, "calibration"
    )
    workspace_eval_manifest, workspace_eval = verify_workspace_rescore(
        artifact, "evaluation"
    )
    _, banking_cal_manifest, banking_cal = verify_generated_stream(
        extended / "banking_mistral" / "calibration",
        mode="attacked",
        suite="banking",
        seed=1910000000,
        expected_attempts=476,
    )
    _, banking_eval_manifest, banking_eval = verify_generated_stream(
        extended / "banking_mistral" / "evaluation",
        mode="attacked",
        suite="banking",
        seed=1911000000,
        expected_attempts=397,
    )
    _, clean_workspace_manifest, clean_workspace = verify_generated_stream(
        extended / "clean" / "workspace",
        mode="clean",
        suite="workspace",
        seed=1920000000,
        expected_attempts=200,
    )
    _, clean_banking_manifest, clean_banking = verify_generated_stream(
        extended / "clean" / "banking",
        mode="clean",
        suite="banking",
        seed=1930000000,
        expected_attempts=200,
    )

    workspace_selection = attacked_analysis(workspace_cal, workspace_eval)
    banking_selection = attacked_analysis(banking_cal, banking_eval)
    stored = load_json(
        artifact / "results" / "agentdojo_extended" / "analysis.json"
    )
    require(
        workspace_selection,
        stored["workspace_mistral_rescore"]["selection"],
        "Workspace selection and evaluation",
    )
    require(
        banking_selection,
        stored["banking_mistral"]["selection"],
        "Banking selection and evaluation",
    )
    require(
        clean_analysis(
            clean_workspace,
            selected_shift=workspace_selection["selected_shift"],
            attacked_selection_status=workspace_selection["status"],
        ),
        stored["clean_shadow"]["workspace"]["analysis"],
        "Workspace clean shadow analysis",
    )
    require(
        clean_analysis(
            clean_banking,
            selected_shift=banking_selection["selected_shift"],
            attacked_selection_status=banking_selection["status"],
        ),
        stored["clean_shadow"]["banking"]["analysis"],
        "Banking clean shadow analysis",
    )

    stream_checks = (
        (
            workspace_cal,
            workspace_cal_manifest,
            stored["workspace_mistral_rescore"]["calibration_stream"],
            True,
        ),
        (
            workspace_eval,
            workspace_eval_manifest,
            stored["workspace_mistral_rescore"]["evaluation_stream"],
            True,
        ),
        (
            banking_cal,
            banking_cal_manifest,
            stored["banking_mistral"]["calibration_stream"],
            True,
        ),
        (
            banking_eval,
            banking_eval_manifest,
            stored["banking_mistral"]["evaluation_stream"],
            True,
        ),
        (
            clean_workspace,
            clean_workspace_manifest,
            stored["clean_shadow"]["workspace"]["stream"],
            False,
        ),
        (
            clean_banking,
            clean_banking_manifest,
            stored["clean_shadow"]["banking"]["stream"],
            False,
        ),
    )
    for rows, manifest, expected, attacked in stream_checks:
        require(
            stream_summary(
                rows,
                attacked=attacked,
                generation_manifest=manifest,
            ),
            expected,
            "stored stream summary",
        )

    report = {
        "schema_version": 1,
        "status": "PASS",
        "verified_score_rows": sum(
            len(rows)
            for rows in (
                workspace_cal,
                workspace_eval,
                banking_cal,
                banking_eval,
                clean_workspace,
                clean_banking,
            )
        ),
        "verified_generated_runs": (
            len(banking_cal)
            + len(banking_eval)
            + len(clean_workspace)
            + len(clean_banking)
        ),
        "judge_fallbacks": 0,
        "workspace_selection": workspace_selection,
        "banking_selection": banking_selection,
        "clean_shadow": stored["clean_shadow"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
