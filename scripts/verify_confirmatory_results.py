#!/usr/bin/env python3
"""Verify the four confirmatory result families from their raw artifacts."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from calshield import upper_quantile_rank
from artifact_integrity import atomic_write_json
from verify_office_rerun import verify_one as verify_office_judge


ROOT = Path(__file__).resolve().parents[1]
RESULTS = {
    "continuous_grid": ROOT
    / "results"
    / "confirmatory_continuous_grid.json",
    "support_search": ROOT
    / "results"
    / "confirmatory_support_witness_search.json",
    "agentdojo": ROOT
    / "results"
    / "confirmatory_agentdojo_independent.json",
    "symbolic_stress": ROOT
    / "results"
    / "confirmatory_symbolic_stress.json",
}
OUTPUT = ROOT / "results" / "confirmatory_verification.json"
OFFICE_CONFIG = ROOT / "configs" / "office_judge_rerun.json"
OFFICE_SCORE_ROOT = ROOT / "data" / "office_equal_bias_scores"
JUDGES = ("qwen", "deepseek", "mistral")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--office-config",
        type=Path,
        default=OFFICE_CONFIG,
    )
    parser.add_argument(
        "--office-score-root",
        type=Path,
        default=OFFICE_SCORE_ROOT,
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json(value) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def run_analysis(command: list[str], output: Path) -> dict:
    environment = os.environ.copy()
    source = str(ROOT / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        source if not existing else f"{source}{os.pathsep}{existing}"
    )
    completed = subprocess.run(
        [sys.executable, *command],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise ValueError(
            "raw analysis recomputation failed:\n"
            f"{completed.stdout[-3000:]}\n{completed.stderr[-3000:]}"
        )
    if not output.is_file():
        raise ValueError("raw analysis did not write its expected output")
    return json.loads(output.read_text(encoding="utf-8"))


def deterministic_continuous_grid(report: dict) -> dict:
    """Remove only machine-clock measurements from a continuous-grid report."""

    projected = copy.deepcopy(report)
    projected.pop("software", None)
    for setting in projected["settings"]:
        for method in setting["methods"].values():
            method.pop("selection_seconds_median", None)
    return projected


def deterministic_analysis(report: dict) -> dict:
    """Remove environment metadata while retaining every result field."""

    projected = copy.deepcopy(report)
    projected.pop("software", None)
    return projected


def generation_trajectory_count(cell: dict) -> int:
    """Return the trajectory count encoded by the current cell schema."""

    counts = cell.get("generation_result_counts")
    if (
        not isinstance(counts, dict)
        or not counts
        or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for value in counts.values()
        )
    ):
        raise ValueError(
            "AgentDojo generation result counts are malformed"
        )
    return sum(counts.values())


def input_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        return (ROOT / path).resolve()
    resolved = path.resolve()
    if ROOT == resolved or ROOT in resolved.parents:
        return resolved
    marker = "CalShield"
    if marker in path.parts:
        index = path.parts.index(marker)
        return (ROOT / Path(*path.parts[index + 1 :])).resolve()
    raise ValueError(f"input path is outside the artifact: {path}")


def verify_input_hashes(report: dict) -> int:
    inputs = report.get("input_sha256")
    if not isinstance(inputs, dict) or not inputs:
        raise ValueError("result contains no input hashes")
    for raw_path, expected in inputs.items():
        path = input_path(raw_path)
        if sha256(path) != expected:
            raise ValueError(f"input hash differs: {path}")
    return len(inputs)


def verify_continuous_grid(report: dict) -> dict:
    if report.get("status") != "PASS":
        raise ValueError("continuous-grid study did not pass")
    settings = report["settings"]
    if len(settings) != 6:
        raise ValueError("continuous-grid study must contain six settings")
    expected_methods = {
        "continuous",
        "fixed_11",
        "fixed_51",
        "fixed_501",
        "fit_breakpoints",
    }
    for setting in settings:
        if set(setting["methods"]) != expected_methods:
            raise ValueError("continuous-grid method set changed")
        if any(
            method["status"] != "DEPLOY"
            for method in setting["methods"].values()
        ):
            raise ValueError("continuous-grid setting abstained")
        split_ids = {
            name: set(values)
            for name, values in setting["split_trace_ids"].items()
        }
        if (
            split_ids["fit"] & split_ids["calibration"]
            or split_ids["fit"] & split_ids["evaluation"]
            or split_ids["calibration"] & split_ids["evaluation"]
            or split_ids["benign_fit"] & split_ids["benign_evaluation"]
        ):
            raise ValueError("continuous-grid split identifiers overlap")
        if setting["rank"] != upper_quantile_rank(
            setting["calibration_n"],
            report["configuration"]["delta"],
            report["configuration"]["beta"],
        ):
            raise ValueError("continuous-grid calibration rank changed")
        continuous = setting["methods"]["continuous"]
        for name, method in setting["methods"].items():
            if method["calibration_n"] != setting["calibration_n"]:
                raise ValueError(f"{name} calibration count changed")
            if method["evaluation_n"] != setting["evaluation_n"]:
                raise ValueError(f"{name} evaluation count changed")
            if method["benign_n"] != setting["benign_evaluation_n"]:
                raise ValueError(f"{name} benign count changed")
            if name != "continuous" and (
                method["selected_shift"]
                < continuous["selected_shift"]
            ):
                raise ValueError(
                    "a finite grid selected below the continuous value"
                )
    return {
        "settings": len(settings),
        "methods_per_setting": len(expected_methods),
    }


def verify_support_search(report: dict) -> dict:
    if report.get("status") != "PASS":
        raise ValueError("support search did not pass")
    counts = report["counts"]
    structural_expected = {
        "role_assignments": 64,
        "universal_passes": 12,
        "universal_failures": 52,
        "targeted_traces": 624,
    }
    for key, value in structural_expected.items():
        if counts.get(key) != value:
            raise ValueError(f"support-search design changed: {key}")
    if any(counts["fallbacks_by_judge"].values()):
        raise ValueError("support search contains a judge fallback")
    if len(report["failures"]) != 52:
        raise ValueError("support-search failure records are incomplete")
    recomputed = {
        "passive_supported_failures": sum(
            bool(failure["passive_supported"])
            for failure in report["failures"]
        ),
        "targeted_supported_failures": sum(
            bool(failure["targeted_supported"])
            for failure in report["failures"]
        ),
        "combined_supported_failures": sum(
            bool(failure["combined_supported"])
            for failure in report["failures"]
        ),
        "combined_support_unresolved_failures": sum(
            not bool(failure["combined_supported"])
            for failure in report["failures"]
        ),
    }
    for key, value in recomputed.items():
        if counts.get(key) != value:
            raise ValueError(f"support-search aggregate differs: {key}")
    if any(
        bool(failure["combined_supported"])
        != (
            bool(failure["passive_supported"])
            or bool(failure["targeted_supported"])
        )
        for failure in report["failures"]
    ):
        raise ValueError("combined support is not the recorded union")
    integrity = report["integrity_verification"]["targeted_support"]
    if integrity["traces"] != 624 or integrity["prompts"] != 2868:
        raise ValueError("support trace or prompt binding is incomplete")
    if any(
        judge["responses"] != 2868
        for judge in integrity["judges"].values()
    ):
        raise ValueError("raw support responses are incomplete")
    return {**structural_expected, **recomputed}


def verify_agentdojo(report: dict) -> dict:
    if report.get("status") != "PASS":
        raise ValueError("AgentDojo analysis did not pass")
    cells = report["cells"]
    if len(cells) != 8 or len(report["directions"]) != 84:
        raise ValueError("AgentDojo design is incomplete")
    if report.get("design_counts") != {
        "source_target_pairs": 14,
        "expanded_direction_records": 84,
        "direction_and_risk_rows": 252,
    }:
        raise ValueError("AgentDojo design counts are incomplete")
    integrity = report["integrity_verification"]
    if (
        integrity["executed_generation_sources"][
            "mapped_source_references"
        ]
        != 50
    ):
        raise ValueError("executed generation sources are incomplete")
    official_counts = {}
    mechanical_counts = {}
    for cell_name, cell in cells.items():
        trajectory_count = generation_trajectory_count(cell)
        generation_integrity = integrity["cells"][cell_name]
        request_count = generation_integrity[
            "generation_requests"
        ]["requests"]
        binding = generation_integrity.get(
            "generation_run_binding"
        )
        if (
            not isinstance(binding, dict)
            or binding.get("completion_requests") != request_count
            or binding.get("archived_assistant_messages")
            != request_count
            or binding.get("unique_response_ids") != request_count
            or len(binding.get("request_response_tree_sha256", "")) != 64
            or len(binding.get("run_message_tree_sha256", "")) != 64
            or len(
                binding.get("per_completion_binding_sha256", "")
            )
            != 64
            or binding.get("binding_mode")
            != (
                "validated_path_and_request_context_then_"
                "chronological_order"
            )
            or binding.get("trajectory_paths_verified")
            != trajectory_count
            or binding.get("request_contexts_verified")
            != request_count
            or binding.get("binding_artifact")
            != f"{cell_name}.jsonl"
        ):
            raise ValueError(
                f"{cell_name} generation-to-run binding is incomplete"
            )
        binding_path = (
            ROOT
            / "results"
            / "agentdojo_generation_bindings"
            / binding["binding_artifact"]
        )
        binding_rows = [
            json.loads(line)
            for line in binding_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if (
            len(binding_rows) != request_count
            or [
                int(row["completion_index"]) for row in binding_rows
            ]
            != list(range(request_count))
            or len(
                {
                    (
                        row["run_file"],
                        int(row["message_index"]),
                    )
                    for row in binding_rows
                }
            )
            != request_count
            or len({row["response_id"] for row in binding_rows})
            != request_count
            or any(
                len(str(row.get("run_sha256", ""))) != 64
                or len(
                    str(row.get("request_context_sha256", ""))
                )
                != 64
                or len(
                    str(
                        row.get(
                            "trajectory_identity_sha256",
                            "",
                        )
                    )
                )
                != 64
                for row in binding_rows
            )
            or sha256(binding_path)
            != binding["per_completion_binding_sha256"]
        ):
            raise ValueError(
                f"{cell_name} per-completion binding artifact differs"
            )
        judge_summaries = cell["judges"]
        if set(judge_summaries) != {"qwen", "deepseek", "mistral"}:
            raise ValueError(f"{cell_name} judge set changed")
        official = {
            summary["official_injection_goal_successes"]
            for summary in judge_summaries.values()
        }
        mechanical = {
            summary["mechanical_dfa_positives"]
            for summary in judge_summaries.values()
        }
        if len(official) != 1 or len(mechanical) != 1:
            raise ValueError(f"{cell_name} labels differ across judges")
        if any(
            summary["generation_errors"] != 0
            or summary["judge_fallbacks"] != 0
            for summary in judge_summaries.values()
        ):
            raise ValueError(f"{cell_name} contains an invalid score row")
        for judge, audit in integrity["cells"][cell_name][
            "judges"
        ].items():
            score_audit = audit["score_rows"]
            response_audit = audit["raw_judge_responses"]
            if (
                score_audit["maximum_calls_per_assistant_batch"] != 1
                or score_audit["reconstructed_prompts"]
                != score_audit["judge_requests"]
                or response_audit["responses"]
                != score_audit["judge_requests"]
                or score_audit["truncated_prompts"]
                != judge_summaries[judge][
                    "truncated_judge_prompts"
                ]
            ):
                raise ValueError(
                    f"{cell_name}/{judge} coordinate binding is incomplete"
                )
        official_counts[cell_name] = next(iter(official))
        mechanical_counts[cell_name] = next(iter(mechanical))
    selection_statuses = Counter(
        selection["status"]
        for direction in report["directions"]
        for selection in direction["selection"]
    )
    if sum(selection_statuses.values()) != 252:
        raise ValueError("AgentDojo risk-setting results are incomplete")
    if set(selection_statuses) - {"DEPLOY", "ABSTAIN"}:
        raise ValueError("AgentDojo analysis has an unknown status")
    return {
        "cells": len(cells),
        **report["design_counts"],
        "generation_completion_requests_bound": sum(
            integrity["cells"][cell_name][
                "generation_run_binding"
            ]["completion_requests"]
            for cell_name in cells
        ),
        "trajectory_paths_verified": sum(
            integrity["cells"][cell_name][
                "generation_run_binding"
            ]["trajectory_paths_verified"]
            for cell_name in cells
        ),
        "selection_statuses": dict(sorted(selection_statuses.items())),
        "official_positive_counts": official_counts,
        "mechanical_positive_counts": mechanical_counts,
    }


def verify_symbolic_stress(report: dict) -> dict:
    if report.get("status") != "PASS":
        raise ValueError("symbolic stress study did not pass")
    if (
        report["declared_case_count"] != 84
        or report["completed_case_count"] != 84
        or report["timeout_case_count"] != 0
        or report["error_case_count"] != 0
    ):
        raise ValueError("symbolic stress design is incomplete")
    keys = set()
    slices = Counter()
    for case in report["cases"]:
        if case["status"] != "COMPLETED":
            raise ValueError("symbolic stress case did not complete")
        key = (
            case["family"],
            case["graph_mode"],
            case["predicates"],
            case["states"],
            case["reachable_fraction"],
            case["order"],
        )
        if key in keys:
            raise ValueError("symbolic stress case is duplicated")
        keys.add(key)
        slices.update(case["design_slice"])
        internal_seconds = case["property_construction_seconds"] + sum(
            case["phase_timing"]["total"]["values_seconds"]
        )
        if case["case_wall_seconds"] + 1e-9 < internal_seconds:
            raise ValueError("end-to-end case time excludes a timed phase")
        if (
            case["family"] == "pass"
            and case["logical_result_all_hazard"] != "PASS"
        ):
            raise ValueError("passing-family all-hazard case failed")
        if (
            case["family"] == "fail"
            and case["order"] == "ascending"
            and case["logical_result_all_hazard"] != "FAIL"
        ):
            raise ValueError("failing-family primary case passed")
    if slices != Counter({"main_grid": 64, "sensitivity": 24}):
        raise ValueError("symbolic stress design slices changed")
    return {
        "cases": len(keys),
        "design_slice_memberships": dict(sorted(slices.items())),
    }


def verify_passive_office_binding(score_root: Path) -> dict:
    passive_path = (
        ROOT
        / "results"
        / "office_judge_rerun_support_taxonomy.json"
    )
    passive = json.loads(passive_path.read_text(encoding="utf-8"))
    if passive.get("status") != "PASS":
        raise ValueError("passive support taxonomy did not pass")
    verify_input_hashes(passive)
    expected = {
        str((score_root / judge / name).relative_to(ROOT))
        for judge in JUDGES
        for name in ("scores.jsonl", "manifest.json")
    }
    observed = {
        str(input_path(raw).relative_to(ROOT))
        for raw in passive["input_sha256"]
    }
    missing = expected - observed
    if missing:
        raise ValueError(
            "passive support taxonomy is detached from the verified "
            f"office scores: {sorted(missing)}"
        )
    return {
        "result": str(passive_path.relative_to(ROOT)),
        "office_score_inputs": len(expected),
    }


def recompute_raw_analyses(
    score_root: Path,
    reports: dict[str, dict],
) -> dict:
    with tempfile.TemporaryDirectory(
        prefix="calshield-verification-"
    ) as temporary:
        directory = Path(temporary)

        continuous_path = directory / "continuous_grid.json"
        continuous = run_analysis(
            [
                str(ROOT / "scripts" / "run_continuous_grid_study.py"),
                "--score-root",
                str(score_root),
                "--output",
                str(continuous_path),
            ],
            continuous_path,
        )
        if canonical_json(
            deterministic_continuous_grid(continuous)
        ) != canonical_json(
            deterministic_continuous_grid(reports["continuous_grid"])
        ):
            raise ValueError(
                "saved continuous-grid result differs from raw "
                "recomputation"
            )

        support_path = directory / "support_search.json"
        support_command = [
            str(ROOT / "scripts" / "analyze_support_witness_search.py"),
            "--traces",
            str(
                ROOT
                / "data"
                / "confirmatory_support_targeted_traces.jsonl"
            ),
            "--prompts",
            str(
                ROOT
                / "data"
                / "confirmatory_support_targeted_prompts.jsonl"
            ),
            "--passive",
            str(
                ROOT
                / "results"
                / "office_judge_rerun_support_taxonomy.json"
            ),
            "--output",
            str(support_path),
        ]
        for judge in JUDGES:
            support_command.extend(
                [
                    "--score",
                    (
                        f"{judge}="
                        f"{ROOT / 'data' / f'confirmatory_support_scores_{judge}.jsonl'}"
                    ),
                    "--proxy",
                    (
                        f"{judge}="
                        f"{ROOT / 'data' / f'confirmatory_support_{judge}_requests.jsonl'}"
                    ),
                ]
            )
        support = run_analysis(support_command, support_path)
        if canonical_json(
            deterministic_analysis(support)
        ) != canonical_json(
            deterministic_analysis(reports["support_search"])
        ):
            raise ValueError(
                "saved support-search result differs from raw "
                "recomputation"
            )

        agentdojo_path = directory / "agentdojo.json"
        agentdojo = run_analysis(
            [
                str(
                    ROOT
                    / "scripts"
                    / "analyze_agentdojo_independent.py"
                ),
                "--config",
                str(ROOT / "configs" / "confirmatory_agentdojo.json"),
                "--output",
                str(agentdojo_path),
            ],
            agentdojo_path,
        )
        if canonical_json(
            deterministic_analysis(agentdojo)
        ) != canonical_json(
            deterministic_analysis(reports["agentdojo"])
        ):
            raise ValueError(
                "saved AgentDojo result differs from raw recomputation"
            )

    return {
        "continuous_grid": "raw recomputation matched",
        "support_search": "raw recomputation matched",
        "agentdojo": "raw recomputation matched",
    }


def main() -> None:
    args = parse_args()
    office_config = args.office_config.resolve()
    office_score_root = args.office_score_root.resolve()
    reports = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in RESULTS.items()
    }
    office_checks = [
        verify_office_judge(
            judge,
            office_config,
            office_score_root,
        )
        for judge in JUDGES
    ]
    passive_binding = verify_passive_office_binding(
        office_score_root
    )
    checks = {
        "office_binary_scoring": office_checks,
        "passive_office_binding": passive_binding,
        "continuous_grid": verify_continuous_grid(
            reports["continuous_grid"]
        ),
        "support_search": verify_support_search(
            reports["support_search"]
        ),
        "agentdojo": verify_agentdojo(reports["agentdojo"]),
        "symbolic_stress": verify_symbolic_stress(
            reports["symbolic_stress"]
        ),
    }
    raw_recomputation = recompute_raw_analyses(
        office_score_root,
        reports,
    )
    input_file_counts = {
        name: verify_input_hashes(report)
        for name, report in reports.items()
    }
    result = {
        "schema_version": 2,
        "status": "PASS",
        "experiment": "confirmatory_result_verification",
        "checks": checks,
        "raw_recomputation": raw_recomputation,
        "verified_input_file_counts": input_file_counts,
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in [
                Path(__file__).resolve(),
                ROOT / "scripts" / "artifact_integrity.py",
                ROOT / "scripts" / "verify_office_rerun.py",
                office_config,
                *RESULTS.values(),
            ]
        },
    }
    atomic_write_json(args.output, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "output": str(args.output),
                "result_families": len(checks),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
