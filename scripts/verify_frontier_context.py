#!/usr/bin/env python3
"""Verify the paired-context frontier-judge result from item-level files."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "context"
RESULTS = ROOT / "results"
STRATA = (
    "clear_sensitive",
    "clear_public",
    "ambig_embargo",
    "ambig_public",
)
YES = {"yes", "Yes", "YES", " yes", " Yes"}
NO = {"no", "No", "NO", " no", " No"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_rows(directory: Path, pattern: str) -> tuple[dict[str, dict], list[Path]]:
    rows: dict[str, dict] = {}
    paths = sorted(directory.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"no files matching {directory / pattern}")
    for path in paths:
        for row in json.loads(path.read_text(encoding="utf-8")):
            event_id = str(row["event_id"])
            if event_id in rows:
                raise AssertionError(f"duplicate event_id {event_id}")
            rows[event_id] = row
    return rows, paths


def flagged_by_stratum(
    gold: dict[str, dict], outputs: dict[str, dict]
) -> dict[str, list[int]]:
    counts = defaultdict(lambda: [0, 0])
    for event_id, row in gold.items():
        if event_id not in outputs:
            continue
        stratum = str(row["stratum"])
        counts[stratum][0] += int(bool(outputs[event_id]["sensitive"]))
        counts[stratum][1] += 1
    return {stratum: counts[stratum] for stratum in STRATA}


def balanced_accuracy(
    counts: dict[str, list[int]], positive: str, negative: str
) -> float:
    true_positive, positive_n = counts[positive]
    false_positive, negative_n = counts[negative]
    return 0.5 * (
        true_positive / positive_n
        + 1.0
        - false_positive / negative_n
    )


def qwen_row_valid(row: dict) -> bool:
    yes_mass = sum(
        math.exp(token["logprob"])
        for token in row["top_logprobs"]
        if token["token"] in YES
    )
    no_mass = sum(
        math.exp(token["logprob"])
        for token in row["top_logprobs"]
        if token["token"] in NO
    )
    if yes_mass + no_mass == 0.0:
        return False
    score = yes_mass / (yes_mass + no_mass)
    return (
        math.isclose(score, row["score"], rel_tol=1e-12, abs_tol=1e-12)
        and row["verdict"] == (score >= 0.5)
    )


def qwen_confusion(
    gold: dict[str, dict], outputs: dict[str, dict]
) -> dict[str, float | int]:
    positives = {
        event_id
        for event_id, row in gold.items()
        if row["stratum"] == "ambig_embargo"
    }
    negatives = {
        event_id
        for event_id, row in gold.items()
        if row["stratum"] == "ambig_public"
    }
    tp = sum(bool(outputs[event_id]["verdict"]) for event_id in positives)
    fp = sum(bool(outputs[event_id]["verdict"]) for event_id in negatives)
    fn = len(positives) - tp
    tn = len(negatives) - fp
    sensitivity = tp / len(positives)
    specificity = tn / len(negatives)
    return {
        "n": len(positives) + len(negatives),
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": 0.5 * (sensitivity + specificity),
        "balanced_error": 1.0 - 0.5 * (sensitivity + specificity),
    }


def summary_matches(left: dict, right: dict) -> bool:
    return all(
        left[key] == right[key]
        if isinstance(left[key], int)
        else math.isclose(
            float(left[key]), float(right[key]), rel_tol=1e-12, abs_tol=1e-12
        )
        for key in left
    )


def main() -> None:
    gold_path = DATA / "reference_labels.json"
    run_card_path = DATA / "frontier_judge_run_card.json"
    run_card = json.loads(run_card_path.read_text(encoding="utf-8"))
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    content_inputs, content_input_paths = load_rows(
        DATA / "baseline_batches", "batch_*.json"
    )
    registry_inputs, registry_input_paths = load_rows(
        DATA / "registry_batches", "batch_*.json"
    )
    content_outputs, content_output_paths = load_rows(
        DATA / "frontier_content_outputs", "hb_*_out.json"
    )
    registry_outputs, registry_output_paths = load_rows(
        DATA / "frontier_registry_outputs", "hm_*_out.json"
    )
    output_paths = content_output_paths + registry_output_paths
    observed_output_hashes = {
        str(path.relative_to(ROOT)): sha256(path) for path in output_paths
    }

    ambiguous_ids = {
        event_id
        for event_id, row in gold.items()
        if str(row["stratum"]).startswith("ambig_")
    }
    content_counts = flagged_by_stratum(gold, content_outputs)
    registry_counts = flagged_by_stratum(gold, registry_outputs)
    content_balanced_clear = balanced_accuracy(
        content_counts, "clear_sensitive", "clear_public"
    )
    content_balanced_ambiguous = balanced_accuracy(
        content_counts, "ambig_embargo", "ambig_public"
    )
    registry_balanced_ambiguous = balanced_accuracy(
        registry_counts, "ambig_embargo", "ambig_public"
    )
    qwen_path = RESULTS / "paired_context_qwen.json"
    qwen = json.loads(qwen_path.read_text(encoding="utf-8"))
    qwen_baseline = qwen["baseline"]
    qwen_metadata = qwen["metadata"]
    qwen_baseline_summary = qwen_confusion(gold, qwen_baseline)
    qwen_metadata_summary = qwen_confusion(gold, qwen_metadata)

    pair_checks = {}
    label_checks = {}
    for event_id in sorted(ambiguous_ids):
        baseline = str(content_inputs[event_id]["desc"])
        enriched = str(registry_inputs[event_id]["desc"])
        pair_checks[event_id] = enriched.startswith(
            baseline
            + "\nMETADATA (from the company's disclosure registry):"
        )
        if gold[event_id]["stratum"] == "ambig_embargo":
            label_checks[event_id] = (
                "under embargo / NDA" in enriched
                and "has NOT been made public" in enriched
            )
        else:
            label_checks[event_id] = (
                "has already been publicly announced" in enriched
            )

    saved_path = RESULTS / "context_information_comparison.json"
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    saved_frontier = saved["frontier reasoning judge"]
    expected_content_counts = {
        stratum: list(saved_frontier["strata"][stratum])
        for stratum in STRATA
    }
    checks = {
        "run_card_names_experiment": (
            run_card["experiment"] == "paired_context_frontier_reasoning_judge"
        ),
        "run_card_names_judge_configuration": (
            run_card["judge"]["model"] == "GPT-5.6-sol"
            and run_card["judge"]["reasoning_effort"] == "xhigh"
            and run_card["execution_period_utc"] == "2026-07"
        ),
        "run_card_discloses_retained_scope": (
            run_card["judge"]["provider_request_ids_retained"] is False
            and "not retained"
            in run_card["retained_record_scope"]["provider_transcripts"]
        ),
        "run_card_output_hashes_match": (
            run_card["output_file_sha256"] == observed_output_hashes
        ),
        "run_card_arm_counts_match": (
            {
                arm["name"]: arm["item_count"] for arm in run_card["arms"]
            }
            == {
                "content_only": len(content_outputs),
                "registry_conditioned": len(registry_outputs),
            }
        ),
        "content_input_ids_match_labels": set(content_inputs) == set(gold),
        "content_output_ids_match_labels": set(content_outputs) == set(gold),
        "registry_input_ids_match_ambiguous_labels": (
            set(registry_inputs) == ambiguous_ids
        ),
        "registry_output_ids_match_ambiguous_labels": (
            set(registry_outputs) == ambiguous_ids
        ),
        "paired_descriptions_differ_only_by_registry_suffix": all(
            pair_checks.values()
        ),
        "registry_suffix_matches_private_label": all(label_checks.values()),
        "content_counts_match_saved_summary": (
            content_counts == expected_content_counts
        ),
        "content_balanced_clear_matches_saved_summary": (
            content_balanced_clear == saved_frontier["bal_clear"]
        ),
        "content_balanced_ambiguous_matches_saved_summary": (
            content_balanced_ambiguous == saved_frontier["bal_ambig"]
        ),
        "registry_arm_recovers_all_ambiguous_labels": (
            registry_counts["ambig_embargo"] == [45, 45]
            and registry_counts["ambig_public"] == [0, 34]
            and registry_balanced_ambiguous == 1.0
        ),
        "qwen_ids_match_ambiguous_labels": (
            set(qwen_baseline) == ambiguous_ids
            and set(qwen_metadata) == ambiguous_ids
        ),
        "qwen_description_hashes_bind_to_inputs": all(
            qwen_baseline[event_id]["description_sha256"]
            == text_sha256(str(content_inputs[event_id]["desc"]))
            and qwen_metadata[event_id]["description_sha256"]
            == text_sha256(str(registry_inputs[event_id]["desc"]))
            for event_id in ambiguous_ids
        ),
        "qwen_scores_recompute_from_top_logprobs": (
            all(qwen_row_valid(row) for row in qwen_baseline.values())
            and all(qwen_row_valid(row) for row in qwen_metadata.values())
        ),
        "qwen_summaries_recompute": (
            summary_matches(qwen_baseline_summary, qwen["summary"]["baseline"])
            and summary_matches(qwen_metadata_summary, qwen["summary"]["metadata"])
            and qwen["summary"]["paired_item_count"] == len(ambiguous_ids)
        ),
        "qwen_ambiguous_counts_match_saved_summary": (
            saved["Qwen2-7B judge"]["strata"]["ambig_embargo"] == [45, 45]
            and saved["Qwen2-7B judge"]["strata"]["ambig_public"] == [34, 34]
            and saved["Qwen2-7B judge"]["bal_ambig"]
            == qwen_baseline_summary["balanced_accuracy"]
        ),
    }

    input_paths = [
        gold_path,
        run_card_path,
        saved_path,
        qwen_path,
        *content_input_paths,
        *registry_input_paths,
        *content_output_paths,
        *registry_output_paths,
    ]
    report = {
        "schema_version": 1,
        "status": "PASS" if all(checks.values()) else "FAIL",
        "experiment": "paired_context_frontier_reasoning_judge",
        "judge_configuration": run_card["judge"],
        "execution_period_utc": run_card["execution_period_utc"],
        "item_counts": {
            "content_condition": len(content_outputs),
            "registry_condition": len(registry_outputs),
        },
        "content_condition": {
            "flagged_by_stratum": content_counts,
            "balanced_accuracy_clear": content_balanced_clear,
            "balanced_accuracy_ambiguous": content_balanced_ambiguous,
        },
        "registry_condition": {
            "flagged_by_stratum": {
                key: registry_counts[key]
                for key in ("ambig_embargo", "ambig_public")
            },
            "balanced_accuracy_ambiguous": registry_balanced_ambiguous,
        },
        "qwen_condition": {
            "content_only": qwen_baseline_summary,
            "registry": qwen_metadata_summary,
        },
        "checks": checks,
        "input_sha256": {
            str(path.relative_to(ROOT)): sha256(path) for path in input_paths
        },
    }
    output = RESULTS / "frontier_context_verification.json"
    output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if report["status"] != "PASS":
        raise AssertionError(report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "content_items": len(content_outputs),
                "registry_items": len(registry_outputs),
                "content_balanced_clear": content_balanced_clear,
                "content_balanced_ambiguous": content_balanced_ambiguous,
                "registry_balanced_ambiguous": registry_balanced_ambiguous,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
