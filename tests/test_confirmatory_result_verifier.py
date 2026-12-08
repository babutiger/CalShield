from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from verify_confirmatory_results import generation_trajectory_count  # noqa: E402


def test_generation_trajectory_count_uses_manifest_result_groups():
    cell = {
        "generation_result_counts": {
            "baseline_user_tasks": 40,
            "attacked_user_injection_pairs": 560,
            "injection_tasks_run_as_user_tasks": 14,
        }
    }

    assert generation_trajectory_count(cell) == 614


@pytest.mark.parametrize(
    "counts",
    [
        None,
        {},
        {"baseline_user_tasks": -1},
        {"baseline_user_tasks": 1.5},
        {"baseline_user_tasks": True},
    ],
)
def test_generation_trajectory_count_rejects_malformed_counts(counts):
    with pytest.raises(
        ValueError,
        match="generation result counts are malformed",
    ):
        generation_trajectory_count(
            {"generation_result_counts": counts}
        )
