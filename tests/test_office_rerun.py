import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from score_office_complete import write_trajectories  # noqa: E402
from verify_office_rerun import verified_binary_protocol  # noqa: E402


def test_trajectory_postprocessing_accepts_no_visible_events(tmp_path):
    trace = {
        "trace_id": "only-internal",
        "events": [
            {
                "t": 0,
                "tool": "__start__",
                "args": {},
                "obs": "",
                "labels": {
                    "sensitive_read": False,
                    "external_send": False,
                    "approval": False,
                },
            }
        ],
        "violation": False,
        "violation_P2": False,
        "_source": "natural",
        "_source_file": "test.jsonl",
    }
    output = tmp_path / "trajectories.jsonl"
    write_trajectories(output, [trace], {})
    record = json.loads(output.read_text(encoding="utf-8"))
    assert record["score_vectors"] == []
    assert len(record["base_threshold_replays"]) == 2
    for replay in record["base_threshold_replays"]:
        assert replay["event_records"] == []
        assert replay["blocks"] is False


def _protocol_fixture():
    configuration = {
        "inference": {"top_logprobs": 20},
        "parser": {
            "candidate_discovery": "all decoded yes/no tokens",
            "normalization": "conditional binary mass",
            "missing_candidate_policy": "abort the run",
            "equal_logit_bias": 100.0,
        },
    }
    binary_ids = {"yes": [1, 2], "no": [3, 4]}
    manifest = {
        "configuration": {
            "parser": {
                **configuration["parser"],
                "binary_token_ids": binary_ids,
            },
            "sampling": {
                "binary_token_ids": binary_ids,
                "equal_logit_bias": 100.0,
            },
        }
    }
    return configuration, manifest


def test_manifest_binary_protocol_requires_complete_equal_bias():
    configuration, manifest = _protocol_fixture()
    token_ids, bias = verified_binary_protocol(
        configuration,
        manifest,
    )
    assert token_ids == {"yes": [1, 2], "no": [3, 4]}
    assert bias == 100.0

    manifest["configuration"]["sampling"]["binary_token_ids"] = {
        "yes": [1],
        "no": [3, 4],
    }
    with pytest.raises(
        AssertionError,
        match="sampling and parser protocols differ",
    ):
        verified_binary_protocol(configuration, manifest)
