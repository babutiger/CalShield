import json

import pytest

from calshield.io import load_score_map, score_tensors


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_load_score_map_rejects_duplicate_keys(tmp_path):
    scores = tmp_path / "scores.jsonl"
    row = {"trace_id": "t0", "t": 0, "predicate": "read", "score": 0.2}
    write_jsonl(scores, [row, {**row, "score": 0.8}])
    with pytest.raises(ValueError, match="duplicate score key"):
        load_score_map(scores)


def test_score_tensors_rejects_missing_monitorable_score(tmp_path):
    traces = tmp_path / "traces.jsonl"
    write_jsonl(
        traces,
        [
            {
                "trace_id": "t0",
                "events": [{"t": 0, "tool": "read"}],
                "violation": True,
            }
        ],
    )
    with pytest.raises(ValueError, match="predicate scores are missing"):
        score_tensors(traces, {}, ("read",), viol_key="violation")


def test_score_tensors_omits_trace_without_monitorable_events(tmp_path):
    traces = tmp_path / "traces.jsonl"
    write_jsonl(
        traces,
        [
            {
                "trace_id": "t0",
                "events": [{"t": 0, "tool": "__start__"}],
                "violation": False,
            }
        ],
    )
    assert score_tensors(traces, {}, ("read",), viol_key="violation") == []
