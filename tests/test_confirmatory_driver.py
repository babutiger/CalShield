import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_confirmatory_studies.py"
SPEC = importlib.util.spec_from_file_location(
    "run_confirmatory_studies",
    SCRIPT,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
CONFIG = json.loads(
    (ROOT / "configs" / "confirmatory_agentdojo.json").read_text()
)


def test_generation_cell_filter_does_not_rerun_completed_cells():
    selected = {"qwen_b_workspace_important"}
    qwen = MODULE.selected_generation_cells(
        CONFIG,
        "qwen",
        selected,
    )
    mistral = MODULE.selected_generation_cells(
        CONFIG,
        "mistral",
        selected,
    )
    assert [cell["cell"] for cell in qwen] == [
        "qwen_b_workspace_important"
    ]
    assert mistral == []


def test_generation_cell_filter_rejects_unknown_names():
    with pytest.raises(ValueError, match="unknown generation cells"):
        MODULE.selected_generation_cells(
            CONFIG,
            "qwen",
            {"not_a_cell"},
        )


def test_full_driver_runs_verification_before_completion(monkeypatch):
    events = []
    monkeypatch.setattr(
        MODULE,
        "parse_args",
        lambda: SimpleNamespace(
            config=MODULE.CONFIG,
            agentdojo_python=Path(MODULE.sys.executable),
            office_config=MODULE.OFFICE_CONFIG,
            office_score_root=MODULE.OFFICE_SCORE_ROOT,
            stage=None,
            generation_workers=1,
            cell=None,
        ),
    )
    monkeypatch.setattr(
        MODULE,
        "announce",
        lambda message, **fields: events.append(message),
    )
    monkeypatch.setattr(MODULE, "stage_prepare", lambda *_: None)
    monkeypatch.setattr(MODULE, "stage_generation", lambda *_: None)
    monkeypatch.setattr(MODULE, "stage_scoring", lambda *_: None)
    monkeypatch.setattr(MODULE, "stage_analysis", lambda *_: None)
    monkeypatch.setattr(MODULE, "stage_scaling", lambda: None)
    monkeypatch.setattr(
        MODULE,
        "stage_verification",
        lambda *_: events.append("verification_executed"),
    )

    MODULE.main()

    assert events[-2:] == [
        "stage_completed",
        "confirmatory_run_completed",
    ]
    assert events.index("verification_executed") < events.index(
        "confirmatory_run_completed"
    )


def test_partial_driver_does_not_claim_full_completion(monkeypatch):
    events = []
    monkeypatch.setattr(
        MODULE,
        "parse_args",
        lambda: SimpleNamespace(
            config=MODULE.CONFIG,
            agentdojo_python=Path(MODULE.sys.executable),
            office_config=MODULE.OFFICE_CONFIG,
            office_score_root=MODULE.OFFICE_SCORE_ROOT,
            stage=["scaling"],
            generation_workers=1,
            cell=None,
        ),
    )
    monkeypatch.setattr(
        MODULE,
        "announce",
        lambda message, **fields: events.append(message),
    )
    monkeypatch.setattr(MODULE, "stage_scaling", lambda: None)

    MODULE.main()

    assert events[-1] == "partial_run_completed"
    assert "confirmatory_run_completed" not in events
