"""Focused tests for the witness-guided role-repair study."""

from __future__ import annotations

import importlib.util
import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = ROOT / "scripts"


def _load_script(name: str):
    path = SCRIPT_ROOT / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


study = _load_script("run_witness_guided_role_repair")
verify = _load_script("verify_witness_guided_role_repair")


def test_explicit_witness_drives_unique_three_backend_repair() -> None:
    report, roles = study.structural_repair_report()
    assert roles == (1, 1, -1)
    assert report["pre_repair"]["status"] == "FAIL"
    witness = report["pre_repair"]["witness"]
    assert witness["pivot"] == {
        "predicate_index": 2,
        "predicate_name": "approval",
        "pre_repair_role": 1,
        "repaired_role": -1,
    }
    replay = witness["independent_replay"]
    assert replay["lower_branch_final_bad"] is True
    assert replay["upper_branch_final_bad"] is False
    assert report["factorized_synthesis"]["admissible_roles"] == [[1], [1], [-1]]
    assert report["factorized_synthesis"]["admissible_role_names"] == [
        ["hazard"],
        ["hazard"],
        ["clearing"],
    ]
    checkers = report["post_repair"]["checkers"]
    assert set(checkers) == {
        "explicit_complete_domain_lattice",
        "sequential_symbolic",
        "sequential_z3",
    }
    assert all(record["pass"] is True for record in checkers.values())
    assert all(record["witness"] is None for record in checkers.values())


def test_binary64_boundary_enumeration_includes_both_neighbours() -> None:
    boundary = 0.2
    shifts = study.inspected_binary64_shifts([[0.3, 0.8, 0.7]], (1, 1, -1))
    assert 0.0 in shifts
    assert 0.5 in shifts
    assert boundary in shifts
    assert float(np.nextafter(boundary, -np.inf)) in shifts
    assert float(np.nextafter(boundary, np.inf)) in shifts
    assert shifts == sorted(set(shifts))
    assert all(0.0 <= value <= 0.5 and math.isfinite(value) for value in shifts)


def test_witness_trace_reverses_pre_repair_but_not_post_repair() -> None:
    policy = study._policy()
    # Approval fires at d=0.1 under the all-hazard role and is ordered first.
    # It therefore clears the latch at the higher shift, exposing the reversal.
    scores = [[0.9, 0.0, 0.4], [0.0, 0.9, 0.4]]
    pre = study.first_block_to_allow_transition(
        policy, scores, study.PRE_REPAIR_ROLES
    )
    post = study.first_block_to_allow_transition(
        policy, scores, study.EXPECTED_REPAIRED_ROLES
    )
    assert pre is not None
    assert pre["lower_blocks"] is True
    assert pre["upper_blocks"] is False
    assert post is None


def test_fixed_rank_and_exact_interval_shape() -> None:
    from calshield.calibration import upper_quantile_rank

    assert upper_quantile_rank(350, 0.05, 0.05) == 340
    zero = study.proportion_record(0, 350)
    assert zero["count"] == 0
    assert zero["total"] == 350
    assert zero["rate"] == 0.0
    lower, upper = zero["clopper_pearson_95"]
    assert lower == 0.0
    assert 0.0 < upper < 0.02


def test_result_writer_refuses_overwrite(tmp_path: Path) -> None:
    target = tmp_path / "result.json"
    study.write_new_json(target, {"first": 1})
    with pytest.raises(FileExistsError):
        study.write_new_json(target, {"second": 2})
    assert target.read_text(encoding="utf-8") == '{\n  "first": 1\n}\n'


@pytest.mark.parametrize(
    ("observed", "expected", "message"),
    [
        (
            {"aggregate": {"reversal_count": 1}},
            {"aggregate": {"reversal_count": 0}},
            "$.aggregate.reversal_count",
        ),
        (
            {"status": "PASS", "extra": True},
            {"status": "PASS"},
            "key mismatch",
        ),
        (
            {"count": 0.0},
            {"count": 0},
            "type mismatch",
        ),
        (
            {"ids": ["a"]},
            {"ids": ["a", "b"]},
            "length mismatch",
        ),
    ],
)
def test_verifier_rejects_tamper_and_schema_drift(
    observed, expected, message
) -> None:
    with pytest.raises(verify.VerificationError, match=re.escape(message)):
        verify.compare_exact(observed, expected)
