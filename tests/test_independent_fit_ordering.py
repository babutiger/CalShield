import copy
import importlib.util
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUNNER = load_script("run_independent_fit_ordering")
VERIFIER = load_script("verify_independent_fit_ordering")


def test_fixed_grids_have_exact_sizes_endpoints_and_strict_order():
    for size in RUNNER.GRID_SIZES:
        grid = RUNNER.fixed_grid(size)
        assert len(grid) == size
        assert grid[0] == 0.0
        assert grid[-1] == 0.5
        assert all(left < right for left, right in zip(grid, grid[1:]))


def test_split_is_deterministic_disjoint_and_exhaustive():
    ids = tuple(f"trace-{index}" for index in range(20))
    first = RUNNER.split_trace_ids(
        ids, seed=2718, fit_count=4, calibration_count=10
    )
    second = RUNNER.split_trace_ids(
        ids, seed=2718, fit_count=4, calibration_count=10
    )
    assert first == second
    assert {len(first[name]) for name in first} == {4, 6, 10}
    sets = [set(values) for values in first.values()]
    assert not any(
        sets[left] & sets[right]
        for left in range(len(sets))
        for right in range(left + 1, len(sets))
    )
    assert set().union(*sets) == set(ids)


def test_fit_order_uses_fixed_fit_key():
    candidates = (0.0, 0.25, 0.5)
    fit_violations = np.asarray([0.1, 0.2, 0.4, np.inf])
    fit_benign = np.asarray([0.15, 0.3, np.inf])
    observed = RUNNER.make_fit_order(
        candidates, fit_violations, fit_benign
    )
    evidence = {
        shift: (
            RUNNER.binomial_lower_tail(
                len(fit_violations),
                int(np.count_nonzero(fit_violations > shift)),
            ),
            int(np.count_nonzero(fit_benign <= shift)),
            shift,
        )
        for shift in candidates
    }
    assert observed == tuple(sorted(candidates, key=evidence.__getitem__))


def test_multiple_testing_rules_match_fixed_definitions():
    candidates = (0.0, 0.1, 0.2)
    pvalues = {
        0.0: Fraction("0.001"),
        0.1: Fraction("0.01"),
        0.2: Fraction("0.2"),
    }
    bonferroni = RUNNER.select_bonferroni(candidates, pvalues)
    assert bonferroni == (0.0, (0.0, 0.1), 3)
    holm = RUNNER.select_holm(candidates, pvalues)
    assert holm == (0.0, (0.0, 0.1), 3)
    natural = RUNNER.select_fixed_sequence(
        tuple(reversed(candidates)), pvalues
    )
    assert natural == (None, (), 1)
    fit_ordered = RUNNER.select_fixed_sequence(
        (0.0, 0.1, 0.2), pvalues
    )
    assert fit_ordered == (0.0, (0.0, 0.1), 3)


def test_verifier_rejects_tamper_and_nonfinite_json(tmp_path):
    expected = {"status": "PASS", "settings": [{"selected_shift": 0.1}]}
    VERIFIER.assert_exact_report(copy.deepcopy(expected), expected)
    tampered = copy.deepcopy(expected)
    tampered["settings"][0]["selected_shift"] = 0.2
    with pytest.raises(AssertionError):
        VERIFIER.assert_exact_report(tampered, expected)

    bad = tmp_path / "bad.json"
    bad.write_text('{"status":"PASS","value":NaN}\\n', encoding="utf-8")
    with pytest.raises(ValueError):
        VERIFIER.load_json_strict(bad)


def test_verifier_rejects_numeric_type_coercion():
    expected = {
        "status": "PASS",
        "count": 1,
        "flag": True,
        "value": 1.0,
    }
    for key, replacement in (
        ("count", 1.0),
        ("flag", 1),
        ("value", 1),
    ):
        observed = copy.deepcopy(expected)
        observed[key] = replacement
        with pytest.raises(VERIFIER.VerificationError):
            VERIFIER.assert_exact_report(observed, expected)


def test_verifier_rejects_noncanonical_inputs(tmp_path):
    with pytest.raises(VERIFIER.VerificationError):
        VERIFIER.require_canonical_path(
            tmp_path / "result.json",
            VERIFIER.RESULT,
            "result",
        )
    with pytest.raises(VERIFIER.VerificationError):
        VERIFIER.require_canonical_path(
            tmp_path / "scores",
            VERIFIER.SCORE_ROOT,
            "score root",
        )


def test_verifier_hash_check_is_fail_closed(tmp_path):
    frozen = tmp_path / "frozen.txt"
    frozen.write_text("one\n", encoding="utf-8")
    digest = VERIFIER.sha256(frozen)
    VERIFIER.require_sha256(frozen, digest)
    frozen.write_text("two\n", encoding="utf-8")
    with pytest.raises(VERIFIER.VerificationError):
        VERIFIER.require_sha256(frozen, digest)


def test_writer_refuses_to_overwrite(tmp_path):
    output = tmp_path / "result.json"
    RUNNER.write_new_json(output, {"status": "PASS"})
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "PASS"
    with pytest.raises(FileExistsError):
        RUNNER.write_new_json(output, {"status": "PASS"})
