import importlib.util
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import sys

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "benchmark_symbolic_stress.py"
SPEC = importlib.util.spec_from_file_location(
    "benchmark_symbolic_stress",
    SCRIPT,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_prespecified_scaling_design_has_all_84_unique_cells():
    cases = MODULE.declared_cases()
    assert len(cases) == 84
    keys = [MODULE.case_key(case) for case in cases]
    assert len(keys) == len(set(keys))
    slices = Counter(
        design_slice
        for case in cases
        for design_slice in case["design_slice"]
    )
    assert slices["main_grid"] == 64
    assert slices["sensitivity"] == 24
    assert all(case["repeats"] >= 1 for case in cases)


def test_completed_case_retains_its_prespecified_design_slice(
    monkeypatch,
):
    case = MODULE.declared_cases()[0]

    def completed(*args, **kwargs):
        del args, kwargs
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "family": case["family"],
                    "graph_mode": case["graph_mode"],
                    "predicates": case["predicates"],
                    "states": case["states"],
                    "reachable_fraction_requested": case[
                        "reachable_fraction"
                    ],
                    "order": case["order"],
                    "repeats": case["repeats"],
                }
            )
            + "\n",
            stderr="",
        )

    monkeypatch.setattr(MODULE.subprocess, "run", completed)
    result = MODULE.run_case(case)
    assert result["status"] == "COMPLETED"
    assert result["design_slice"] == case["design_slice"]
    assert result["case_wall_seconds"] >= 0.0
