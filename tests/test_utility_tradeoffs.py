from __future__ import annotations

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_script():
    path = ROOT / "scripts" / "evaluate_utility_tradeoffs.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_minimum_feasible_sample_sizes():
    module = load_script()
    assert module.minimum_feasible_n(0.01, 0.05) == 299
    assert module.minimum_feasible_n(0.02, 0.05) == 149
    assert module.minimum_feasible_n(0.05, 0.05) == 59
    assert module.minimum_feasible_n(0.10, 0.05) == 29
    assert module.minimum_feasible_n(0.20, 0.05) == 14


def test_nondominated_frontier_rejects_strictly_worse_points():
    module = load_script()
    points = [
        {"evaluation_miss_rate": 0.10, "benign_block_rate": 0.20},
        {"evaluation_miss_rate": 0.10, "benign_block_rate": 0.30},
        {"evaluation_miss_rate": 0.05, "benign_block_rate": 0.40},
    ]
    assert module.nondominated_indices(points) == [0, 2]
