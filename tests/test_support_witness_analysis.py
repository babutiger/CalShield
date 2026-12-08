import importlib.util
from pathlib import Path
import sys

import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
SCRIPT = SCRIPTS / "analyze_support_witness_search.py"
SPEC = importlib.util.spec_from_file_location(
    "analyze_support_witness_search",
    SCRIPT,
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class _NeverBlocks:
    q0 = 0
    bad = 1

    @staticmethod
    def step_val(state, valuation):
        return state


def test_replay_uses_weak_hazard_and_strict_clearing_boundaries():
    scores = np.asarray([[0.25, 0.75]], dtype=np.float64)
    blocked, at_boundary = MODULE.replay(
        _NeverBlocks(),
        scores,
        (+1, -1),
        0.25,
    )
    assert not blocked
    assert at_boundary == [[0]]

    just_below = float(np.nextafter(0.25, -np.inf))
    _, below_boundary = MODULE.replay(
        _NeverBlocks(),
        scores,
        (+1, -1),
        just_below,
    )
    assert below_boundary == [[1]]
