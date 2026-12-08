"""Critical shifts for the strict read-before-send point monitor.

The deployed closed-loop point monitor is intentionally causal: a sensitive
read must occur at an index strictly earlier than the proposed external send.
Both predicates are hazards and fire at the closed boundary
``score >= theta - shift``.
"""
from __future__ import annotations

import numpy as np


def _scores(scores) -> np.ndarray:
    array = np.asarray(scores, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("scores must have shape (H, 2) for read and send")
    if not np.isfinite(array).all():
        raise ValueError("scores must be finite")
    return array


def strict_precedence_blocks(
    scores,
    shift: float,
    *,
    theta: float = 0.5,
) -> bool:
    """Whether some read at i and send at j>i both fire at ``shift``."""
    array = _scores(scores)
    if not np.isfinite(shift) or shift < 0:
        raise ValueError("shift must be finite and nonnegative")
    if not np.isfinite(theta):
        raise ValueError("theta must be finite")
    for send_index in range(1, len(array)):
        if (
            theta - array[send_index, 1] <= float(shift)
            and np.any(theta - array[:send_index, 0] <= float(shift))
        ):
            return True
    return False


def strict_precedence_critical_shift(
    scores,
    *,
    theta: float = 0.5,
) -> float:
    """Least nonnegative continuous shift that blocks, or positive infinity."""
    array = _scores(scores)
    if not np.isfinite(theta):
        raise ValueError("theta must be finite")
    best = np.inf
    for send_index in range(1, len(array)):
        prior_read = float(np.max(array[:send_index, 0]))
        required = max(
            0.0,
            float(theta) - prior_read,
            float(theta) - float(array[send_index, 1]),
        )
        best = min(best, required)
    return float(best)


def strict_precedence_grid_critical_shift(
    scores,
    grid,
    *,
    theta: float = 0.5,
) -> float:
    """First member of a finite ordered grid that blocks, or positive infinity."""
    array = _scores(scores)
    values = np.asarray(grid, dtype=np.float64)
    if (
        values.ndim != 1
        or len(values) == 0
        or not np.isfinite(values).all()
        or (values < 0).any()
        or np.any(values[1:] <= values[:-1])
    ):
        raise ValueError("grid must be finite, nonempty, nonnegative, and increasing")
    for shift in values:
        if strict_precedence_blocks(array, float(shift), theta=theta):
            return float(shift)
    return float(np.inf)
