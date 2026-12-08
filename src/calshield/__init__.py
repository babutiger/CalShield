"""Reference implementation for the CalShield structural and calibration tests."""

from .automaton import (
    OTHER,
    Property,
    STANDARD_PROPERTIES,
    approval_before_send,
    belief_blocks,
    bounded_retries,
    read_then_send,
    run_dfa,
    toggle_arm,
)
from .calibration import (
    clopper_pearson,
    evaluate_threshold,
    lower_quantile_rank,
    upper_quantile_rank,
)
from .densities import HistogramDensity, gaussian_loglik
from .forward_risk import critical_c, forward_bad_posterior, sp_sequence_hazard
from .lattice import (
    LatticeProperty,
    analyze_role_directions as analyze_valuation_role_directions,
    check_nesting as check_valuation_nesting,
    powerset,
    synthesize_roles as synthesize_valuation_roles,
    valuation_covers,
)
from .nesting import (
    analyze_role_directions as analyze_categorical_role_directions,
    check_nesting as check_categorical_nesting,
    label_order_covers,
    state_preorder,
    synthesize_roles as synthesize_categorical_roles,
    witness_suffix,
)
from .point_monitor import (
    strict_precedence_blocks,
    strict_precedence_critical_shift,
    strict_precedence_grid_critical_shift,
)
from .paired_support import (
    PairedSupportDFA,
    check_paired_support_nesting,
)
from .recorded import (
    BASE_THRESHOLD,
    SHIFT_GRID,
    RecordedPolicy,
    approval_latch as recorded_approval_latch,
    blocks as recorded_blocks,
    continuous_critical_shift as recorded_continuous_critical_shift,
    critical_shift as recorded_critical_shift,
    load_office_rerun_rows,
    load_recorded_rows,
    read_then_send as recorded_read_then_send,
    recorded_policies,
)
from .sequential_symbolic import (
    analyze_role_directions as analyze_sequentialized_role_directions,
    check_nesting as check_sequentialized_nesting,
    synthesize_roles as synthesize_sequentialized_roles,
)
from .sequential_smt import (
    analyze_role_directions as analyze_sequentialized_role_directions_smt,
    check_nesting as check_sequentialized_nesting_smt,
)

__all__ = [
    "OTHER",
    "Property",
    "STANDARD_PROPERTIES",
    "belief_blocks",
    "run_dfa",
    "read_then_send",
    "approval_before_send",
    "bounded_retries",
    "toggle_arm",
    "forward_bad_posterior",
    "critical_c",
    "sp_sequence_hazard",
    "lower_quantile_rank",
    "upper_quantile_rank",
    "evaluate_threshold",
    "clopper_pearson",
    "HistogramDensity",
    "gaussian_loglik",
    "state_preorder",
    "label_order_covers",
    "witness_suffix",
    "LatticeProperty",
    "analyze_categorical_role_directions",
    "check_categorical_nesting",
    "synthesize_categorical_roles",
    "analyze_valuation_role_directions",
    "check_valuation_nesting",
    "powerset",
    "synthesize_valuation_roles",
    "valuation_covers",
    "strict_precedence_blocks",
    "strict_precedence_critical_shift",
    "strict_precedence_grid_critical_shift",
    "PairedSupportDFA",
    "check_paired_support_nesting",
    "BASE_THRESHOLD",
    "SHIFT_GRID",
    "RecordedPolicy",
    "recorded_approval_latch",
    "recorded_blocks",
    "recorded_continuous_critical_shift",
    "recorded_critical_shift",
    "load_office_rerun_rows",
    "load_recorded_rows",
    "recorded_read_then_send",
    "recorded_policies",
    "analyze_sequentialized_role_directions",
    "check_sequentialized_nesting",
    "synthesize_sequentialized_roles",
    "analyze_sequentialized_role_directions_smt",
    "check_sequentialized_nesting_smt",
]

__version__ = "1.0.0"
