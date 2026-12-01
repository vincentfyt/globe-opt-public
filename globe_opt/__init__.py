"""Pure optimization tools for the paper's frozen GloBE model."""

from .baseline import (
    baseline_allocation,
    classify_breakpoint,
    compare_allocation,
    derive_width_proportional,
    evaluate_baseline,
)
from .classify import (
    ScreeningResult,
    classify_allocation,
    classify_jurisdiction,
    screening_map,
)
from .enumeration import EnumerationResult, candidate_set, solve_enumeration
from .evaluate import (
    Evaluation,
    JurisdictionReport,
    evaluate,
    evaluate_allocation,
    evaluate_jurisdiction,
)
from .greedy import GreedyResult, solve_greedy
from .lp import LPResult, solve_lp
from .milp import MILPResult, solve_milp
from .model import (
    BASELINE_TOL,
    FEASIBILITY_CONDITION,
    T_MIN,
    T_MIN_CONDITION,
    Certificate,
    GlobeProblem,
    Jurisdiction,
    Model,
    Problem,
    cure_threshold,
    kappa_j,
    validate_t_min,
)
from .routing import (
    R_CONVEX_LINEAR,
    R_CONVEX_OFFSET,
    R_PWL,
    route_jurisdiction,
    route_problem,
)
from .solver import ConvexResult, solve, solve_problem

__all__ = [
    "BASELINE_TOL",
    "baseline_allocation",
    "classify_breakpoint",
    "compare_allocation",
    "derive_width_proportional",
    "evaluate_baseline",
    "Evaluation",
    "Certificate",
    "ConvexResult",
    "EnumerationResult",
    "FEASIBILITY_CONDITION",
    "GlobeProblem",
    "GreedyResult",
    "Jurisdiction",
    "JurisdictionReport",
    "LPResult",
    "MILPResult",
    "Model",
    "Problem",
    "R_CONVEX_LINEAR",
    "R_CONVEX_OFFSET",
    "R_PWL",
    "ScreeningResult",
    "T_MIN",
    "T_MIN_CONDITION",
    "validate_t_min",
    "evaluate",
    "evaluate_allocation",
    "evaluate_jurisdiction",
    "candidate_set",
    "classify_allocation",
    "classify_jurisdiction",
    "cure_threshold",
    "kappa_j",
    "screening_map",
    "route_jurisdiction",
    "route_problem",
    "solve",
    "solve_enumeration",
    "solve_greedy",
    "solve_lp",
    "solve_milp",
    "solve_problem",
]
