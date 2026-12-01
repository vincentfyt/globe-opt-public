"""Shape-routed solver for the complete frozen firm-side model."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from ._solver_common import (
    BUDGET_ULP_FACTOR,
    HIGHS_LP_FEASIBILITY_TOL,
    HIGHS_SMALL_MATRIX_VALUE,
    HIGHS_ROW_SCALE_MAX,
    HIGHS_ROW_TARGET,
    epigraph_row_scale as _epigraph_row_scale,
    repair_auxiliary_lower_bound,
    repair_budget_roundoff,
    convex_offset_supports as _convex_offset_supports,
    highs_options,
)
from .evaluate import Evaluation, JurisdictionReport, evaluate
from .lp import (
    LP_AUDIT_TOL,
    LP_FEASIBILITY_TOL,
    SUPPORTED_METHODS,
    solve_lp,
)
from .milp import (
    DEFAULT_K,
    MILPResult,
    solve_milp,
)
from .model import Certificate, GlobeProblem
from .time_limits import LP, checkpoint, raise_if_time_limited
from .routing import (
    AFFINENESS_AUDIT_ABS_TOL,
    R_CONVEX_LINEAR,
    R_CONVEX_OFFSET,
    R_PWL,
    route_problem,
)


CONVEX_AUXILIARY_ABS_TOL = 1e-13
"""D1/D2 roundoff allowance that still resolves D6's ``1e-12`` row."""

CONVEX_AUXILIARY_ULP_FACTOR = 256.0
"""D2 ULP allowance preserving Case I pinning at larger scales."""

CONVEX_OBJECTIVE_ULP_FACTOR = 256.0
"""D5 scale allowance matching the raw auxiliary audit at large values."""

CONVEX_AUXILIARY_BOUND_REPAIR_TOL = HIGHS_LP_FEASIBILITY_TOL
"""D6 repair limit for a raw auxiliary just below its zero bound."""

D5_NORMALIZED_BOUND_REPAIR_TOL = HIGHS_LP_FEASIBILITY_TOL
"""D5 repair allowance measured in HiGHS' normalized income units."""


# Bind route policy once; reconstruction and zero-bound repair have one implementation.
_repair_budget_roundoff = partial(
    repair_budget_roundoff,
    feasibility_tolerance=LP_FEASIBILITY_TOL,
    normalized_bound_tolerance=D5_NORMALIZED_BOUND_REPAIR_TOL,
)
_repair_auxiliary_lower_bound = partial(
    repair_auxiliary_lower_bound, tolerance=CONVEX_AUXILIARY_BOUND_REPAIR_TOL,
)


@dataclass(frozen=True, slots=True)
class ConvexResult:
    """Exact result from the mixed convex-linear/offset LP path."""

    allocation: tuple[float, ...]
    c: tuple[float | None, ...]
    y: tuple[float | None, ...]
    vartheta: tuple[float | None, ...]
    lower: float
    evaluation: Evaluation
    method: str
    routes: tuple[str, ...]

    @property
    def achieved(self) -> float:
        """Return the exact evaluator objective at the LP allocation."""

        return self.evaluation.total

    @property
    def gamma(self) -> float:
        """Return the exact-evaluation minus convex-LP audit gap."""

        return self.achieved - self.lower

    @property
    def objective(self) -> float:
        """Return the convex LP objective."""

        return self.lower

    @property
    def total(self) -> float:
        """Return the exact evaluator objective at the LP allocation."""

        return self.achieved

    @property
    def eps_sum(self) -> float:
        """Return zero because the convex path is exact."""

        return 0.0

    @property
    def certificate(self) -> Certificate:
        """Return the exact convex-path certificate."""

        return Certificate(self.lower, self.achieved, self.gamma, 0.0)

    @property
    def reports(self) -> tuple[JurisdictionReport, ...]:
        """Return exact evaluator reports."""

        return self.evaluation.reports

    @property
    def path(self) -> str:
        """Identify the distinct mixed-convex assembled path."""

        return "convex"


def _solve_convex(
    problem: GlobeProblem,
    *,
    method: str = "highs",
) -> ConvexResult:
    """Assemble and solve the exact mixed convex LP from P1-rev2."""

    if method not in SUPPORTED_METHODS:
        raise ValueError(f"method must be one of {sorted(SUPPORTED_METHODS)}")
    routes = route_problem(problem)
    if R_PWL in routes:
        raise ValueError("convex path cannot contain an R-pwl jurisdiction")

    jurisdictions = problem.jurisdictions
    t_min = problem.t_min
    n = len(jurisdictions)
    lower_sum = sum(item.I_min for item in jurisdictions)
    upper_sum = sum(item.I_max for item in jurisdictions)
    fixed: tuple[float, ...] | None = None
    if problem.I_total == lower_sum:
        fixed = tuple(item.I_min for item in jurisdictions)
    elif problem.I_total == upper_sum:
        fixed = tuple(item.I_max for item in jurisdictions)
    if fixed is not None:
        exact = evaluate(problem, fixed)
        return ConvexResult(
            allocation=fixed,
            c=tuple(
                report.C if route == R_CONVEX_LINEAR else None
                for route, report in zip(routes, exact.reports, strict=True)
            ),
            y=tuple(
                report.collected_top_up if route == R_CONVEX_LINEAR else None
                for route, report in zip(routes, exact.reports, strict=True)
            ),
            vartheta=tuple(
                report.T_j if route == R_CONVEX_OFFSET else None
                for route, report in zip(routes, exact.reports, strict=True)
            ),
            lower=exact.total,
            evaluation=exact,
            method=method,
            routes=routes,
        )

    remaining = problem.I_total - lower_sum
    income_scale = remaining if remaining > 0.0 else 1.0
    # Variables start with normalized residual incomes z.  Each D=0 block then
    # receives its literal S2 c/y pair; each offset-convex block receives only
    # P1-rev2's total-cost vartheta variable.
    objective: list[float] = [0.0] * n
    bounds: list[tuple[float, float | None]] = [
        (0.0, (item.I_max - item.I_min) / income_scale)
        for item in jurisdictions
    ]

    def append_variable(coefficient: float) -> int:
        variable = len(objective)
        objective.append(coefficient)
        bounds.append((0.0, None))
        return variable

    c_indices: list[int | None] = [None] * n
    y_indices: list[int | None] = [None] * n
    vartheta_indices: list[int | None] = [None] * n
    for index, route in enumerate(routes):
        if route == R_CONVEX_LINEAR:
            c_indices[index] = append_variable(1.0)
            y_indices[index] = append_variable(1.0)
        elif route == R_CONVEX_OFFSET:
            vartheta_indices[index] = append_variable(1.0)
        else:  # pragma: no cover - route guard above
            raise RuntimeError(f"unexpected convex route {route}")

    row_coefficients: list[dict[int, float]] = []
    rhs: list[float] = []

    def append_lower_epigraph(
        coefficients: dict[int, float],
        lower: float,
        *,
        marginal: float,
    ) -> None:
        scale = _epigraph_row_scale(marginal)
        row_coefficients.append(
            {column: -coefficient * scale for column, coefficient in coefficients.items()}
        )
        rhs.append(-lower * scale)

    for index, (jurisdiction, route) in enumerate(
        zip(jurisdictions, routes, strict=True)
    ):
        checkpoint()
        if route == R_CONVEX_LINEAR:
            c_index = c_indices[index]
            y_index = y_indices[index]
            if c_index is None or y_index is None:  # pragma: no cover
                raise RuntimeError("missing S2 auxiliary variables")
            covered_marginal = jurisdiction.tau * income_scale
            append_lower_epigraph(
                {c_index: 1.0, index: -covered_marginal},
                jurisdiction.tau * jurisdiction.I_min,
                marginal=covered_marginal,
            )
            collected_rate = jurisdiction.phi * jurisdiction.kappa_at(t_min)
            collected_marginal = collected_rate * income_scale
            append_lower_epigraph(
                {y_index: 1.0, index: -collected_marginal},
                collected_rate * (jurisdiction.I_min - jurisdiction.S),
                marginal=collected_marginal,
            )
            continue
        if route != R_CONVEX_OFFSET:  # pragma: no cover - route invariant
            raise RuntimeError(f"unexpected convex route {route}")
        vartheta_index = vartheta_indices[index]
        if vartheta_index is None:  # pragma: no cover
            raise RuntimeError("missing convex-offset vartheta variable")
        for slope, intercept in _convex_offset_supports(
            jurisdiction, t_min=t_min
        ):
            support_marginal = slope * income_scale
            append_lower_epigraph(
                {
                    vartheta_index: 1.0,
                    index: -support_marginal,
                },
                slope * jurisdiction.I_min + intercept,
                marginal=support_marginal,
            )

    variable_count = len(objective)
    inequality = np.zeros((len(row_coefficients), variable_count))
    for row, coefficients in enumerate(row_coefficients):
        for column, coefficient in coefficients.items():
            inequality[row, column] = coefficient
    equality = np.zeros((1, variable_count))
    equality[0, :n] = 1.0
    checkpoint()
    options = highs_options(
        LP,
        primal_feasibility_tolerance=HIGHS_LP_FEASIBILITY_TOL,
        dual_feasibility_tolerance=HIGHS_LP_FEASIBILITY_TOL,
        small_matrix_value=HIGHS_SMALL_MATRIX_VALUE,
    )
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Unrecognized options detected.*",
            category=OptimizeWarning,
        )
        raw = linprog(
            np.asarray(objective),
            A_ub=inequality,
            b_ub=np.asarray(rhs),
            A_eq=equality,
            b_eq=np.array([remaining / income_scale]),
            bounds=bounds,
            method=method,
            options=options,
        )
    raise_if_time_limited(LP, raw.status, options.get("time_limit"))
    if not raw.success or raw.x is None or raw.fun is None:
        raise RuntimeError(f"HiGHS convex LP failed: {raw.message}")

    solver_allocation = tuple(
        jurisdiction.I_min + income_scale * float(raw.x[index])
        for index, jurisdiction in enumerate(jurisdictions)
    )
    allocation = _repair_budget_roundoff(
        problem,
        solver_allocation,
        income_scale=income_scale,
    )
    solver_exact = evaluate(problem, solver_allocation)
    exact = evaluate(problem, allocation)
    c_values: list[float | None] = [None] * n
    y_values: list[float | None] = [None] * n
    vartheta_values: list[float | None] = [None] * n

    def audit_auxiliary(
        label: str,
        index: int,
        value: float,
        expected: float,
        *,
        row_scale: float,
        absolute_tolerance: float = CONVEX_AUXILIARY_ABS_TOL,
    ) -> None:
        scale = max(abs(value), abs(expected))
        tolerance = max(
            absolute_tolerance,
            CONVEX_AUXILIARY_ULP_FACTOR * math.ulp(scale),
            HIGHS_LP_FEASIBILITY_TOL / row_scale,
        )
        if abs(value - expected) > tolerance:
            raise RuntimeError(
                f"HiGHS convex LP did not pin {label}[{index}] to the exact "
                f"evaluator value: gap={value - expected}"
            )

    for index, (route, solver_report, report) in enumerate(
        zip(routes, solver_exact.reports, exact.reports, strict=True)
    ):
        if route == R_CONVEX_LINEAR:
            c_index = c_indices[index]
            y_index = y_indices[index]
            if c_index is None or y_index is None:  # pragma: no cover
                raise RuntimeError("missing solved S2 auxiliary variables")
            raw_c = _repair_auxiliary_lower_bound(float(raw.x[c_index]))
            raw_y = _repair_auxiliary_lower_bound(float(raw.x[y_index]))
            covered_scale = _epigraph_row_scale(
                jurisdictions[index].tau * income_scale
            )
            collected_scale = _epigraph_row_scale(
                jurisdictions[index].phi
                * jurisdictions[index].kappa_at(t_min)
                * income_scale
            )
            audit_auxiliary(
                "c",
                index,
                raw_c,
                solver_report.C,
                row_scale=covered_scale,
            )
            audit_auxiliary(
                "y",
                index,
                raw_y,
                solver_report.collected_top_up,
                row_scale=collected_scale,
            )
            c_values[index] = report.C
            y_values[index] = report.collected_top_up
        else:
            vartheta_index = vartheta_indices[index]
            if vartheta_index is None:  # pragma: no cover
                raise RuntimeError("missing solved vartheta variable")
            raw_vartheta = _repair_auxiliary_lower_bound(
                float(raw.x[vartheta_index])
            )
            supports = _convex_offset_supports(
                jurisdictions[index], t_min=t_min
            )
            support_values = tuple(
                slope * solver_allocation[index] + intercept
                for slope, intercept in supports
            )
            largest_support = max(support_values)
            active_row_scale = max(
                _epigraph_row_scale(slope * income_scale)
                for (slope, _), support_value in zip(
                    supports, support_values, strict=True
                )
                if largest_support - support_value <= AFFINENESS_AUDIT_ABS_TOL
            )
            audit_auxiliary(
                "vartheta",
                index,
                raw_vartheta,
                solver_report.T_j,
                row_scale=active_row_scale,
                absolute_tolerance=AFFINENESS_AUDIT_ABS_TOL,
            )
            vartheta_values[index] = report.T_j

    raw_lower = float(raw.fun)
    audit_scale = max(abs(raw_lower), abs(exact.total))
    audit_tolerance = max(
        LP_AUDIT_TOL,
        CONVEX_OBJECTIVE_ULP_FACTOR * math.ulp(audit_scale),
    )
    lower = exact.total if 0.0 < raw_lower - exact.total <= audit_tolerance else raw_lower
    result = ConvexResult(
        allocation=allocation,
        c=tuple(c_values),
        y=tuple(y_values),
        vartheta=tuple(vartheta_values),
        lower=lower,
        evaluation=exact,
        method=method,
        routes=routes,
    )
    feasibility_tolerance = max(
        LP_FEASIBILITY_TOL,
        BUDGET_ULP_FACTOR * n * math.ulp(problem.I_total),
    )
    if abs(sum(allocation) - problem.I_total) > feasibility_tolerance:
        raise RuntimeError("HiGHS convex LP returned an allocation that violates the budget")
    if any(
        income < jurisdiction.I_min - feasibility_tolerance
        or income > jurisdiction.I_max + feasibility_tolerance
        for jurisdiction, income in zip(jurisdictions, allocation, strict=True)
    ):
        raise RuntimeError("HiGHS convex LP returned an allocation outside its box bounds")
    if abs(result.gamma) > audit_tolerance:
        raise RuntimeError(
            "exact evaluator disagrees with the convex LP objective: "
            f"gap={result.gamma}"
        )
    return result


def solve(
    problem: GlobeProblem,
    *,
    method: str = "highs",
    K: int = DEFAULT_K,
) -> ConvexResult | MILPResult:
    """Classify jurisdiction shapes and dispatch to the exact LP or MILP."""

    if method not in SUPPORTED_METHODS:
        raise ValueError(f"method must be one of {sorted(SUPPORTED_METHODS)}")
    routes = route_problem(problem)
    if R_PWL in routes:
        return solve_milp(problem, K=K)
    if all(route == R_CONVEX_LINEAR for route in routes):
        exact_lp = solve_lp(problem, method=method)
        return ConvexResult(
            allocation=exact_lp.allocation,
            c=exact_lp.c,
            y=exact_lp.y,
            vartheta=(None,) * len(routes),
            lower=exact_lp.lower,
            evaluation=exact_lp.evaluation,
            method=exact_lp.method,
            routes=routes,
        )
    return _solve_convex(problem, method=method)


solve_problem = solve
