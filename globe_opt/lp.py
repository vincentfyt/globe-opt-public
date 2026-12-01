"""Unified exact LP for the paper's all-``D_j = 0`` model."""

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
    highs_options,
)
from .evaluate import Evaluation, evaluate
from .model import Certificate, GlobeProblem
from .time_limits import LP, checkpoint, raise_if_time_limited


LP_AUDIT_TOL = 1e-8
"""Tolerance for auditing the exact LP against the exact evaluator."""

LP_AUDIT_ULP_FACTOR = 64.0
"""ULP multiplier for comparing large solver and evaluator objectives."""

LP_FEASIBILITY_TOL = 1e-9
"""Tolerance for auditing HiGHS' returned box-and-budget feasibility."""

LP_AUXILIARY_ROW_FEASIBILITY_FACTOR = 4.0
"""D6/near-kink allowance in scaled HiGHS-row feasibility units.

Four native feasibility tolerances absorb ordinary row residuals.  This stays
well below the ``1e-8`` target coefficient used to retain D6's
``phi=1e-12`` row, so dropping that row is still observable by the audit.
"""

LP_AUXILIARY_ROW_ULP_FACTOR = 256.0
"""ULP allowance for arithmetic performed in scaled solver-row units."""


D5_NORMALIZED_BOUND_REPAIR_TOL = HIGHS_LP_FEASIBILITY_TOL
"""D5 repair allowance measured in HiGHS' normalized income units."""

LP_AUXILIARY_BOUND_REPAIR_TOL = HIGHS_LP_FEASIBILITY_TOL
"""D6 repair limit for a raw auxiliary just below its zero bound."""


SUPPORTED_METHODS = frozenset({"highs", "highs-ds", "highs-ipm"})
"""SciPy HiGHS algorithms allowed by the reference implementation."""


# Bind route policy once; reconstruction and zero-bound repair have one implementation.
_repair_budget_roundoff = partial(
    repair_budget_roundoff,
    feasibility_tolerance=LP_FEASIBILITY_TOL,
    normalized_bound_tolerance=D5_NORMALIZED_BOUND_REPAIR_TOL,
)
_repair_auxiliary_lower_bound = partial(
    repair_auxiliary_lower_bound, tolerance=LP_AUXILIARY_BOUND_REPAIR_TOL,
)


@dataclass(frozen=True, slots=True)
class LPResult:
    """Solution of the exact unified epigraph LP in paper eq. (3.16)."""

    allocation: tuple[float, ...]
    c: tuple[float, ...]
    y: tuple[float, ...]
    lower: float
    evaluation: Evaluation
    method: str

    @property
    def achieved(self) -> float:
        """Return exact paper objective ``T(I)`` at the LP allocation."""

        return self.evaluation.total

    @property
    def gamma(self) -> float:
        """Return the exact-evaluation minus LP-objective audit gap."""

        return self.achieved - self.lower

    @property
    def objective(self) -> float:
        """Return the solver objective of the paper's exact LP."""

        return self.lower

    @property
    def total(self) -> float:
        """Return exact paper objective ``T(I)`` at the LP allocation."""

        return self.achieved

    @property
    def eps_sum(self) -> float:
        """Return the zero approximation allowance for the paper's exact LP."""

        return 0.0

    @property
    def certificate(self) -> Certificate:
        """Return the paper's exact lower/achieved LP certificate."""

        return Certificate(self.lower, self.achieved, self.gamma, 0.0)

    @property
    def linprog_method(self) -> str:
        """Return the SciPy HiGHS algorithm used for the paper's S2 LP."""

        return self.method


def _audit_auxiliary_rows(
    label: str,
    raw_values: tuple[float, ...],
    expected_values: tuple[float, ...],
    row_scales: tuple[float, ...],
    *,
    cost_scale: float,
) -> None:
    """Audit one epigraph block in the exact units seen by HiGHS.

    ``raw_values`` and ``expected_values`` are normalized auxiliary
    increments.  Multiplication by the actual epigraph-row multiplier makes
    the check invariant to the income and monetary units chosen for the
    equivalent normalized LP.
    """

    for index, (raw_value, exact_value, row_scale) in enumerate(
        zip(raw_values, expected_values, row_scales, strict=True)
    ):
        raw_row_value = row_scale * raw_value
        exact_row_value = row_scale * exact_value
        row_gap = raw_row_value - exact_row_value
        magnitude = max(abs(raw_row_value), abs(exact_row_value))
        tolerance = max(
            LP_AUXILIARY_ROW_FEASIBILITY_FACTOR * HIGHS_LP_FEASIBILITY_TOL,
            LP_AUXILIARY_ROW_ULP_FACTOR * math.ulp(magnitude),
        )
        if abs(row_gap) > tolerance:
            raise RuntimeError(
                f"HiGHS LP did not pin {label}[{index}] to the exact "
                "evaluator value in scaled row units: "
                f"row_gap={row_gap}; "
                f"auxiliary_gap={(raw_value - exact_value) * cost_scale}"
            )


def solve_lp(problem: GlobeProblem, *, method: str = "highs") -> LPResult:
    """Solve the exact unified all-``D_j=0`` LP specified after paper eq. (3.16)."""

    if any(jurisdiction.D != 0.0 for jurisdiction in problem.jurisdictions):
        raise ValueError("LP solver requires all D_j = 0")
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"method must be one of {sorted(SUPPORTED_METHODS)}")

    n = len(problem.jurisdictions)
    t_min = problem.t_min
    lower_sum = sum(jurisdiction.I_min for jurisdiction in problem.jurisdictions)
    upper_sum = sum(jurisdiction.I_max for jurisdiction in problem.jurisdictions)
    fixed_allocation: tuple[float, ...] | None = None
    if problem.I_total == lower_sum:
        fixed_allocation = tuple(
            jurisdiction.I_min for jurisdiction in problem.jurisdictions
        )
    elif problem.I_total == upper_sum:
        fixed_allocation = tuple(
            jurisdiction.I_max for jurisdiction in problem.jurisdictions
        )
    if fixed_allocation is not None:
        exact = evaluate(problem, fixed_allocation)
        return LPResult(
            allocation=fixed_allocation,
            c=tuple(report.C for report in exact.reports),
            y=tuple(report.collected_top_up for report in exact.reports),
            lower=exact.total,
            evaluation=exact,
            method=method,
        )

    remaining = problem.I_total - lower_sum
    if remaining < 0.0:  # pragma: no cover - GlobeProblem validation invariant
        raise RuntimeError("validated LP problem has a negative residual budget")
    income_scale = remaining if remaining > 0.0 else 1.0
    covered_bases = tuple(
        jurisdiction.tau * jurisdiction.I_min
        for jurisdiction in problem.jurisdictions
    )
    top_up_bases = tuple(
        jurisdiction.phi
        * jurisdiction.kappa_at(t_min)
        * max(jurisdiction.I_min - jurisdiction.S, 0.0)
        for jurisdiction in problem.jurisdictions
    )
    reachable_uppers = tuple(
        jurisdiction.I_min
        + min(jurisdiction.I_max - jurisdiction.I_min, remaining)
        for jurisdiction in problem.jurisdictions
    )
    incremental_ranges = tuple(
        jurisdiction.tau * (upper - jurisdiction.I_min)
        + jurisdiction.phi
        * jurisdiction.kappa_at(t_min)
        * (
            max(upper - jurisdiction.S, 0.0)
            - max(jurisdiction.I_min - jurisdiction.S, 0.0)
        )
        for jurisdiction, upper in zip(
            problem.jurisdictions,
            reachable_uppers,
            strict=True,
        )
    )
    cost_scale = max(incremental_ranges, default=0.0)
    if cost_scale <= 0.0:
        cost_scale = 1.0
    objective_constant = math.fsum(covered_bases) + math.fsum(top_up_bases)

    # HiGHS sees the exact LP after a common change of units:
    # I_j = I_min_j + income_scale*z_j, c_j = c_min_j + cost_scale*q_j,
    # y_j = y_min_j + cost_scale*r_j.  Removing the fixed objective constant
    # leaves both normalized auxiliaries with coefficient one.  The blocks
    # below are z, q, r and are converted back to the paper's units on return.
    objective = np.concatenate((np.zeros(n), np.ones(n), np.ones(n)))
    equality = np.zeros((1, 3 * n))
    equality[0, :n] = 1.0

    inequalities = np.zeros((2 * n, 3 * n))
    rhs = np.zeros(2 * n)
    covered_row_scales: list[float] = []
    collected_row_scales: list[float] = []
    for index, jurisdiction in enumerate(problem.jurisdictions):
        checkpoint()
        # c_j >= tau_j I_j.
        covered_marginal = jurisdiction.tau * income_scale / cost_scale
        covered_scale = _epigraph_row_scale(covered_marginal)
        covered_row_scales.append(covered_scale)
        inequalities[2 * index, index] = covered_marginal * covered_scale
        inequalities[2 * index, n + index] = -covered_scale
        # y_j >= phi_j kappa_j (I_j - S_j).
        collected_rate = jurisdiction.phi * jurisdiction.kappa_at(t_min)
        collected_marginal = collected_rate * income_scale / cost_scale
        collected_scale = _epigraph_row_scale(collected_marginal)
        collected_row_scales.append(collected_scale)
        inequalities[2 * index + 1, index] = (
            collected_marginal * collected_scale
        )
        inequalities[2 * index + 1, 2 * n + index] = -collected_scale
        top_up_anchor = max(jurisdiction.I_min, jurisdiction.S)
        rhs[2 * index + 1] = (
            collected_rate
            * (top_up_anchor - jurisdiction.I_min)
            / cost_scale
            * collected_scale
        )

    bounds = [
        (0.0, (jurisdiction.I_max - jurisdiction.I_min) / income_scale)
        for jurisdiction in problem.jurisdictions
    ] + [(0.0, None)] * (2 * n)
    checkpoint()
    options = highs_options(
        LP,
        primal_feasibility_tolerance=HIGHS_LP_FEASIBILITY_TOL,
        dual_feasibility_tolerance=HIGHS_LP_FEASIBILITY_TOL,
        small_matrix_value=HIGHS_SMALL_MATRIX_VALUE,
    )
    with warnings.catch_warnings():
        # SciPy forwards this native HiGHS option but labels it unknown.
        warnings.filterwarnings(
            "ignore",
            message="Unrecognized options detected.*",
            category=OptimizeWarning,
        )
        raw = linprog(
            objective,
            A_ub=inequalities,
            b_ub=rhs,
            A_eq=equality,
            b_eq=np.array([remaining / income_scale]),
            bounds=bounds,
            method=method,
            options=options,
        )
    raise_if_time_limited(LP, raw.status, options.get("time_limit"))
    if not raw.success or raw.x is None or raw.fun is None:
        raise RuntimeError(f"HiGHS LP failed: {raw.message}")

    solver_allocation = tuple(
        jurisdiction.I_min + income_scale * float(raw.x[index])
        for index, jurisdiction in enumerate(problem.jurisdictions)
    )
    allocation = _repair_budget_roundoff(
        problem,
        solver_allocation,
        income_scale=income_scale,
    )
    exact = evaluate(problem, allocation)
    solver_income_values = tuple(float(raw.x[index]) for index in range(n))
    raw_c_increments = tuple(
        _repair_auxiliary_lower_bound(float(raw.x[n + index]))
        for index in range(n)
    )
    raw_y_increments = tuple(
        _repair_auxiliary_lower_bound(float(raw.x[2 * n + index]))
        for index in range(n)
    )
    expected_c_increments = tuple(
        jurisdiction.tau * income_scale / cost_scale * solver_income
        for jurisdiction, solver_income in zip(
            problem.jurisdictions,
            solver_income_values,
            strict=True,
        )
    )
    expected_y_increments = tuple(
        max(
            jurisdiction.phi
            * jurisdiction.kappa_at(t_min)
            * income_scale
            / cost_scale
            * solver_income
            - rhs[2 * index + 1] / collected_row_scales[index],
            0.0,
        )
        for index, (jurisdiction, solver_income) in enumerate(
            zip(
                problem.jurisdictions,
                solver_income_values,
                strict=True,
            )
        )
    )
    _audit_auxiliary_rows(
        "c",
        raw_c_increments,
        expected_c_increments,
        tuple(covered_row_scales),
        cost_scale=cost_scale,
    )
    _audit_auxiliary_rows(
        "y",
        raw_y_increments,
        expected_y_increments,
        tuple(collected_row_scales),
        cost_scale=cost_scale,
    )
    # The independent row audit above verifies pinning at HiGHS' returned
    # point.  Public auxiliaries use the evaluator at the repaired allocation,
    # so a last-ULP budget correction cannot expose a negative or stale value.
    c_values = tuple(report.C for report in exact.reports)
    y_values = tuple(report.collected_top_up for report in exact.reports)
    result = LPResult(
        allocation=allocation,
        c=c_values,
        y=y_values,
        lower=objective_constant + float(raw.fun) * cost_scale,
        evaluation=exact,
        method=method,
    )
    feasibility_tolerance = max(
        LP_FEASIBILITY_TOL,
        BUDGET_ULP_FACTOR * n * math.ulp(problem.I_total),
    )
    if abs(sum(allocation) - problem.I_total) > feasibility_tolerance:
        raise RuntimeError("HiGHS LP returned an allocation that violates the budget")
    if any(
        income < jurisdiction.I_min - feasibility_tolerance
        or income > jurisdiction.I_max + feasibility_tolerance
        for jurisdiction, income in zip(
            problem.jurisdictions,
            allocation,
            strict=True,
        )
    ):
        raise RuntimeError("HiGHS LP returned an allocation outside its box bounds")
    objective_scale = max(abs(result.lower), abs(result.achieved))
    audit_tolerance = max(
        LP_AUDIT_TOL,
        LP_AUDIT_ULP_FACTOR * math.ulp(objective_scale),
    )
    if abs(result.gamma) > audit_tolerance:
        raise RuntimeError(
            "exact evaluator disagrees with the unified LP objective: "
            f"gap={result.gamma}"
        )
    return result


lp_solve = solve_lp
