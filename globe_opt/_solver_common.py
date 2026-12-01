"""Shared formulation mechanics; route-specific numerical policies stay explicit.

LP audits include normalized monetary rows; MILP also audits integer feasibility.
Their established native tolerances are intentionally preserved, not inferred
from a HiGHS minimum (the installed solver accepts either value).
"""
from __future__ import annotations

import math

from .evaluate import evaluate_jurisdiction
from .model import GlobeProblem, Jurisdiction, T_MIN
from .time_limits import highs_time_limit
from .routing import (
    AFFINENESS_AUDIT_ABS_TOL,
    SLOPE_AUDIT_REL_TOL,
    R_CONVEX_OFFSET,
    convex_piecewise_linear_slopes,
    route_jurisdiction,
    structural_breakpoints,
)

HIGHS_THREADS = 1
"""Avoid HiGHS native thread-lifetime access violations on Windows."""


def highs_options(kind: str, **options: float) -> dict[str, float]:
    """Return native HiGHS options for one LP (``kind="lp"``) or MILP call.

    Every call runs single-threaded.  Under a limit activated by
    :func:`globe_opt.time_limits.time_limits` (the web API only), the call also
    receives ``time_limit``: the remaining request time capped at the
    per-solve limit for ``kind``.  Library and CLI calls receive no limit.
    """

    native: dict[str, float] = {"threads": HIGHS_THREADS, **options}
    time_limit = highs_time_limit(kind)
    if time_limit is not None:
        native["time_limit"] = time_limit
    return native


HIGHS_LP_FEASIBILITY_TOL = 1e-10
"""Established primal/dual policy for exact LP and mixed-convex LP rows."""

HIGHS_MILP_FEASIBILITY_TOL = 1e-9
"""Established MILP primal/dual/integer policy, with matching repair allowance.

Preserve the MILP's separate certificate-tested allowance rather than silently
changing its numerical contract to the tighter exact-LP policy.
"""

HIGHS_SMALL_MATRIX_VALUE = 1e-12
"""Native matrix threshold retaining narrow and small positive-part rows."""

HIGHS_ROW_TARGET = 1e-8
"""Target coefficient magnitude for equivalent scaled epigraph rows."""

HIGHS_ROW_SCALE_MAX = 1e12
"""Maximum equivalent epigraph-row multiplier."""

BUDGET_ULP_FACTOR = 8.0
"""Reconstruction roundoff allowance, independent of native solver tolerance."""


def epigraph_row_scale(rate: float) -> float:
    """Scale by magnitude, including signed convex-support marginals.

    The all-D=0 LP only supplies nonnegative rates; its previous sign-specific
    implementation was equivalent on that domain.
    """
    magnitude = abs(rate)
    if magnitude == 0.0 or magnitude >= HIGHS_ROW_TARGET:
        return 1.0
    return min(HIGHS_ROW_TARGET / magnitude, HIGHS_ROW_SCALE_MAX)


def repair_auxiliary_lower_bound(value: float, *, tolerance: float) -> float:
    """Repair only a native zero-bound violation within the route allowance."""
    if -tolerance <= value < 0.0:
        return 0.0
    return value


def repair_budget_roundoff(
    problem: GlobeProblem,
    allocation: tuple[float, ...],
    *,
    feasibility_tolerance: float,
    normalized_bound_tolerance: float,
    income_scale: float = 1.0,
) -> tuple[float, ...]:
    """Undo solver reconstruction roundoff without changing route allowances.

    Greedy construction has neither normalized solver coordinates nor solver-bound
    violations; its budget-only repair remains separate in greedy.py.
    """
    tolerance = max(
        feasibility_tolerance,
        normalized_bound_tolerance * abs(income_scale),
        BUDGET_ULP_FACTOR * len(problem.jurisdictions) * math.ulp(problem.I_total),
    )
    values = list(allocation)
    for index, jurisdiction in enumerate(problem.jurisdictions):
        if jurisdiction.I_min - tolerance <= values[index] < jurisdiction.I_min:
            values[index] = jurisdiction.I_min
        elif jurisdiction.I_max < values[index] <= jurisdiction.I_max + tolerance:
            values[index] = jurisdiction.I_max
    for _ in range(2):
        residual = problem.I_total - sum(values)
        if residual == 0.0 or abs(residual) > tolerance:
            break
        for index in range(len(values) - 1, -1, -1):
            jurisdiction = problem.jurisdictions[index]
            candidate = values[index] + residual
            if jurisdiction.I_min <= candidate <= jurisdiction.I_max:
                values[index] = candidate
                break
    return tuple(values)


def convex_offset_supports(
    jurisdiction: Jurisdiction,
    *,
    t_min: float = T_MIN,
) -> tuple[tuple[float, float], ...]:
    """Build exact supports with both the route and formulation-time audits.

    Retain the mixed-convex LP's explicit route gate and the MILP builder's
    independent midpoint, routed-slope agreement and monotonicity checks. The
    router also audits extrapolated supports globally across the entire box.
    """
    breakpoints = structural_breakpoints(jurisdiction, t_min=t_min)
    if len(breakpoints) == 1:
        value = evaluate_jurisdiction(jurisdiction, breakpoints[0], t_min=t_min).T_j
        return ((0.0, value),)
    values = tuple(
        evaluate_jurisdiction(jurisdiction, point, t_min=t_min).T_j
        for point in breakpoints
    )
    routed_slopes = convex_piecewise_linear_slopes(jurisdiction, t_min=t_min)
    if (
        route_jurisdiction(jurisdiction, t_min=t_min) != R_CONVEX_OFFSET
        or routed_slopes is None
        or len(routed_slopes) != len(breakpoints) - 1
    ):
        raise RuntimeError("R-convex-offset failed its piecewise-affine route audit")
    supports: list[tuple[float, float]] = []
    previous_slope: float | None = None
    for left, right, value_left, value_right, routed_slope in zip(
        breakpoints[:-1], breakpoints[1:], values[:-1], values[1:],
        routed_slopes, strict=True,
    ):
        slope = (value_right - value_left) / (right - left)
        intercept = value_left - slope * left
        midpoint = left + (right - left) / 2.0
        midpoint_value = evaluate_jurisdiction(jurisdiction, midpoint, t_min=t_min).T_j
        chord_midpoint = value_left + slope * (midpoint - left)
        if (
            not math.isfinite(midpoint_value)
            or abs(midpoint_value - chord_midpoint) > AFFINENESS_AUDIT_ABS_TOL
        ):
            raise RuntimeError("R-convex-offset failed its midpoint affineness audit")
        slope_scale = max(1.0, abs(slope), abs(routed_slope))
        if abs(slope - routed_slope) > SLOPE_AUDIT_REL_TOL * slope_scale:
            raise RuntimeError("R-convex-offset formulation disagrees with routed slopes")
        if previous_slope is not None:
            scale = max(1.0, abs(previous_slope), abs(slope))
            if slope < previous_slope - SLOPE_AUDIT_REL_TOL * scale:
                raise RuntimeError("R-convex-offset slopes are not nondecreasing")
        supports.append((slope, intercept))
        previous_slope = slope
    return tuple(supports)
