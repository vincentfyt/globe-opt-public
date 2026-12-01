"""Shape-based jurisdiction routing for the patched paper formulation.

Convex routes are deliberately conservative.  A jurisdiction is sent to the
offset epigraph only after the exact evaluator confirms that every affine
piece has a nondecreasing slope.  Any smooth concave piece, failed audit, or
non-finite diagnostic sends the jurisdiction to the general PWL route.
"""

from __future__ import annotations

import math

from .evaluate import evaluate_jurisdiction
from .model import GlobeProblem, Jurisdiction, T_MIN
from .time_limits import checkpoint


R_CONVEX_LINEAR = "R-convex-linear"
R_CONVEX_OFFSET = "R-convex-offset"
R_PWL = "R-pwl"

AFFINENESS_AUDIT_ABS_TOL = 1e-9
"""Absolute midpoint-audit tolerance required by D1/P1-rev2."""

SLOPE_AUDIT_REL_TOL = 1e-10
"""Relative slope allowance motivated by D1 near-degenerate kinks."""


def _require_jurisdiction(jurisdiction: Jurisdiction) -> Jurisdiction:
    if not isinstance(jurisdiction, Jurisdiction):
        raise ValueError("jurisdiction must be a Jurisdiction")
    return jurisdiction


def structural_breakpoints(
    jurisdiction: Jurisdiction,
    *,
    t_min: float = T_MIN,
) -> tuple[float, ...]:
    """Return box endpoints and every distinct in-box structural kink.

    Deduplication is exact.  In particular, two representable kink values are
    never merged merely because they are numerically close: that could erase a
    real affine piece and invalidate the P1-rev2 shape gate.
    """

    jurisdiction = _require_jurisdiction(jurisdiction)
    values = {jurisdiction.I_min, jurisdiction.I_max}
    for candidate in (
        jurisdiction.S,
        jurisdiction.D,
        jurisdiction.istar_at(t_min),
    ):
        if (
            math.isfinite(candidate)
            and jurisdiction.I_min <= candidate <= jurisdiction.I_max
        ):
            values.add(float(candidate))
    result = tuple(sorted(values))
    if any(right <= left for left, right in zip(result, result[1:])):
        raise RuntimeError("structural breakpoints must be strictly increasing")
    return result


def smooth_concave_interval(
    jurisdiction: Jurisdiction,
    *,
    t_min: float = T_MIN,
) -> tuple[float, float] | None:
    """Return the clipped interval carrying the exact evaluator's ``-A/I`` term.

    The returned pair describes the closure of a positive-length open smooth
    piece.  No numerical tolerance is used here: if the exact model has any
    positive-length strictly concave piece, the safe route is R-pwl.
    """

    jurisdiction = _require_jurisdiction(jurisdiction)
    # Test factors individually so a mathematically positive curvature term
    # cannot disappear through floating-point underflow.  P1-rev says that any
    # doubt must choose the safe incremental route.  The curvature factor
    # ``phi*tau*D*S`` carries no ``t_min``; only the interval it lives on does.
    if not all(
        factor > 0.0
        for factor in (
            jurisdiction.phi,
            jurisdiction.tau,
            jurisdiction.D,
            jurisdiction.S,
        )
    ):
        return None

    left = max(
        jurisdiction.S,
        jurisdiction.D,
        jurisdiction.I_min,
    )
    right = min(jurisdiction.istar_at(t_min), jurisdiction.I_max)
    if right > left:
        return (left, right)
    return None


def convex_piecewise_linear_slopes(
    jurisdiction: Jurisdiction,
    *,
    t_min: float = T_MIN,
) -> tuple[float, ...] | None:
    """Return exact-evaluator slopes when the in-box shape is piecewise linear.

    Every inter-kink interval must pass an evaluator midpoint test before its
    chord slope is accepted as an affine-piece slope.  ``None`` is the
    deliberate failed-shape-check result for a non-affine or non-finite piece.
    """

    jurisdiction = _require_jurisdiction(jurisdiction)
    points = structural_breakpoints(jurisdiction, t_min=t_min)
    values = tuple(
        evaluate_jurisdiction(jurisdiction, point, t_min=t_min).T_j
        for point in points
    )
    if not all(math.isfinite(value) for value in values):
        return None

    slopes: list[float] = []
    for left, right, left_value, right_value in zip(
        points,
        points[1:],
        values,
        values[1:],
    ):
        width = right - left
        slope = (right_value - left_value) / width
        if not math.isfinite(width) or width <= 0.0 or not math.isfinite(slope):
            return None

        midpoint = left + 0.5 * width
        # Adjacent floating-point values need not have a representable number
        # strictly between them.  Such an interval cannot be audited safely.
        if not math.isfinite(midpoint) or not left < midpoint < right:
            return None
        midpoint_value = evaluate_jurisdiction(
            jurisdiction, midpoint, t_min=t_min
        ).T_j
        predicted_value = left_value + slope * (midpoint - left)
        if (
            not math.isfinite(midpoint_value)
            or not math.isfinite(predicted_value)
            or abs(midpoint_value - predicted_value)
            > AFFINENESS_AUDIT_ABS_TOL
        ):
            return None
        slopes.append(slope)

    # The factor-level guard remains intentionally stricter than the absolute
    # midpoint tolerance: a mathematically smooth concave piece is never sent
    # through a convex shortcut just because its curvature is very small.
    if smooth_concave_interval(jurisdiction, t_min=t_min) is not None:
        return None

    # The actual theta formulation extrapolates every affine-piece line over
    # the whole box.  Audit those floating-point lines globally as well as
    # auditing each local midpoint.  This catches D1-scale zero-jump pseudo-
    # kinks whose nearly equal computed slopes can otherwise extrapolate above
    # the evaluator; the safe fallback is the local incremental graph.
    for left, left_value, slope in zip(
        points[:-1], values[:-1], slopes, strict=True
    ):
        intercept = left_value - slope * left
        for point, exact_value in zip(points, values, strict=True):
            support_value = slope * point + intercept
            if (
                not math.isfinite(support_value)
                or support_value - exact_value > AFFINENESS_AUDIT_ABS_TOL
            ):
                return None
    return tuple(slopes)


def _slopes_are_nondecreasing(slopes: tuple[float, ...]) -> bool:
    for previous, current in zip(slopes, slopes[1:]):
        scale = max(1.0, abs(previous), abs(current))
        if current < previous - SLOPE_AUDIT_REL_TOL * scale:
            return False
    return True


def route_jurisdiction(
    jurisdiction: Jurisdiction,
    *,
    t_min: float = T_MIN,
) -> str:
    """Classify one jurisdiction into the safest exact solver route."""

    jurisdiction = _require_jurisdiction(jurisdiction)
    if jurisdiction.D == 0.0:
        return R_CONVEX_LINEAR

    slopes = convex_piecewise_linear_slopes(jurisdiction, t_min=t_min)
    if slopes is None or not _slopes_are_nondecreasing(slopes):
        return R_PWL

    # This assertion is intentionally kept next to the routing decision: no
    # convex shortcut may be selected without P1's runtime shape audit.
    assert _slopes_are_nondecreasing(slopes)
    return R_CONVEX_OFFSET


def route_problem(problem: GlobeProblem) -> tuple[str, ...]:
    """Return shape routes in the problem's jurisdiction order."""

    if not isinstance(problem, GlobeProblem):
        raise ValueError("problem must be a GlobeProblem")
    routes = []
    for jurisdiction in problem.jurisdictions:
        checkpoint()
        routes.append(route_jurisdiction(jurisdiction, t_min=problem.t_min))
    return tuple(routes)


__all__ = [
    "R_CONVEX_LINEAR",
    "R_CONVEX_OFFSET",
    "R_PWL",
    "AFFINENESS_AUDIT_ABS_TOL",
    "SLOPE_AUDIT_REL_TOL",
    "structural_breakpoints",
    "smooth_concave_interval",
    "convex_piecewise_linear_slopes",
    "route_jurisdiction",
    "route_problem",
]
