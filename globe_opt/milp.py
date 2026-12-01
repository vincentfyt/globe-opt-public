"""Certified incremental MILP for jurisdictions with fixed tax offsets."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
import math
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from ._solver_common import (
    BUDGET_ULP_FACTOR,
    HIGHS_MILP_FEASIBILITY_TOL,
    HIGHS_SMALL_MATRIX_VALUE,
    HIGHS_ROW_SCALE_MAX,
    HIGHS_ROW_TARGET,
    epigraph_row_scale as _epigraph_row_scale,
    repair_auxiliary_lower_bound,
    repair_budget_roundoff,
    convex_offset_supports as _convex_offset_supports,
    highs_options,
)
from .evaluate import Evaluation, JurisdictionReport, evaluate, evaluate_jurisdiction
from .model import Certificate, GlobeProblem, Jurisdiction, T_MIN
from .routing import (
    AFFINENESS_AUDIT_ABS_TOL as AFFINENESS_AUDIT_TOL,
    R_CONVEX_LINEAR,
    R_CONVEX_OFFSET,
    R_PWL,
    route_problem,
    structural_breakpoints,
)
from .time_limits import MILP, checkpoint, raise_if_time_limited


DEFAULT_K = 20
"""Default number of uniform subintervals in each concave interval."""

CERTIFICATE_LOWER_TOL = 1e-9
"""Permitted negative roundoff in the paper's MILP certificate gap."""

CERTIFICATE_UPPER_TOL = 1e-7
"""Permitted roundoff above the paper's interpolation-error bound."""

CERTIFICATE_UPPER_REL_TOL = 1e-12
"""Scale-aware certificate audit tolerance motivated by D5."""

CERTIFICATE_ULP_FACTOR = 8.0
"""ULP multiplier for downward-rounding a numerical lower certificate."""

CERTIFICATE_LOWER_REL_TOL = 1e-12
"""Scale-aware lower repair motivated by D5's 147k-objective roundoff."""

EXACT_GRAPH_OBJECTIVE_REL_TOL = 1e-10
"""D5/D1 audit allowance for cancellation in a scale-large exact graph."""

MIP_REL_GAP = 0.0
"""Required HiGHS relative gap for the certified reference solve."""

MIP_ABS_GAP = 0.0
"""Required HiGHS absolute gap for the certified reference solve."""


D5_NORMALIZED_BOUND_REPAIR_TOL = HIGHS_MILP_FEASIBILITY_TOL
"""D5 repair allowance measured in HiGHS' normalized income units."""

D6_AUXILIARY_BOUND_REPAIR_TOL = HIGHS_MILP_FEASIBILITY_TOL
"""D6 repair limit for a raw auxiliary just below its zero bound."""


MILP_FEASIBILITY_TOL = 1e-9
"""Tolerance for auditing the returned box-and-budget allocation."""


D6_AUXILIARY_AUDIT_ABS_TOL = 1e-13
"""D1/D2 roundoff allowance that still resolves D6's tiny ``phi`` row."""

D6_AUXILIARY_AUDIT_ULP_FACTOR = 256.0
"""D2 ULP allowance preserving D6 raw auxiliary pinning."""

BREAKPOINT_MERGE_TOL = 1e-9
"""Merge tolerance motivated by D1(d)'s nearly coincident ``S_j`` and ``D_j``."""


MILPCertificate = Certificate
"""Backward-compatible name for the paper's shared solver certificate."""


# Bind route policy once; reconstruction and zero-bound repair have one implementation.
_repair_budget_roundoff = partial(
    repair_budget_roundoff,
    feasibility_tolerance=MILP_FEASIBILITY_TOL,
    normalized_bound_tolerance=D5_NORMALIZED_BOUND_REPAIR_TOL,
)
_repair_auxiliary_lower_bound = partial(
    repair_auxiliary_lower_bound, tolerance=D6_AUXILIARY_BOUND_REPAIR_TOL,
)


@dataclass(frozen=True, slots=True)
class MILPResult:
    """Solution and mandatory certificate for the paper's S3 MILP."""

    allocation: tuple[float, ...]
    c: tuple[float | None, ...]
    y: tuple[float | None, ...]
    vartheta: tuple[float | None, ...]
    lower: float
    evaluation: Evaluation
    epsilons: tuple[float, ...]
    K: int

    @property
    def achieved(self) -> float:
        """Return exact paper objective ``T(I)`` at the MILP allocation."""

        return self.evaluation.total

    @property
    def gamma(self) -> float:
        """Return achieved tax minus the incremental lower objective."""

        return self.achieved - self.lower

    @property
    def Gamma(self) -> float:
        """Return the paper's capital-``Gamma`` certificate quantity."""

        return self.gamma

    @property
    def eps_sum(self) -> float:
        """Return the summed interpolation-error allowance of paper eq. (3.17)."""

        return math.fsum(self.epsilons)

    @property
    def epsilon_sum(self) -> float:
        """Return the summed interpolation-error allowance of paper eq. (3.17)."""

        return self.eps_sum

    @property
    def certificate(self) -> Certificate:
        """Return the mandatory lower/achieved/``Gamma`` certificate."""

        return Certificate(
            lower=self.lower,
            achieved=self.achieved,
            gamma=self.gamma,
            eps_sum=self.eps_sum,
        )

    @property
    def objective(self) -> float:
        """Return the solver objective including incremental constants."""

        return self.lower

    @property
    def total(self) -> float:
        """Return exact paper objective ``T(I)`` at the MILP allocation."""

        return self.achieved

    @property
    def method(self) -> str:
        """Return the solver route name used by the thin API layer."""

        return "milp"

    @property
    def reports(self) -> tuple[JurisdictionReport, ...]:
        """Return exact jurisdiction reports (paper eqs. (3.3)-(3.6) and (3.9))."""

        return self.evaluation.reports


@dataclass(frozen=True, slots=True)
class _IncrementalBlock:
    jurisdiction_index: int
    breakpoints: tuple[float, ...]
    values: tuple[float, ...]
    u_indices: tuple[int, ...]
    w_indices: tuple[int, ...]
    interval: tuple[float, float]


def _validate_K(K: int) -> int:
    if isinstance(K, bool) or not isinstance(K, int) or K < 1:
        raise ValueError("K must be a positive integer number of subintervals")
    return K


def incentive_interval(
    jurisdiction: Jurisdiction,
    *,
    t_min: float = T_MIN,
) -> tuple[float, float]:
    """Return S3's clipped concave interval ``[a_j, bbar_j]``."""

    return (
        max(jurisdiction.S, jurisdiction.D, jurisdiction.I_min),
        min(jurisdiction.istar_at(t_min), jurisdiction.I_max),
    )


def is_incentive_type(
    jurisdiction: Jurisdiction,
    *,
    t_min: float = T_MIN,
) -> bool:
    """Apply the paper's S3 definition of an incentive-type jurisdiction."""

    a, bbar = incentive_interval(jurisdiction, t_min=t_min)
    return (
        jurisdiction.phi > 0.0
        and jurisdiction.D > 0.0
        and jurisdiction.S > 0.0
        and bbar > a
    )


def _structural_breakpoints(
    jurisdiction: Jurisdiction,
    *,
    t_min: float = T_MIN,
) -> tuple[float, ...]:
    """Use the router's audited, D1-deduplicated structural partition."""

    return structural_breakpoints(jurisdiction, t_min=t_min)


def _deduplicate_incremental_breakpoints(
    jurisdiction: Jurisdiction,
    structural: tuple[float, ...],
    grid: tuple[float, ...],
    *,
    t_min: float = T_MIN,
) -> tuple[float, ...]:
    """Merge numerically coincident incremental nodes without losing box ends.

    Structural kinks take precedence over nearby uniform-grid nodes.  Distinct
    box endpoints are always retained because they define the full domain of
    the incremental graph, including valid boxes narrower than the D1 merge
    tolerance.
    """

    lower = jurisdiction.I_min
    upper = jurisdiction.I_max
    a, bbar = incentive_interval(jurisdiction, t_min=t_min)
    records = [
        (
            value,
            0 if value in (lower, upper) else 1 if value in (a, bbar) else 2,
        )
        for value in structural
    ]
    records.extend(
        (value, 1 if value in (a, bbar) else 3)
        for value in grid
    )
    records.sort(key=lambda item: (item[0], item[1]))

    clusters: list[list[tuple[float, int]]] = []
    for record in records:
        if (
            clusters
            and record[0] - clusters[-1][-1][0] < BREAKPOINT_MERGE_TOL
        ):
            clusters[-1].append(record)
        else:
            clusters.append([record])

    merged: list[float] = []
    for cluster in clusters:
        values = tuple(record[0] for record in cluster)
        if lower in values:
            chosen = lower
        elif upper in values:
            chosen = upper
        else:
            chosen = min(cluster, key=lambda item: (item[1], item[0]))[0]
        if not merged or chosen > merged[-1]:
            merged.append(chosen)

    # A sub-tolerance box is the one intentional exception to merging: both
    # endpoints are essential to represent every feasible allocation.
    if not merged or merged[0] != lower:
        merged.insert(0, lower)
    if merged[-1] != upper:
        merged.append(upper)
    result = tuple(merged)
    if any(right <= left for left, right in zip(result[:-1], result[1:])):
        raise RuntimeError("incremental breakpoint deduplication was not strict")
    return result


def incentive_breakpoints(
    jurisdiction: Jurisdiction,
    *,
    K: int = DEFAULT_K,
    t_min: float = T_MIN,
) -> tuple[float, ...]:
    """Build S3 breakpoints with ``K`` uniform concave subintervals."""

    subdivisions = _validate_K(K)
    if not is_incentive_type(jurisdiction, t_min=t_min):
        raise ValueError("jurisdiction is not incentive-type")

    a, bbar = incentive_interval(jurisdiction, t_min=t_min)
    structural = _structural_breakpoints(jurisdiction, t_min=t_min)
    width = bbar - a
    # K is the number of subintervals, so the grid has K+1 nodes.  Writing
    # the endpoints explicitly prevents floating duplicates near a and bbar.
    grid = [a, bbar]
    for step in range(1, subdivisions):
        grid.append(a + width * step / subdivisions)
    return _deduplicate_incremental_breakpoints(
        jurisdiction,
        structural,
        tuple(grid),
        t_min=t_min,
    )


def pwl_breakpoints(
    jurisdiction: Jurisdiction,
    *,
    K: int = DEFAULT_K,
    t_min: float = T_MIN,
) -> tuple[float, ...]:
    """Build the safe incremental graph for any P1-rev R-pwl route."""

    subdivisions = _validate_K(K)
    if jurisdiction.D == 0.0:
        raise ValueError("R-pwl breakpoint machinery requires D_j > 0")
    if is_incentive_type(jurisdiction, t_min=t_min):
        return incentive_breakpoints(
            jurisdiction, K=subdivisions, t_min=t_min
        )
    return _deduplicate_incremental_breakpoints(
        jurisdiction,
        _structural_breakpoints(jurisdiction, t_min=t_min),
        (),
        t_min=t_min,
    )


def _exact_values(
    jurisdiction: Jurisdiction,
    breakpoints: tuple[float, ...],
    *,
    t_min: float = T_MIN,
) -> tuple[float, ...]:
    return tuple(
        evaluate_jurisdiction(jurisdiction, point, t_min=t_min).T_j
        for point in breakpoints
    )


def _incremental_value_at(
    jurisdiction: Jurisdiction,
    income: float,
    *,
    K: int,
    t_min: float = T_MIN,
) -> float:
    """Evaluate the incremental chord graph at one budget-pinned income."""

    points = pwl_breakpoints(jurisdiction, K=K, t_min=t_min)
    values = _exact_values(jurisdiction, points, t_min=t_min)
    if income == points[-1]:
        return values[-1]
    for left, right, left_value, right_value in zip(
        points[:-1],
        points[1:],
        values[:-1],
        values[1:],
        strict=True,
    ):
        if left <= income <= right:
            fraction = (income - left) / (right - left)
            return math.fsum((left_value, fraction * (right_value - left_value)))
    raise RuntimeError("budget-pinned income is outside its incremental graph")


def _certificate_epsilon(
    jurisdiction: Jurisdiction,
    K: int,
    *,
    t_min: float = T_MIN,
) -> float:
    if not is_incentive_type(jurisdiction, t_min=t_min):
        return 0.0
    a, bbar = incentive_interval(jurisdiction, t_min=t_min)
    points = incentive_breakpoints(jurisdiction, K=K, t_min=t_min)
    # D1 merging can remove a nominal grid node.  The certificate must use the
    # largest retained chord touching the smooth interval, not width/K.
    step = max(
        right - left
        for left, right in zip(points[:-1], points[1:], strict=True)
        if right > a and left < bbar
    )
    # Ratio form avoids the a**3 underflow exposed by D5 scale stress while
    # remaining algebraically identical to the curvature bound of paper eq. (3.17).
    return (
        jurisdiction.phi
        * jurisdiction.tau
        * (jurisdiction.D / a)
        * (jurisdiction.S / a)
        * (step / a)
        * step
        / 4.0
    )


def _auxiliary_audit_tolerance(
    observed: float,
    expected: float,
    *,
    row_scale: float,
    absolute_tolerance: float = D6_AUXILIARY_AUDIT_ABS_TOL,
) -> float:
    """Return the named D6 tolerance for one pinned exact-block auxiliary."""

    scale = max(abs(observed), abs(expected))
    return max(
        absolute_tolerance,
        D6_AUXILIARY_AUDIT_ULP_FACTOR * math.ulp(scale),
        HIGHS_MILP_FEASIBILITY_TOL / row_scale,
    )


def _audit_auxiliary(
    label: str,
    observed: float,
    expected: float,
    *,
    row_scale: float,
    absolute_tolerance: float = D6_AUXILIARY_AUDIT_ABS_TOL,
) -> None:
    """Reject an unpinned exact-block solver auxiliary."""

    if (
        not math.isfinite(observed)
        or abs(observed - expected)
        > _auxiliary_audit_tolerance(
            observed,
            expected,
            row_scale=row_scale,
            absolute_tolerance=absolute_tolerance,
        )
    ):
        raise RuntimeError(
            f"HiGHS MILP {label} auxiliary disagrees with the exact evaluator: "
            f"observed={observed}, expected={expected}"
        )


def _reconcile_certificate_lower(
    raw_lower: float,
    exact_total: float,
    eps_sum: float,
) -> float:
    """Reconcile only audited floating-point representations of one lower."""

    lower_roundoff_tolerance = max(
        CERTIFICATE_LOWER_TOL,
        CERTIFICATE_ULP_FACTOR
        * math.ulp(max(abs(raw_lower), abs(exact_total))),
        CERTIFICATE_LOWER_REL_TOL
        * max(1.0, abs(raw_lower), abs(exact_total)),
    )
    exact_graph_tolerance = max(
        lower_roundoff_tolerance,
        EXACT_GRAPH_OBJECTIVE_REL_TOL
        * max(1.0, abs(raw_lower), abs(exact_total)),
    )
    if eps_sum == 0.0:
        if abs(raw_lower - exact_total) > exact_graph_tolerance:
            raise RuntimeError(
                "exact incremental graph disagrees with the evaluator: "
                f"gap={exact_total - raw_lower}"
            )
        return exact_total
    if exact_total == 0.0:
        # T is globally nonnegative.  D1 scale stress can leave a tiny
        # positive raw incremental objective at an exact zero-cost kink; zero
        # is then the strongest numerically safe lower certificate.
        return 0.0
    if (
        abs(raw_lower - exact_total) <= lower_roundoff_tolerance
        and exact_total < raw_lower
    ):
        return exact_total
    return raw_lower


def solve_milp(
    problem: GlobeProblem,
    *,
    K: int = DEFAULT_K,
    force_pwl: bool = False,
) -> MILPResult:
    """Solve and certify the shape-routed incremental MILP.

    ``force_pwl`` is a verification hook that sends every offset jurisdiction
    through its exact/incremental graph.  Production dispatch leaves it false
    and follows the P1-rev2 runtime shape classification.
    """

    subdivisions = _validate_K(K)
    if not isinstance(force_pwl, bool):
        raise ValueError("force_pwl must be a boolean")
    if all(jurisdiction.D == 0.0 for jurisdiction in problem.jurisdictions):
        raise ValueError("MILP solver requires some D_j > 0")

    jurisdictions = problem.jurisdictions
    t_min = problem.t_min
    routes = route_problem(problem)
    use_incremental = tuple(
        jurisdiction.D > 0.0 and (force_pwl or route == R_PWL)
        for jurisdiction, route in zip(jurisdictions, routes, strict=True)
    )
    n = len(jurisdictions)
    lower_sum = sum(jurisdiction.I_min for jurisdiction in jurisdictions)
    upper_sum = sum(jurisdiction.I_max for jurisdiction in jurisdictions)
    fixed_allocation: tuple[float, ...] | None = None
    if problem.I_total == lower_sum:
        fixed_allocation = tuple(jurisdiction.I_min for jurisdiction in jurisdictions)
    elif problem.I_total == upper_sum:
        fixed_allocation = tuple(jurisdiction.I_max for jurisdiction in jurisdictions)
    if fixed_allocation is not None:
        exact = evaluate(problem, fixed_allocation)
        epsilons = tuple(
            _certificate_epsilon(jurisdiction, subdivisions, t_min=t_min)
            for jurisdiction in jurisdictions
        )
        fixed_c = tuple(
            report.C if route == R_CONVEX_LINEAR else None
            for route, report in zip(routes, exact.reports, strict=True)
        )
        fixed_y = tuple(
            report.collected_top_up if route == R_CONVEX_LINEAR else None
            for route, report in zip(routes, exact.reports, strict=True)
        )
        fixed_vartheta = tuple(
            report.T_j
            if route == R_CONVEX_OFFSET and not force_pwl
            else None
            for route, report in zip(routes, exact.reports, strict=True)
        )
        return MILPResult(
            allocation=fixed_allocation,
            c=fixed_c,
            y=fixed_y,
            vartheta=fixed_vartheta,
            lower=exact.total,
            evaluation=exact,
            epsilons=epsilons,
            K=subdivisions,
        )

    if n == 1:
        # The budget equality fixes the only income coordinate.  Evaluating
        # the corresponding incremental chord is an exact elimination of the
        # S3 variables and avoids sending scale-extreme but trivial models to
        # HiGHS (D5 scale hardening).
        allocation = (problem.I_total,)
        exact = evaluate(problem, allocation)
        epsilons = (
            _certificate_epsilon(jurisdictions[0], subdivisions, t_min=t_min),
        )
        eps_sum = epsilons[0]
        raw_lower = (
            _incremental_value_at(
                jurisdictions[0],
                problem.I_total,
                K=subdivisions,
                t_min=t_min,
            )
            if use_incremental[0]
            else exact.total
        )
        lower = _reconcile_certificate_lower(raw_lower, exact.total, eps_sum)
        result = MILPResult(
            allocation=allocation,
            c=(None,),
            y=(None,),
            vartheta=(
                exact.total
                if routes[0] == R_CONVEX_OFFSET and not force_pwl
                else None,
            ),
            lower=lower,
            evaluation=exact,
            epsilons=epsilons,
            K=subdivisions,
        )
        if result.gamma < -CERTIFICATE_LOWER_TOL:
            raise RuntimeError(
                "incremental objective is not a valid lower certificate: "
                f"Gamma={result.gamma}"
            )
        upper_tolerance = max(
            CERTIFICATE_UPPER_TOL,
            CERTIFICATE_UPPER_REL_TOL
            * max(1.0, abs(result.lower), abs(result.achieved)),
        )
        if result.gamma > result.eps_sum + upper_tolerance:
            raise RuntimeError(
                "incremental certificate exceeds Lemma 3.3's error bound: "
                f"Gamma={result.gamma}, eps_sum={result.eps_sum}"
            )
        return result

    remaining = problem.I_total - lower_sum
    if remaining < 0.0:  # pragma: no cover - GlobeProblem validation invariant
        raise RuntimeError("validated MILP problem has a negative residual budget")
    income_scale = remaining if remaining > 0.0 else 1.0

    # The first n variables are z_j in the exact affine change of units
    # I_j = I_min_j + income_scale*z_j.  This preserves S3 while keeping a
    # narrow feasible budget visible to HiGHS.  Remaining blocks are appended
    # dynamically because only incentive jurisdictions need u/w variables.
    objective: list[float] = [0.0] * n
    variable_lower: list[float] = [0.0] * n
    variable_upper: list[float] = [
        (item.I_max - item.I_min) / income_scale for item in jurisdictions
    ]
    integrality: list[int] = [0] * n

    def append_variable(
        coefficient: float,
        lower: float,
        upper: float,
        *,
        integer: bool = False,
    ) -> int:
        index = len(objective)
        objective.append(coefficient)
        variable_lower.append(lower)
        variable_upper.append(upper)
        integrality.append(1 if integer else 0)
        return index

    blocks: dict[int, _IncrementalBlock] = {}
    c_indices: list[int | None] = [None] * n
    y_indices: list[int | None] = [None] * n
    vartheta_indices: list[int | None] = [None] * n
    objective_constants: list[float] = []

    for index, jurisdiction in enumerate(jurisdictions):
        checkpoint()
        if use_incremental[index]:
            points = pwl_breakpoints(
                jurisdiction, K=subdivisions, t_min=t_min
            )
            values = _exact_values(jurisdiction, points, t_min=t_min)
            u_indices = tuple(
                append_variable(values[p + 1] - values[p], 0.0, 1.0)
                for p in range(len(points) - 1)
            )
            w_indices = tuple(
                append_variable(0.0, 0.0, 1.0, integer=True)
                for _ in range(max(len(points) - 2, 0))
            )
            blocks[index] = _IncrementalBlock(
                jurisdiction_index=index,
                breakpoints=points,
                values=values,
                u_indices=u_indices,
                w_indices=w_indices,
                interval=incentive_interval(jurisdiction, t_min=t_min),
            )
            objective_constants.append(values[0])
        elif routes[index] == R_CONVEX_LINEAR:
            c_indices[index] = append_variable(1.0, 0.0, math.inf)
            y_indices[index] = append_variable(1.0, 0.0, math.inf)
        elif routes[index] == R_CONVEX_OFFSET:
            # P1-rev2: one total-cost epigraph variable, with no c/y split.
            assert not force_pwl
            vartheta_indices[index] = append_variable(1.0, 0.0, math.inf)
        else:  # pragma: no cover - route/use_incremental construction invariant
            raise RuntimeError(f"unexpected non-incremental route {routes[index]}")

    row_coefficients: list[dict[int, float]] = []
    row_lower: list[float] = []
    row_upper: list[float] = []

    def append_constraint(
        coefficients: dict[int, float],
        lower: float,
        upper: float,
    ) -> None:
        row_coefficients.append(coefficients)
        row_lower.append(lower)
        row_upper.append(upper)

    normalized_budget = remaining / income_scale
    append_constraint(
        {index: 1.0 for index in range(n)},
        normalized_budget,
        normalized_budget,
    )

    for index, jurisdiction in enumerate(jurisdictions):
        checkpoint()
        block = blocks.get(index)
        if block is not None:
            link = {index: 1.0}
            for p, u_index in enumerate(block.u_indices):
                width = block.breakpoints[p + 1] - block.breakpoints[p]
                link[u_index] = -width / income_scale
            normalized_origin = (
                block.breakpoints[0] - jurisdiction.I_min
            ) / income_scale
            append_constraint(
                link,
                normalized_origin,
                normalized_origin,
            )

            for p, w_index in enumerate(block.w_indices):
                # u_{p+1} <= w_p <= u_p, exactly as required by S3.
                append_constraint(
                    {block.u_indices[p + 1]: 1.0, w_index: -1.0},
                    -math.inf,
                    0.0,
                )
                append_constraint(
                    {w_index: 1.0, block.u_indices[p]: -1.0},
                    -math.inf,
                    0.0,
                )
            continue

        if routes[index] == R_CONVEX_LINEAR:
            c_index = c_indices[index]
            y_index = y_indices[index]
            if c_index is None or y_index is None:  # pragma: no cover
                raise RuntimeError("missing R-convex-linear epigraph variables")
            if jurisdiction.D != 0.0:  # pragma: no cover - route invariant
                raise RuntimeError("R-convex-linear requires D_j == 0")
            # The exact S2 epigraph; both auxiliaries have coefficient one.
            covered_marginal = jurisdiction.tau * income_scale
            covered_scale = _epigraph_row_scale(covered_marginal)
            append_constraint(
                {
                    c_index: covered_scale,
                    index: -covered_marginal * covered_scale,
                },
                jurisdiction.tau * jurisdiction.I_min * covered_scale,
                math.inf,
            )
            collected_rate = jurisdiction.phi * jurisdiction.kappa_at(t_min)
            collected_marginal = collected_rate * income_scale
            collected_scale = _epigraph_row_scale(collected_marginal)
            scaled_collected_marginal = (
                collected_marginal * collected_scale
            )
            append_constraint(
                {
                    y_index: collected_scale,
                    index: -scaled_collected_marginal,
                },
                collected_rate
                * (jurisdiction.I_min - jurisdiction.S)
                * collected_scale,
                math.inf,
            )
            continue

        if routes[index] == R_CONVEX_OFFSET:
            # The route gate is repeated at formulation-build time.  The
            # single vartheta epigraph pins total cost without inventing an
            # underdetermined covered/collected auxiliary split.
            assert not use_incremental[index]
            vartheta_index = vartheta_indices[index]
            if vartheta_index is None:  # pragma: no cover - construction invariant
                raise RuntimeError("missing R-convex-offset vartheta variable")
            for slope, intercept in _convex_offset_supports(
                jurisdiction, t_min=t_min
            ):
                support_marginal = slope * income_scale
                support_scale = _epigraph_row_scale(support_marginal)
                append_constraint(
                    {
                        vartheta_index: support_scale,
                        index: -support_marginal * support_scale,
                    },
                    (slope * jurisdiction.I_min + intercept) * support_scale,
                    math.inf,
                )
            continue

        raise RuntimeError(
            "an R-pwl offset jurisdiction bypassed its incremental graph"
        )

    matrix_rows: list[int] = []
    matrix_columns: list[int] = []
    matrix_values: list[float] = []
    for row, coefficients in enumerate(row_coefficients):
        for column, value in coefficients.items():
            if value != 0.0:
                matrix_rows.append(row)
                matrix_columns.append(column)
                matrix_values.append(value)
    constraint_matrix = coo_matrix(
        (matrix_values, (matrix_rows, matrix_columns)),
        shape=(len(row_coefficients), len(objective)),
    ).tocsr()
    checkpoint()
    options = highs_options(
        MILP,
        mip_rel_gap=MIP_REL_GAP,
        mip_abs_gap=MIP_ABS_GAP,
        primal_feasibility_tolerance=HIGHS_MILP_FEASIBILITY_TOL,
        dual_feasibility_tolerance=HIGHS_MILP_FEASIBILITY_TOL,
        mip_feasibility_tolerance=HIGHS_MILP_FEASIBILITY_TOL,
        small_matrix_value=HIGHS_SMALL_MATRIX_VALUE,
    )

    with warnings.catch_warnings():
        # SciPy forwards these native HiGHS options but labels them unknown.
        warnings.filterwarnings(
            "ignore",
            message="Unrecognized options detected.*",
            category=RuntimeWarning,
        )
        raw = milp(
            c=np.asarray(objective, dtype=float),
            integrality=np.asarray(integrality, dtype=np.uint8),
            bounds=Bounds(
                np.asarray(variable_lower, dtype=float),
                np.asarray(variable_upper, dtype=float),
            ),
            constraints=LinearConstraint(
                constraint_matrix,
                np.asarray(row_lower, dtype=float),
                np.asarray(row_upper, dtype=float),
            ),
            options=options,
        )
    # A time-limited stop may carry an unproven incumbent; it is never a result.
    raise_if_time_limited(MILP, raw.status, options.get("time_limit"))
    if not raw.success or raw.x is None or raw.fun is None:
        raise RuntimeError(f"HiGHS MILP failed: {raw.message}")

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
    raw_lower = float(raw.fun) + math.fsum(objective_constants)
    epsilons = tuple(
        _certificate_epsilon(jurisdiction, subdivisions, t_min=t_min)
        for jurisdiction in jurisdictions
    )
    eps_sum = math.fsum(epsilons)
    lower = _reconcile_certificate_lower(raw_lower, exact.total, eps_sum)

    # Audit and expose only auxiliaries that exist in the selected formulation.
    # Covered/collected semantic reporting itself remains evaluator-only via
    # ``evaluation.reports``.  Raw variables are independently audited below;
    # exposed values use the evaluator after any last-ULP allocation repair.
    c_values: list[float | None] = [None] * n
    y_values: list[float | None] = [None] * n
    vartheta_values: list[float | None] = [None] * n
    for index, (solver_report, report) in enumerate(
        zip(solver_exact.reports, exact.reports, strict=True)
    ):
        c_index = c_indices[index]
        y_index = y_indices[index]
        vartheta_index = vartheta_indices[index]
        if c_index is not None or y_index is not None:
            if c_index is None or y_index is None:  # pragma: no cover
                raise RuntimeError("incomplete R-convex-linear auxiliary block")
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
            _audit_auxiliary(
                f"c[{index}]",
                raw_c,
                solver_report.C,
                row_scale=covered_scale,
            )
            _audit_auxiliary(
                f"y[{index}]",
                raw_y,
                solver_report.collected_top_up,
                row_scale=collected_scale,
            )
            c_values[index] = report.C
            y_values[index] = report.collected_top_up
        if vartheta_index is not None:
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
                if largest_support - support_value <= AFFINENESS_AUDIT_TOL
            )
            _audit_auxiliary(
                f"vartheta[{index}]",
                raw_vartheta,
                solver_report.T_j,
                row_scale=active_row_scale,
                absolute_tolerance=AFFINENESS_AUDIT_TOL,
            )
            vartheta_values[index] = report.T_j

    result = MILPResult(
        allocation=allocation,
        c=tuple(c_values),
        y=tuple(y_values),
        vartheta=tuple(vartheta_values),
        lower=lower,
        evaluation=exact,
        epsilons=epsilons,
        K=subdivisions,
    )

    feasibility_tolerance = max(
        MILP_FEASIBILITY_TOL,
        BUDGET_ULP_FACTOR * n * math.ulp(problem.I_total),
    )
    if abs(sum(allocation) - problem.I_total) > feasibility_tolerance:
        raise RuntimeError("HiGHS MILP returned an allocation that violates the budget")
    if any(
        income < jurisdiction.I_min - feasibility_tolerance
        or income > jurisdiction.I_max + feasibility_tolerance
        for jurisdiction, income in zip(jurisdictions, allocation, strict=True)
    ):
        raise RuntimeError("HiGHS MILP returned an allocation outside its box bounds")
    if result.gamma < -CERTIFICATE_LOWER_TOL:
        raise RuntimeError(
            "incremental objective is not a valid lower certificate: "
            f"Gamma={result.gamma}"
        )
    certificate_upper_tolerance = max(
        CERTIFICATE_UPPER_TOL,
        CERTIFICATE_UPPER_REL_TOL
        * max(1.0, abs(result.lower), abs(result.achieved)),
    )
    if result.gamma > result.eps_sum + certificate_upper_tolerance:
        raise RuntimeError(
            "incremental certificate exceeds Lemma 3.3's error bound: "
            f"Gamma={result.gamma}, eps_sum={result.eps_sum}"
        )
    return result


milp_solve = solve_milp
