"""Seeded stress and degeneracy checks for the reference implementation.

There are intentionally no stored solver objectives in this module.  Every
optimization assertion is cross-checked by an independent method and by the
exact evaluator from paper equation (3.16).
"""

# All four D1 coincident-breakpoint cases are single-jurisdiction by design.
# They test breakpoint handling, evaluation and certificate arithmetic rather
# than allocation choice: the budget fixes income.

from __future__ import annotations

import math
import random
from time import perf_counter

import pytest

from globe_opt.classify import classify
from globe_opt.enumeration import solve_enumeration
from globe_opt.evaluate import evaluate
from globe_opt.greedy import solve_greedy
from globe_opt.lp import (
    _repair_budget_roundoff as _repair_lp_budget_roundoff,
    solve_lp,
)
from globe_opt.milp import (
    BREAKPOINT_MERGE_TOL,
    _repair_budget_roundoff as _repair_milp_budget_roundoff,
    incentive_breakpoints,
    is_incentive_type,
    solve_milp,
)
from globe_opt.model import GlobeProblem, Jurisdiction
from globe_opt.solver import (
    _repair_budget_roundoff as _repair_convex_budget_roundoff,
)


def _assert_exact_evaluator(problem: GlobeProblem, result: object) -> None:
    allocation = result.allocation  # type: ignore[attr-defined]
    achieved = result.achieved  # type: ignore[attr-defined]
    assert sum(allocation) == pytest.approx(problem.I_total, abs=1e-8, rel=0.0)
    assert evaluate(problem, allocation).total == pytest.approx(
        achieved,
        abs=1e-10,
        rel=0.0,
    )


def _d1_cases() -> tuple[tuple[str, Jurisdiction], ...]:
    exact_threshold = 0.25 * 40.0 / (0.25 - 0.15)
    return (
        (
            "D-on-grid",
            Jurisdiction("D-on-grid", 0.25, 10.0, 40.0, 1.0, 0.0, 120.0),
        ),
        (
            "S-equals-lower",
            Jurisdiction("S-equals-lower", 0.25, 10.0, 40.0, 1.0, 10.0, 120.0),
        ),
        (
            "Istar-equals-upper",
            Jurisdiction(
                "Istar-equals-upper",
                0.25,
                10.0,
                40.0,
                1.0,
                0.0,
                exact_threshold,
            ),
        ),
        (
            "near-S-D",
            Jurisdiction(
                "near-S-D",
                0.25,
                40.0 - 1e-12,
                40.0,
                1.0,
                0.0,
                120.0,
            ),
        ),
    )


@pytest.mark.parametrize(("case_name", "jurisdiction"), _d1_cases())
def test_d1_coincident_breakpoints_are_deduplicated(
    case_name: str,
    jurisdiction: Jurisdiction,
) -> None:
    """D1: coincident structural/grid nodes never create empty intervals."""

    del case_name
    points = incentive_breakpoints(jurisdiction, K=20)
    widths = tuple(right - left for left, right in zip(points, points[1:]))

    assert all(width > 0.0 for width in widths)
    assert all(width >= BREAKPOINT_MERGE_TOL for width in widths)
    assert all(left < right for left, right in zip(points, points[1:]))

    # These also verify that exact structural coincidences survive as one node.
    assert sum(point == jurisdiction.D for point in points) == 1
    if jurisdiction.S == jurisdiction.I_min:
        assert sum(point == jurisdiction.S for point in points) == 1
    if jurisdiction.Istar == jurisdiction.I_max:
        assert sum(point == jurisdiction.Istar for point in points) == 1
    if 0.0 < jurisdiction.D - jurisdiction.S < BREAKPOINT_MERGE_TOL:
        assert not any(point == jurisdiction.S for point in points)

    problem = GlobeProblem((jurisdiction,), 60.0)
    exact = solve_enumeration(problem)
    approximate = solve_milp(problem, K=20)
    _assert_exact_evaluator(problem, exact)
    _assert_exact_evaluator(problem, approximate)
    assert abs(approximate.achieved - exact.achieved) <= approximate.gamma + 1e-7


def _d2_problem(seed: int) -> GlobeProblem:
    rng = random.Random(0xD200 + seed)
    tax_rate_grid = (0.02, 0.07, 0.12, 0.15, 0.25)
    phi_grid = (0.0, 0.5, 1.0)
    jurisdictions: list[Jurisdiction] = []
    for index in range(30):
        lower = float(rng.randint(0, 5))
        capacity = rng.randint(4, 24)
        upper = lower + capacity
        shelter = lower + rng.randint(0, capacity)
        jurisdictions.append(
            Jurisdiction(
                f"D2_{seed}_{index}",
                rng.choice(tax_rate_grid),
                shelter,
                0.0,
                rng.choice(phi_grid),
                lower,
                upper,
            )
        )
    lower_sum = math.fsum(item.I_min for item in jurisdictions)
    capacity_sum = math.fsum(item.I_max - item.I_min for item in jurisdictions)
    total = lower_sum + rng.random() * capacity_sum
    return GlobeProblem(tuple(jurisdictions), total)


def test_d2_tied_rates_at_scale() -> None:
    """D2: exact ties affect allocations, never the attained objective."""

    for seed in range(100):
        problem = _d2_problem(seed)
        greedy = solve_greedy(problem)
        dual_simplex = solve_lp(problem, method="highs-ds")
        interior_point = solve_lp(problem, method="highs-ipm")

        _assert_exact_evaluator(problem, greedy)
        _assert_exact_evaluator(problem, dual_simplex)
        _assert_exact_evaluator(problem, interior_point)
        assert greedy.achieved == pytest.approx(
            dual_simplex.achieved,
            abs=1e-8,
            rel=0.0,
        )
        assert dual_simplex.achieved == pytest.approx(
            interior_point.achieved,
            abs=1e-7,
            rel=0.0,
        )


@pytest.mark.parametrize(
    ("target", "other"),
    (
        (
            Jurisdiction("D3_target_zero", 0.04, 12.0, 0.0, 1.0, 0.0, 50.0),
            Jurisdiction("D3_other_zero", 0.24, 8.0, 0.0, 1.0, 0.0, 40.0),
        ),
        (
            Jurisdiction("D3_target_offset", 0.03, 18.0, 0.0, 1.0, 3.0, 55.0),
            Jurisdiction("D3_other_offset", 0.22, 9.0, 0.0, 0.5, 2.0, 45.0),
        ),
    ),
)
def test_d3_budget_exactly_on_a_segment_kink(
    target: Jurisdiction,
    other: Jurisdiction,
) -> None:
    """D3: zero budget slack still classifies the active kink."""

    segment_capacity = target.S - target.I_min
    total = target.I_min + other.I_min + segment_capacity
    problem = GlobeProblem((target, other), total)
    greedy = solve_greedy(problem)
    linear = solve_lp(problem, method="highs-ds")

    _assert_exact_evaluator(problem, greedy)
    _assert_exact_evaluator(problem, linear)
    assert linear.achieved == pytest.approx(greedy.achieved, abs=1e-8, rel=0.0)
    assert linear.allocation[0] == pytest.approx(target.S, abs=1e-8, rel=0.0)
    tags = classify(problem, linear.allocation)
    assert "starve" in tags[0]
    assert "interior (budget-pinned)" not in tags[0]


def _d4_problem(seed: int) -> GlobeProblem:
    rng = random.Random(0xD400 + seed)
    d = 1.0
    widths = [0.2 * 10.0 ** (2.0 * index / 7.0) for index in range(8)]
    rng.shuffle(widths)

    jurisdictions: list[Jurisdiction] = []
    for index, width in enumerate(widths):
        tau = 0.15 * (1.0 + d / width)
        item = Jurisdiction(
            f"D4_{seed}_incentive_{index}",
            tau,
            d * (0.35 + 0.30 * rng.random()),
            d,
            0.35 + 0.65 * rng.random(),
            d,
            # tau was chosen so Istar = d + width.  Add a tail beyond it.
            d + width + 0.25 + 0.10 * rng.random(),
        )
        assert item.Istar == pytest.approx(d + width, abs=1e-12, rel=0.0)
        jurisdictions.append(item)

    # Their 0.95 marginal rate makes these genuine alternatives without
    # obscuring the narrow, overlapping incentive intervals under stress.
    jurisdictions.extend(
        Jurisdiction(
            f"D4_{seed}_ordinary_{index}",
            0.95,
            0.0,
            0.0,
            1.0,
            0.0,
            1.0,
        )
        for index in range(4)
    )
    return GlobeProblem(
        tuple(jurisdictions),
        8.0 + 0.035 + 0.14 * rng.random(),
    )


def test_d4_many_incentive_jurisdictions(record_property: object) -> None:
    """D4: pruned exact corners bracket 30 certified MILP solves."""

    max_observed_gamma = -math.inf
    for seed in range(30):
        problem = _d4_problem(seed)
        assert sum(is_incentive_type(item) for item in problem.jurisdictions) == 8
        exact = solve_enumeration(problem, max_jurisdictions=12)
        approximate = solve_milp(problem, K=20)

        _assert_exact_evaluator(problem, exact)
        _assert_exact_evaluator(problem, approximate)
        assert exact.achieved <= approximate.achieved
        assert approximate.achieved <= exact.achieved + approximate.gamma + 1e-7
        assert approximate.gamma <= approximate.eps_sum
        max_observed_gamma = max(max_observed_gamma, approximate.gamma)

    record_property("D4_max_observed_Gamma", max_observed_gamma)  # type: ignore[operator]
    assert max_observed_gamma >= -1e-9


def _d5_problem() -> GlobeProblem:
    rng = random.Random(0xD500)
    jurisdictions: list[Jurisdiction] = []
    for index in range(10):
        d = rng.uniform(25.0, 40.0)
        width = rng.uniform(30.0, 90.0)
        tau = 0.15 * (1.0 + d / width)
        jurisdictions.append(
            Jurisdiction(
                f"D5_incentive_{index}",
                tau,
                d * rng.uniform(0.2, 0.8),
                d,
                rng.uniform(0.2, 1.0),
                d,
                d + width + rng.uniform(5.0, 20.0),
            )
        )
    jurisdictions.extend(
        Jurisdiction(
            f"D5_ordinary_{index}",
            rng.uniform(0.45, 0.85),
            rng.uniform(0.0, 10.0),
            0.0,
            rng.random(),
            0.0,
            rng.uniform(10.0, 30.0),
        )
        for index in range(40)
    )
    lower_sum = math.fsum(item.I_min for item in jurisdictions)
    return GlobeProblem(tuple(jurisdictions), lower_sum + rng.uniform(20.0, 35.0))


def test_d5_scale_sanity_certificate_under_sixty_seconds() -> None:
    """D5: at n=50 the certificate replaces infeasible enumeration."""

    problem = _d5_problem()
    assert len(problem.jurisdictions) == 50
    assert sum(is_incentive_type(item) for item in problem.jurisdictions) == 10

    started = perf_counter()
    result = solve_milp(problem, K=20)
    wall_time = perf_counter() - started

    _assert_exact_evaluator(problem, result)
    assert result.gamma >= -1e-9
    assert result.gamma <= result.eps_sum + 1e-7
    assert result.lower <= result.achieved + 1e-9
    assert wall_time < 60.0


@pytest.mark.parametrize(
    "repair",
    (
        _repair_lp_budget_roundoff,
        _repair_convex_budget_roundoff,
        _repair_milp_budget_roundoff,
    ),
)
def test_d5_normalized_bound_residual_is_repaired(repair: object) -> None:
    """D5: a native normalized residual is snapped in income units."""

    problem = GlobeProblem(
        (
            Jurisdiction("snap", 0.1, 0, 0, 1, 1_000_000, 2_000_000),
            Jurisdiction("balance", 0.2, 0, 0, 1, 0, 2_000_000),
        ),
        1_500_000,
    )
    raw = (999_999.99996, 500_000.00004)
    repaired = repair(  # type: ignore[operator]
        problem,
        raw,
        income_scale=500_000.0,
    )
    assert repaired[0] == 1_000_000.0
    assert repaired[1] == pytest.approx(500_000.0, abs=1e-9, rel=0.0)
    assert sum(repaired) == problem.I_total


def _d6_problem() -> GlobeProblem:
    return GlobeProblem(
        (
            Jurisdiction("D6_phi_zero", 0.05, 10.0, 0.0, 0.0, 20.0, 80.0),
            Jurisdiction("D6_phi_tiny", 0.05, 10.0, 0.0, 1e-12, 20.0, 80.0),
            Jurisdiction("D6_phi_one", 0.05, 10.0, 0.0, 1.0, 20.0, 80.0),
        ),
        120.0,
    )


@pytest.mark.parametrize("method", ("highs-ds", "highs-ipm"))
def test_d6_near_degenerate_phi_pins_top_up(method: str) -> None:
    """D6: zero, nearly-zero, and unit collection agree with evaluation."""

    problem = _d6_problem()
    result = solve_lp(problem, method=method)
    exact = evaluate(problem, result.allocation)

    _assert_exact_evaluator(problem, result)
    expected_c = tuple(report.C for report in exact.reports)
    expected_y = tuple(report.collected_top_up for report in exact.reports)
    assert result.c == pytest.approx(expected_c, abs=1e-12, rel=0.0)
    assert result.y == pytest.approx(expected_y, abs=1e-15, rel=0.0)
    assert result.y[0] == 0.0
    assert result.y[1] == pytest.approx(
        1e-12 * 0.10 * max(result.allocation[1] - 10.0, 0.0),
        abs=1e-15,
        rel=0.0,
    )
    assert result.y[2] == pytest.approx(
        0.10 * max(result.allocation[2] - 10.0, 0.0),
        abs=1e-12,
        rel=0.0,
    )
