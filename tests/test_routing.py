"""Gold cases for the P1-rev2 jurisdiction-shape router."""

# Case H, Case H-prime and numerically_unstable_global_support are
# single-jurisdiction by design. They test evaluation, routing and certificate
# arithmetic rather than allocation choice: the budget fixes income.

import math
import random

import pytest

from globe_opt.classify import classify_allocation
from globe_opt.enumeration import solve_enumeration
from globe_opt.evaluate import evaluate, evaluate_jurisdiction
from globe_opt.lp import solve_lp
from globe_opt.milp import solve_milp
from globe_opt.model import GlobeProblem, Jurisdiction
from globe_opt.routing import (
    R_CONVEX_LINEAR,
    R_CONVEX_OFFSET,
    R_PWL,
    convex_piecewise_linear_slopes,
    route_jurisdiction,
    smooth_concave_interval,
    structural_breakpoints,
)
from globe_opt.solver import solve


def _one_sided_slopes(
    jurisdiction: Jurisdiction,
    kink: float,
    *,
    h: float = 1e-6,
) -> tuple[float, float]:
    at_kink = evaluate_jurisdiction(jurisdiction, kink).T_j
    left = (
        at_kink - evaluate_jurisdiction(jurisdiction, kink - h).T_j
    ) / h
    right = (
        evaluate_jurisdiction(jurisdiction, kink + h).T_j - at_kink
    ) / h
    return left, right


def test_case_g_smooth_concavity_routes_to_incremental_pwl() -> None:
    jurisdiction = Jurisdiction("G", 0.10, 20, 50, 1, 0, 200)
    assert math.isinf(jurisdiction.Istar)
    expected = {20: 0.0, 35: 2.25, 50: 4.5, 80: 9.75}
    for income, total in expected.items():
        report = evaluate_jurisdiction(jurisdiction, income)
        assert report.T_j == pytest.approx(total, abs=1e-12)
        if income > 50:
            assert report.T_j == pytest.approx(
                0.15 * income - 1.0 - 100.0 / income,
                abs=1e-12,
            )

    h = 1e-6
    at_kink = evaluate_jurisdiction(jurisdiction, 50).T_j
    left = (
        at_kink - evaluate_jurisdiction(jurisdiction, 50 - h).T_j
    ) / h
    right = (
        evaluate_jurisdiction(jurisdiction, 50 + h).T_j - at_kink
    ) / h
    assert left == pytest.approx(0.15, abs=1e-6)
    assert right == pytest.approx(0.19, abs=1e-6)
    assert right - left == pytest.approx(0.04, abs=2e-6)

    assert smooth_concave_interval(jurisdiction) == pytest.approx((50, 200))
    assert convex_piecewise_linear_slopes(jurisdiction) is None
    assert route_jurisdiction(jurisdiction) == R_PWL
    # The rejected frozen-offset shortcut is exactly the erroneous value in R2.
    at_80 = evaluate_jurisdiction(jurisdiction, 80)
    naive_convex_epigraph = at_80.C + jurisdiction.phi * jurisdiction.kappa * (
        80 - jurisdiction.S
    )
    assert naive_convex_epigraph == pytest.approx(6.0)
    assert naive_convex_epigraph != pytest.approx(at_80.T_j)


def test_case_h_convex_offset_matches_forced_incremental_route() -> None:
    jurisdiction = Jurisdiction("H", 0.25, 0, 30, 1, 0, 150)
    assert convex_piecewise_linear_slopes(jurisdiction) == pytest.approx(
        (0.15, 0.15, 0.25)
    )
    assert route_jurisdiction(jurisdiction) == R_CONVEX_OFFSET
    at_d = _one_sided_slopes(jurisdiction, jurisdiction.D)
    at_istar = _one_sided_slopes(jurisdiction, jurisdiction.Istar)
    assert at_d == pytest.approx((0.15, 0.15), abs=2e-6)
    assert at_d[1] - at_d[0] == pytest.approx(0.0, abs=2e-6)
    assert at_istar == pytest.approx((0.15, 0.25), abs=2e-6)
    assert at_istar[1] - at_istar[0] == pytest.approx(0.10, abs=2e-6)

    rng = random.Random(0x482026)
    for index in range(20):
        total = rng.uniform(0.01, 149.99)
        problem = GlobeProblem((jurisdiction,), total)
        convex = solve(
            problem,
            method="highs-ds" if index % 2 == 0 else "highs-ipm",
        )
        incremental = solve_milp(problem, K=20, force_pwl=True)
        assert convex.achieved == pytest.approx(
            evaluate(problem, convex.allocation).total,
            abs=1e-12,
        )
        assert incremental.achieved == pytest.approx(
            evaluate(problem, incremental.allocation).total,
            abs=1e-12,
        )
        assert convex.achieved == pytest.approx(
            incremental.achieved,
            abs=1e-8,
            rel=0.0,
        )


def test_case_h_prime_has_two_live_convex_kinks() -> None:
    jurisdiction = Jurisdiction("H-prime", 0.25, 0, 30, 0.5, 0, 150)
    assert convex_piecewise_linear_slopes(jurisdiction) == pytest.approx(
        (0.075, 0.20, 0.25)
    )
    assert route_jurisdiction(jurisdiction) == R_CONVEX_OFFSET

    at_d = _one_sided_slopes(jurisdiction, jurisdiction.D)
    at_istar = _one_sided_slopes(jurisdiction, jurisdiction.Istar)
    assert at_d == pytest.approx((0.075, 0.20), abs=2e-6)
    assert at_d[1] - at_d[0] == pytest.approx(0.125, abs=2e-6)
    assert at_istar == pytest.approx((0.20, 0.25), abs=2e-6)
    assert at_istar[1] - at_istar[0] == pytest.approx(0.05, abs=2e-6)

    rng = random.Random(0x482027)
    for index in range(20):
        problem = GlobeProblem((jurisdiction,), rng.uniform(0.01, 149.99))
        convex = solve(
            problem,
            method="highs-ds" if index % 2 == 0 else "highs-ipm",
        )
        incremental = solve_milp(problem, K=20, force_pwl=True)
        assert convex.achieved == pytest.approx(
            incremental.achieved,
            abs=1e-8,
            rel=0.0,
        )


def test_convex_route_never_merges_a_distinct_nearby_kink() -> None:
    jurisdictions = tuple(
        Jurisdiction(str(index), 0.9, 10, 40, 0, 40 - 0.9e-9, 41)
        for index in range(20)
    )
    assert all(
        jurisdiction.D in structural_breakpoints(jurisdiction)
        for jurisdiction in jurisdictions
    )
    problem = GlobeProblem(jurisdictions, 800)
    result = solve(problem, method="highs-ds")
    assert result.achieved == pytest.approx(0.0, abs=1e-10)
    assert evaluate(problem, result.allocation).total == pytest.approx(
        result.achieved,
        abs=1e-14,
    )


def test_numerically_unstable_global_support_falls_back_to_pwl() -> None:
    jurisdiction = Jurisdiction(
        "unstable-support",
        0.24257862399834604,
        7310093.558904097,
        2763171.517319905,
        0.9072144841844246,
        520220.04291576036,
        12201860.520045707,
    )
    assert route_jurisdiction(jurisdiction) == R_PWL

    problem = GlobeProblem((jurisdiction,), 2856548.13834175)
    result = solve(problem)
    exact = evaluate(problem, result.allocation)
    assert result.achieved == pytest.approx(exact.total, abs=1e-10)
    assert result.gamma == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("method", ["highs-ds", "highs-ipm"])
def test_case_i_mixed_convex_path_pins_components(method: str) -> None:
    problem = GlobeProblem(
        (
            Jurisdiction("J1", 0.12, 10, 40, 0, 0, 100),
            Jurisdiction("J2", 0.20, 0, 0, 1, 0, 100),
        ),
        120,
    )
    assert tuple(route_jurisdiction(item) for item in problem.jurisdictions) == (
        R_CONVEX_OFFSET,
        R_CONVEX_LINEAR,
    )
    with pytest.raises(ValueError, match="all D_j = 0"):
        solve_lp(problem, method=method)

    result = solve(problem, method=method)
    assert result.allocation == pytest.approx((100, 20), abs=1e-8)
    assert result.achieved == pytest.approx(11.2, abs=1e-8)
    assert result.c[0] is None
    assert result.y[0] is None
    assert result.vartheta[0] == pytest.approx(7.2, abs=1e-10)
    assert result.c[1] == pytest.approx(4.0, abs=1e-10)
    assert result.y[1] == pytest.approx(0.0, abs=1e-12)
    assert result.vartheta[1] is None
    assert result.evaluation.total == pytest.approx(
        evaluate(problem, result.allocation).total,
        abs=1e-12,
    )
    first = result.reports[0]
    assert first.C == pytest.approx(7.2)
    assert first.rho == pytest.approx(0.072)
    assert first.Delta_statutory == pytest.approx(7.02)
    assert first.collected_top_up == 0.0

    exact = solve_enumeration(problem)
    assert exact.achieved == pytest.approx(11.2, abs=1e-10)
    assert exact.allocation == pytest.approx((100, 20), abs=1e-10)
    assert classify_allocation(problem, exact.allocation) == (
        ("box-upper",),
        ("interior (budget-pinned)",),
    )
