"""Gold and regression tests for the exact unified LP."""

# The tiny-positive-rate-gap and narrow-box-budget cases (three methods each)
# are single-jurisdiction by design. They test evaluation/epigraph values and
# budget handling rather than allocation choice: the budget fixes income.

import pytest

from globe_opt.lp import solve_lp
from globe_opt.model import GlobeProblem, Jurisdiction


def test_case_b_prime_pins_y_to_zero() -> None:
    problem = GlobeProblem((Jurisdiction("J", 0.25, 20, 0, 1, 10, 10),), 10)
    result = solve_lp(problem)
    assert result.allocation == pytest.approx((10,))
    assert result.y == pytest.approx((0,))
    assert result.achieved == pytest.approx(2.5)


def test_case_e_defeats_signed_rate_epigraph() -> None:
    problem = GlobeProblem(
        (
            Jurisdiction("J1", 0.25, 30, 0, 1, 0, 50),
            Jurisdiction("J2", 0.16, 0, 0, 1, 0, 100),
        ),
        60,
    )
    result = solve_lp(problem)
    assert result.allocation == pytest.approx((0, 60))
    assert result.achieved == pytest.approx(9.6)


@pytest.mark.parametrize("method", ["highs-ds", "highs-ipm"])
def test_case_d_pins_phi_zero_auxiliary(method: str) -> None:
    problem = GlobeProblem(
        (
            Jurisdiction("J1", 0.05, 30, 0, 1, 0, 80),
            Jurisdiction("J2", 0.25, 20, 0, 1, 10, 100),
            Jurisdiction("J3", 0.12, 10, 0, 0, 0, 50),
        ),
        150,
    )
    result = solve_lp(problem, method=method)
    assert result.y[2] == pytest.approx(0)
    assert result.evaluation.reports[2].Delta_statutory == pytest.approx(1.2)
    assert result.achieved == pytest.approx(20)


@pytest.mark.parametrize("method", ["highs", "highs-ds", "highs-ipm"])
def test_tiny_positive_rate_gap_remains_in_the_epigraph(method: str) -> None:
    problem = GlobeProblem(
        (Jurisdiction("J", 0.149999999, 0, 0, 1, 100, 100),),
        100,
    )
    result = solve_lp(problem, method=method)
    assert result.y[0] == pytest.approx(1e-7, rel=1e-8)
    assert result.achieved == pytest.approx(result.lower, abs=1e-12)


@pytest.mark.parametrize("method", ["highs", "highs-ds", "highs-ipm"])
def test_narrow_box_budget_is_not_lost_to_solver_tolerance(method: str) -> None:
    problem = GlobeProblem(
        (Jurisdiction("J", 0.25, 0, 0, 1, 10, 10.00001),),
        10.0000001,
    )
    result = solve_lp(problem, method=method)
    assert sum(result.allocation) == pytest.approx(problem.I_total, abs=1e-12)


def test_micro_scale_budget_and_extreme_rates_are_preserved() -> None:
    micro = GlobeProblem(
        tuple(
            Jurisdiction(f"J{index}", 0.25, 0, 0, 1, 0, 1e-10)
            for index in range(3)
        ),
        1.5e-10,
    )
    micro_result = solve_lp(micro)
    assert sum(micro_result.allocation) == pytest.approx(micro.I_total, abs=1e-20)

    tiny_rates = GlobeProblem(
        (
            Jurisdiction("A", 8e-25, 0, 0, 0, 0, 1e25),
            Jurisdiction("B", 5e-25, 0, 0, 0, 0, 1e25),
        ),
        1e25,
    )
    tiny_result = solve_lp(tiny_rates)
    assert tiny_result.allocation == pytest.approx((0, 1e25))
    assert tiny_result.achieved == pytest.approx(5.0)
