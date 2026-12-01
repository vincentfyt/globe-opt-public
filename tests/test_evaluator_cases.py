"""Gold evaluator cases frozen by the paper."""

import pytest

from globe_opt.evaluate import evaluate_jurisdiction
from globe_opt.model import FEASIBILITY_CONDITION, GlobeProblem, Jurisdiction


def jurisdiction(*, tau: float, S: float, D: float, phi: float = 1.0) -> Jurisdiction:
    return Jurisdiction("J", tau, S, D, phi, 0.0, 1_000.0)


def test_case_a() -> None:
    report = evaluate_jurisdiction(jurisdiction(tau=0.05, S=30, D=0), 70)
    assert report.C == pytest.approx(3.5)
    assert report.rho == pytest.approx(0.05)
    assert report.E == pytest.approx(40)
    assert report.Delta_statutory == pytest.approx(4.0)
    assert report.T_j == pytest.approx(7.5)


@pytest.mark.parametrize(
    ("income", "expected"),
    [(100.0, 25.0), (22.0, 5.5), (10.0, 2.5)],
)
def test_cases_b_and_b_prime_have_no_phantom_top_up(income: float, expected: float) -> None:
    report = evaluate_jurisdiction(jurisdiction(tau=0.25, S=20, D=0), income)
    assert report.Delta_statutory == 0.0
    assert report.T_j == pytest.approx(expected)


def test_case_c_values_and_cure_threshold() -> None:
    item = jurisdiction(tau=0.25, S=10, D=40)
    assert item.Istar == pytest.approx(100.0)
    expected = {30.0: 3.0, 50.0: 6.5, 60.0: 8.333333333333334, 100.0: 15.0, 120.0: 20.0}
    for income, value in expected.items():
        assert evaluate_jurisdiction(item, income).T_j == pytest.approx(value, rel=1e-6)


def test_case_c_continuity_and_kink_slopes() -> None:
    item = jurisdiction(tau=0.25, S=10, D=40)
    h = 1e-6

    def value(income: float) -> float:
        return evaluate_jurisdiction(item, income).T_j

    assert value(40 - h) == pytest.approx(value(40 + h), abs=1e-6)
    slope_left_d = (value(40) - value(40 - h)) / h
    slope_right_d = (value(40 + h) - value(40)) / h
    assert slope_left_d == pytest.approx(0.15, abs=1e-3)
    assert slope_right_d == pytest.approx(0.2125, abs=1e-3)

    assert value(100 - h) == pytest.approx(value(100 + h), abs=1e-6)
    slope_left_star = (value(100) - value(100 - h)) / h
    slope_right_star = (value(100 + h) - value(100)) / h
    assert slope_left_star == pytest.approx(0.16, abs=1e-3)
    assert slope_right_star == pytest.approx(0.25, abs=1e-3)


def test_nonpositive_income_keeps_evaluator_total() -> None:
    report = evaluate_jurisdiction(jurisdiction(tau=0.25, S=10, D=40), -3)
    assert report.rho is None
    assert report.Delta_statutory == 0.0
    assert report.T_j == 0.0


def test_budget_feasibility_condition_is_exact_and_in_error() -> None:
    item = Jurisdiction("J", 0.1, 0, 0, 1, 2, 3)
    with pytest.raises(ValueError, match=r"sum\(I_min\) <= I_total <= sum\(I_max\)"):
        GlobeProblem((item,), 4)
    assert FEASIBILITY_CONDITION == "sum(I_min) <= I_total <= sum(I_max)"

