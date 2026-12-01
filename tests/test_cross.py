"""Seeded solver cross-checks from the paper specification."""

import random

import pytest

from globe_opt.greedy import solve_greedy
from globe_opt.classify import classify_allocation, classify_jurisdiction, screening_map
from globe_opt.enumeration import solve_enumeration
from globe_opt.lp import solve_lp
from globe_opt.milp import solve_milp
from globe_opt.model import GlobeProblem, Jurisdiction


def test_200_seeded_all_d_zero_instances_greedy_equals_lp() -> None:
    rng = random.Random(20240316)
    for case in range(200):
        n = rng.randint(2, 6)
        jurisdictions = []
        for index in range(n):
            lower = rng.uniform(0.0, 10.0)
            upper = lower + rng.uniform(0.01, 100.0)
            jurisdictions.append(
                Jurisdiction(
                    f"J{case}_{index}",
                    rng.uniform(0.0, 0.35),
                    rng.uniform(0.0, 80.0),
                    0.0,
                    rng.random(),
                    lower,
                    upper,
                )
            )
        lower_sum = sum(item.I_min for item in jurisdictions)
        upper_sum = sum(item.I_max for item in jurisdictions)
        total = rng.uniform(lower_sum, upper_sum)
        problem = GlobeProblem(tuple(jurisdictions), total)
        assert solve_greedy(problem).achieved == pytest.approx(
            solve_lp(problem).achieved,
            abs=1e-8,
            rel=0.0,
        )


def case_f() -> GlobeProblem:
    return GlobeProblem(
        (
            Jurisdiction("J1", 0.25, 10, 40, 1, 0, 120),
            Jurisdiction("J2", 0.16, 0, 0, 1, 0, 200),
        ),
        160,
    )


def test_case_f_exact_enumeration_and_classification() -> None:
    exact = solve_enumeration(case_f())
    assert exact.allocation == pytest.approx((40, 120))
    assert exact.achieved == pytest.approx(23.7)
    assert classify_allocation(case_f(), exact.allocation) == (
        ("shelter-fill",),
        ("interior (budget-pinned)",),
    )


def test_classification_returns_every_matching_tag() -> None:
    # Low-taxed, so the strategy tags are defined for it (tests/test_classify_eligibility.py).
    item = Jurisdiction("J", 0.05, 0, 0, 1, 0, 0)
    assert classify_jurisdiction(item, 0) == (
        "starve",
        "shelter-fill",
        "box-lower",
        "box-upper",
    )


def test_screening_map() -> None:
    result = screening_map(0.25, 0.10, 0.5)
    assert result.ratio == pytest.approx(1.5)
    assert result.reachable is True


def test_enumeration_guard() -> None:
    jurisdictions = tuple(
        Jurisdiction(f"J{index}", 0.1, 0, 0, 1, 0, 1)
        for index in range(11)
    )
    with pytest.raises(ValueError, match="n <= 10"):
        solve_enumeration(GlobeProblem(jurisdictions, 1))


def test_50_seeded_incentive_instances_enumeration_brackets_milp() -> None:
    rng = random.Random(20240317)
    for case in range(50):
        n = rng.randint(2, 4)
        incentive_count = rng.randint(1, min(2, n))
        jurisdictions = []
        for index in range(n):
            if index < incentive_count:
                tau = rng.uniform(0.05, 0.35)
                D = rng.uniform(5.0, 35.0)
                S = rng.uniform(0.1 * D, 0.9 * D)
                Istar = tau * D / (tau - 0.15) if tau > 0.15 else float("inf")
                upper = max(D, Istar if Istar != float("inf") else D) + rng.uniform(5, 60)
                jurisdictions.append(
                    Jurisdiction(
                        f"J{case}_{index}", tau, S, D, rng.uniform(0.1, 1), 0, upper
                    )
                )
            else:
                jurisdictions.append(
                    Jurisdiction(
                        f"J{case}_{index}",
                        rng.uniform(0, 0.35),
                        rng.uniform(0, 50),
                        0,
                        rng.random(),
                        0,
                        rng.uniform(20, 150),
                    )
                )
        total = rng.uniform(0.01, sum(item.I_max for item in jurisdictions))
        problem = GlobeProblem(tuple(jurisdictions), total)
        exact = solve_enumeration(problem)
        approximate = solve_milp(problem)
        assert exact.achieved <= approximate.achieved + 1e-7
        assert approximate.achieved <= exact.achieved + approximate.gamma + 1e-7
        assert approximate.gamma <= approximate.eps_sum + 1e-7
