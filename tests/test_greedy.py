"""Tests for paper Prop. 3.1's greedy segment solver."""

import random

import pytest

from globe_opt.greedy import solve_greedy
from globe_opt.model import GlobeProblem, Jurisdiction


def case_d() -> GlobeProblem:
    return GlobeProblem(
        (
            Jurisdiction("J1", 0.05, 30, 0, 1, 0, 80),
            Jurisdiction("J2", 0.25, 20, 0, 1, 10, 100),
            Jurisdiction("J3", 0.12, 10, 0, 0, 0, 50),
        ),
        150,
    )


def test_case_d() -> None:
    result = solve_greedy(case_d())
    assert result.allocation == pytest.approx((80, 20, 50))
    assert result.achieved == pytest.approx(20)
    assert result.m_star == pytest.approx(0.25)


def test_seeded_random_allocations_are_feasible() -> None:
    rng = random.Random(316)
    for _ in range(100):
        n = rng.randint(2, 6)
        jurisdictions = []
        for index in range(n):
            lower = rng.uniform(0, 20)
            upper = lower + rng.uniform(0, 100)
            jurisdictions.append(
                Jurisdiction(
                    f"J{index}",
                    rng.uniform(0, 0.4),
                    rng.uniform(0, 80),
                    0,
                    rng.random(),
                    lower,
                    upper,
                )
            )
        lower_sum = sum(item.I_min for item in jurisdictions)
        upper_sum = sum(item.I_max for item in jurisdictions)
        total = rng.uniform(lower_sum, upper_sum)
        result = solve_greedy(GlobeProblem(tuple(jurisdictions), total))
        assert sum(result.allocation) == pytest.approx(total, abs=1e-9)
        assert all(
            item.I_min - 1e-9 <= income <= item.I_max + 1e-9
            for item, income in zip(jurisdictions, result.allocation, strict=True)
        )

