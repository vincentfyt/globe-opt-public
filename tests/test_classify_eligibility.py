"""The strategy tags are given only where the paper defines them.

Corollary 3.3 names three strategies for a jurisdiction that can bear top-up
tax: starve (hold at the carve-out S_j), shelter-fill (fill the offset D_j)
and feed (reach the cure threshold I_j*). A jurisdiction with no offset and a
statutory rate at or above the minimum never bears top-up tax: its T_j is
linear, so S_j is no breakpoint of it, and it has neither an offset nor a cure
threshold. It is tagged by its position alone: the box bound it sits on, or
"interior (budget-pinned)".
"""

from __future__ import annotations

import pytest

from globe_opt.classify import bears_no_top_up, classify_allocation, classify_jurisdiction
from globe_opt.model import GlobeProblem, Jurisdiction
from globe_opt.solver import solve

STRATEGIES = {"starve", "shelter-fill", "feed"}


def case_d() -> GlobeProblem:
    return GlobeProblem(
        (
            Jurisdiction("J1", 0.05, 30, 0, 1, 0, 80),
            Jurisdiction("J2", 0.25, 20, 0, 1, 10, 100),
            Jurisdiction("J3", 0.12, 10, 0, 0, 0, 50),
        ),
        150,
    )


def test_case_d_high_tax_j2_is_not_tagged_starve() -> None:
    # Regression: J2 (25%, no offset) ends at 20, which is its S_2 by coincidence.
    problem = case_d()
    result = solve(problem)
    assert result.allocation == pytest.approx((80, 20, 50), abs=1e-8)
    assert result.achieved == pytest.approx(20.0)
    tags = classify_allocation(problem, result.allocation)
    assert "starve" not in tags[1]
    assert tags == (("box-upper",), ("interior (budget-pinned)",), ("box-upper",))


@pytest.mark.parametrize("income", [0.0, 5.0, 20.0, 60.0])
def test_a_high_tax_jurisdiction_without_offset_gets_no_strategy_tag(income: float) -> None:
    item = Jurisdiction("H", 0.25, 20, 0, 1, 0, 100)
    assert bears_no_top_up(item)
    tags = classify_jurisdiction(item, income)
    assert not STRATEGIES & set(tags)
    # At I = 0 = D it was once also "shelter-fill"; at an interior point it is the pinned one.
    expected = ("box-lower",) if income == 0.0 else ("interior (budget-pinned)",)
    assert tags == expected


def test_the_box_tags_stay() -> None:
    item = Jurisdiction("H", 0.30, 40, 0, 1, 10, 10)
    assert classify_jurisdiction(item, 10) == ("box-lower", "box-upper")


def test_a_rate_exactly_at_the_minimum_bears_no_top_up() -> None:
    item = Jurisdiction("M", 0.15, 30, 0, 1, 0, 100)
    assert bears_no_top_up(item)
    assert classify_jurisdiction(item, 30) == ("interior (budget-pinned)",)


@pytest.mark.parametrize(
    "item, income, expected",
    [
        # Low-taxed without offset: the carve-out is a real kink, so starve stays.
        (Jurisdiction("L", 0.05, 30, 0, 1, 0, 80), 30, ("starve",)),
        # High-taxed with an offset: every strategy is defined.
        (Jurisdiction("C", 0.25, 10, 40, 1, 0, 120), 10, ("starve",)),
        (Jurisdiction("C", 0.25, 10, 40, 1, 0, 120), 40, ("shelter-fill",)),
        (Jurisdiction("C", 0.25, 10, 40, 1, 0, 120), 100, ("feed",)),
        # Low-taxed with an offset (Case G).
        (Jurisdiction("G", 0.10, 20, 50, 1, 0, 200), 50, ("shelter-fill",)),
    ],
)
def test_jurisdictions_that_can_bear_top_up_keep_their_tags(item, income, expected) -> None:
    assert not bears_no_top_up(item)
    assert classify_jurisdiction(item, income) == expected


def test_the_minimum_rate_of_the_problem_decides() -> None:
    # 17% is high-taxed at a 15% minimum and low-taxed at 20%.
    item = Jurisdiction("SG", 0.17, 30, 0, 1, 0, 100)
    assert bears_no_top_up(item, t_min=0.15)
    assert not bears_no_top_up(item, t_min=0.20)
    assert classify_jurisdiction(item, 30, t_min=0.15) == ("interior (budget-pinned)",)
    assert classify_jurisdiction(item, 30, t_min=0.20) == ("starve",)
    problem = GlobeProblem((item, Jurisdiction("X", 0.30, 0, 0, 1, 0, 100)), 100, t_min=0.20)
    assert classify_allocation(problem, (30, 70))[0] == ("starve",)
