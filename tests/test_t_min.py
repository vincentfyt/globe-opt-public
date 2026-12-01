"""The minimum rate as an instance parameter rather than a frozen constant.

``t_min`` is a scalar on :class:`GlobeProblem`.  These tests lock the default
path against drift, exercise the degenerate rates, and pin what is and is not
monotone in the rate.
"""

# The rate-equals-tau offset and zero-rate one-ULP phantom cases are
# single-jurisdiction by design. They test evaluation, routing and certificate
# arithmetic rather than allocation choice: the budget fixes income.

from __future__ import annotations

import math
import random

import pytest

from globe_opt.classify import classify_jurisdiction, screening_map
from globe_opt.enumeration import solve_enumeration
from globe_opt.evaluate import evaluate, evaluate_jurisdiction
from globe_opt.greedy import solve_greedy
from globe_opt.lp import solve_lp
from globe_opt.milp import incentive_interval, is_incentive_type, solve_milp
from globe_opt.model import (
    T_MIN,
    GlobeProblem,
    Jurisdiction,
    cure_threshold,
    kappa_j,
)
from globe_opt.routing import R_CONVEX_LINEAR, R_PWL, route_jurisdiction
from globe_opt.solver import solve


def case_f(t_min: float = T_MIN) -> GlobeProblem:
    return GlobeProblem(
        (
            Jurisdiction("J1", 0.25, 10, 40, 1, 0, 120),
            Jurisdiction("J2", 0.16, 0, 0, 1, 0, 200),
        ),
        160,
        t_min,
    )


def case_i(t_min: float = T_MIN) -> GlobeProblem:
    return GlobeProblem(
        (
            Jurisdiction("J1", 0.12, 10, 40, 0, 0, 100),
            Jurisdiction("J2", 0.20, 0, 0, 1, 0, 100),
        ),
        120,
        t_min,
    )


def _seeded_instances(
    seed: int,
    count: int,
    *,
    with_offsets: bool = True,
) -> list[tuple[tuple[Jurisdiction, ...], float]]:
    rng = random.Random(seed)
    instances = []
    for case in range(count):
        n = rng.randint(2, 4)
        jurisdictions = []
        for index in range(n):
            offset = (
                rng.choice([0.0, 0.0, rng.uniform(5.0, 40.0)])
                if with_offsets
                else 0.0
            )
            jurisdictions.append(
                Jurisdiction(
                    f"S{seed}_{case}_{index}",
                    rng.uniform(0.0, 0.35),
                    rng.uniform(0.0, 40.0),
                    offset,
                    rng.uniform(0.0, 1.0),
                    0.0,
                    rng.uniform(20.0, 120.0),
                )
            )
        total = rng.uniform(1.0, sum(item.I_max for item in jurisdictions))
        instances.append((tuple(jurisdictions), total))
    return instances


# ------------------------------------------------------------------
# Regression lock on the default path
# ------------------------------------------------------------------


def test_the_default_rate_is_still_the_paper_rate() -> None:
    assert T_MIN == 0.15
    assert GlobeProblem((Jurisdiction("J", 0.1, 0, 0, 1, 0, 10),), 5).t_min == 0.15


def test_stating_the_default_explicitly_is_bit_for_bit_identical() -> None:
    """Threading the rate must not perturb the arithmetic by one ULP."""

    for build in (case_f, case_i):
        implicit = solve(build())
        explicit = solve(build(0.15))
        assert implicit.achieved == explicit.achieved
        assert implicit.lower == explicit.lower
        assert implicit.allocation == explicit.allocation

    implicit_milp = solve_milp(case_f())
    explicit_milp = solve_milp(case_f(0.15))
    assert implicit_milp.achieved == explicit_milp.achieved
    assert implicit_milp.lower == explicit_milp.lower
    assert implicit_milp.epsilons == explicit_milp.epsilons
    assert implicit_milp.allocation == explicit_milp.allocation


def test_the_frozen_gold_objectives_are_unmoved() -> None:
    """The published numbers, asserted as exact doubles rather than approx."""

    assert solve_milp(case_f()).achieved == 23.7
    assert solve_enumeration(case_f()).achieved == 23.7
    assert solve(case_i()).achieved == 11.2
    assert evaluate_jurisdiction(
        Jurisdiction("J", 0.25, 10, 40, 1.0, 0.0, 1000.0), 100
    ).T_j == 15.0


def test_the_per_jurisdiction_helpers_still_default_to_the_paper_rate() -> None:
    item = Jurisdiction("J", 0.25, 10, 40, 1, 0, 120)
    assert item.Istar == 100.0
    assert item.kappa == 0.0
    assert cure_threshold(item) == 100.0
    assert kappa_j(item) == 0.0
    assert item.istar_at(T_MIN) == item.Istar
    assert item.kappa_at(T_MIN) == item.kappa


# ------------------------------------------------------------------
# Validation
# ------------------------------------------------------------------


@pytest.mark.parametrize("bad", [-0.01, 1.0, 1.5, float("nan"), float("inf")])
def test_a_rate_outside_the_admissible_range_is_rejected(bad: float) -> None:
    with pytest.raises(ValueError):
        GlobeProblem((Jurisdiction("J", 0.1, 0, 0, 1, 0, 10),), 5, bad)


@pytest.mark.parametrize("good", [0.0, 0.15, 0.5, 0.999])
def test_the_admissible_range_is_inclusive_at_zero(good: float) -> None:
    assert GlobeProblem(
        (Jurisdiction("J", 0.1, 0, 0, 1, 0, 10),), 5, good
    ).t_min == good


def test_the_evaluator_rejects_a_rate_outside_the_range() -> None:
    item = Jurisdiction("J", 0.1, 0, 0, 1, 0, 10)
    with pytest.raises(ValueError):
        evaluate_jurisdiction(item, 5.0, t_min=1.5)


# ------------------------------------------------------------------
# t_min = 0
# ------------------------------------------------------------------


def test_a_zero_rate_removes_the_top_up_entirely() -> None:
    """With no minimum there is nothing to top up, on any instance."""

    for jurisdictions, total in _seeded_instances(0x7E40, 60):
        problem = GlobeProblem(jurisdictions, total, 0.0)
        result = solve(problem)
        evaluation = result.evaluation
        assert evaluation.Delta_statutory_total == 0.0
        assert evaluation.collected_top_up_total == 0.0
        for report in evaluation.reports:
            assert report.Delta_statutory == 0.0
            assert report.collected_top_up == 0.0
        # Total tax is then exactly the covered tax.
        assert result.achieved == pytest.approx(
            evaluation.C_total, abs=1e-9, rel=0.0
        )


def test_a_zero_rate_leaves_no_rate_gap_anywhere() -> None:
    """No minimum means no gap to close, whatever the offset."""

    for jurisdictions, _ in _seeded_instances(0x7E41, 40):
        for item in jurisdictions:
            assert item.kappa_at(0.0) == 0.0
            if item.D == 0.0:
                assert route_jurisdiction(item, t_min=0.0) == R_CONVEX_LINEAR


def test_a_zero_rate_leaves_a_one_ulp_phantom_concave_interval() -> None:
    """Documents a benign artefact rather than asserting it is absent.

    At ``t_min = 0`` the cure threshold degenerates to ``tau*D/tau``, which is
    ``D`` in exact arithmetic but can land one ULP above it in floating point.
    ``[a, bbar]`` is then a one-ULP interval, the jurisdiction reads as
    incentive-type, and the safe incremental route is taken instead of the
    exact convex one.  The top-up is identically zero either way, so the
    answer is unaffected -- only the route is.
    """

    item = Jurisdiction(
        "phantom", 0.03534240587814346, 8.993637117605896,
        31.5137754345239, 0.9188648713103502, 0.0, 39.98664678883121,
    )
    threshold = item.istar_at(0.0)
    assert threshold != item.D
    assert threshold - item.D == math.ulp(item.D)
    assert is_incentive_type(item, t_min=0.0)
    assert route_jurisdiction(item, t_min=0.0) == R_PWL

    # The route is wasteful, never wrong: the answer still has no top-up and
    # still matches the independent enumeration.
    problem = GlobeProblem((item,), 30.0, 0.0)
    result = solve(problem)
    assert result.evaluation.collected_top_up_total == 0.0
    assert result.achieved == pytest.approx(
        solve_enumeration(problem).achieved, abs=1e-9, rel=0.0
    )


def test_a_zero_rate_agrees_with_the_exact_enumeration() -> None:
    for jurisdictions, total in _seeded_instances(0x7E42, 25):
        problem = GlobeProblem(jurisdictions, total, 0.0)
        assert solve(problem).achieved == pytest.approx(
            solve_enumeration(problem).achieved, abs=1e-7, rel=0.0
        )


# ------------------------------------------------------------------
# t_min exactly on a statutory rate
# ------------------------------------------------------------------


def test_a_rate_equal_to_tau_with_an_offset_never_cures() -> None:
    """The ``tau - t_min`` denominator is the one that must not divide."""

    item = Jurisdiction("on-the-nose", 0.25, 10.0, 40.0, 1.0, 0.0, 400.0)
    threshold = item.istar_at(0.25)
    assert math.isinf(threshold)
    assert threshold > 0.0
    assert not math.isnan(threshold)
    assert item.kappa_at(0.25) == 0.0

    # An offset still dilutes the effective rate below tau, so top-up accrues
    # however far income runs: there is no cure point to reach.
    problem = GlobeProblem((item,), 400.0, 0.25)
    report = evaluate(problem, (400.0,)).reports[0]
    assert report.rho < 0.25
    assert report.Delta_statutory > 0.0
    assert "feed" not in classify_jurisdiction(item, 400.0, t_min=0.25)
    assert solve(problem).achieved == pytest.approx(
        solve_enumeration(problem).achieved, abs=1e-7, rel=0.0
    )


def test_a_rate_equal_to_tau_without_an_offset_yields_no_top_up() -> None:
    """With D = 0 the effective rate is exactly tau, so the gap is exactly
    zero and the top-up vanishes -- no negative rate, no clamping artefact."""

    item = Jurisdiction("flat", 0.25, 10.0, 0.0, 1.0, 0.0, 400.0)
    assert math.isinf(item.istar_at(0.25))
    assert item.kappa_at(0.25) == 0.0

    problem = GlobeProblem((item,), 400.0, 0.25)
    report = evaluate(problem, (400.0,)).reports[0]
    assert report.rho == 0.25
    assert report.Delta_statutory == 0.0
    assert report.collected_top_up == 0.0
    assert report.T_j == pytest.approx(100.0)
    assert solve_greedy(problem).achieved == pytest.approx(
        solve_lp(problem).achieved, abs=1e-9, rel=0.0
    )


def test_a_rate_below_tau_is_unchanged_by_the_unfreezing() -> None:
    """tau < t_min already occurred at the frozen rate; confirm it still
    behaves the same way -- infinite threshold, positive rate gap."""

    item = Jurisdiction("low", 0.10, 20.0, 50.0, 1.0, 0.0, 200.0)
    assert math.isinf(item.Istar)
    assert math.isinf(item.istar_at(T_MIN))
    assert item.kappa == pytest.approx(0.05)
    assert item.kappa_at(0.30) == pytest.approx(0.20)
    assert math.isinf(item.istar_at(0.30))


# ------------------------------------------------------------------
# t_min above every statutory rate
# ------------------------------------------------------------------


def test_a_rate_above_every_tau_makes_every_jurisdiction_low_taxed() -> None:
    jurisdictions = (
        Jurisdiction("a", 0.05, 5.0, 0.0, 1.0, 0.0, 60.0),
        Jurisdiction("b", 0.20, 0.0, 0.0, 0.8, 0.0, 60.0),
        Jurisdiction("c", 0.35, 10.0, 25.0, 1.0, 0.0, 60.0),
    )
    rate = 0.40
    assert rate > max(item.tau for item in jurisdictions)

    problem = GlobeProblem(jurisdictions, 120.0, rate)
    for item in jurisdictions:
        # No jurisdiction can ever reach the minimum, so no cure point exists.
        assert math.isinf(item.istar_at(rate))
        assert item.kappa_at(rate) == pytest.approx(rate - item.tau)

    # Losing the cure point makes the concave region *larger*, not smaller:
    # dilution now runs to the top of the box instead of stopping at Istar.
    offset_jurisdiction = jurisdictions[2]
    assert offset_jurisdiction.Istar < offset_jurisdiction.I_max
    assert not is_incentive_type(jurisdictions[0], t_min=rate)  # D = 0
    assert is_incentive_type(offset_jurisdiction, t_min=rate)
    assert incentive_interval(offset_jurisdiction, t_min=rate) == (
        offset_jurisdiction.D,
        offset_jurisdiction.I_max,
    )

    result = solve(problem)
    for report in result.evaluation.reports:
        assert report.rho is None or report.rho < rate
        if report.E > 0.0:
            assert report.Delta_statutory > 0.0
    assert result.achieved == pytest.approx(
        solve_enumeration(problem).achieved, abs=1e-7, rel=0.0
    )


# ------------------------------------------------------------------
# Monotonicity in t_min
# ------------------------------------------------------------------


RATE_GRID = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def test_the_top_up_at_a_fixed_allocation_is_nondecreasing_in_the_rate() -> None:
    """Pointwise monotonicity: this is the property that actually holds."""

    for jurisdictions, total in _seeded_instances(0x7E43, 40):
        allocation = solve(GlobeProblem(jurisdictions, total)).allocation
        previous = -math.inf
        for rate in RATE_GRID:
            problem = GlobeProblem(jurisdictions, total, rate)
            current = evaluate(problem, allocation).collected_top_up_total
            assert current >= previous - 1e-9
            previous = current


def test_the_optimal_total_tax_is_nondecreasing_in_the_rate() -> None:
    """The objective is pointwise nondecreasing in the rate, so its minimum
    over a rate-independent feasible set is nondecreasing too."""

    for jurisdictions, total in _seeded_instances(0x7E44, 40):
        previous = -math.inf
        for rate in RATE_GRID:
            achieved = solve(GlobeProblem(jurisdictions, total, rate)).achieved
            assert achieved >= previous - 1e-9
            previous = achieved


def test_the_optimal_top_up_component_is_not_monotone_in_the_rate() -> None:
    """Counterexample lock -- see the note in the review.

    Raising the minimum rate can make the optimal *top-up* fall sharply, even
    though the optimal *total tax* rises.  The optimizer moves income out of
    the low-taxed jurisdiction and down onto its carve-out, where excess
    profit -- and therefore top-up -- is zero, paying ordinary covered tax
    elsewhere instead.  Anything asserting a nondecreasing optimal top-up is
    asserting something false; this pins the counterexample so the claim
    cannot quietly reappear.
    """

    jurisdictions = (
        Jurisdiction("J0", 0.02118251103668224, 33.76897044261083, 0.0,
                     0.9130342102251425, 0.0, 59.34469470606842),
        Jurisdiction("J1", 0.13971466647706937, 20.728068869762556, 0.0,
                     0.5370148383674863, 0.0, 29.73770748442595),
        Jurisdiction("J2", 0.16319170321414525, 33.722961056756226,
                     28.981127285983337, 0.02662971544663828, 0.0,
                     47.51989129497592),
    )
    total = 98.09187841854626

    low = solve(GlobeProblem(jurisdictions, total, 0.15))
    high = solve(GlobeProblem(jurisdictions, total, 0.20))

    # Total tax rises, as theory requires.
    assert high.achieved > low.achieved

    # The top-up component collapses: not roundoff, two orders of magnitude.
    low_top_up = low.evaluation.collected_top_up_total
    high_top_up = high.evaluation.collected_top_up_total
    assert low_top_up == pytest.approx(3.008083036775133, rel=1e-9)
    assert high_top_up == pytest.approx(0.0381960356393273, rel=1e-9)
    assert high_top_up < low_top_up / 50.0

    # The independent corner enumeration reaches the same optima, so this is
    # a property of the model and not of a solver.
    for rate, result in ((0.15, low), (0.20, high)):
        problem = GlobeProblem(jurisdictions, total, rate)
        assert solve_enumeration(problem).achieved == pytest.approx(
            result.achieved, abs=1e-9, rel=0.0
        )

    # The mechanism: J0 is pulled back to exactly its carve-out.
    assert high.allocation[0] == pytest.approx(jurisdictions[0].S, abs=1e-7)


# ------------------------------------------------------------------
# Screening map
# ------------------------------------------------------------------


def test_the_screening_map_takes_the_rate_too() -> None:
    assert screening_map(0.25, 0.10, 0.5).ratio == pytest.approx(1.5)
    assert screening_map(0.25, 0.10, 0.5, t_min=0.20).ratio == pytest.approx(3.0)
    # tau == t_min is rejected rather than dividing by zero.
    with pytest.raises(ValueError, match="tau must satisfy"):
        screening_map(0.20, 0.10, 0.5, t_min=0.20)
