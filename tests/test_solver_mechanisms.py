"""Allocation-choice regressions for QDMTT, cure thresholds and offsets."""

from dataclasses import replace
import math

import pytest

from globe_opt import solve
from globe_opt.baseline import compare_allocation, evaluate_baseline
from globe_opt.enumeration import solve_enumeration
from globe_opt.evaluate import evaluate
from globe_opt.milp import MILPResult
from globe_opt.model import GlobeProblem, Jurisdiction
from globe_opt.ownership import assemble_phi
from globe_opt.routing import R_CONVEX_LINEAR, R_CONVEX_OFFSET, R_PWL, route_problem
from globe_opt.solver import ConvexResult


TOL = 1e-7


def _checked_solve(problem, expected_allocation, expected_tax):
    reference = solve_enumeration(problem)
    result = solve(problem)
    assert reference.allocation == pytest.approx(expected_allocation, abs=TOL, rel=0)
    assert reference.achieved == pytest.approx(expected_tax, abs=TOL, rel=0)
    assert result.allocation == pytest.approx(reference.allocation, abs=TOL, rel=0)
    assert math.fsum(result.allocation) == pytest.approx(problem.I_total, abs=TOL, rel=0)
    assert all(math.isfinite(income) and j.I_min - TOL <= income <= j.I_max + TOL
               for j, income in zip(problem.jurisdictions, result.allocation, strict=True))
    actual = evaluate(problem, result.allocation).total
    assert result.achieved == pytest.approx(actual, abs=TOL, rel=0)
    gap = result.certificate.eps_sum if isinstance(result, MILPResult) else 0.0
    assert reference.achieved - TOL <= actual <= reference.achieved + gap + TOL
    assert actual < evaluate_baseline(problem).total
    return result


def test_qdmtt_short_circuit_reverses_low_tax_allocation_incentive():
    # Both rows have S=D=0, so their marginal tax is tau + phi*(t_min-tau).
    # Without QDMTT: Low=0.07 < Alternative=0.1125. With QDMTT on Low:
    # Low=0.15 > Alternative=0.1125. Only the QDMTT flag changes.
    without_phi = assemble_phi(0.2, qdmtt=False, utpr_backstop=False)
    domestic_phi = assemble_phi(0.2, qdmtt=True, utpr_backstop=False)
    alternative_phi = assemble_phi(0.25, qdmtt=False, utpr_backstop=False)
    assert without_phi == 0.2
    assert domestic_phi == 1.0
    assert alternative_phi == 0.25
    low = Jurisdiction("Low", 0.05, 0, 0, without_phi, 0, 100, 50)
    alternative = Jurisdiction("Alternative", 0.1, 0, 0, alternative_phi, 0, 100, 50)
    without = GlobeProblem((low, alternative), t_min=0.15)
    domestic = GlobeProblem((replace(low, phi=domestic_phi), alternative), t_min=0.15)
    assert route_problem(without) == route_problem(domestic) == (R_CONVEX_LINEAR,) * 2
    before = _checked_solve(without, (100, 0), 7.0)
    after = _checked_solve(domestic, (0, 100), 11.25)
    assert isinstance(before, ConvexResult) and isinstance(after, ConvexResult)
    assert after.allocation[0] < before.allocation[0]


def test_public_solve_allocates_at_cure_threshold_with_a_real_alternative():
    # I_star=0.25*40/(0.25-0.15)=100. At the relevant corners, total T is
    # 28.5 at (40,120), 27 at (100,60), and 28 at (120,40).
    # Thus the cure threshold wins over both the shelter kink and the box end.
    cure = Jurisdiction("Cure", 0.25, 10, 40, 1, 0, 120, 60)
    alternative = Jurisdiction("Alternative", 0.2, 0, 0, 1, 0, 200, 100)
    problem = GlobeProblem((cure, alternative), t_min=0.15)
    assert route_problem(problem) == (R_PWL, R_CONVEX_LINEAR)
    result = _checked_solve(problem, (100, 60), 27.0)
    assert isinstance(result, MILPResult)
    threshold = cure.istar_at(problem.t_min)
    assert cure.I_min < threshold < cure.I_max
    assert result.allocation[0] == pytest.approx(threshold, abs=TOL, rel=0)
    comparison = compare_allocation(problem, result.allocation)["comparison"]
    assert comparison["jurisdictions"][0]["breakpoint"] == "I_star"


def test_public_solve_competes_between_two_convex_offsets():
    # Marginal slopes: A=(0.075,0.20,0.25) at D=30 / I_star=75;
    # B=(0.0375,0.2625,0.30) at D=20 / I_star=40.
    # Fill B to 20, then allocate the remaining 100 to A: even A's last
    # slope (0.25) beats B's next (0.2625). T=0.25*(100-30)+0.25*0.15*20=18.25.
    first = Jurisdiction("A", 0.25, 0, 30, 0.5, 0, 150, 60)
    second = Jurisdiction("B", 0.3, 0, 20, 0.25, 0, 150, 60)
    problem = GlobeProblem((first, second), t_min=0.15)
    assert route_problem(problem) == (R_CONVEX_OFFSET,) * 2
    result = _checked_solve(problem, (100, 20), 18.25)
    assert isinstance(result, ConvexResult)
    assert result.routes == (R_CONVEX_OFFSET,) * 2
    assert result.allocation[0] > first.istar_at(problem.t_min)
    assert result.allocation[1] == pytest.approx(second.D, abs=TOL, rel=0)
