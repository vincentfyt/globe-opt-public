"""Seeded allocation-choice checks through the public solver dispatcher."""

import math
import random

import pytest

from globe_opt import solve
from globe_opt.enumeration import solve_enumeration
from globe_opt.evaluate import evaluate
from globe_opt.milp import MILPResult
from globe_opt.model import GlobeProblem, Jurisdiction
from globe_opt.routing import (
    R_CONVEX_LINEAR, R_CONVEX_OFFSET, R_PWL, route_problem,
)
from globe_opt.solver import ConvexResult


ROUTES = (R_CONVEX_LINEAR, R_PWL, R_CONVEX_OFFSET)
TOL = 1e-7
K = 12


def _seeded_problem(route, t_min, n):
    rng = random.Random(20260914 + 10000 * ROUTES.index(route) + 100 * round(100 * t_min) + n)
    jurisdictions = []
    for index in range(n - 1):
        # Coarse, discrete parameter grids keep the structural-corner reference
        # small. The PWL boxes include a live smooth interval; offset rows use
        # S=0 and positive D, rather than accidentally taking the D=0 LP path.
        tau = rng.choice((0.05, 0.08, 0.12)) if route == R_CONVEX_LINEAR else t_min + 0.1
        offset = 0 if route == R_CONVEX_LINEAR else rng.choice((20, 30, 40))
        exclusion = rng.choice((5, 10, 15)) if route == R_PWL else 0
        jurisdictions.append(Jurisdiction(
            name=f"J{index}", tau=tau, S=exclusion, D=offset,
            phi=rng.choice((0.25, 0.5, 0.75)), I_min=0,
            I_max=rng.choice((160, 180, 200)),
            I_initial=rng.choice((20, 40, 60)),
        ))
    # The expensive row starts with movable income. Every instance has spare
    # capacity elsewhere, making a baseline-returning dispatcher falsifiable.
    jurisdictions.append(Jurisdiction(
        name="Expensive", tau=rng.choice((0.45, 0.5, 0.55)), S=0, D=0,
        phi=1, I_min=0, I_max=160, I_initial=rng.choice((60, 80, 100)),
    ))
    return GlobeProblem(tuple(jurisdictions), t_min=t_min)


@pytest.mark.parametrize("route", ROUTES, ids=("linear", "pwl", "convex-offset"))
@pytest.mark.parametrize("t_min", (0.15, 0.2))
@pytest.mark.parametrize("n", (3, 4, 5))
def test_seeded_public_solve_matches_enumeration_and_is_feasible(route, t_min, n):
    problem = _seeded_problem(route, t_min, n)
    expected_routes = (route,) * (n - 1) + (R_CONVEX_LINEAR,)
    assert route_problem(problem) == expected_routes

    # Use the existing exact structural-corner grid plus its budget residual.
    # A uniform income mesh could miss the optimum and invalidate the bracket's
    # lower bound. No backend optimizer is called directly by this test.
    reference = solve_enumeration(problem)
    result = solve(problem, K=K)
    if route == R_PWL:
        assert isinstance(result, MILPResult)
        gap = result.certificate.eps_sum
    else:
        assert isinstance(result, ConvexResult)
        assert result.routes == expected_routes
        gap = 0.0

    assert len(result.allocation) == n
    assert all(math.isfinite(income) and j.I_min - TOL <= income <= j.I_max + TOL
               for j, income in zip(problem.jurisdictions, result.allocation, strict=True))
    assert math.fsum(result.allocation) == pytest.approx(problem.I_total, abs=TOL, rel=0)
    actual = evaluate(problem, result.allocation).total
    assert result.achieved == pytest.approx(actual, abs=TOL, rel=0)

    baseline = evaluate(problem, tuple(j.I_initial for j in problem.jurisdictions)).total
    # Guard the instances themselves against becoming vacuous as inputs change.
    assert baseline > reference.achieved + gap + TOL
    assert reference.achieved - TOL <= actual <= reference.achieved + gap + TOL
