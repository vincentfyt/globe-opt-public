"""Gold and certificate tests for the incremental S3 MILP."""

# The micro-width and merged-grid cases are single-jurisdiction by design.
# They test budget pinning and certificate arithmetic rather than allocation
# choice; the n=1 shortcut does not build a MILP or invoke HiGHS.

import pytest

from globe_opt.milp import incentive_breakpoints, solve_milp
from globe_opt.enumeration import solve_enumeration
from globe_opt.model import GlobeProblem, Jurisdiction
from globe_opt.routing import R_PWL, route_jurisdiction


def case_f() -> GlobeProblem:
    return GlobeProblem(
        (
            Jurisdiction("J1", 0.25, 10, 40, 1, 0, 120),
            Jurisdiction("J2", 0.16, 0, 0, 1, 0, 200),
        ),
        160,
    )


def test_case_f_incremental_certificate() -> None:
    result = solve_milp(case_f())
    assert result.allocation == pytest.approx((40, 120), abs=1e-7)
    assert result.achieved == pytest.approx(23.7, rel=1e-6)
    assert result.gamma == pytest.approx(result.achieved - result.lower)
    assert result.gamma >= -1e-9
    assert result.epsilons[0] == pytest.approx(0.003515625)
    assert result.epsilons[1] == 0.0
    assert result.c[0] is None
    assert result.y[0] is None
    assert result.vartheta[0] is None
    assert result.c[1] == pytest.approx(result.reports[1].C)
    assert result.y[1] == pytest.approx(result.reports[1].collected_top_up)
    assert result.gamma <= result.eps_sum + 1e-7


def test_k_is_number_of_subintervals() -> None:
    item = case_f().jurisdictions[0]
    points = incentive_breakpoints(item, K=20)
    uniform = [point for point in points if 40 <= point <= 100]
    assert len(uniform) == 21
    assert uniform[1] - uniform[0] == pytest.approx(3)


def test_allowed_nonincentive_offset_is_still_evaluated_exactly() -> None:
    problem = GlobeProblem(
        (
            Jurisdiction("offset_phi_zero", 0.25, 10, 40, 0, 0, 100),
            Jurisdiction("ordinary", 0.16, 0, 0, 1, 0, 100),
        ),
        60,
    )
    result = solve_milp(problem)
    assert result.c[0] is None
    assert result.y[0] is None
    assert result.vartheta[0] == pytest.approx(result.reports[0].T_j)
    assert result.c[1] == pytest.approx(result.reports[1].C)
    assert result.y[1] == pytest.approx(result.reports[1].collected_top_up)
    assert result.vartheta[1] is None
    assert result.gamma >= -1e-9
    assert result.gamma <= 1e-7


def test_narrow_scale_solution_keeps_budget_and_global_lower_bound() -> None:
    problem = GlobeProblem(
        (
            Jurisdiction("J0", 0.25, 10, 10, 1, 10, 10.00001),
            Jurisdiction("J1", 0.05, 20, 30, 1e-12, 0, 100),
        ),
        50,
    )
    exact = solve_enumeration(problem)
    result = solve_milp(problem, K=1)
    assert sum(result.allocation) == pytest.approx(problem.I_total, abs=1e-12)
    assert result.lower <= exact.achieved + 1e-12
    assert result.achieved <= exact.achieved + result.gamma + 1e-7


def test_micro_width_single_jurisdiction_budget_and_certificate() -> None:
    problem = GlobeProblem(
        (Jurisdiction("J", 0.25, 1, 1, 1, 1, 1.0000000001),),
        1.0000000001,
    )
    result = solve_milp(problem, K=2)
    assert result.allocation == pytest.approx((problem.I_total,), abs=1e-14)
    assert result.gamma >= -1e-9
    assert result.gamma <= result.eps_sum + 1e-7


def test_merged_grid_certificate_uses_largest_retained_chord() -> None:
    jurisdiction = Jurisdiction(
        "merged-grid",
        0.25,
        1.0,
        1.0,
        1.0,
        1.0,
        1.0000000001,
    )
    width = jurisdiction.I_max - jurisdiction.I_min
    problem = GlobeProblem((jurisdiction,), jurisdiction.I_min + width / 2.0)
    points = incentive_breakpoints(jurisdiction, K=20)
    result = solve_milp(problem, K=20)

    assert points == (jurisdiction.I_min, jurisdiction.I_max)
    expected_epsilon = (
        jurisdiction.phi
        * jurisdiction.tau
        * (jurisdiction.D / jurisdiction.I_min)
        * (jurisdiction.S / jurisdiction.I_min)
        * (width / jurisdiction.I_min)
        * width
        / 4.0
    )
    obsolete_nominal_grid_bound = expected_epsilon / (20.0**2)
    assert result.epsilons[0] == pytest.approx(expected_epsilon, rel=1e-12)
    assert result.gamma > obsolete_nominal_grid_bound
    assert result.gamma <= result.eps_sum


def test_scale_large_exact_pwl_singleton_is_eliminated_safely() -> None:
    jurisdiction = Jurisdiction(
        "scale-large-exact-pwl",
        0.7297170042859251,
        0.0,
        1.3064504530732888e19,
        0.5832713976879041,
        0.0,
        1.6242486418199685e20,
    )
    problem = GlobeProblem((jurisdiction,), 8.121243209099842e19)
    assert route_jurisdiction(jurisdiction) == R_PWL
    result = solve_milp(problem)

    assert result.allocation == (problem.I_total,)
    assert result.eps_sum == 0.0
    assert result.lower == result.achieved
    assert result.gamma == 0.0


def test_large_objective_certificate_roundoff_is_scale_aware() -> None:
    problem = GlobeProblem(
        (
            Jurisdiction(
                "J0",
                .2,
                29532.28918994114,
                63020.35248833011,
                .5,
                41709.35477332941,
                1122234.920204924,
            ),
            Jurisdiction(
                "J1",
                .2,
                48132.07611672929,
                38050.2832872581,
                .01,
                0,
                1.7389456057351973,
            ),
            Jurisdiction(
                "J2",
                .9,
                205800.97407955216,
                185325.1181032583,
                .5,
                20444.39219489996,
                20445.026012861355,
            ),
            Jurisdiction(
                "J3",
                .149999,
                15143.138256790704,
                7682.215510828031,
                1e-12,
                15143.138256698105,
                15143.19201120214,
            ),
        ),
        828082.5556756539,
    )
    exact = solve_enumeration(problem)
    result = solve_milp(problem)
    assert result.gamma >= -1e-9
    assert result.gamma <= result.eps_sum + 1e-7
    assert exact.achieved <= result.achieved + 1e-7
    assert result.achieved <= exact.achieved + result.gamma + 1e-7
