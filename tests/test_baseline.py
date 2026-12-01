"""Baseline validation, exact evaluation, comparison, and frozen responses."""

import json
import math
from pathlib import Path

import pytest

from globe_opt.baseline import (
    baseline_allocation, classify_breakpoint, compare_allocation,
    derive_width_proportional, evaluate_baseline,
)
from globe_opt.classify import CLASSIFICATION_TOL, classify_jurisdiction
from globe_opt.enumeration import solve_enumeration
from globe_opt.milp import MILPResult
from globe_opt.model import BASELINE_TOL, GlobeProblem, Jurisdiction
from globe_opt.solver import solve


ROOT = Path(__file__).resolve().parent.parent
LEGACY = json.loads((ROOT / "tests/fixtures/baseline_legacy_responses.json").read_text())


def jurisdiction(name="J", initial=None, lower=0, upper=100, **kwargs):
    return Jurisdiction(name, kwargs.get("tau", 0.1), kwargs.get("S", 0),
                        kwargs.get("D", 0), kwargs.get("phi", 1), lower, upper, initial)


def problem_from_payload(payload):
    return GlobeProblem(tuple(Jurisdiction.from_mapping(j) for j in payload["jurisdictions"]),
                        payload["I_total"], payload.get("t_min", 0.15))


def test_partial_baseline_is_accepted_without_a_comparison():
    problem = GlobeProblem((jurisdiction("A", 5), jurisdiction("B"), jurisdiction("C")), 15)
    assert problem.baseline_source == "partial"
    assert problem.i_total_source == "user"
    with pytest.raises(ValueError, match="only some jurisdictions"):
        baseline_allocation(problem)
    comparison = compare_allocation(problem, (5, 5, 5))
    assert comparison == {"baseline": None, "comparison": None,
                          "baseline_source": "partial", "i_total_source": "user"}


@pytest.mark.parametrize("value", [8, 21])
def test_out_of_range_names_jurisdiction_and_all_three_numbers(value):
    with pytest.raises(ValueError) as exc:
        jurisdiction("Named jurisdiction", value, 10, 20)
    assert str(exc.value) == (
        f"Named jurisdiction: I_initial={float(value)} must lie inside [I_min=10.0, I_max=20.0]"
    )


@pytest.mark.parametrize("value", [True, "5", math.nan, math.inf, -math.inf])
def test_baseline_requires_a_finite_real_number(value):
    with pytest.raises(ValueError, match=r"J.I_initial must be a finite real number"):
        jurisdiction(initial=value)


def test_mapping_accepts_optional_baseline_and_rejects_explicit_null():
    data = dict(name="J", tau=0.1, S=0, D=0, phi=1, I_min=0, I_max=100)
    assert Jurisdiction.from_mapping(data).I_initial is None
    assert Jurisdiction.from_mapping({**data, "I_initial": 25}).I_initial == 25
    with pytest.raises(ValueError, match="finite real number"):
        Jurisdiction.from_mapping({**data, "I_initial": None})


def test_sum_mismatch_reports_both_numbers():
    with pytest.raises(ValueError, match=r"sum\(I_initial\)=25.0 must equal I_total=30.0"):
        GlobeProblem((jurisdiction("A", 10), jurisdiction("B", 15)), 30)


def test_total_is_derived_and_sources_are_recorded():
    items = (jurisdiction("A", 10), jurisdiction("B", 15))
    derived = GlobeProblem.from_iterable(items)
    supplied = GlobeProblem(items, 25)
    assert derived.I_total == supplied.I_total == 25
    assert derived.i_total_source == "derived_from_I_initial"
    assert supplied.i_total_source == "user"
    assert derived.baseline_source == supplied.baseline_source == "user"


def test_zero_derived_total_preserves_existing_error():
    with pytest.raises(ValueError, match="^I_total must satisfy I_total > 0$"):
        GlobeProblem((jurisdiction(initial=0),))


def test_absent_total_and_absent_baseline_remain_invalid():
    with pytest.raises(ValueError, match="I_total must be a finite real number"):
        GlobeProblem((jurisdiction(),))


@pytest.mark.parametrize("total", [0.1, 100.0, 1e8])
def test_budget_tolerance_scales_with_supplied_total(total):
    tolerance = BASELINE_TOL * max(1, total)
    accepted = GlobeProblem((jurisdiction(initial=total + tolerance / 2, upper=2 * total),), total)
    assert accepted.I_total == total
    assert accepted.jurisdictions[0].I_initial == total + tolerance / 2
    with pytest.raises(ValueError, match=r"sum\(I_initial\)"):
        GlobeProblem((jurisdiction(initial=total + 2 * tolerance, upper=2 * total),), total)


@pytest.mark.parametrize("width", [0.1, 100.0, 1e8])
@pytest.mark.parametrize("side", ["lower", "upper"])
def test_range_tolerance_clips_outside_values_and_rejects_larger_errors(width, side):
    lower, upper = 10.0, 10.0 + width
    tolerance = BASELINE_TOL * max(1, width)
    bound, sign = (lower, -1) if side == "lower" else (upper, 1)
    item = jurisdiction(initial=bound + sign * tolerance / 2, lower=lower, upper=upper)
    assert item.I_initial == bound
    assert GlobeProblem((item,)).I_total == bound
    with pytest.raises(ValueError, match="must lie inside"):
        jurisdiction(initial=bound + sign * tolerance * 2, lower=lower, upper=upper)


def test_fixed_box_and_near_zero_outside_value_are_clipped():
    fixed = jurisdiction(initial=5 + BASELINE_TOL / 2, lower=5, upper=5)
    assert fixed.I_initial == 5
    zero = jurisdiction(initial=-BASELINE_TOL / 2, upper=1)
    assert zero.I_initial == 0


def test_sum_validation_uses_clipped_incomes():
    # Width=1e6 allows 0.5 of outside roundoff, but the budget check at
    # total=9.5 only allows 9.5e-6. Derive/check against the clipped 10.
    item = jurisdiction(initial=9.5, lower=10, upper=1_000_010)
    assert item.I_initial == 10
    assert GlobeProblem((item,)).I_total == 10
    with pytest.raises(ValueError, match=r"sum\(I_initial\)=10.0 must equal I_total=9.5"):
        GlobeProblem((item,), 9.5)


@pytest.mark.parametrize("income", [10 + 5e-6, 20 - 5e-6])
def test_feasible_values_near_bounds_are_not_snapped(income):
    item = jurisdiction(initial=income, lower=10, upper=20)
    assert item.I_initial == income
    assert evaluate_baseline(GlobeProblem((item,))).reports[0].I == income


def test_width_proportional_three_jurisdiction_hand_case():
    items = (jurisdiction("A", lower=10, upper=30, S=1000),
             jurisdiction("B", lower=20, upper=80, S=0),
             jurisdiction("C", lower=5, upper=25, S=7))
    # Lower sum = 35; widths = (20, 60, 20); theta = (85-35)/100 = 1/2.
    problem = GlobeProblem(items, 85)
    assert baseline_allocation(problem) == (20, 50, 15)
    assert problem.baseline_source == "derived_width_proportional"
    assert problem.i_total_source == "user"
    assert all(j.I_initial is None for j in items)


@pytest.mark.parametrize("total,expected", [(-1, (10, 20)), (1000, (30, 80))])
def test_width_proportional_theta_is_clipped(total, expected):
    items = (jurisdiction("A", lower=10, upper=30), jurisdiction("B", lower=20, upper=80))
    assert derive_width_proportional(items, total) == expected


def test_zero_width_baseline_is_the_lower_bounds():
    problem = GlobeProblem((jurisdiction("A", lower=5, upper=5),
                            jurisdiction("B", lower=8, upper=8)), 13)
    assert baseline_allocation(problem) == (5, 8)


def test_zero_baseline_tax_has_no_saving_percentage():
    problem = GlobeProblem((jurisdiction(initial=10, tau=0, phi=0),))
    comparison = compare_allocation(problem, (10,))["comparison"]
    assert comparison["T_baseline"] == comparison["saving"] == 0
    assert comparison["saving_pct"] is None
    assert comparison["moved_count"] == 0


@pytest.mark.parametrize("width", [0.1, 100.0, 1e8])
def test_moved_uses_width_scaled_tolerance(width):
    middle = width / 2
    tol = BASELINE_TOL * max(1, width)
    problem = GlobeProblem((jurisdiction("A", middle, upper=width),
                            jurisdiction("B", middle, upper=width)))
    for delta, expected in ((tol / 2, False), (2 * tol, True)):
        comparison = compare_allocation(problem, (middle + delta, middle - delta))["comparison"]
        assert all(row["moved"] is expected for row in comparison["jurisdictions"])
        assert comparison["moved_count"] == (2 if expected else 0)


def test_moved_threshold_is_strict():
    problem = GlobeProblem((jurisdiction("A", 100, upper=1e6),
                            jurisdiction("B", 100, upper=1e6)))
    # Width=1e6 gives exactly 1 as the threshold, with exact integer deltas.
    comparison = compare_allocation(problem, (101, 99))["comparison"]
    assert comparison["moved_count"] == 0


def test_supplied_baseline_does_not_change_solver_output():
    for fixture in LEGACY.values():
        original = problem_from_payload(fixture["payload"])
        allocation = baseline_allocation(original)
        supplied = GlobeProblem(tuple(
            jurisdiction_from_original(j, income)
            for j, income in zip(original.jurisdictions, allocation)
        ), original.I_total, original.t_min)
        before, after = solve(original), solve(supplied)
        assert before.allocation == after.allocation
        assert before.evaluation == after.evaluation
        assert before.certificate == after.certificate


def jurisdiction_from_original(j, income):
    return Jurisdiction(j.name, j.tau, j.S, j.D, j.phi, j.I_min, j.I_max, income)


@pytest.mark.parametrize("income,label", [(100, "I_star"), (40, "D"), (10, "S"),
                                         (2, "I_min"), (120, "I_max"), (60, "interior")])
def test_breakpoint_labels(income, label):
    item = jurisdiction(lower=2, upper=120, tau=0.25, D=40, S=10)
    assert classify_breakpoint(item, income) == label


def test_infinite_cure_threshold_and_existing_tags_are_safe():
    item = jurisdiction(tau=0.15, D=40, S=10)
    assert item.istar_at(0.15) == math.inf
    assert classify_breakpoint(item, 70) == "interior"
    assert classify_breakpoint(item, 40) == "D"
    assert classify_jurisdiction(item, 5) == ("starve",)
    assert classify_breakpoint(item, 5) == "interior"


def test_overlapping_breakpoints_use_first_match_even_if_another_is_nearer():
    item = jurisdiction(lower=10, upper=10 + 0.5e-6, D=10 + 0.8e-6, S=10)
    # S and I_min are exact matches, but D is checked first.
    assert classify_breakpoint(item, 10) == "D"
    item = jurisdiction(lower=100, upper=100, tau=0.25, D=40, S=100)
    assert classify_breakpoint(item, 100) == "I_star"
    item = jurisdiction(lower=10, upper=10, S=10)
    assert classify_breakpoint(item, 10) == "S"
    item = jurisdiction(lower=10, upper=10)
    assert classify_breakpoint(item, 10) == "I_min"


def test_breakpoint_tolerance_is_absolute_not_width_scaled():
    item = jurisdiction(upper=1e8, D=40, S=10)
    assert classify_breakpoint(item, 40 + CLASSIFICATION_TOL / 2) == "D"
    assert classify_breakpoint(item, 40 + 2 * CLASSIFICATION_TOL) == "interior"


def test_breakpoint_uses_instance_rate():
    item = jurisdiction(tau=0.25, D=40, S=10, upper=300)
    assert classify_breakpoint(item, item.istar_at(0.2), t_min=0.2) == "I_star"
    assert classify_breakpoint(item, 100, t_min=0.2) == "interior"


@pytest.mark.parametrize("name", LEGACY)
def test_existing_presets_satisfy_certificate_adjusted_total_tax_invariant(name):
    problem = problem_from_payload(LEGACY[name]["payload"])
    result = solve(problem)
    # eps_sum is the MILP certificate's theoretical approximation bound.
    gap = result.certificate.eps_sum if isinstance(result, MILPResult) else 0.0
    assert result.achieved <= evaluate_baseline(problem).total + gap + BASELINE_TOL
    if len(problem.jurisdictions) == 1:
        # C and H_PRIME have no allocation freedom: the budget fixes income,
        # so their invariant cannot be strict.
        return
    # D, F and I must improve on the baseline; returning it unchanged fails.
    assert result.achieved < evaluate_baseline(problem).total
    exact = solve_enumeration(problem)
    assert exact.achieved - BASELINE_TOL <= result.achieved <= exact.achieved + gap + BASELINE_TOL


def test_deliberately_bad_feasible_user_baseline_satisfies_invariant():
    problem = GlobeProblem((jurisdiction("A", 0, tau=0.05),
                            jurisdiction("B", 100, tau=0.25)))
    result = solve(problem)
    assert result.achieved <= evaluate_baseline(problem).total + BASELINE_TOL
    assert result.achieved < evaluate_baseline(problem).total


def test_gold_values_are_exactly_unchanged():
    f = solve(problem_from_payload(LEGACY["F"]["payload"]))
    i = solve(problem_from_payload(LEGACY["I"]["payload"]))
    assert f.achieved == 23.7
    assert i.achieved == 11.2
    # The pre-change binary value is one ULP below the printed gold decimal.
    # Preserve it exactly rather than change solver mathematics to round it.
    assert f.eps_sum == 0.0035156249999999997
    assert f.eps_sum == json.loads(LEGACY["F"]["response_text"])["certificate"]["eps_sum"]


