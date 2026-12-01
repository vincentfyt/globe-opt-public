"""Pin shared solver mechanics without flattening route-specific numerical policy."""
from dataclasses import replace
import math

import pytest

from globe_opt import _solver_common as common
from globe_opt import lp, milp, solver, routing, greedy
from globe_opt.model import GlobeProblem, Jurisdiction


@pytest.mark.parametrize(('name', 'expected'), [
    ('HIGHS_LP_FEASIBILITY_TOL', 1e-10),
    ('HIGHS_MILP_FEASIBILITY_TOL', 1e-9),
    ('HIGHS_SMALL_MATRIX_VALUE', 1e-12),
    ('HIGHS_ROW_TARGET', 1e-8),
    ('HIGHS_ROW_SCALE_MAX', 1e12),
    ('BUDGET_ULP_FACTOR', 8.0),
])
def test_shared_constant_value_is_pinned(name, expected):
    assert getattr(common, name) == expected


def test_routes_import_shared_constants_and_bind_their_own_policy():
    for module, native in ((lp, 1e-10), (solver, 1e-10), (milp, 1e-9)):
        for name in ('HIGHS_SMALL_MATRIX_VALUE', 'HIGHS_ROW_TARGET',
                     'HIGHS_ROW_SCALE_MAX', 'BUDGET_ULP_FACTOR'):
            assert getattr(module, name) == getattr(common, name)
        assert not hasattr(module, 'HIGHS_FEASIBILITY_TOL')
        name = 'HIGHS_MILP_FEASIBILITY_TOL' if module is milp else 'HIGHS_LP_FEASIBILITY_TOL'
        assert getattr(module, name) == native
        assert module._repair_budget_roundoff.func is common.repair_budget_roundoff
        assert module._repair_budget_roundoff.keywords == {
            'feasibility_tolerance': 1e-9, 'normalized_bound_tolerance': native,
        }
        assert module._repair_auxiliary_lower_bound.func is common.repair_auxiliary_lower_bound
        assert module._repair_auxiliary_lower_bound.keywords == {'tolerance': native}
        assert module._epigraph_row_scale is common.epigraph_row_scale
    assert solver._convex_offset_supports is common.convex_offset_supports
    assert milp._convex_offset_supports is common.convex_offset_supports
    assert milp.AFFINENESS_AUDIT_TOL == common.AFFINENESS_AUDIT_ABS_TOL == routing.AFFINENESS_AUDIT_ABS_TOL == 1e-9
    assert common.SLOPE_AUDIT_REL_TOL == routing.SLOPE_AUDIT_REL_TOL == 1e-10
    # Greedy has no native solver-coordinate or bound-snapping policy.
    assert greedy.GREEDY_BUDGET_ULP_FACTOR == 8.0
    assert greedy._repair_budget_roundoff is not common.repair_budget_roundoff


@pytest.mark.parametrize(('rate', 'expected'), [
    (0.0, 1.0), (0.2, 1.0), (-0.2, 1.0), (1e-8, 1.0),
    (1e-12, 1e4), (-1e-12, 1e4), (1e-30, 1e12), (-1e-30, 1e12),
])
def test_row_scale_uses_magnitude_and_retains_cap(rate, expected):
    assert common.epigraph_row_scale(rate) == expected


def test_lp_callers_only_supply_nonnegative_marginals(monkeypatch):
    observed = []
    def record(rate):
        observed.append(rate)
        return common.epigraph_row_scale(rate)
    monkeypatch.setattr(lp, '_epigraph_row_scale', record)
    problem = GlobeProblem((
        Jurisdiction('zero', 0, 10, 0, 1, 0, 100),
        Jurisdiction('high', .25, 10, 0, 0, 0, 100),
        Jurisdiction('tiny', .05, 10, 0, 1e-12, 0, 100),
    ), 150, t_min=.2)
    lp.solve_lp(problem)
    assert observed
    assert min(observed) == 0.0
    assert all(math.isfinite(rate) and rate >= 0.0 for rate in observed)


def test_auxiliary_repair_preserves_distinct_route_allowances():
    for module in (lp, solver):
        assert module._repair_auxiliary_lower_bound(-5e-11) == 0.0
        assert module._repair_auxiliary_lower_bound(-5e-10) == -5e-10
    assert milp._repair_auxiliary_lower_bound(-5e-10) == 0.0
    for module in (lp, solver, milp):
        assert module._repair_auxiliary_lower_bound(-2e-9) == -2e-9
        assert module._repair_auxiliary_lower_bound(.25) == .25


def test_budget_repair_preserves_distinct_normalized_allowances():
    problem = GlobeProblem((
        Jurisdiction('snap', .1, 0, 0, 1, 1_000_000, 2_000_000),
        Jurisdiction('balance', .2, 0, 0, 1, 0, 2_000_000),
    ), 1_500_000)
    # A binary-exact residual between the LP and MILP repair allowances.
    residual = 2 ** -11
    raw = (1_000_000 - residual, 500_000 + residual)
    for module in (lp, solver):
        assert module._repair_budget_roundoff(problem, raw, income_scale=1_000_000) == raw
    assert milp._repair_budget_roundoff(problem, raw, income_scale=1_000_000) == (1_000_000, 500_000)
    # A material budget error remains untouched so the caller's audit rejects it.
    for module in (lp, solver, milp):
        assert module._repair_budget_roundoff(problem, (1_000_000, 400_000)) == (1_000_000, 400_000)


def test_supports_match_exact_evaluator_over_offset_pieces():
    item = Jurisdiction('offset', .2, 10, 40, 0, 0, 100)
    supports = common.convex_offset_supports(item)
    assert supports == ((0.0, 0.0), (0.0, 0.0), (.2, -8.0))
    for income in (0, 5, 10, 20, 40, 55, 100):
        assert max(slope * income + intercept for slope, intercept in supports) == pytest.approx(
            common.evaluate_jurisdiction(item, income).T_j, abs=1e-14)


def test_support_builder_rejects_non_offset_route():
    # Convex and piecewise affine alone is insufficient: preserve the explicit route gate.
    with pytest.raises(RuntimeError, match='route audit'):
        common.convex_offset_supports(Jurisdiction('linear', .2, 0, 0, 1, 0, 100))


def test_support_builder_retains_independent_midpoint_audit(monkeypatch):
    exact = common.evaluate_jurisdiction
    def corrupt_midpoint(item, income, *, t_min):
        report = exact(item, income, t_min=t_min)
        return replace(report, T_j=report.T_j + .01) if income == 20 else report
    # Router still sees the real evaluator; corrupt only formulation-time evaluation.
    monkeypatch.setattr(common, 'evaluate_jurisdiction', corrupt_midpoint)
    with pytest.raises(RuntimeError, match='midpoint affineness'):
        common.convex_offset_supports(Jurisdiction('offset', .2, 0, 40, 0, 0, 100))


def test_support_builder_retains_routed_slope_agreement_audit(monkeypatch):
    monkeypatch.setattr(common, 'convex_piecewise_linear_slopes', lambda *args, **kwargs: (0.0, .21))
    with pytest.raises(RuntimeError, match='disagrees with routed slopes'):
        common.convex_offset_supports(Jurisdiction('offset', .2, 0, 40, 0, 0, 100))
