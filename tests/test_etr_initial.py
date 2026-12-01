"""ETR-based offset construction, evaluator identities, and legacy regressions."""

import json
import math
from pathlib import Path

import pytest

from globe_opt.evaluate import evaluate, evaluate_jurisdiction
from globe_opt.model import BASELINE_TOL, GlobeProblem, Jurisdiction
from globe_opt.ownership import compute_ownership
from globe_opt.solver import solve


LEGACY = json.loads((Path(__file__).parent / "fixtures/baseline_legacy_responses.json").read_text())
# Captured before Feature 2: all nine Feature 1 response fields, including comparisons.
LEGACY_SHA256 = {
    "C": "0bef1700e39147297068bc081a9890e03b7dbff8cfa2294e7408c6cbba1fd6e8",
    # Re-captured when the high-tax J2 (D = 0) stopped being tagged "starve".
    "D": "a2a35aabd527777b4f9afa5698c31c195062af14fff698cc284238471e34ae10",
    "F": "254cf13764b3040240489902e643d9e4e9b1907a9c389c0237509cae8ee1a66e",
    "H_PRIME": "948ab95cc508e30d05dd69a31d274096f57b532fd05d5d81de082c5ed30b208f",
    "I": "df1e0ecb1c0e463388c746615091289c42d71f2f654baf62ced6048a0208f88f",
}


@pytest.fixture(params=[Jurisdiction, Jurisdiction.from_mapping], ids=["direct", "mapping"])
def make(request):
    def construct(**changes):
        values = dict(name="Named J", tau=0.25, S=10, phi=1, I_min=0, I_max=200,
                      I_initial=100, etr_initial=0.10)
        values.update(changes)
        if request.param is Jurisdiction:
            return Jurisdiction(**values)
        return Jurisdiction.from_mapping(values)
    return construct


def test_both_inputs_are_ambiguous(make):
    with pytest.raises(ValueError, match="Named J.*D or etr_initial.*ambiguous"):
        make(D=0)


@pytest.mark.parametrize("income", [None, 0])
def test_etr_requires_positive_initial_income(make, income):
    with pytest.raises(ValueError, match=r"Named J.*I_initial.*(?:> 0|finite real number)"):
        make(I_initial=income)


def test_etr_without_initial_income():
    data = dict(name="Missing baseline", tau=0.25, S=0, phi=1, I_min=0, I_max=200,
                etr_initial=0.1)
    for construct in (lambda: Jurisdiction(**data), lambda: Jurisdiction.from_mapping(data)):
        with pytest.raises(ValueError, match="Missing baseline.*etr_initial requires I_initial > 0"):
            construct()


@pytest.mark.parametrize("rate", [0, 0.1])
def test_zero_tau_requires_explicit_offset(make, rate):
    with pytest.raises(ValueError) as exc:
        make(tau=0, etr_initial=rate)
    message = str(exc.value)
    assert "Named J" in message
    assert "with tau = 0" in message
    assert "D is unidentified" in message
    assert "must supply D directly" in message


@pytest.mark.parametrize("rate", [-0.01, 1.01, True, "0.1", None, math.nan, math.inf])
def test_etr_is_a_finite_fraction(make, rate):
    with pytest.raises(ValueError, match=r"Named J.etr_initial"):
        make(etr_initial=rate)


@pytest.mark.parametrize("excess", [0.05, 10 * BASELINE_TOL])
def test_material_excess_names_rates_and_model_limit(make, excess):
    rate = 0.25 + excess
    with pytest.raises(ValueError) as exc:
        make(etr_initial=rate)
    message = str(exc.value)
    assert "Named J" in message
    assert f"etr_initial={rate}" in message
    assert "tau=0.25" in message
    assert "covered taxes exceeding tau * income are outside the model's covered-tax function" in message


def test_float_noise_above_tau_resolves_to_zero(make):
    item = make(etr_initial=0.25 + 0.5 * BASELINE_TOL)
    assert item.D == 0
    assert item.D_source == "derived_from_etr"
    assert evaluate_jurisdiction(item, item.I_initial).rho == pytest.approx(
        0.25 + 0.5 * BASELINE_TOL, abs=BASELINE_TOL, rel=0)


def test_feasible_rate_just_below_tau_is_not_snapped(make):
    item = make(etr_initial=0.25 - 0.5 * BASELINE_TOL)
    assert item.D > 0
    assert evaluate_jurisdiction(item, item.I_initial).rho == pytest.approx(
        0.25 - 0.5 * BASELINE_TOL, abs=1e-12, rel=0)


def test_float_tolerance_endpoint_is_inclusive(make):
    assert make(tau=0.1, etr_initial=0.1 + BASELINE_TOL).D == 0


@pytest.mark.parametrize("rate, expected_D", [(0, 100), (0.10, 60), (0.25, 0)])
def test_hand_derivation_and_boundary_rates(make, rate, expected_D):
    # For I=100, tau=1/4, ETR=1/10: D=100*(1-0.4)=60;
    # C=(1/4)*(100-60)=10, so rho=10/100=1/10.
    # ETR=0 selects D=I; ETR=tau selects D=0.
    item = make(etr_initial=rate)
    assert item.D == expected_D
    assert item.D_source == "derived_from_etr"
    assert evaluate_jurisdiction(item, 100).rho == pytest.approx(rate, abs=1e-12)


def test_derivation_uses_clipped_income(make):
    item = make(I_initial=100 + 0.5 * BASELINE_TOL * 100, I_max=100)
    assert item.I_initial == 100
    assert item.D == 60


def test_clipping_to_zero_is_rejected(make):
    with pytest.raises(ValueError, match="Named J.*I_initial > 0"):
        make(I_initial=-0.5 * BASELINE_TOL * 200)


def test_missing_offset_error_and_legacy_constructor_are_preserved():
    values = dict(name="J", tau=0, S=0, phi=1, I_min=0, I_max=100)
    with pytest.raises(ValueError) as exc:
        Jurisdiction.from_mapping(values)
    assert str(exc.value) == "missing jurisdiction field(s): D"
    with pytest.raises(ValueError, match="^missing jurisdiction field\\(s\\): D$"):
        Jurisdiction(**values)
    legacy = Jurisdiction("J", 0, 0, 7, 1, 0, 100, 50)
    assert legacy.D == 7
    assert legacy.D_source == "user"
    assert legacy.I_initial == 50


def test_etr_row_beside_a_direct_row_without_baseline_is_a_partial_baseline():
    derived = Jurisdiction("Derived", 0.25, 0, phi=1, I_min=0, I_max=100,
                           I_initial=50, etr_initial=0.1)
    explicit = Jurisdiction("Missing", 0.1, 0, 0, 1, 0, 100)
    problem = GlobeProblem((derived, explicit), 100)
    assert problem.baseline_source == "partial"
    assert derived.D == pytest.approx(30)


def test_identity_with_partial_collection_and_qdmtt_preprocessing():
    ownership = compute_ownership({
        "entities": [
            {"id": "Parent", "jurisdiction": "P", "iir_qualified": False},
            {"id": "LTCE", "jurisdiction": "Q", "iir_qualified": False,
             "is_ltce": True, "income_weight": 1},
        ],
        "edges": [{"owner": "Parent", "owned": "LTCE", "share": 1}],
        "group_flags": {"sbs_group": False},
        "jurisdiction_flags": {"Q": {"qdmtt": True, "utpr_backstop": False}},
    })
    phi_q = ownership["jurisdictions"]["Q"]["phi_true"]
    assert ownership["jurisdictions"]["Q"]["A_true"] == 0
    assert phi_q == 1
    items = tuple(Jurisdiction(name, 0.25, 10, phi=phi, I_min=0, I_max=200,
                               I_initial=100, etr_initial=0.1)
                  for name, phi in [("Partial", 0.4), ("Q", phi_q)])
    reports = evaluate(GlobeProblem(items), [100, 100]).reports
    for item, report in zip(items, reports, strict=True):
        assert item.D_source == "derived_from_etr"
        assert report.rho == pytest.approx(0.1, abs=1e-12, rel=0)
        assert report.C == 10
    assert reports[0].collected_top_up == pytest.approx(0.4 * reports[1].collected_top_up)


def test_mixed_inputs_solve_and_retain_sources():
    explicit = Jurisdiction("Explicit", 0.1, 10, 0, 1, 0, 200, 100)
    derived = Jurisdiction.from_mapping(dict(name="Derived", tau=0.25, S=10, phi=0.5,
        I_min=0, I_max=200, I_initial=100, etr_initial=0.1))
    problem = GlobeProblem((explicit, derived))
    result = solve(problem)
    assert math.isfinite(result.achieved)
    assert sum(result.allocation) == pytest.approx(200)
    assert [item.D_source for item in problem.jurisdictions] == ["user", "derived_from_etr"]
    assert [item.D for item in problem.jurisdictions] == [0, 60]


@pytest.mark.parametrize("name, gold", [("F", 23.7), ("I", 11.2)])
def test_gold_objectives_and_certificate_are_unchanged(name, gold):
    payload = LEGACY[name]["payload"]
    problem = GlobeProblem(tuple(Jurisdiction.from_mapping(row) for row in payload["jurisdictions"]),
                           payload["I_total"], payload.get("t_min", 0.15))
    result = solve(problem)
    assert result.achieved == gold
    expected_gap = 0.0035156249999999997 if name == "F" else 0.0
    assert result.eps_sum == expected_gap
