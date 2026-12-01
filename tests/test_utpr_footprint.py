"""UTPR applicability is aggregated over the submitted entity footprint."""

from copy import deepcopy

import pytest
from reference_data import requires_reference_data

from globe_opt.jurisdiction_defaults import load_jurisdiction_defaults, map_phi_defaults
from globe_opt.ownership import compute_ownership


@pytest.fixture
def evaluate():
    return compute_ownership


@pytest.fixture
def de_us():
    return {
        "entities": [
            {"id": "P", "jurisdiction": "DE", "iir_qualified": False},
            {"id": "L", "jurisdiction": "US", "iir_qualified": False,
             "is_ltce": True},
        ],
        "edges": [{"owner": "P", "owned": "L", "share": 1}],
        "group_flags": {"sbs_group": False},
        "jurisdiction_flags": {},
    }


def apply_defaults(payload, reference):
    dataset = load_jurisdiction_defaults()
    for code in {entity["jurisdiction"] for entity in payload["entities"]}:
        local = map_phi_defaults(dataset["jurisdictions"][code], reference, code=code)
        assert "utpr_backstop" not in local
        # Preserve /api/phi's request shape: this legacy field now means
        # that the named jurisdiction applies UTPR, not that its income is covered.
        payload["jurisdiction_flags"][code] = {
            "qdmtt": local["qdmtt"], "utpr_backstop": local["utpr_applies"],
        }
    # Qualified IIR is deliberately off to isolate the UTPR collection route.


@pytest.mark.parametrize("reference, expected", [
    ("2024-12-30", 0), ("2024-12-31", 1), ("2026-01-01", 1),
])
@requires_reference_data
def test_de_utpr_covers_us_from_its_effective_date(evaluate, de_us, reference, expected):
    apply_defaults(de_us, reference)
    original = deepcopy(de_us)
    result = evaluate(de_us)
    assert result["jurisdictions"]["US"] == {
        "A_true": 0, "A_additive": 0,
        "phi_true": expected, "phi_additive": expected,
    }
    assert de_us == original


@pytest.mark.parametrize("flags", [None, {}, {
    "DE": {"utpr_backstop": False}, "US": {"utpr_backstop": False},
}])
def test_no_applying_group_jurisdiction_means_no_backstop(evaluate, de_us, flags):
    if flags is None:
        del de_us["jurisdiction_flags"]
    else:
        de_us["jurisdiction_flags"] = flags
    row = evaluate(de_us)["jurisdictions"]["US"]
    assert row["A_true"] == row["A_additive"] == 0
    assert row["phi_true"] == row["phi_additive"] == 0


@requires_reference_data
def test_flags_only_jurisdiction_outside_structure_does_not_count(evaluate, de_us):
    apply_defaults(de_us, "2026-01-01")
    assert de_us["jurisdiction_flags"]["DE"]["utpr_backstop"] is True
    # An extra flag entry is accepted by the existing contract, but DE is no
    # longer represented by an entity. Its law cannot supply the group's u.
    de_us["entities"][0]["jurisdiction"] = "CA"
    row = evaluate(de_us)["jurisdictions"]["US"]
    assert row["phi_true"] == row["phi_additive"] == 0


@pytest.mark.parametrize("sbs", [False, True])
@requires_reference_data
def test_group_backstop_and_sbs_apply_to_every_ltce_jurisdiction(evaluate, de_us, sbs):
    apply_defaults(de_us, "2026-01-01")
    de_us["entities"].append({
        "id": "L2", "jurisdiction": "CA", "iir_qualified": False, "is_ltce": True,
    })
    de_us["edges"].append({"owner": "P", "owned": "L2", "share": 1})
    de_us["group_flags"]["sbs_group"] = sbs
    result = evaluate(de_us)
    assert set(result["jurisdictions"]) == {"US", "CA"}
    for row in result["jurisdictions"].values():
        assert row["A_true"] == row["A_additive"] == 0
        assert row["phi_true"] == row["phi_additive"] == (0 if sbs else 1)


@requires_reference_data
def test_sbs_leaves_qdmtt_local_and_effective(evaluate, de_us):
    apply_defaults(de_us, "2026-01-01")
    de_us["group_flags"]["sbs_group"] = True
    de_us["jurisdiction_flags"]["US"]["qdmtt"] = True
    row = evaluate(de_us)["jurisdictions"]["US"]
    assert row["A_true"] == row["A_additive"] == 0
    assert row["phi_true"] == row["phi_additive"] == 1
