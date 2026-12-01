"""Reference schema, bundled-code parity, and deterministic status mapping."""

from copy import deepcopy
import json
import math
from pathlib import Path

import pytest

from globe_opt.jurisdiction_defaults import (
    load_jurisdiction_defaults, map_phi_defaults, validate_jurisdiction_defaults,
)
from globe_opt.ownership import OwnershipEntity, OwnershipJurisdictionFlags, assemble_phi


ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "tests/fixtures/jurisdiction_defaults_sample.json"
RULES = ("iir", "utpr", "qdmtt")
FLAG = {"iir": "iir_suggested", "utpr": "utpr_applies", "qdmtt": "qdmtt"}


@pytest.fixture()
def dataset():
    return load_jurisdiction_defaults(SAMPLE)


def test_sample_round_trip_and_exactly_three_placeholders(tmp_path, dataset):
    raw = json.loads(SAMPLE.read_text(encoding="utf-8"))
    assert dataset == raw
    assert len(dataset["jurisdictions"]) == 3
    for entry in dataset["jurisdictions"].values():
        assert entry["verified"] is False
        assert entry["notes"] == "placeholder"
        assert entry["statutory_cit_rate"] is None
        assert entry["sources"] == []
        for rule in RULES:
            assert entry[rule] == {"status": "unknown", "effective_from": None}
    path = tmp_path / "roundtrip.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")
    assert load_jurisdiction_defaults(path) == raw
    assert load_jurisdiction_defaults(str(path)) == raw


def test_bundled_iso_codes_include_every_sample_key(dataset):
    bundled = json.loads((ROOT / "globe_opt/data/iso_jurisdiction_codes.json").read_text())
    assert len(bundled) == len(set(bundled)) == 249
    assert set(dataset["jurisdictions"]) <= set(bundled)


@pytest.mark.parametrize("rate", [-0.01, -0.1, 1.01, True, "0.2", math.nan, math.inf, 10**400])
def test_bad_rate_names_code_and_field(dataset, rate):
    dataset["jurisdictions"]["IE"]["statutory_cit_rate"] = rate
    with pytest.raises(ValueError, match=r"IE.statutor[y]_cit_rate"):
        validate_jurisdiction_defaults(dataset)


@pytest.mark.parametrize("rate", [None, 0, 0.2, 1.0])
def test_allowed_rates_round_trip(dataset, rate):
    dataset["jurisdictions"]["IE"]["statutory_cit_rate"] = rate
    assert validate_jurisdiction_defaults(dataset) == dataset


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("status", ["active", "Enacted", None, [], True])
def test_invalid_status_names_code_and_rule(dataset, rule, status):
    dataset["jurisdictions"]["IE"][rule]["status"] = status
    with pytest.raises(ValueError, match=rf"IE.{rule}.status"):
        validate_jurisdiction_defaults(dataset)


@pytest.mark.parametrize("field", ["as_of", *RULES])
@pytest.mark.parametrize("bad_date", ["2025-02-29", "2026-13-01", "2026-1-01", "20260911", 20260911])
def test_invalid_dates_reject_format_and_calendar_errors(dataset, field, bad_date):
    if field == "as_of":
        dataset["as_of"] = bad_date
        expected = "as_of"
    else:
        dataset["jurisdictions"]["IE"][field]["effective_from"] = bad_date
        expected = f"IE.{field}.effective_from"
    with pytest.raises(ValueError, match=expected):
        validate_jurisdiction_defaults(dataset)


def test_real_leap_day_is_valid(dataset):
    dataset["as_of"] = "2024-02-29"
    dataset["jurisdictions"]["IE"]["iir"]["effective_from"] = "2024-02-29"
    assert validate_jurisdiction_defaults(dataset) == dataset


@pytest.mark.parametrize("code", ["ZZ", "UK", "XK", "IRL", "ie"])
def test_unknown_iso_code_is_rejected(dataset, code):
    dataset["jurisdictions"][code] = dataset["jurisdictions"].pop("IE")
    with pytest.raises(ValueError, match=rf"jurisdictions.{code}.*unknown ISO code"):
        validate_jurisdiction_defaults(dataset)


@pytest.mark.parametrize("field, value", [
    ("notes", None), ("verified", 0), ("verified", "false"),
    ("sources", "https://example.test"), ("sources", ["not a URL"]),
    ("sources", [None]), ("sources", ["https://"]),
    ("sources", ["https://example.test:bad"]), ("sources", ["https://exa mple.test"]),
])
def test_other_entry_types_and_urls_are_validated(dataset, field, value):
    dataset["jurisdictions"]["IE"][field] = value
    with pytest.raises(ValueError, match=rf"IE.{field}"):
        validate_jurisdiction_defaults(dataset)


def test_valid_source_urls_are_preserved_without_fetching(dataset):
    dataset["jurisdictions"]["IE"]["sources"] = ["https://example.test/reference?x=1#part"]
    assert validate_jurisdiction_defaults(dataset) == dataset


@pytest.mark.parametrize("field", ["statutory_cit_rate", "iir", "notes", "sources", "verified"])
def test_missing_entry_fields_are_named(dataset, field):
    del dataset["jurisdictions"]["IE"][field]
    with pytest.raises(ValueError, match=rf"IE.{field} is required"):
        validate_jurisdiction_defaults(dataset)


@pytest.mark.parametrize("field, value", [("disclaimer", None), ("jurisdictions", []), ("as_of", None)])
def test_top_level_types_are_validated(dataset, field, value):
    dataset[field] = value
    with pytest.raises(ValueError, match=field):
        validate_jurisdiction_defaults(dataset)


def test_unknown_entry_field_is_not_silently_ignored(dataset):
    dataset["jurisdictions"]["IE"]["typo"] = False
    with pytest.raises(ValueError, match="IE.typo"):
        validate_jurisdiction_defaults(dataset)


def test_loader_and_validation_return_independent_data(dataset):
    validated = validate_jurisdiction_defaults(dataset)
    validated["jurisdictions"]["IE"]["notes"] = "changed"
    assert dataset["jurisdictions"]["IE"]["notes"] == "placeholder"
    assert load_jurisdiction_defaults(SAMPLE) == dataset


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("status, effective, expected", [
    ("enacted", "2025-01-01", True),
    ("enacted", "2026-09-11", True),
    ("enacted", "2027-01-01", False),
    ("enacted", None, False),
    ("proposed", "2025-01-01", False),
    ("none", "2025-01-01", False),
    ("unknown", None, False),
])
def test_each_status_date_branch_for_each_rule(dataset, rule, status, effective, expected):
    entry = dataset["jurisdictions"]["IE"]
    entry[rule] = {"status": status, "effective_from": effective}
    original = deepcopy(entry)
    mapped = map_phi_defaults(entry, "2026-09-11", code="IE")
    assert mapped[FLAG[rule]] is expected
    for other in set(RULES) - {rule}:
        assert mapped[FLAG[other]] is False
    assumptions = ([f"IE {rule}: enacted, commencement date not set"]
                   if status == "enacted" and effective is None else [])
    assert mapped["assumptions"] == assumptions
    assert mapped["reference_date"] == "2026-09-11"
    assert entry == original
    assert map_phi_defaults(entry, "2026-09-11", code="IE") == mapped


@pytest.mark.parametrize("rule", RULES)
def test_future_effective_date_flips_on_that_date(dataset, rule):
    entry = dataset["jurisdictions"]["IE"]
    entry[rule] = {"status": "enacted", "effective_from": "2027-01-01"}
    assert map_phi_defaults(entry, "2026-12-31", code="IE")[FLAG[rule]] is False
    assert map_phi_defaults(entry, "2027-01-01", code="IE")[FLAG[rule]] is True
    assert map_phi_defaults(entry, "2027-01-02", code="IE")[FLAG[rule]] is True


@pytest.mark.parametrize("verified", [False, True])
def test_verification_does_not_change_flags_and_assumptions_are_ordered(dataset, verified):
    entry = dataset["jurisdictions"]["IE"]
    entry["verified"] = verified
    for rule in RULES:
        entry[rule] = {"status": "enacted", "effective_from": None}
    assert map_phi_defaults(entry, "2026-09-11", code="IE") == {
        "qdmtt": False, "utpr_applies": False, "iir_suggested": False,
        "reference_date": "2026-09-11", "verified": verified,
        "assumptions": [f"IE {rule}: enacted, commencement date not set" for rule in RULES],
    }


def test_exact_mapper_fields_compose_with_existing_ownership_inputs(dataset):
    entry = dataset["jurisdictions"]["IE"]
    for rule in RULES:
        entry[rule] = {"status": "enacted", "effective_from": "2025-01-01"}
    mapped = map_phi_defaults(entry, "2026-09-11", code="IE")
    assert set(mapped) == {"qdmtt", "utpr_applies", "iir_suggested",
                           "reference_date", "assumptions", "verified"}
    flags = OwnershipJurisdictionFlags.from_mapping("IE", {
        "qdmtt": mapped["qdmtt"], "utpr_backstop": mapped["utpr_applies"],
    })
    entity = OwnershipEntity.from_mapping({"id": "P", "jurisdiction": "IE",
                                          "iir_qualified": mapped["iir_suggested"]})
    assert entity.iir_qualified is True
    assert flags.qdmtt is True and flags.utpr_backstop is True
    assert assemble_phi(0, qdmtt=flags.qdmtt, utpr_backstop=flags.utpr_backstop) == 1


def test_reference_date_is_required(dataset):
    with pytest.raises(TypeError, match="reference_date"):
        map_phi_defaults(dataset["jurisdictions"]["IE"], code="IE")


@pytest.mark.parametrize("reference", [None, "2026-9-11", "2026-02-30", "today"])
def test_reference_date_is_strictly_validated(dataset, reference):
    with pytest.raises(ValueError, match="reference_date.*YYYY-MM-DD"):
        map_phi_defaults(dataset["jurisdictions"]["IE"], reference, code="IE")
