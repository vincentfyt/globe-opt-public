"""Explicit source exceptions, cache invalidation, and populated-data integration."""

import json
from pathlib import Path

import pytest
from reference_data import requires_reference_data

from globe_opt.jurisdiction_defaults import load_jurisdiction_defaults
from scripts import build_jurisdiction_defaults as builder
from tests.test_defaults_builder import sources, csv_bytes


def exception(code="IE", rule="qdmtt", fields=None, values=None):
    return {"code": code, "rule": rule,
            "field": ["status", "effective_from"] if fields is None else fields,
            "value": ["none", None] if values is None else values,
            "reason": "The domestic rule is not a QDMTT.",
            "source_url": "https://example.com/source.csv", "added_on": "2026-09-13"}


def test_override_applied_and_each_changed_field_noted(capsys):
    data = load_jurisdiction_defaults(Path(__file__).parent / "fixtures/jurisdiction_defaults_sample.json")
    data["jurisdictions"]["IE"]["qdmtt"] = {"status": "enacted", "effective_from": "2025-01-01"}
    report = {}
    override = exception()
    builder.apply_overrides(data, [override], report)
    entry = data["jurisdictions"]["IE"]
    assert entry["qdmtt"] == {"status": "none", "effective_from": None}
    assert entry["notes"] == "placeholder; OVERRIDE: The domestic rule is not a QDMTT. [qdmtt.status]; OVERRIDE: The domestic rule is not a QDMTT. [qdmtt.effective_from]"
    assert entry["sources"] == [override["source_url"]]
    assert report["overrides"] == [{**override, "no_longer_needed": False, "changes": [
        {"field": "status", "source_value": "enacted", "value": "none", "applied": True},
        {"field": "effective_from", "source_value": "2025-01-01", "value": None, "applied": True}]}]
    assert capsys.readouterr().out.splitlines() == ['override applied: IE qdmtt status = "none"', 'override applied: IE qdmtt effective_from = null']


def test_override_no_longer_needed_is_reported_without_changing_data(capsys):
    data = load_jurisdiction_defaults(Path(__file__).parent / "fixtures/jurisdiction_defaults_sample.json")
    data["jurisdictions"]["IE"]["qdmtt"] = {"status": "none", "effective_from": None}
    before = json.dumps(data)
    report = {}
    builder.apply_overrides(data, [exception()], report)
    assert capsys.readouterr().out == "override no longer needed: IE qdmtt\n"
    assert json.dumps(data) == before
    assert report["overrides"][0]["no_longer_needed"] is True
    assert [change["applied"] for change in report["overrides"][0]["changes"]] == [False, False]


@pytest.mark.parametrize("field,value,message", [("code", "ZZ", "unknown code"), ("rule", "not_a_rule", "unknown rule")])
def test_unknown_override_aborts_run(sources, tmp_path, monkeypatch, field, value, message):
    rows, codes, draft = sources
    workbook = tmp_path / "rates.xlsx"
    workbook.write_bytes(b"mock workbook")
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps(draft), encoding="utf-8")
    override = exception(code=codes[0])
    override[field] = value
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text(json.dumps([override]), encoding="utf-8")
    monkeypatch.setattr(builder, "workbook_rates", lambda *_: dict.fromkeys(codes, 0.2))
    def download(url):
        return f'"{builder.LAST_KNOWN_URL}"'.encode() if url == builder.PAGE_URL else b"{}" if url == builder.ISO_URL else csv_bytes(rows)
    output = tmp_path / "output"
    assert builder.run(output, workbook, [draft_path], download=download, overrides_path=overrides_path) == 1
    assert message in json.loads((output / "report.json").read_text(encoding="utf-8"))["error"]
    assert not (output / "accepted-source.csv").exists()
    assert not (output / "jurisdiction_defaults.json").exists()


def test_override_changes_rebuild_unchanged_csv_and_crosscheck_resolved_values(sources, tmp_path, monkeypatch, capsys):
    rows, codes, draft = sources
    # Draft agrees with the exception, not with the territory-level source mapping.
    draft["jurisdictions"][codes[0]]["utpr"]["status"] = "proposed"
    workbook = tmp_path / "rates.xlsx"
    workbook.write_bytes(b"mock workbook")
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps(draft), encoding="utf-8")
    overrides_path = tmp_path / "overrides.json"
    overrides_path.write_text("[]", encoding="utf-8")
    monkeypatch.setattr(builder, "workbook_rates", lambda *_: dict.fromkeys(codes, 0.2))
    def download(url):
        return f'"{builder.LAST_KNOWN_URL}"'.encode() if url == builder.PAGE_URL else b"{}" if url == builder.ISO_URL else csv_bytes(rows)
    output = tmp_path / "output"
    assert builder.run(output, workbook, [draft_path], download=download, overrides_path=overrides_path) == 0
    assert load_jurisdiction_defaults(output / "jurisdiction_defaults.json")["jurisdictions"][codes[0]]["verified"] is False
    overrides_path.write_text(json.dumps([exception(code=codes[0], rule="utpr", fields="status", values="proposed")]), encoding="utf-8")
    assert builder.run(output, workbook, [draft_path], download=download, overrides_path=overrides_path) == 0
    entry = load_jurisdiction_defaults(output / "jurisdiction_defaults.json")["jurisdictions"][codes[0]]
    assert entry["utpr"] == {"status": "proposed", "effective_from": "2025-01-01"}
    assert entry["verified"] is True
    capsys.readouterr()
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()}
    def no_network(url):
        raise AssertionError(f"Cached run must not fetch {url}")
    assert builder.run(output, workbook, [draft_path], download=no_network, overrides_path=overrides_path, cached=True) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()}


@requires_reference_data
def test_populated_bundle_and_three_seeded_overrides_round_trip(tmp_path):
    dataset = load_jurisdiction_defaults()
    overrides = json.loads((builder.ROOT / "globe_opt/data/jurisdiction_defaults_overrides.json").read_text(encoding="utf-8"))
    assert [(e["code"], e["rule"], e["field"], e["value"]) for e in overrides] == [
        ("CA", "utpr", "status", "proposed"),
        ("JE", "qdmtt", ["status", "effective_from"], ["none", None]),
        ("NZ", "qdmtt", ["status", "effective_from"], ["none", None])]
    assert all(e["added_on"] == "2026-09-13" and e["source_url"] == builder.LAST_KNOWN_URL for e in overrides)
    entries = dataset["jurisdictions"]
    assert len(entries) == 128
    assert sorted(c for c, e in entries.items() if e["verified"]) == ["AU", "CA", "ID", "JP", "NO", "NZ"]
    assert sorted(c for c, e in entries.items() if e["statutory_cit_rate"] is None) == ["BO", "CY", "EC", "MZ", "NI", "PR", "SV", "TW", "UG", "ZW"]
    assert sorted(c for c, e in entries.items() if e["statutory_cit_rate"] == 0) == ["BH", "BM", "BS", "GG", "IM", "JE", "KY", "VG"]
    for rule in ("utpr", "qdmtt"):
        assert entries["JP"][rule] == {"status": "enacted", "effective_from": "2026-04-01"}
        assert f"{rule.upper()} irregular date cell: 1 April 2026 (TBC)" in entries["JP"]["notes"]
    for override in overrides:
        assert "OVERRIDE: " + override["reason"] in entries[override["code"]]["notes"]
    path = tmp_path / "roundtrip.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")
    assert load_jurisdiction_defaults(path) == dataset


