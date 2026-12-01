"""Offline tests for source discovery, mechanical conversion, and safe reruns."""

import csv
import io
import json
import zipfile

import pytest

from scripts import build_jurisdiction_defaults as builder


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    csv.writer(stream).writerows(rows)
    return stream.getvalue().encode("utf-8-sig")


@pytest.fixture
def sources():
    codes = sorted(builder.bundled_codes())[:40]
    names = ["OECD Model Rules", "EU Directive", "Missing", "Unlisted", *codes]
    rows = [["Empty", *names], ["Territory ISO Code", "OECD", "EU", "", "XX", *codes],
            ["Last update", "4 September 2026", "1 January 2024", "", "", *(["31 December 2024"] * 40)],
            ["Status of enactment:Status", *(["Final law in force"] * len(names))]]
    for rule in builder.RULES:
        prefix = builder.PREFIXES[rule]
        rows.append([prefix + (":Date\n" if rule == "qdmtt" else ":Date entry into force"), *(["1 January 2025"] * len(names))])
        rows.append([prefix if rule == "qdmtt" else prefix + ":Other details", *(["Long\u00a0details\u200b\r\n" + "x" * 400] * len(names))])
        if rule != "utpr":
            rows.append([("Q. " if rule == "qdmtt" else "") + prefix + ": qualified status for a transitional period?", *(["Yes"] * len(names))])
    draft = {"jurisdictions": {code: {"statutory_cit_rate": 0.2, **{r: {"status": "enacted", "effective_from": "2025-01-01"} for r in builder.RULES}} for code in codes}}
    return rows, codes, draft


def test_discovery_single_strict_candidate_is_deduplicated():
    report = {}
    candidate = "/content/pwc/script/gx/en/pillar-two/pillar-two-md-new.csv"
    html = f'"{candidate}" "https://www.pwc.com{candidate}"'
    assert builder.discover(html, report) == "https://www.pwc.com" + candidate
    assert report["discovery_pass"] == "strict"
    assert report["strict_candidates"] == [candidate]


def test_discovery_loose_reports_all_and_excludes_registration():
    report = {}
    paths = ["/content/pwc/script/gx/en/pillar-two/registration-tracker-2026.csv", "/content/pwc/script/gx/en/pillar-two/renamed.csv"]
    assert builder.discover(json.dumps(paths), report) == "https://www.pwc.com" + paths[1]
    assert report["loose_candidates"] == paths
    assert report["loose_eligible_candidates"] == paths[1:]
    assert report["discovery_pass"] == "loose"


def test_discovery_ambiguous_aborts_with_candidates():
    report = {}
    paths = [f"/content/pwc/script/gx/en/pillar-two/{name}.csv" for name in ("one", "two")]
    with pytest.raises(ValueError, match="Ambiguous") as error:
        builder.discover(json.dumps(paths), report)
    assert all(path in str(error.value) for path in paths)
    assert report["loose_candidates"] == paths


@pytest.mark.parametrize("label", ["Territory ISO Code", "Status of enactment:Status"])
def test_structure_guard_reports_first_three_labels(sources, label):
    rows, _, _ = sources
    rows = [r for r in rows if r[0] != label]
    with pytest.raises(ValueError) as error:
        builder.read_csv(csv_bytes(rows))
    assert str(error.value) == "Structure check failed; first three row labels: " + repr([r[0] for r in rows[:3]])


def test_ragged_csv_rejected(sources):
    rows, _, _ = sources
    rows[-1].pop()
    with pytest.raises(ValueError, match="ragged"):
        builder.read_csv(csv_bytes(rows))


@pytest.mark.parametrize("raw,expected,irregular", [
    ("1 January 2025", {"status": "enacted", "effective_from": "2025-01-01"}, False),
    ("31-Dec-26", {"status": "enacted", "effective_from": "2026-12-31"}, True),
    ("16/12/2025", {"status": "enacted", "effective_from": "2025-12-16"}, True),
    *[(raw, {"status": "none", "effective_from": None}, False) for raw in ("", "No public announcement yet", "N/A", "Six year extension")],
    ("To be confirmed", {"status": "unknown", "effective_from": None}, False),
    *[(raw, {"status": "unknown", "effective_from": None}, True) for raw in sorted(builder.IRREGULAR_UNKNOWN)],
])
def test_mapping_vocabulary(raw, expected, irregular):
    assert builder.map_rule(raw, "Final law in force", "Test", "IIR date") == (expected, irregular)


@pytest.mark.parametrize("raw,effective", [("1 January 2025", "2025-01-01"), ("31-Dec-26", "2026-12-31"), ("16/12/2025", "2025-12-16")])
def test_dates_without_final_law_are_proposed(raw, effective):
    assert builder.map_rule(raw, "Draft legislation", "Test", "IIR date")[0] == {"status": "proposed", "effective_from": effective}


@pytest.mark.parametrize("raw", ["Tomorrow", "31 February 2025", "17/12/2025", "1 May 2027 TBC", "Other (TBC)"])
def test_unrecognized_values_abort_with_context(raw):
    with pytest.raises(ValueError) as error:
        builder.map_rule(raw, "Final law in force", "Territory", "UTPR row")
    assert str(error.value) == f"Unrecognized rule cell: territory='Territory', row='UTPR row', raw={raw!r}"


@pytest.mark.parametrize("status,expected", [("Final law in force", "enacted"), ("Draft legislation", "proposed")])
@pytest.mark.parametrize("raw,effective", [("1 April 2026 (TBC)", "2026-04-01"), ("1 May 2027 (subject to confirmation)", "2027-05-01"), ("16/12/2025 (TBC)", "2025-12-16")])
def test_parenthesised_date_suffix_uses_normal_status_gate(raw, effective, status, expected):
    assert builder.map_rule(raw, status, "Test", "UTPR row") == ({"status": expected, "effective_from": effective}, True)


def test_suffix_cell_is_preserved_verbatim_in_notes(sources):
    rows, codes, draft = sources
    raw = "1 January 2025\u00a0(TBC)\u200b\n"
    builder.find_row(rows, builder.PREFIXES["utpr"] + ":Date entry into force")[5] = raw
    report = {}
    data = builder.build_dataset(rows, dict.fromkeys(codes, 0.2), set(codes), "https://example.com/s.csv", "2026-09-13", [draft], report)
    assert data["jurisdictions"][codes[0]]["utpr"] == {"status": "enacted", "effective_from": "2025-01-01"}
    assert f"UTPR irregular date cell: {raw}; Rate:" in data["jurisdictions"][codes[0]]["notes"]
    assert report["irregular_cells"] == [{"code": codes[0], "rule": "utpr", "raw": raw}]


def test_reordered_normalized_rows_notes_staleness_and_crosscheck(sources):
    rows, codes, draft = sources
    rows = [rows[0], *reversed(rows[1:])]
    builder.find_row(rows, "Territory ISO Code", exact=True)[0] = "\u200bTerritory\u00a0ISO Code\n"
    # One rate disagreement and one date disagreement must prevent verification.
    draft["jurisdictions"][codes[0]]["statutory_cit_rate"] = 0.25
    draft["jurisdictions"][codes[1]]["utpr"]["effective_from"] = None
    report = {}
    data = builder.build_dataset(builder.read_csv(csv_bytes(rows)), dict.fromkeys(codes, 0.2), set(codes), "https://example.com/source.csv", "2026-09-13", [draft], report)
    assert data["as_of"] == "2026-09-04"
    assert report["territory_count"] == 40
    assert len(report["stale"]) == 40
    assert [s["reason"] for s in report["skips"]] == ["reference column", "reference column", "empty ISO code", "ISO code absent from bundled ISO list"]
    assert report["verified_codes"] == codes[2:]
    assert report["cross_check"][0]["differences"] == {"statutory_cit_rate": {"generated": 0.2, "primary_source_draft": 0.25}}
    entry = data["jurisdictions"][codes[0]]
    notes = entry["notes"].split("; ")
    assert notes[:4] == ["STALE SOURCE ROW", "PwC tracker last update for this territory: 31 December 2024", "Status of enactment: Final law in force", "OECD transitional qualified status: IIR Yes, QDMTT Yes"]
    assert [n.split(": ", 1)[0] for n in notes[4:7]] == ["IIR Other details", "UTPR Other details", "QDMTT Other details"]
    assert all(len(n.split(": ", 1)[1]) == 300 for n in notes[4:7])
    assert notes[7:] == ["Rate: OECD 2026 combined statutory CIT", "primary-source draft differs: statutory_cit_rate=0.25"]
    assert "\u00a0" not in entry["notes"] and "\u200b" not in entry["notes"]
    assert entry["sources"] == ["https://example.com/source.csv", builder.PAGE_URL, builder.WORKBOOK_URL]
    assert report["loader_validation"] == "passed"


def test_null_rates_and_irregular_raw_preserved(sources):
    rows, codes, draft = sources
    builder.find_row(rows, builder.PREFIXES["utpr"] + ":Date entry into force")[5] = "Other\u00a0"
    report = {}
    data = builder.build_dataset(rows, {}, set(codes), "https://example.com/s.csv", "2026-09-13", [draft], report)
    assert report["rate_null_codes"] == codes
    assert report["rate_null_count"] == 40
    assert "UTPR irregular date cell: Other\u00a0; rate unavailable" in data["jurisdictions"][codes[0]]["notes"]
    assert report["irregular_cells"] == [{"code": codes[0], "rule": "utpr", "raw": "Other\u00a0"}]


def test_staleness_cutoff_and_embedded_whitespace(sources):
    rows, codes, draft = sources
    builder.find_row(rows, "Last update", exact=True)[5] = "1 January 2025"
    report = {}
    data = builder.build_dataset(rows, {}, set(codes), "https://example.com/s.csv", "2026-09-13", [draft], report)
    assert not data["jurisdictions"][codes[0]]["notes"].startswith("STALE SOURCE ROW")
    assert report["stale_count"] == 39
    assert builder.normalize_details("a\u00a0b\u200b\r\nc   d  e") == "a b c d  e"


def test_workbook_alpha3_join_preserves_fraction_cells(tmp_path):
    codes = builder.bundled_codes()
    # Synthetic identifiers for the unused rows; the two exercised ISO pairs are explicit.
    crosswalk = [{"alpha_2": code, "alpha_3": "unused_" + code} for code in codes - {"GB", "BH"}]
    crosswalk += [{"alpha_2": "GB", "alpha_3": "GBR"}, {"alpha_2": "BH", "alpha_3": "BHR"}]
    path = tmp_path / "rates.xlsx"
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}"><si><t>Statutory corporate income tax rates, 2026</t></si><si><t>GBR</t></si><si><t>BHR</t></si></sst>')
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="g2_1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData><row><c r="A1" t="s"><v>0</v></c></row><row><c r="A82" t="s"><v>1</v></c><c r="B82"><v>0.25</v></c></row><row><c r="A83" t="s"><v>2</v></c><c r="B83"><v>0</v></c></row></sheetData></worksheet>')
    assert builder.workbook_rates(path, {"3166-1": crosswalk}, codes) == {"GB": 0.25, "BH": 0.0}


def test_success_then_identical_no_rewrite_and_fallback_nonzero(sources, tmp_path, monkeypatch, capsys):
    rows, codes, draft = sources
    workbook = tmp_path / "rates.xlsx"
    workbook.write_bytes(b"mock workbook")
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps(draft), encoding="utf-8")
    output = tmp_path / "output"
    monkeypatch.setattr(builder, "workbook_rates", lambda *_: dict.fromkeys(codes, 0.2))
    html = f'"{builder.LAST_KNOWN_URL}"'.encode()
    def download(url):
        return html if url == builder.PAGE_URL else b"{}" if url == builder.ISO_URL else csv_bytes(rows)
    assert builder.run(output, workbook, [draft_path], download=download, retrieval_date="2026-09-13") == 0
    capsys.readouterr()
    before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()}
    assert builder.run(output, workbook, [draft_path], download=download) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()}
    html = b'"/content/pwc/script/gx/en/pillar-two/renamed.csv"'
    assert builder.run(output, workbook, [draft_path], download=download) == 0
    loose_output = capsys.readouterr().out
    assert len(loose_output.splitlines()) == 1
    assert "discovery fell back to loose match: https://www.pwc.com/content/pwc/script/gx/en/pillar-two/renamed.csv" in loose_output
    assert before == {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()}
    html = b"no CSV links"
    assert builder.run(output, workbook, [draft_path], download=download) == 1
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    assert report["discovery_pass"] == "last_known_fallback"
    assert report["exit_code"] == 1
    assert (output / "accepted-source.csv").stat().st_mtime_ns == before["accepted-source.csv"][1]


def test_parse_failure_does_not_promote_cache(sources, tmp_path, monkeypatch):
    rows, codes, draft = sources
    builder.find_row(rows, builder.PREFIXES["iir"] + ":Date entry into force")[5] = "New unexpected wording"
    workbook = tmp_path / "rates.xlsx"
    workbook.write_bytes(b"mock workbook")
    draft_path = tmp_path / "draft.json"
    draft_path.write_text(json.dumps(draft), encoding="utf-8")
    monkeypatch.setattr(builder, "workbook_rates", lambda *_: dict.fromkeys(codes, 0.2))
    def download(url):
        return f'"{builder.LAST_KNOWN_URL}"'.encode() if url == builder.PAGE_URL else b"{}" if url == builder.ISO_URL else csv_bytes(rows)
    output = tmp_path / "output"
    assert builder.run(output, workbook, [draft_path], download=download) == 1
    assert not (output / "accepted-source.csv").exists()
    assert not (output / "jurisdiction_defaults.json").exists()
    assert "New unexpected wording" in json.loads((output / "report.json").read_text(encoding="utf-8"))["error"]
