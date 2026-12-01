"""H1/H2 regressions through main(), with real parsing and stubbed networking.

Every publication targets a temporary bundle. The repository dataset is never
written; only HTTP responses and the builder's root/CLI arguments are replaced.
"""

from copy import deepcopy
import io
import json
from pathlib import Path
import sys
import zipfile

import pytest

from scripts import build_jurisdiction_defaults as builder
from tests.test_defaults_builder import sources, csv_bytes


@pytest.fixture
def publication(tmp_path, monkeypatch, sources):
    rows, draft_codes, draft = sources
    real_root = builder.ROOT
    codes = sorted(builder.bundled_codes())
    root = tmp_path / "repo"
    bundle = root / "globe_opt/data/jurisdiction_defaults.json"
    bundle.parent.mkdir(parents=True)
    (bundle.parent / "iso_jurisdiction_codes.json").write_bytes(
        (real_root / "globe_opt/data/iso_jurisdiction_codes.json").read_bytes()
    )
    overrides = bundle.with_name("jurisdiction_defaults_overrides.json")
    overrides.write_text("[]", encoding="utf-8")
    drafts = [tmp_path / f"draft-{i}.json" for i in range(2)]
    for i, path in enumerate(drafts):
        subset = draft_codes[i * 20:(i + 1) * 20]
        path.write_text(json.dumps({"jurisdictions": {c: draft["jurisdictions"][c] for c in subset}}), encoding="utf-8")

    # Synthetic crosswalk and workbook: exercise the actual XLSX reader without
    # relying on the unbundled production research workbook.
    crosswalk = [{"alpha_2": c, "alpha_3": c + "X"} for c in codes]
    workbook = tmp_path / "rates.xlsx"
    ns = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    strings = ["Statutory corporate income tax rates, 2026", *(c + "X" for c in codes)]
    with zipfile.ZipFile(workbook, "w") as z:
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{ns}">' + ''.join(f'<si><t>{s}</t></si>' for s in strings) + '</sst>')
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{ns}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="g2_1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        cells = '<row><c r="A1" t="s"><v>0</v></c></row>' + ''.join(
            f'<row><c r="A{i+1}" t="s"><v>{i}</v></c><c r="B{i+1}"><v>0.2</v></c></row>'
            for i in range(1, len(codes) + 1))
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{ns}"><sheetData>{cells}</sheetData></worksheet>')
    output = tmp_path / "output"
    calls = []
    config = {"html": f'<a href="{builder.LAST_KNOWN_URL}">tracker</a>', "count": 128,
              "as_of": "4 September 2026", "url": builder.LAST_KNOWN_URL}

    def download(request, **_kwargs):
        url = request.full_url
        calls.append(url)
        if url == builder.PAGE_URL:
            return io.BytesIO(config["html"].encode())
        if url == builder.ISO_URL:
            return io.BytesIO(json.dumps({"3166-1": crosswalk}).encode())
        assert url == config["url"], f"Unexpected/concatenated URL: {url}"
        selected = codes[:config["count"]]
        expanded = [r[:5] + [r[5]] * len(selected) for r in deepcopy(rows)]
        expanded[0][5:] = selected
        builder.find_row(expanded, "Territory ISO Code", exact=True)[5:] = selected
        builder.find_row(expanded, "Last update", exact=True)[1] = config["as_of"]
        return io.BytesIO(csv_bytes(expanded))

    def current(count=128, as_of="2026-09-04"):
        entry = {"statutory_cit_rate": 0.2,
                 **{r: {"status": "enacted", "effective_from": "2025-01-01"} for r in builder.RULES},
                 "notes": "existing bundle", "sources": [], "verified": False}
        bundle.write_text(json.dumps({"as_of": as_of, "disclaimer": "existing bundle",
                                      "jurisdictions": {c: entry for c in codes[:count]}}), encoding="utf-8")

    def run(*flags, publish=True):
        monkeypatch.setattr(sys, "argv", ["builder", "--output-dir", str(output), "--workbook", str(workbook),
            "--drafts", *map(str, drafts), "--overrides", str(overrides),
            *(["--publish"] if publish else []), *flags])
        return builder.main()

    monkeypatch.setattr(builder, "ROOT", root)
    monkeypatch.setattr(builder, "urlopen", download)
    current()
    return {"run": run, "config": config, "current": current, "bundle": bundle, "calls": calls,
            "report": lambda: json.loads((output / "report.json").read_text(encoding="utf-8")),
            "markdown": lambda: (output / "report.md").read_text(encoding="utf-8")}


@pytest.mark.parametrize("reverse", [False, True])
def test_two_strict_candidates_abort_before_download_or_publish(publication, capsys, reverse):
    p = publication
    candidates = ["/content/pwc/script/gx/en/pillar-two/pillar-two-md-2026-2.csv",
                  "/content/pwc/script/gx/en/pillar-two/pillar-two-md-2026-3.csv"]
    if reverse:
        candidates.reverse()
    p["config"]["html"] = " ".join(f'<a href="{c}">tracker</a>' for c in [*candidates, candidates[0]])
    before = p["bundle"].read_bytes()
    assert p["run"]("--allow-older", "--allow-shrink") == 1
    report = p["report"]()
    assert report["strict_candidates"] == candidates
    assert report["exit_code"] == 1
    assert "Ambiguous strict discovery" in report["error"]
    output = capsys.readouterr().out
    assert all(c in output for c in candidates)
    assert p["calls"] == [builder.PAGE_URL]
    assert p["bundle"].read_bytes() == before


@pytest.mark.parametrize("filename,discovery", [("pillar-two-md-new.csv", "strict"), ("renamed.csv", "loose")])
def test_unquoted_href_is_never_concatenated(publication, filename, discovery):
    p = publication
    candidate = "/content/pwc/script/gx/en/pillar-two/" + filename
    registration = "/content/pwc/script/gx/en/pillar-two/registration-tracker-2026.csv"
    p["config"].update(html=f'<a href={candidate}>download</a><a href={registration}>registration</a>',
                        url="https://www.pwc.com" + candidate)
    assert p["run"]() == 0
    report = p["report"]()
    assert report["csv_url"] == p["config"]["url"]
    assert report["discovery_pass"] == discovery
    assert report["strict_candidates"] == ([candidate] if discovery == "strict" else [])
    if discovery == "loose":
        assert report["loose_candidates"] == [candidate, registration]
    assert report["publication"]["status"] == "published"


@pytest.mark.parametrize("allow", [False, True])
def test_older_as_of_requires_explicit_override(publication, capsys, allow):
    p = publication
    p["config"]["as_of"] = "1 March 2026"
    before = p["bundle"].read_bytes()
    assert p["run"](*(["--allow-older"] if allow else [])) == (0 if allow else 1)
    report = p["report"]()
    assert report["publication"]["current_as_of"] == "2026-09-04"
    assert report["publication"]["candidate_as_of"] == "2026-03-01"
    assert report["publication"]["older_override_used"] is allow
    output = capsys.readouterr().out
    assert "2026-09-04" in output and "2026-03-01" in output
    if allow:
        assert "WARNING: --allow-older used" in output
        assert json.loads(p["bundle"].read_bytes())["as_of"] == "2026-03-01"
        assert '"older_override_used": true' in p["markdown"]()
    else:
        assert report["publication"]["status"] == "blocked"
        assert p["bundle"].read_bytes() == before


@pytest.mark.parametrize("allow", [False, True])
def test_forty_territories_cannot_silently_replace_128(publication, capsys, allow):
    p = publication
    p["config"]["count"] = 40
    before = p["bundle"].read_bytes()
    assert p["run"](*(["--allow-shrink"] if allow else [])) == (0 if allow else 1)
    publication_report = p["report"]()["publication"]
    assert publication_report["current_territory_count"] == 128
    assert publication_report["candidate_territory_count"] == 40
    assert publication_report["shrink_override_used"] is allow
    output = capsys.readouterr().out
    if allow:
        assert "WARNING: --allow-shrink used: bundled 128 -> candidate 40" in output
        assert len(json.loads(p["bundle"].read_bytes())["jurisdictions"]) == 40
        assert '"shrink_override_used": true' in p["markdown"]()
    else:
        assert "candidate 40, bundled 128" in output
        assert p["bundle"].read_bytes() == before


@pytest.mark.parametrize("count", [128, 140])
def test_unchanged_count_and_growth_publish_without_overrides(publication, count):
    p = publication
    p["config"]["count"] = count
    assert p["run"]() == 0
    assert len(json.loads(p["bundle"].read_bytes())["jurisdictions"]) == count
    assert p["report"]()["publication"]["older_override_used"] is False
    assert p["report"]()["publication"]["shrink_override_used"] is False


@pytest.mark.parametrize("count,exit_code", [(76, 0), (75, 1)])
def test_exactly_five_percent_drop_is_allowed_but_more_is_blocked(publication, count, exit_code):
    p = publication
    p["current"](80)
    p["config"]["count"] = count
    before = p["bundle"].read_bytes()
    assert p["run"]() == exit_code
    if exit_code:
        assert "Territory shrink blocked" in p["report"]()["error"]
        assert p["bundle"].read_bytes() == before
    else:
        assert len(json.loads(p["bundle"].read_bytes())["jurisdictions"]) == 76


@pytest.mark.parametrize("flags,exit_code", [(["--allow-older"], 1), (["--allow-shrink"], 1), (["--allow-older", "--allow-shrink"], 0)])
def test_each_override_applies_only_to_its_own_guard(publication, flags, exit_code):
    p = publication
    p["config"].update(count=40, as_of="1 March 2026")
    before = p["bundle"].read_bytes()
    assert p["run"](*flags) == exit_code
    if exit_code:
        expected = "Territory shrink blocked" if "--allow-older" in flags else "Older as_of blocked"
        assert expected in p["report"]()["error"]
        assert p["bundle"].read_bytes() == before
    else:
        assert p["report"]()["publication"]["older_override_used"] is True
        assert p["report"]()["publication"]["shrink_override_used"] is True


@pytest.mark.parametrize("change", ["date", "count"])
def test_cached_unchanged_build_still_checks_current_bundle(publication, capsys, change):
    p = publication
    assert p["run"]() == 0
    capsys.readouterr()
    p["current"](128 if change == "date" else 200,
                 "2026-10-01" if change == "date" else "2026-09-04")
    before = p["bundle"].read_bytes()
    calls = list(p["calls"])
    assert p["run"]("--cached") == 1
    assert p["calls"] == calls
    assert p["bundle"].read_bytes() == before
    assert "Unchanged:" in capsys.readouterr().out
    assert p["report"]()["publication"]["status"] == "blocked"


def test_unused_override_flags_are_not_reported_as_used(publication):
    p = publication
    assert p["run"]("--allow-older", "--allow-shrink") == 0
    report = p["report"]()["publication"]
    assert report["allow_older"] is True and report["allow_shrink"] is True
    assert report["older_override_used"] is False
    assert report["shrink_override_used"] is False


def test_review_build_does_not_publish_or_require_publish_overrides(publication):
    p = publication
    p["config"].update(count=40, as_of="1 March 2026")
    before = p["bundle"].read_bytes()
    assert p["run"](publish=False) == 0
    assert p["bundle"].read_bytes() == before
    assert "publication" not in p["report"]()


@pytest.mark.parametrize("guard,flag", [("date", "--allow-older"), ("count", "--allow-shrink")])
def test_blocked_publication_can_retry_cached_with_override(publication, guard, flag):
    p = publication
    p["config"].update(as_of="1 March 2026" if guard == "date" else "4 September 2026",
                        count=40 if guard == "count" else 128)
    assert p["run"]() == 1
    calls = list(p["calls"])
    assert p["run"]("--cached", flag) == 0
    assert p["calls"] == calls
    report = p["report"]()
    assert report["exit_code"] == 0
    assert "error" not in report
    assert report["publication"]["older_override_used" if guard == "date" else "shrink_override_used"] is True


def test_unchanged_csv_records_new_strict_candidate(publication):
    p = publication
    assert p["run"]() == 0
    candidate = "/content/pwc/script/gx/en/pillar-two/pillar-two-md-replacement.csv"
    p["config"].update(html=f'<a href="{candidate}">tracker</a>', url="https://www.pwc.com" + candidate)
    assert p["run"]() == 0
    report = p["report"]()
    assert report["strict_candidates"] == [candidate]
    assert report["csv_url"] == p["config"]["url"]
