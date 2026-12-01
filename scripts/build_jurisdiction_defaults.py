"""Build review artifacts from PwC's public CSV; --publish updates bundled data.

Run from the repository with its Python environment. Only the standard library
and the existing model validator are used. OECD's workbook uses alpha-3 codes;
the cached pycountry ISO database supplies identifiers, not tax facts. All
downloads, generated data, and reports live in artifacts/defaults-build/.

The dataset is not distributed with the repository: each user generates it
locally with ``python scripts/build_jurisdiction_defaults.py --publish``. If
the OECD workbook is not at --workbook, it is downloaded there first. The
primary-source drafts (--drafts) are an optional cross-check.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import date
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen
from urllib.parse import urlsplit
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from globe_opt.jurisdiction_defaults import load_jurisdiction_defaults, validate_jurisdiction_defaults

PAGE_URL = "https://www.pwc.com/gx/en/services/tax/pillar-two-readiness/country-tracker.html"
WORKBOOK_URL = "https://stat.link/mstq82"
ISO_URL = "https://raw.githubusercontent.com/pycountry/pycountry/main/src/pycountry/databases/iso3166-1.json"
LAST_KNOWN_URL = "https://www.pwc.com/content/pwc/script/gx/en/pillar-two/pillar-two-md-2026-2.csv"
STRICT = r'/content/pwc/script/gx/en/pillar-two/pillar-two-md-[^"\'\s<>]+\.csv'
LOOSE = r'/content/pwc/script/gx/en/pillar-two/[^"\'\s<>]+\.csv'
RULES = ("iir", "utpr", "qdmtt")
PREFIXES = {
    "iir": "Income Inclusion Rule (IIR)",
    "utpr": "Undertaxed Profits Rule (UTPR)",
    "qdmtt": "Qualified Domestic Minimum Top-up Tax (QDMTT)",
}
MONTHS = {m: i for i, m in enumerate(
    "January February March April May June July August September October November December".split(), 1)}
IRREGULAR_UNKNOWN = {"Other", "Fiscal year ends on or after 1 January 2025"}
ALTERNATIVE_DATES = {"31-Dec-26": "2026-12-31", "16/12/2025": "2025-12-16"}
FIELDS = ("statutory_cit_rate", *(f"{rule}.{field}" for rule in RULES for field in ("status", "effective_from")))
MAPPING_TABLE = [
    ["<d> <English Month> <yyyy>", "Final law in force", "enacted", "parsed date"],
    ["<d> <English Month> <yyyy>", "any other status", "proposed", "parsed date"],
    ["31-Dec-26; 16/12/2025", "same status gate", "enacted/proposed", "2026-12-31; 2025-12-16 (raw noted)"],
    ["parseable date followed by a parenthesised suffix", "same status gate", "enacted/proposed", "parsed date (raw noted verbatim)"],
    ["Six year extension", "any", "none", "null"],
    ["To be confirmed", "any", "unknown", "null"],
    ["empty; No public announcement yet; N/A", "any", "none", "null"],
    ["Other; Fiscal year ends on or after 1 January 2025", "any", "unknown", "null (raw noted)"],
    ["anything else", "any", "ABORT", "territory, row label, raw cell reported"],
]


def normalize(text: str) -> str:
    return " ".join(text.replace("\u00a0", " ").replace("\u200b", "").split())


def normalize_details(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u200b", "")
    text = re.sub(r"[\r\n\t]+", " ", text)
    return re.sub(r" {3,}", " ", text).strip()[:300]


def discover(html: str, report: dict) -> str:
    strict = list(dict.fromkeys(re.findall(STRICT, html)))
    report["strict_candidates"] = strict
    if strict:
        report["discovery_pass"] = "strict"
        if len(strict) > 1:
            raise ValueError("Ambiguous strict discovery candidates: " + json.dumps(strict))
        report["csv_url"] = "https://www.pwc.com" + strict[0]
    else:
        candidates = list(dict.fromkeys(re.findall(LOOSE, html)))
        usable = [p for p in candidates if not p.rsplit("/", 1)[-1].startswith("registration-tracker")]
        report.update(loose_candidates=candidates, loose_eligible_candidates=usable)
        if len(usable) > 1:
            raise ValueError("Ambiguous loose discovery candidates: " + json.dumps(usable))
        report.update(discovery_pass="loose" if usable else "last_known_fallback",
                      csv_url="https://www.pwc.com" + usable[0] if usable else LAST_KNOWN_URL)
    return report["csv_url"]


def read_csv(raw: bytes) -> list[list[str]]:
    rows = list(csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline="")))
    labels = [normalize(row[0]) if row else "" for row in rows]
    if not all(required in labels for required in ("Territory ISO Code", "Status of enactment:Status")):
        raise ValueError("Structure check failed; first three row labels: " + repr(labels[:3]))
    if any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Structure check failed: ragged CSV rows")
    return rows


def find_row(rows: list[list[str]], label: str, *, exact: bool = False) -> list[str]:
    label = normalize(label)
    matches = [row for row in rows if (normalize(row[0]) == label if exact else label in normalize(row[0]))]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {label!r}; found {len(matches)}")
    return matches[0]


def english_date(value: str) -> str:
    match = re.fullmatch(r"(\d{1,2}) ([A-Za-z]+) (\d{4})", normalize(value))
    if match is None or match[2] not in MONTHS:
        raise ValueError(f"Unrecognized English date: {value!r}")
    return date(int(match[3]), MONTHS[match[2]], int(match[1])).isoformat()


def csv_as_of(rows: list[list[str]]) -> str:
    columns = [i for i, name in enumerate(rows[0]) if normalize(name) == "OECD Model Rules"]
    if len(columns) != 1:
        raise ValueError("Expected exactly one OECD Model Rules column for as_of")
    return english_date(find_row(rows, "Last update", exact=True)[columns[0]])


def map_rule(raw: str, status: str, territory: str, label: str) -> tuple[dict, bool]:
    value = normalize(raw)
    suffix = re.fullmatch(r"(.+?)\s*\([^()]+\)", value)
    date_value = suffix[1].strip() if suffix else value
    irregular = bool(suffix) or value in IRREGULAR_UNKNOWN or value in ALTERNATIVE_DATES
    if value in {"", "No public announcement yet", "N/A", "Six year extension"}:
        result = {"status": "none", "effective_from": None}
    elif value == "To be confirmed" or value in IRREGULAR_UNKNOWN:
        result = {"status": "unknown", "effective_from": None}
    else:
        try:
            effective = ALTERNATIVE_DATES[date_value] if date_value in ALTERNATIVE_DATES else english_date(date_value)
        except ValueError as exc:
            raise ValueError(f"Unrecognized rule cell: territory={territory!r}, row={label!r}, raw={raw!r}") from exc
        result = {"status": "enacted" if status == "Final law in force" else "proposed", "effective_from": effective}
    return result, irregular


def bundled_codes() -> set[str]:
    """The 249 ISO 3166-1 alpha-2 codes bundled with globe_opt."""
    codes = set(json.loads((ROOT / "globe_opt/data/iso_jurisdiction_codes.json").read_text(encoding="utf-8")))
    if len(codes) != 249:
        raise ValueError("The bundled ISO list must contain 249 codes")
    return codes


def workbook_rates(path: Path, iso_data: dict, valid_codes: set[str]) -> dict[str, float]:
    """Read the identified 2026 OECD figure; percentage-formatted cells store fractions."""
    crosswalk = {item["alpha_3"]: item["alpha_2"] for item in iso_data["3166-1"]}
    if len(crosswalk) != 249 or set(crosswalk.values()) != valid_codes:
        raise ValueError("ISO crosswalk must match all 249 bundled identifiers")
    ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as workbook:
        strings = ["".join(node.itertext()) for node in ET.fromstring(workbook.read("xl/sharedStrings.xml")).findall("s:si", ns)]
        sheets = ET.fromstring(workbook.read("xl/workbook.xml")).findall("s:sheets/s:sheet", ns)
        sheet = next((s for s in sheets if s.attrib["name"] == "g2_1"), None)
        if sheet is None:
            raise ValueError("OECD workbook is missing g2_1")
        relation_id = sheet.attrib["{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"]
        relations = ET.fromstring(workbook.read("xl/_rels/workbook.xml.rels"))
        target = next(r.attrib["Target"] for r in relations if r.attrib["Id"] == relation_id)
        sheet_path = target.lstrip("/") if target.startswith("/") else "xl/" + target
        rows = ET.fromstring(workbook.read(sheet_path)).findall("s:sheetData/s:row", ns)
        values = []
        for row in rows:
            cells = {}
            for cell in row.findall("s:c", ns):
                value = cell.find("s:v", ns)
                if value is not None:
                    cells[re.sub(r"\d", "", cell.attrib["r"])] = strings[int(value.text)] if cell.attrib.get("t") == "s" else value.text
            values.append(cells)
    if not any(normalize(str(row.get("A", ""))) == "Statutory corporate income tax rates, 2026" for row in values):
        raise ValueError("OECD workbook does not identify the 2026 rate series")
    rates = {}
    for cells in values:
        alpha3 = cells.get("A", "")
        if re.fullmatch(r"[A-Z]{3}", alpha3):
            if alpha3 not in crosswalk:
                raise ValueError(f"Unknown OECD alpha-3 code: {alpha3}")
            code = crosswalk[alpha3]
            if code in rates:
                raise ValueError(f"Duplicate OECD rate: {code}")
            rates[code] = float(cells["B"])
    if not rates:
        raise ValueError("No OECD rate cells found")
    return rates


def field_value(entry: dict, field: str):
    value = entry
    for part in field.split("."):
        value = value[part]
    return value


def apply_overrides(dataset: dict, overrides: list, report: dict) -> None:
    """Apply explicit per-rule exceptions before cross-checking and validation.

    A field/value pair can be scalar or parallel arrays, allowing one auditable
    entry to change both status and commencement. No other fields are writable.
    """
    if not isinstance(overrides, list):
        raise ValueError("overrides must be a list")
    report["overrides"] = []
    seen = set()
    pending = []
    for index, override in enumerate(overrides):
        context = f"overrides[{index}]"
        if not isinstance(override, dict) or set(override) != {"code", "rule", "field", "value", "reason", "source_url", "added_on"}:
            raise ValueError(f"{context}: expected code, rule, field, value, reason, source_url, added_on")
        code, rule = override["code"], override["rule"]
        if not isinstance(code, str) or code not in dataset["jurisdictions"]:
            raise ValueError(f"{context}: unknown code {code!r}")
        if rule not in RULES:
            raise ValueError(f"{context} {code}: unknown rule {rule!r}")
        fields = override["field"] if isinstance(override["field"], list) else [override["field"]]
        values = override["value"] if isinstance(override["field"], list) else [override["value"]]
        if not fields or not isinstance(values, list) or len(fields) != len(values):
            raise ValueError(f"{context} {code} {rule}: field/value arrays must be nonempty and have equal lengths")
        for field, value in zip(fields, values):
            if field not in ("status", "effective_from"):
                raise ValueError(f"{context} {code} {rule}: unknown field {field!r}")
            key = (code, rule, field)
            if key in seen:
                raise ValueError(f"{context}: duplicate override for {code} {rule} {field}")
            seen.add(key)
            if field == "status" and value not in ("enacted", "proposed", "none", "unknown"):
                raise ValueError(f"{context} {code} {rule}: invalid status {value!r}")
            if field == "effective_from" and value is not None:
                if not isinstance(value, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) is None:
                    raise ValueError(f"{context} {code} {rule}: invalid effective_from {value!r}")
                date.fromisoformat(value)
        if not isinstance(override["reason"], str) or not override["reason"].strip():
            raise ValueError(f"{context}: reason must be a nonempty string")
        source = override["source_url"]
        parsed = urlsplit(source) if isinstance(source, str) else None
        if parsed is None or parsed.scheme not in {"http", "https"} or not parsed.hostname or any(c.isspace() for c in source):
            raise ValueError(f"{context}: source_url must be an absolute HTTP(S) URL")
        parsed.port
        added = override["added_on"]
        if not isinstance(added, str) or re.fullmatch(r"\d{4}-\d{2}-\d{2}", added) is None:
            raise ValueError(f"{context}: added_on must be a YYYY-MM-DD date")
        date.fromisoformat(added)
        pending.append((override, fields, values))
    # Validate the entire layer before mutating any entry.
    for override, fields, values in pending:
        code, rule = override["code"], override["rule"]
        entry = dataset["jurisdictions"][code]
        changes = [{"field": field, "source_value": entry[rule][field], "value": value,
                    "applied": entry[rule][field] != value} for field, value in zip(fields, values)]
        no_longer_needed = not any(change["applied"] for change in changes)
        if no_longer_needed:
            print(f"override no longer needed: {code} {rule}")
        for change in changes:
            if change["applied"]:
                entry[rule][change["field"]] = change["value"]
                entry["notes"] += f"; OVERRIDE: {override['reason']} [{rule}.{change['field']}]"
                print(f"override applied: {code} {rule} {change['field']} = {json.dumps(change['value'])}")
        if not no_longer_needed and override["source_url"] not in entry["sources"]:
            entry["sources"].append(override["source_url"])
        report["overrides"].append({**override, "changes": changes, "no_longer_needed": no_longer_needed})


def cross_check(dataset: dict, drafts: list[dict]) -> list[dict]:
    comparisons = []
    seen = set()
    for draft in drafts:
        for code, original in draft["jurisdictions"].items():
            if code in seen:
                raise ValueError(f"Duplicate Source C jurisdiction: {code}")
            seen.add(code)
            if code not in dataset["jurisdictions"]:
                raise ValueError(f"Source C jurisdiction missing from tracker: {code}")
            current = dataset["jurisdictions"][code]
            differences = {}
            for field in FIELDS:
                actual, expected = field_value(current, field), field_value(original, field)
                if actual != expected:
                    differences[field] = {"generated": actual, "primary_source_draft": expected}
                    current["notes"] += f"; primary-source draft differs: {field}={json.dumps(expected, ensure_ascii=False)}"
            current["verified"] = not differences
            comparisons.append({"code": code, "verified": not differences, "differences": differences,
                                "generated": {f: field_value(current, f) for f in FIELDS},
                                "primary_source_draft": {f: field_value(original, f) for f in FIELDS}})
    if len(comparisons) != 40:
        raise ValueError(f"Expected 40 Source C jurisdictions, found {len(comparisons)}")
    return comparisons


def build_dataset(rows: list[list[str]], rates: dict, codes: set[str], csv_url: str,
                  retrieval_date: str, drafts: list[dict], report: dict, overrides: list | None = None) -> dict:
    iso = find_row(rows, "Territory ISO Code", exact=True)
    updates = find_row(rows, "Last update", exact=True)
    statuses = find_row(rows, "Status of enactment:Status")
    dates = {r: find_row(rows, PREFIXES[r] + (":Date" if r == "qdmtt" else ":Date entry into force")) for r in RULES}
    details = {r: find_row(rows, PREFIXES[r] if r == "qdmtt" else PREFIXES[r] + ":Other details", exact=r == "qdmtt") for r in RULES}
    qualified = {r: find_row(rows, PREFIXES[r] + ": qualified status for a transitional period?") for r in ("iir", "qdmtt")}
    dataset = {
        "as_of": csv_as_of(rows),
        "disclaimer": f"Jurisdiction defaults compiled from the PwC Pillar Two Country Tracker ({PAGE_URL}), retrieved {retrieval_date}, and OECD corporate tax statistics. Reproduced as publicly published factual data; this tool is not affiliated with or endorsed by PwC. Per-territory update dates vary and are recorded in each entry's notes. Starting-point values only — verify against current legislation before relying on them.",
        "jurisdictions": {},
    }
    report.update(skips=[], stale=[], irregular_cells=[])
    for column in range(1, len(rows[0])):
        name, code = normalize(rows[0][column]), normalize(iso[column])
        reason = ("reference column" if name in {"OECD Model Rules", "EU Directive"} else
                  "empty ISO code" if not code else "ISO code absent from bundled ISO list" if code not in codes else None)
        if reason:
            report["skips"].append({"territory": name, "code": code, "reason": reason})
            continue
        if code in dataset["jurisdictions"]:
            raise ValueError(f"Duplicate tracker ISO code: {code}")
        status, update = normalize(statuses[column]), normalize(updates[column])
        try:
            update_iso = english_date(update)
        except ValueError as exc:
            raise ValueError(f"{code} {name}: invalid Last update {updates[column]!r}") from exc
        notes = [f"PwC tracker last update for this territory: {update}", f"Status of enactment: {status}",
                 f"OECD transitional qualified status: IIR {normalize(qualified['iir'][column])}, QDMTT {normalize(qualified['qdmtt'][column])}"]
        notes.extend(f"{r.upper()} Other details: {normalize_details(details[r][column])}" for r in RULES)
        entry = {"statutory_cit_rate": rates.get(code)}
        for rule in RULES:
            raw = dates[rule][column]
            entry[rule], irregular = map_rule(raw, status, name, dates[rule][0])
            if irregular:
                notes.append(f"{rule.upper()} irregular date cell: {raw}")
                report["irregular_cells"].append({"code": code, "rule": rule, "raw": raw})
        notes.append("Rate: OECD 2026 combined statutory CIT" if code in rates else "rate unavailable")
        if update_iso < "2025-01-01":
            notes.insert(0, "STALE SOURCE ROW")
            report["stale"].append({"code": code, "territory": name, "last_update": update_iso})
        entry.update(notes="; ".join(notes), sources=[csv_url, PAGE_URL, WORKBOOK_URL], verified=False)
        dataset["jurisdictions"][code] = entry
    apply_overrides(dataset, [] if overrides is None else overrides, report)
    report["cross_check"] = cross_check(dataset, drafts)
    entries = list(dataset["jurisdictions"].values())
    report.update(territory_count=len(entries),
                  counts={r: {s: Counter(e[r]["status"] for e in entries)[s] for s in ("enacted", "proposed", "none", "unknown")} for r in RULES},
                  rate_null_codes=[c for c, e in dataset["jurisdictions"].items() if e["statutory_cit_rate"] is None],
                  verified_codes=[c for c, e in dataset["jurisdictions"].items() if e["verified"]],
                  mapping_table=MAPPING_TABLE)
    report["rate_null_count"] = len(report["rate_null_codes"])
    report["rate_available_count"] = len(entries) - report["rate_null_count"]
    report["stale_count"] = len(report["stale"])
    validate_jurisdiction_defaults(dataset)
    report["loader_validation"] = "passed"
    return dataset


def fetch(url: str) -> bytes:
    with urlopen(Request(url, headers={"User-Agent": "jurisdiction-defaults-reference-builder/1.0"}), timeout=60) as response:
        return response.read()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def markdown_report(report: dict) -> str:
    lines = ["# Jurisdiction defaults build report", "", "```json",
             json.dumps({k: v for k, v in report.items() if k not in {"cross_check", "mapping_table"}}, indent=2, ensure_ascii=False), "```", "",
             "## Mapping table", "", "| Raw date cell | Territory status | Rule status | Effective date |", "|---|---|---|---|"]
    lines.extend("| " + " | ".join(row) + " |" for row in report.get("mapping_table", []))
    lines += ["", "## Source C: all seven fields compared per jurisdiction", "",
              "Differences are generated PwC/OECD → primary-source draft. A match means all seven fields agree.", "",
              "| Code | Verified | Differences |", "|---|---|---|"]
    for comparison in report.get("cross_check", []):
        differences = "; ".join(f"{field}: {json.dumps(v['generated'], ensure_ascii=False)} → {json.dumps(v['primary_source_draft'], ensure_ascii=False)}" for field, v in comparison["differences"].items()) or "match (all seven fields)"
        lines.append(f"| {comparison['code']} | {str(comparison['verified']).lower()} | {differences} |")
    return "\n".join(lines) + "\n"


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(output_dir: Path, workbook: Path, draft_paths: list[Path], *, download=fetch,
        retrieval_date: str | None = None, overrides_path: Path | None = None,
        cached: bool = False, rebuild: bool = False) -> int:
    retrieval_date = retrieval_date or date.today().isoformat()
    report = {"retrieval_date": retrieval_date}
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        cache = output_dir / "accepted-source.csv"
        previous_path = output_dir / "report.json"
        previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.exists() else {}
        previous_build_ok = previous.get("build_exit_code", previous.get("exit_code")) == 0
        if cached:
            if not previous_build_ok or not cache.exists():
                raise ValueError("--cached requires a successful prior report and accepted-source.csv")
            url, raw = previous["csv_url"], cache.read_bytes()
            if digest(raw) != previous["content_sha256"]:
                raise ValueError("Cached CSV does not match its successful discovery report")
            report.update({k: previous[k] for k in ("csv_url", "discovery_pass", "strict_candidates", "loose_candidates", "loose_eligible_candidates") if k in previous})
            report.update(retrieval_date=previous["retrieval_date"], cached_source=True)
            retrieval_date = previous["retrieval_date"]
        else:
            url = discover(download(PAGE_URL).decode("utf-8-sig"), report)
            raw = download(url)
        rows = read_csv(raw)
        report.update(as_of=csv_as_of(rows), content_sha256=digest(raw), csv_shape=[len(rows), len(rows[0])])
        overrides_raw = overrides_path.read_bytes() if overrides_path is not None else b"[]"
        if not workbook.exists():
            if cached:
                raise ValueError("--cached requires the OECD workbook at --workbook")
            workbook.parent.mkdir(parents=True, exist_ok=True)
            workbook.write_bytes(download(WORKBOOK_URL))
        build_inputs = {"builder": digest(Path(__file__).read_bytes()), "overrides": digest(overrides_raw),
                        "workbook": digest(workbook.read_bytes()), "drafts": [digest(p.read_bytes()) for p in draft_paths]}
        report["build_inputs"] = build_inputs
        unchanged = (not rebuild and previous_build_ok and previous.get("build_inputs") == build_inputs
                     and cache.exists() and digest(cache.read_bytes()) == report["content_sha256"]
                     and csv_as_of(read_csv(cache.read_bytes())) == report["as_of"])
        if unchanged and report["discovery_pass"] != "last_known_fallback":
            discovery_keys = ("csv_url", "discovery_pass", "strict_candidates", "loose_candidates", "loose_eligible_candidates")
            if report["discovery_pass"] == "strict" and any(previous.get(k) != report.get(k) for k in discovery_keys):
                for key in discovery_keys:
                    previous.pop(key, None)
                previous.update({k: report[k] for k in discovery_keys if k in report})
                write_json(previous_path, previous)
                (output_dir / "report.md").write_text(markdown_report(previous), encoding="utf-8")
            notice = ("Loose discovery candidates: " + json.dumps(report["loose_candidates"]) +
                      f"; discovery fell back to loose match: {url}; " if report["discovery_pass"] == "loose" else "")
            print(notice + f"Unchanged: as_of={report['as_of']}, SHA-256={report['content_sha256']}; dataset not rewritten.")
            return 0
        if "loose_candidates" in report:
            print("Loose discovery candidates: " + json.dumps(report["loose_candidates"]))
        if report["discovery_pass"] == "loose":
            print(f"discovery fell back to loose match: {url}")
        codes = bundled_codes()
        iso_cache = output_dir / "iso3166-1.json"
        if cached and not iso_cache.exists():
            raise ValueError("--cached requires the cached ISO crosswalk")
        iso_raw = iso_cache.read_bytes() if iso_cache.exists() else download(ISO_URL)
        rates = workbook_rates(workbook, json.loads(iso_raw), codes)
        report.update(iso_crosswalk={"url": ISO_URL, "content_sha256": digest(iso_raw)},
                      workbook={"url": WORKBOOK_URL, "content_sha256": digest(workbook.read_bytes()), "rate_count": len(rates)},
                      source_c=[{"path": str(p), "content_sha256": digest(p.read_bytes())} for p in draft_paths])
        drafts = [json.loads(p.read_text(encoding="utf-8")) for p in draft_paths]
        dataset = build_dataset(rows, rates, codes, url, retrieval_date, drafts, report, json.loads(overrides_raw))
        report["exit_code"] = 1 if report["discovery_pass"] == "last_known_fallback" else 0
        if report["exit_code"]:
            report["warning"] = "Last-known URL fallback used; human review required. Accepted source cache was not updated."
        output = output_dir / "jurisdiction_defaults.json"
        write_json(output, dataset)
        load_jurisdiction_defaults(output)
        if not iso_cache.exists():
            iso_cache.write_bytes(iso_raw)
    except Exception as exc:
        report.update(error=str(exc), exit_code=1)
        print(str(exc))
    write_json(output_dir / "report.json", report)
    rendered = markdown_report(report)
    (output_dir / "report.md").write_text(rendered, encoding="utf-8")
    # Promote only after successful output validation and report writes.
    # A failure or last-known fallback must not poison change detection.
    if not report["exit_code"]:
        cache.write_bytes(raw)
    print(rendered)
    return report["exit_code"]


def publish_dataset(output_dir: Path, destination: Path, *,
                    allow_older: bool = False, allow_shrink: bool = False) -> int:
    """Guard the actual bundle replacement, including cached/no-op builds."""
    report_path = output_dir / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    # A publication refusal does not invalidate the successfully built cache.
    report["build_exit_code"] = report.get("build_exit_code", report["exit_code"])
    report.pop("error", None)
    publication = {"allow_older": allow_older, "allow_shrink": allow_shrink,
                   "older_override_used": False, "shrink_override_used": False}
    report["publication"] = publication
    try:
        source = output_dir / "jurisdiction_defaults.json"
        candidate = load_jurisdiction_defaults(source)
        current = load_jurisdiction_defaults(destination) if destination.exists() else None
        new_count = len(candidate["jurisdictions"])
        old_count = len(current["jurisdictions"]) if current is not None else 0
        older = current is not None and candidate["as_of"] < current["as_of"]
        # Integer arithmetic keeps an exactly 5% drop on the allowed side.
        shrink = new_count * 100 < old_count * 95
        publication.update(current_as_of=current["as_of"] if current else None,
                           candidate_as_of=candidate["as_of"], current_territory_count=old_count,
                           candidate_territory_count=new_count)
        errors = []
        if older and not allow_older:
            errors.append(f"Older as_of blocked: candidate {candidate['as_of']} precedes bundled {current['as_of']}; use --allow-older to override")
        if shrink and not allow_shrink:
            errors.append(f"Territory shrink blocked: candidate {new_count}, bundled {old_count}; drop exceeds 5%; use --allow-shrink to override")
        if errors:
            raise ValueError("; ".join(errors))
        publication.update(older_override_used=older and allow_older,
                           shrink_override_used=shrink and allow_shrink)
        if publication["older_override_used"]:
            print(f"WARNING: --allow-older used: bundled {current['as_of']} -> candidate {candidate['as_of']}")
        if publication["shrink_override_used"]:
            print(f"WARNING: --allow-shrink used: bundled {old_count} -> candidate {new_count}")
        payload = source.read_bytes()
        if not destination.exists() or destination.read_bytes() != payload:
            destination.write_bytes(payload)
            print(f"Published validated defaults to {destination}")
            publication["status"] = "published"
        else:
            publication["status"] = "unchanged"
        report["exit_code"] = 0
    except Exception as exc:
        report.update(error=str(exc), exit_code=1)
        publication["status"] = "blocked"
        print(str(exc))
    write_json(report_path, report)
    (output_dir / "report.md").write_text(markdown_report(report), encoding="utf-8")
    return report["exit_code"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/defaults-build")
    parser.add_argument("--workbook", type=Path, default=ROOT / "artifacts/defaults-research/rates.xlsx")
    parser.add_argument("--drafts", nargs="*", type=Path, default=[],
                        help="Optional primary-source draft files to cross-check against (none by default)")
    parser.add_argument("--overrides", type=Path, default=ROOT / "globe_opt/data/jurisdiction_defaults_overrides.json")
    parser.add_argument("--cached", action="store_true", help="Re-use the accepted CSV and ISO cache without network access")
    parser.add_argument("--rebuild", action="store_true", help="Rebuild even if source and build inputs are unchanged")
    parser.add_argument("--publish", action="store_true", help="Copy validated output to the bundled dataset after a successful build")
    parser.add_argument("--allow-older", action="store_true", help="Allow publishing an as_of earlier than the bundled dataset; record the override")
    parser.add_argument("--allow-shrink", action="store_true", help="Allow publishing a territory count drop greater than 5%; record the override")
    args = parser.parse_args()
    result = run(args.output_dir, args.workbook, args.drafts, overrides_path=args.overrides,
                 cached=args.cached, rebuild=args.rebuild)
    if result == 0 and args.publish:
        return publish_dataset(args.output_dir, ROOT / "globe_opt/data/jurisdiction_defaults.json",
                               allow_older=args.allow_older, allow_shrink=args.allow_shrink)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
