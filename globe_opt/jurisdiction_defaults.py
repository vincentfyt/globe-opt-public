"""Validated reference defaults, independent of optimization and ownership logic.

The bundled ISO 3166-1 alpha-2 identifiers (249 codes) are the valid
jurisdiction keys.
This module never fetches sources or reads the clock. Callers choose the date
and compose suggested entity IIR flags with their own ownership graph.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date
from importlib.resources import files
import json
import math
from os import PathLike
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlsplit


_DATA = files("globe_opt").joinpath("data")
_ISO_CODES = frozenset(json.loads(_DATA.joinpath("iso_jurisdiction_codes.json").read_text(encoding="utf-8")))
_RULES = ("iir", "utpr", "qdmtt")
_STATUSES = frozenset(("enacted", "proposed", "none", "unknown"))
_ENTRY_FIELDS = frozenset(("statutory_cit_rate", *_RULES, "notes", "sources", "verified"))


def _object(value: object, expected: set[str] | frozenset[str], field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    missing = expected - value.keys()
    if missing:
        raise ValueError(f"{field}.{sorted(missing)[0]} is required")
    extra = value.keys() - expected
    if extra:
        raise ValueError(f"{field}.{sorted(extra, key=str)[0]} is not a recognized field")
    return value


def _date(value: object, field: str) -> date:
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
        raise ValueError(f"{field} must be a valid YYYY-MM-DD date")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{field} must be a valid YYYY-MM-DD date") from exc


def _entry(code: str, value: object) -> dict[str, Any]:
    if not isinstance(code, str) or code not in _ISO_CODES:
        raise ValueError(f"jurisdictions.{code}: unknown ISO code (expected a bundled ISO alpha-2 code)")
    entry = _object(value, _ENTRY_FIELDS, code)
    rate = entry["statutory_cit_rate"]
    if rate is not None:
        try:
            valid = (not isinstance(rate, bool) and isinstance(rate, (int, float))
                     and math.isfinite(rate) and 0 <= rate <= 1)
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f"{code}.statutory_cit_rate must be a finite fraction in [0, 1] or null")
    for rule in _RULES:
        record = _object(entry[rule], {"status", "effective_from"}, f"{code}.{rule}")
        if not isinstance(record["status"], str) or record["status"] not in _STATUSES:
            raise ValueError(f"{code}.{rule}.status must be enacted, proposed, none, or unknown")
        if record["effective_from"] is not None:
            _date(record["effective_from"], f"{code}.{rule}.effective_from")
    if not isinstance(entry["notes"], str):
        raise ValueError(f"{code}.notes must be a string")
    if not isinstance(entry["sources"], list):
        raise ValueError(f"{code}.sources must be a list of URLs")
    for index, source in enumerate(entry["sources"]):
        try:
            parsed = urlsplit(source) if isinstance(source, str) else None
            valid = (parsed is not None and parsed.scheme in {"http", "https"}
                     and bool(parsed.hostname) and not any(character.isspace() for character in source))
            if valid:
                parsed.port  # Reject malformed numeric ports without fetching the URL.
        except ValueError:
            valid = False
        if not valid:
            raise ValueError(f"{code}.sources[{index}] must be an absolute HTTP(S) URL")
    if not isinstance(entry["verified"], bool):
        raise ValueError(f"{code}.verified must be a boolean")
    return entry


def validate_jurisdiction_defaults(value: object) -> dict[str, Any]:
    """Validate the complete schema and return an independent JSON-ready copy."""

    dataset = _object(value, {"as_of", "disclaimer", "jurisdictions"}, "dataset")
    _date(dataset["as_of"], "as_of")
    if not isinstance(dataset["disclaimer"], str):
        raise ValueError("disclaimer must be a string")
    if not isinstance(dataset["jurisdictions"], dict):
        raise ValueError("jurisdictions must be an object keyed by ISO code")
    for code, entry in dataset["jurisdictions"].items():
        _entry(code, entry)
    return deepcopy(dataset)


def load_jurisdiction_defaults(path: str | PathLike[str] | None = None) -> dict[str, Any]:
    """Read and validate the bundled defaults or a caller-supplied JSON file.

    No dataset cache is maintained here; an application may retain the result
    of one startup load. Source dates and limitations are recorded in the data.
    """

    resource = _DATA.joinpath("jurisdiction_defaults.json") if path is None else Path(path)
    return validate_jurisdiction_defaults(json.loads(resource.read_text(encoding="utf-8")))


def map_phi_defaults(entry: dict[str, Any], reference_date: str, *, code: str) -> dict[str, Any]:
    """Map a raw entry at an explicit date; code identifies validation/assumptions.

    reference_date is the group's fiscal-year start, resolved by the caller.
    This pure mapper never substitutes today for an omitted date.
    qdmtt and utpr_applies describe this jurisdiction's rules at the date.
    utpr_applies is not the group's backstop indicator: callers put it in the
    legacy /api/phi jurisdiction_flags[code].utpr_backstop input, and ownership
    analysis aggregates applicability over the submitted group footprint.
    iir_suggested is only a suggestion for entities' iir_qualified flags;
    no entity or group is changed.
    Unverified entries use the same rules and retain their verification marker.
    """

    reference = _date(reference_date, "reference_date")
    entry = _entry(code, entry)
    assumptions = []
    active = {}
    for rule in _RULES:
        record = entry[rule]
        enabled = record["status"] == "enacted"
        if enabled:
            effective = record["effective_from"]
            if effective is None:
                enabled = False
                assumptions.append(f"{code} {rule}: enacted, commencement date not set")
            else:
                enabled = _date(effective, f"{code}.{rule}.effective_from") <= reference
        active[rule] = enabled
    return {
        "qdmtt": active["qdmtt"],
        "utpr_applies": active["utpr"],
        "iir_suggested": active["iir"],
        "reference_date": reference_date,
        "assumptions": assumptions,
        "verified": entry["verified"],
    }
