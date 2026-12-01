"""Screen the Taxplorer public CbCR database for candidate group-years.

Data acquisition and descriptive statistics only: no instance generation and
no dependency on the model package. Reads the raw files under
data/taxplorer/raw/ (see data/taxplorer/README.md) and writes derived tables
plus a JSON summary under data/taxplorer/derived/.

Values come from taxplorer-data.csv. The CSV has no report-scope or
transparency-score column, so the score is joined from taxplorer-data.json
(same 2026-09-19 build, the file the site itself reads) on (company, year).
Per the Taxplorer methodology, the score is blank exactly when the report does
not cover the whole group, so "score present" is the whole-group test.

Run:  python scripts/taxplorer_screen.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "taxplorer" / "raw"
OUT = ROOT / "data" / "taxplorer" / "derived"

MONEY = [
    "total_revenues", "unrelated_revenues", "related_revenues", "profit_before_tax",
    "tax_paid", "tax_accrued", "employees", "tangible_assets", "stated_capital",
    "accumulated_earnings",
]
REQUIRED = ["profit_before_tax", "tax_accrued", "tangible_assets", "employees"]
SCORE_MIN = 60
MIN_NAMED = 5
MIN_COMPLETE_SHARE = 0.80
KEY = ["company", "year"]
QS = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Undisclosed values are empty cells; read them as NaN and never as 0.
    rows = pd.read_csv(
        RAW / "taxplorer-data.csv",
        dtype={c: str for c in ["company", "sector", "parent_country_code", "jur_code", "jur_name", "row_type"]},
        keep_default_na=False,
        na_values={c: [""] for c in MONEY},
    )
    rows["year"] = rows["year"].astype(int)
    doc = json.loads((RAW / "taxplorer-data.json").read_text(encoding="utf-8"))
    js = pd.DataFrame(doc["rows"], columns=doc["schema"])
    meta = (
        js.groupby(["mnc", "year"])
        .agg(
            transparency_score=("transparencyScore", "first"),
            disclosure_quality=("disclosureQuality", "first"),
            disclosure_type=("disclosureType", "first"),
            n_score_values=("transparencyScore", lambda s: s.nunique(dropna=False)),
        )
        .reset_index()
        .rename(columns={"mnc": "company"})
    )
    assert (meta["n_score_values"] == 1).all(), "transparency score varies within a group-year"
    return rows, meta.drop(columns="n_score_values")


def revenue(df: pd.DataFrame) -> pd.Series:
    """Total revenue, falling back to unrelated + related where only the split is given."""
    split = df[["unrelated_revenues", "related_revenues"]].sum(axis=1, min_count=1)
    return df["total_revenues"].fillna(split)


def quantiles(s: pd.Series) -> dict:
    s = s.dropna()
    if s.empty:
        return {"n": 0}
    out = {"n": int(s.size), "mean": float(s.mean()), "min": float(s.min())}
    out.update({f"p{int(q * 100):02d}": float(s.quantile(q)) for q in QS})
    out["max"] = float(s.max())
    return out


def describe(rows: pd.DataFrame, meta: pd.DataFrame) -> dict:
    empty = {c: int(rows[c].isna().sum()) for c in MONEY}
    zero = {c: int((rows[c] == 0).sum()) for c in MONEY}
    return {
        "columns": list(rows.columns),
        "n_rows": int(len(rows)),
        "row_type_counts": rows["row_type"].value_counts().to_dict(),
        "years": [int(rows["year"].min()), int(rows["year"].max())],
        "n_groups": int(rows["company"].nunique()),
        "n_group_years": int(rows[KEY].drop_duplicates().shape[0]),
        "n_jur_codes_country_rows": int(rows.loc[rows["row_type"] == "country", "jur_code"].nunique()),
        "empty_cells": empty,
        "zero_cells": zero,
        "parent_code_anomalies": sorted(
            set(rows.loc[~rows["parent_country_code"].str.fullmatch(r"[A-Z]{3}"), "parent_country_code"])
        ),
        "duplicate_company_year_jur_country_rows": int(
            rows[rows["row_type"] == "country"].duplicated(KEY + ["jur_code"]).sum()
        ),
        "other_codes": rows.loc[rows["row_type"] == "other", "jur_code"].value_counts().to_dict(),
        "score_present_group_years": int(meta["transparency_score"].notna().sum()),
        "disclosure_type_group_years": meta["disclosure_type"].value_counts().to_dict(),
    }


def group_year_table(rows: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    df = rows[rows["row_type"] != "adjustment"].copy()  # eliminations are not jurisdictions and not additive
    df["rev"] = revenue(df)
    df["abs_pbt"] = df["profit_before_tax"].abs()
    df["is_other"] = df["row_type"] == "other"
    df["complete"] = df[REQUIRED].notna().all(axis=1)

    def share_other(col: str) -> pd.Series:
        tot = df.groupby(KEY)[col].sum(min_count=1)
        oth = df[df["is_other"]].groupby(KEY)[col].sum(min_count=1).reindex(tot.index).fillna(0.0)
        return (oth / tot.where(tot > 0)).rename(f"other_share_{col}")

    named = df[~df["is_other"]]
    gy = meta.set_index(KEY)
    gy = gy.join(df.groupby(KEY).size().rename("n_rows_ex_adjustment"))
    gy = gy.join(df[df["is_other"]].groupby(KEY).size().rename("n_other_rows")).fillna({"n_other_rows": 0})
    gy = gy.join(named.groupby(KEY).size().rename("n_named_rows"))
    gy = gy.join(named.groupby(KEY)["jur_code"].nunique().rename("n_named_jur"))
    gy = gy.join(named.groupby(KEY)["complete"].mean().rename("complete_share"))
    for col, name in [("rev", "revenue"), ("employees", "employees"), ("abs_pbt", "abs_pbt"), ("tangible_assets", "tangible_assets")]:
        gy = gy.join(share_other(col).rename(f"other_share_{name}"))
    gy[["n_named_rows", "n_named_jur"]] = gy[["n_named_rows", "n_named_jur"]].fillna(0).astype(int)
    gy["n_other_rows"] = gy["n_other_rows"].astype(int)

    gy["s1_whole_group"] = gy["transparency_score"].notna()
    gy["s2_score"] = gy["s1_whole_group"] & (gy["transparency_score"] >= SCORE_MIN)
    gy["s3_has_named"] = gy["s2_score"] & (gy["n_named_rows"] > 0)
    gy["s4_min_named"] = gy["s3_has_named"] & (gy["n_named_jur"] >= MIN_NAMED)
    gy["s5_complete"] = gy["s4_min_named"] & (gy["complete_share"] >= MIN_COMPLETE_SHARE)
    return gy.reset_index()


def funnel(rows: pd.DataFrame, gy: pd.DataFrame) -> pd.DataFrame:
    steps = [
        ("0 all group-years", pd.Series(True, index=gy.index)),
        ("1 whole-group scope (transparency score present)", gy["s1_whole_group"]),
        (f"2 transparency score >= {SCORE_MIN}", gy["s2_score"]),
        ("3 drop OTHER_* aggregate rows (and adjustment rows)", gy["s3_has_named"]),
        (f"4 named jurisdictions >= {MIN_NAMED}", gy["s4_min_named"]),
        (f"5 rows with PBT, tax accrued, tangible assets, employees all present >= {MIN_COMPLETE_SHARE:.0%}", gy["s5_complete"]),
    ]
    out = []
    for i, (label, mask) in enumerate(steps):
        keep = gy.loc[mask, KEY]
        r = rows.merge(keep, on=KEY)
        if i >= 3:
            r = r[r["row_type"] == "country"]
        out.append({
            "step": label,
            "group_years": int(mask.sum()),
            "groups": int(gy.loc[mask, "company"].nunique()),
            "rows": int(len(r)),
            "dropped_group_years": None if i == 0 else int(out[-1]["group_years"] - mask.sum()),
        })
    return pd.DataFrame(out)


def etr_bins(etr: pd.Series) -> dict:
    bins = {
        "<0": etr < 0,
        "=0": etr == 0,
        "(0,0.15)": (etr > 0) & (etr < 0.15),
        "[0.15,0.25)": (etr >= 0.15) & (etr < 0.25),
        "[0.25,0.50)": (etr >= 0.25) & (etr < 0.50),
        "[0.50,1.00]": (etr >= 0.50) & (etr <= 1.0),
        ">1": etr > 1.0,
    }
    n = len(etr)
    return {k: {"n": int(m.sum()), "share": float(m.sum() / n) if n else None} for k, m in bins.items()}


def post_screen(rows: pd.DataFrame, gy: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    cand = gy[gy["s5_complete"]]
    r = rows.merge(cand[KEY], on=KEY)
    r = r[r["row_type"] == "country"].copy()

    both = r.dropna(subset=["profit_before_tax", "tax_accrued"]).copy()
    both["etr"] = both["tax_accrued"] / both["profit_before_tax"]
    pos, neg = both[both["profit_before_tax"] > 0], both[both["profit_before_tax"] < 0]

    pbt = r.dropna(subset=["profit_before_tax"])
    loss_by_gy = pbt.assign(loss=pbt["profit_before_tax"] < 0).groupby(KEY)["loss"].agg(["mean", "any"])

    summary = {
        "group_years": int(len(cand)),
        "groups": int(cand["company"].nunique()),
        "groups_by_n_years": cand.groupby("company").size().value_counts().sort_index().to_dict(),
        "named_jur_per_group_year": quantiles(cand["n_named_jur"].astype(float)),
        "named_rows": int(len(r)),
        "complete_rows": int(r[REQUIRED].notna().all(axis=1).sum()),
        "etr_positive_pbt": {
            "quantiles": quantiles(pos["etr"]),
            "bins": etr_bins(pos["etr"]),
            "pbt_weighted": float(pos["tax_accrued"].sum() / pos["profit_before_tax"].sum()),
        },
        "etr_negative_pbt": {
            "quantiles": quantiles(neg["etr"]),
            "tax_accrued_sign": {
                "positive": int((neg["tax_accrued"] > 0).sum()),
                "zero": int((neg["tax_accrued"] == 0).sum()),
                "negative": int((neg["tax_accrued"] < 0).sum()),
            },
        },
        "zero_pbt_rows_with_tax": int((both["profit_before_tax"] == 0).sum()),
        "rows_pbt_missing": int(r["profit_before_tax"].isna().sum()),
        "rows_tax_accrued_missing": int(r["tax_accrued"].isna().sum()),
        "loss_rows": {
            "n_rows_with_pbt": int(len(pbt)),
            "n_negative": int((pbt["profit_before_tax"] < 0).sum()),
            "n_zero": int((pbt["profit_before_tax"] == 0).sum()),
            "share_negative": float((pbt["profit_before_tax"] < 0).mean()),
            "group_years_with_any_loss_row": int(loss_by_gy["any"].sum()),
            "loss_row_share_per_group_year": quantiles(loss_by_gy["mean"]),
            "sum_losses_over_sum_profits": float(
                -pbt.loc[pbt["profit_before_tax"] < 0, "profit_before_tax"].sum()
                / pbt.loc[pbt["profit_before_tax"] > 0, "profit_before_tax"].sum()
            ),
        },
        "years": cand["year"].value_counts().sort_index().to_dict(),
        "years_all_group_years": gy["year"].value_counts().sort_index().to_dict(),
        "disclosure_type": cand["disclosure_type"].value_counts().to_dict(),
        "sector": cand["sector"].value_counts().to_dict() if "sector" in cand else None,
    }
    return summary, r


def code_match(rows: pd.DataFrame, cand_rows: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    cw = pd.read_csv(OUT / "iso3_iso2_crosswalk.csv", dtype=str, keep_default_na=False)
    iso2 = dict(zip(cw["iso3"], cw["iso2"]))
    site = set(re.findall(r'code:\s*"([A-Z]{2})"', (ROOT / "site" / "jurisdictions.js").read_text(encoding="utf-8")))
    defaults_doc = json.loads((ROOT / "globe_opt" / "data" / "jurisdiction_defaults.json").read_text(encoding="utf-8"))
    defaults = set(defaults_doc["jurisdictions"])

    country = rows[rows["row_type"] == "country"]
    tbl = (
        country.groupby("jur_code")
        .agg(jur_name=("jur_name", "first"), n_rows=("jur_code", "size"))
        .join(cand_rows.groupby("jur_code").size().rename("n_rows_candidates"))
        .fillna({"n_rows_candidates": 0})
        .reset_index()
    )
    tbl["n_rows_candidates"] = tbl["n_rows_candidates"].astype(int)
    tbl["iso2"] = tbl["jur_code"].map(iso2).fillna("")
    tbl["in_site_jurisdictions"] = tbl["iso2"].isin(site)
    tbl["in_jurisdiction_defaults"] = tbl["iso2"].isin(defaults)

    def bad(mask: pd.Series) -> list[dict]:
        return tbl.loc[mask, ["jur_code", "jur_name", "iso2", "n_rows", "n_rows_candidates"]].to_dict("records")

    used2 = set(tbl["iso2"]) - {""}
    summary = {
        "site_codes": len(site),
        "defaults_codes": len(defaults),
        "taxplorer_country_codes": int(len(tbl)),
        "taxplorer_codes_without_iso2": bad(tbl["iso2"] == ""),
        "not_in_site_jurisdictions": bad(~tbl["in_site_jurisdictions"]),
        "not_in_jurisdiction_defaults": bad(~tbl["in_jurisdiction_defaults"]),
        "defaults_minus_site": sorted(defaults - site),
        "site_codes_absent_from_taxplorer": len(site - used2),
        "defaults_codes_absent_from_taxplorer": sorted(defaults - used2),
        "candidate_codes": int((tbl["n_rows_candidates"] > 0).sum()),
        "candidate_codes_not_in_defaults": int(((tbl["n_rows_candidates"] > 0) & ~tbl["in_jurisdiction_defaults"]).sum()),
        "candidate_rows_not_in_defaults": int(tbl.loc[~tbl["in_jurisdiction_defaults"], "n_rows_candidates"].sum()),
        "candidate_rows_not_in_site": int(tbl.loc[~tbl["in_site_jurisdictions"], "n_rows_candidates"].sum()),
    }
    return summary, tbl


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows, meta = load()
    meta = meta.merge(rows[KEY + ["sector"]].drop_duplicates(KEY), on=KEY, how="left")
    desc = describe(rows, meta)
    gy = group_year_table(rows, meta)
    fun = funnel(rows, gy)

    s2 = gy[gy["s2_score"]]
    other_loss = {
        "group_years_at_step2": int(len(s2)),
        "group_years_with_other_rows": int((s2["n_other_rows"] > 0).sum()),
        "other_rows_dropped": int(s2["n_other_rows"].sum()),
        **{
            f"share_{m}": quantiles(s2[f"other_share_{m}"])
            for m in ["revenue", "employees", "abs_pbt", "tangible_assets"]
        },
        "share_revenue_gt": {
            str(t): int((s2["other_share_revenue"] > t).sum()) for t in [0, 0.05, 0.10, 0.25]
        },
    }
    s4 = gy[gy["s4_min_named"]]
    s4_rows = rows.merge(s4[KEY], on=KEY)
    s4_rows = s4_rows[s4_rows["row_type"] == "country"]
    field_presence = {c: float(s4_rows[c].notna().mean()) for c in REQUIRED}

    # Diagnostics: how binding are steps 2 and 5 (reported only, not applied).
    s1 = gy[gy["s1_whole_group"]]
    score_bands = pd.cut(s1["transparency_score"], [-0.1, 19.5, 39.5, 59.5, 79.5, 100], labels=["0-19", "20-39", "40-59", "60-79", "80-100"])
    step5_without = {}
    for c in REQUIRED:
        req = [x for x in REQUIRED if x != c]
        share = s4_rows.assign(ok=s4_rows[req].notna().all(axis=1)).groupby(KEY)["ok"].mean()
        step5_without[c] = int((share >= MIN_COMPLETE_SHARE).sum())
    dup = rows[(rows["row_type"] == "country") & rows.duplicated(KEY + ["jur_code"], keep=False)]
    diagnostics = {
        "step1_score_bands": score_bands.value_counts().sort_index().to_dict(),
        "step5_pass_if_field_not_required": step5_without,
        "duplicate_country_rows": dup[KEY + ["jur_code"]].drop_duplicates().to_dict("records"),
        "duplicate_rows_in_candidates": int(len(dup.merge(gy.loc[gy["s5_complete"], KEY], on=KEY))),
    }

    post, cand_rows = post_screen(rows, gy)
    codes, code_tbl = code_match(rows, cand_rows)

    summary = {
        "describe": desc,
        "funnel": fun.to_dict("records"),
        "step3_other_loss": other_loss,
        "step4_field_presence_in_named_rows": field_presence,
        "diagnostics": diagnostics,
        "post_screen": post,
        "codes": codes,
    }
    gy.to_csv(OUT / "group_years.csv", index=False)
    fun.to_csv(OUT / "screening_funnel.csv", index=False)
    cand_rows.to_csv(OUT / "candidate_rows.csv", index=False)
    code_tbl.to_csv(OUT / "jurisdiction_code_match.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(fun.to_string(index=False))


if __name__ == "__main__":
    main()
