"""Build GlobeProblem instances from the screened Taxplorer candidate group-years.

Reads data/taxplorer/derived/candidate_rows.csv (224 group-years that passed
scripts/taxplorer_screen.py) and writes one solver-ready JSON per group-year
plus a summary CSV under data/taxplorer/instances/theta_<theta>/.

Jurisdiction classes (by profit_before_tax):
  profitable (> 0)  -- decision jurisdictions:
      tau       = statutory_cit_rate (OECD 2026) from globe_opt/data/jurisdiction_defaults.json
      ETR       = tax_accrued / profit_before_tax, clipped to [0, 1]
      D         = I_initial * max(0, 1 - ETR/tau)   (computed here; etr_initial is not used)
      I_initial = profit_before_tax;  box = I_initial * [1 - theta, 1 + theta]
      S         = c_t * tangible_assets + payroll term chosen by --payroll-mode (below)
      phi       = globe_opt.ownership on a star graph (UPE -> every jurisdiction, 100%),
                  with IIR/UTPR/QDMTT flags from the PwC tracker defaults
                  (globe_opt.jurisdiction_defaults.map_phi_defaults) at --reference-date
  non-profitable (<= 0) -- kept but fixed: tau = D = S = phi = 0, box [0, 0], I_initial = 0.
      Raw PBT and tax accrued go to metadata; summed tax accrued is metadata.C_constant,
      to be added to the solver's covered tax when reporting.

--payroll-mode selects the payroll term of S:
  assets-only  payroll term 0, so S = c_t * tangible_assets.
  cost-proxy   payroll term c_p * employees * wage_proxy, where the group-year
               wage proxy is (sum revenue - sum PBT) / sum employees * wage_share
               over the group-year's named rows that have all three values.
               This proxy is high (it counts intra-group revenue and every
               non-payroll cost); it is kept for comparison.
  external     reserved for industry/country wage data; not implemented yet.
The wage proxy is computed and recorded in metadata in every mode.

Money unit: solver-facing amounts (S, D, I_min, I_max, I_initial, I_total and
metadata.C_constant) are in units of --money-unit EUR (default 1e6, i.e. EUR
millions). The model is homogeneous in money, so this changes no solution, but
globe_opt's absolute audit/HiGHS tolerances are not scale-invariant: in raw EUR
two instances fail (one MILP reported "infeasible", one vartheta audit gap of
3.6e-8), while all instances solve in EUR thousands or millions. Raw
per-row values in metadata stay in EUR.

Rows are dropped (and counted) when: PBT is missing; tau is missing (code absent
from the defaults dataset, or its statutory rate is null); a profitable row has no
tax_accrued (ETR undefined). After dropping, a group-year needs >= --min-profitable
distinct profitable jurisdictions, otherwise it is dropped as a whole.

Run:  python scripts/build_taxplorer_instances.py --theta 0.2 --payroll-mode assets-only
      (writes data/taxplorer/instances/theta_0.2_assets_only/; cost-proxy keeps the
      original theta_<theta>/ directory name)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from globe_opt.jurisdiction_defaults import load_jurisdiction_defaults, map_phi_defaults  # noqa: E402
from globe_opt.model import T_MIN, GlobeProblem, Jurisdiction  # noqa: E402
from globe_opt.ownership import (  # noqa: E402
    OwnershipEdge, OwnershipEntity, OwnershipGroupFlags, OwnershipJurisdictionFlags,
    OwnershipProblem, analyze_ownership,
)

DERIVED = ROOT / "data" / "taxplorer" / "derived"
OUT_ROOT = ROOT / "data" / "taxplorer" / "instances"
MONEY = [
    "total_revenues", "unrelated_revenues", "related_revenues", "profit_before_tax",
    "tax_paid", "tax_accrued", "employees", "tangible_assets", "stated_capital",
    "accumulated_earnings",
]
KEY = ["company", "year"]
SCHEMA = "taxplorer-globe-instance/1"

# parent_country_code is blank for this group-year in the source (SCREENING_REPORT §1).
# Allianz SE is headquartered in Munich.
MANUAL_PARENT = {"ALLIANZ": "DEU"}

PAYROLL_MODES = ("assets-only", "cost-proxy", "external")


def default_out_dir(theta: float, payroll_mode: str) -> Path:
    suffix = "" if payroll_mode == "cost-proxy" else "_" + payroll_mode.replace("-", "_")
    return OUT_ROOT / f"theta_{theta:g}{suffix}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--theta", type=float, required=True,
                   help="relative half-width of each profitable box, 0 <= theta <= 1")
    p.add_argument("--payroll-mode", choices=PAYROLL_MODES, required=True,
                   help="payroll term of S: assets-only (none), cost-proxy (group wage proxy), "
                        "external (not implemented yet)")
    p.add_argument("--reference-date", default="2026-01-01",
                   help="fiscal-year start used to map PwC tracker IIR/UTPR/QDMTT status to flags "
                        "(default 2026-01-01, the same regime year as the OECD 2026 rates)")
    p.add_argument("--wage-share", type=float, default=0.6,
                   help="share of per-employee cost treated as payroll (default 0.6)")
    p.add_argument("--tangible-rate", type=float, default=0.05, help="SBIE tangible-asset rate")
    p.add_argument("--payroll-rate", type=float, default=0.05, help="SBIE payroll rate")
    p.add_argument("--t-min", type=float, default=T_MIN, help="GloBE minimum rate")
    p.add_argument("--money-unit", type=float, default=1e6,
                   help="EUR per model money unit for solver-facing amounts (default 1e6)")
    p.add_argument("--min-profitable", type=int, default=5,
                   help="minimum distinct profitable jurisdictions after dropping rows")
    p.add_argument("--out", type=Path, default=None,
                   help="output directory (default data/taxplorer/instances/theta_<theta>[_<mode>], "
                        "no suffix for cost-proxy)")
    args = p.parse_args(argv)
    if args.payroll_mode == "external":
        p.error("--payroll-mode external is not implemented yet: it is reserved for industry- or "
                "country-level wage-per-employee data; use assets-only or cost-proxy")
    if not (math.isfinite(args.theta) and 0.0 <= args.theta <= 1.0):
        p.error("--theta must satisfy 0 <= theta <= 1 (I_min must stay >= 0)")
    if not (math.isfinite(args.money_unit) and args.money_unit > 0.0):
        p.error("--money-unit must be a positive number")
    return args


def load_rows() -> pd.DataFrame:
    # Undisclosed values are empty cells; read them as NaN and never as 0.
    rows = pd.read_csv(
        DERIVED / "candidate_rows.csv",
        dtype={c: str for c in ["company", "sector", "parent_country_code", "jur_code", "jur_name", "row_type"]},
        keep_default_na=False,
        na_values={c: [""] for c in MONEY},
    )
    rows["year"] = rows["year"].astype(int)
    split = rows[["unrelated_revenues", "related_revenues"]].sum(axis=1, min_count=1)
    rows["revenue"] = rows["total_revenues"].fillna(split)  # Taxplorer's own fallback rule
    return rows


def num(value: object) -> float | None:
    """JSON-safe float: NaN becomes None."""
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) else value


def slug(company: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "_", company.upper()).strip("_")


def wage_proxy(g: pd.DataFrame, wage_share: float) -> dict:
    used = g.dropna(subset=["revenue", "profit_before_tax", "employees"])
    revenue, pbt, employees = (float(used[c].sum()) for c in ("revenue", "profit_before_tax", "employees"))
    cost = revenue - pbt
    valid = employees > 0.0 and cost > 0.0
    return {
        "value": cost / employees * wage_share if valid else None,
        "cost_per_employee": cost / employees if valid else None,
        "wage_share": wage_share,
        "revenue_sum": revenue,
        "pbt_sum": pbt,
        "employees_sum": employees,
        "n_rows_used": int(len(used)),
        "n_rows_total": int(len(g)),
    }


def phi_for(parent2: str, profitable: list[str], footprint: list[str], defaults: dict, ref: str) -> tuple[dict, dict]:
    """Star ownership graph: UPE in parent2 owns 100% of one entity per footprint code.

    The UPE entity itself is the LTCE of its own jurisdiction, so IIR coverage is
    0 there (an IIR never reaches the UPE's own income); every other profitable
    jurisdiction is fully covered iff the parent applies a qualified IIR.
    """
    flags, mapped = {}, {}
    for code in dict.fromkeys([parent2, *footprint]):
        if code in defaults:
            m = map_phi_defaults(defaults[code], ref, code=code)
            mapped[code] = m
            flags[code] = OwnershipJurisdictionFlags(qdmtt=m["qdmtt"], utpr_backstop=m["utpr_applies"])
    parent_iir = mapped.get(parent2, {}).get("iir_suggested", False)
    entities = [OwnershipEntity("UPE", parent2, iir_qualified=parent_iir, is_ltce=parent2 in profitable)]
    edges = []
    for code in dict.fromkeys(footprint):
        if code == parent2:
            continue
        entities.append(OwnershipEntity(code, code, iir_qualified=False, is_ltce=code in profitable))
        edges.append(OwnershipEdge("UPE", code, 1.0))
    analysis = analyze_ownership(OwnershipProblem(tuple(entities), tuple(edges), OwnershipGroupFlags(False), flags))
    utpr_group = any(flags.get(c, OwnershipJurisdictionFlags()).utpr_backstop for c in {parent2, *footprint})
    per_code = {}
    for code in profitable:
        cov = analysis.jurisdictions[code]
        f = flags.get(code, OwnershipJurisdictionFlags())
        per_code[code] = {"phi": cov.phi_true, "A": cov.A_true, "qdmtt": f.qdmtt, "utpr_group": utpr_group}
    group = {"parent_iir": parent_iir, "utpr_group": utpr_group, "sbs_group": False,
             "assumptions": sorted({a for m in mapped.values() for a in m["assumptions"]})}
    return per_code, group


def build_group_year(company: str, year: int, g: pd.DataFrame, ctx: dict) -> dict:
    args, defaults, iso2 = ctx["args"], ctx["defaults"], ctx["iso2"]
    parent3 = g["parent_country_code"].iloc[0]
    parent_source = "data"
    if parent3 not in iso2:
        parent3, parent_source = MANUAL_PARENT[company], f"manual: blank in source, {MANUAL_PARENT[company]} assigned"
    parent2 = iso2[parent3]

    wp = wage_proxy(g, args.wage_share)
    kept, dropped = [], []
    for row in g.itertuples(index=False):
        code2 = iso2[row.jur_code]
        entry = defaults.get(code2)
        tau = None if entry is None else entry["statutory_cit_rate"]
        base = {"jur_code": row.jur_code, "iso2": code2, "jur_name": row.jur_name,
                "profit_before_tax": num(row.profit_before_tax), "tax_accrued": num(row.tax_accrued)}
        if math.isnan(row.profit_before_tax):
            dropped.append({**base, "reason": "pbt_missing"})
        elif tau is None:
            dropped.append({**base, "reason": "tau_missing_not_in_defaults" if entry is None else "tau_missing_null_rate",
                            "class": "profitable" if row.profit_before_tax > 0 else "nonprofit"})
        elif row.profit_before_tax > 0 and math.isnan(row.tax_accrued):
            dropped.append({**base, "reason": "tax_accrued_missing_profitable"})
        else:
            kept.append((row, code2, float(tau), base))

    profitable_codes = [c for r, c, _, _ in kept if r.profit_before_tax > 0]
    n_profitable = len(set(profitable_codes))
    n_prof_tau_only = len({iso2[r.jur_code] for r in g.itertuples(index=False)
                           if r.profit_before_tax > 0 and defaults.get(iso2[r.jur_code], {}).get("statutory_cit_rate") is not None})
    n_prof_raw = int(g.loc[g["profit_before_tax"] > 0, "jur_code"].nunique())
    status = {"company": company, "year": year, "n_rows": len(g),
              "n_profitable_before_any_drop": n_prof_raw,
              "n_profitable_after_tau_drop_only": n_prof_tau_only,
              "n_profitable_after_all_drops": n_profitable}
    if n_profitable < args.min_profitable:
        status["kept"] = False
        # The screen counted all named jurisdictions; here only profitable ones count.
        status["drop_reason"] = ("lt_min_profitable_before_any_drop" if n_prof_raw < args.min_profitable
                                 else "tau_missing" if n_prof_tau_only < args.min_profitable
                                 else "tax_accrued_missing_profitable")
        return {"status": status}

    footprint = [iso2[c] for c in g["jur_code"]]
    phis, phi_group = phi_for(parent2, profitable_codes, footprint, defaults, args.reference_date)

    jurisdictions, meta_rows = [], []
    counts = {"etr_clipped_high": 0, "etr_clipped_low": 0, "etr_above_tau_D0": 0, "tau_zero_D0": 0,
              "S_tangible_missing": 0, "S_employees_missing": 0, "S_wage_proxy_missing": 0,
              "nonprofit_tax_missing": 0, "nonprofit_zero_pbt": 0}
    c_constant = 0.0
    nonprofit_loss = 0.0
    for row, code2, tau, base in kept:
        if row.profit_before_tax > 0:
            income = float(row.profit_before_tax)
            etr_raw = float(row.tax_accrued) / income
            etr = min(1.0, max(0.0, etr_raw))
            flag = "clipped_high" if etr_raw > 1.0 else "clipped_low" if etr_raw < 0.0 else None
            if flag:
                counts[f"etr_{flag}"] += 1
            if tau == 0.0:
                D, d_rule = 0.0, "tau_zero"  # C = 0 for every D; the offset is unidentified
                counts["tau_zero_D0"] += 1
            else:
                D = income * max(0.0, 1.0 - etr / tau)
                d_rule = "etr_ge_tau" if etr >= tau else "formula"
                if etr >= tau and flag != "clipped_high":
                    counts["etr_above_tau_D0"] += 1
            ta = 0.0 if math.isnan(row.tangible_assets) else max(0.0, float(row.tangible_assets))
            emp = 0.0 if math.isnan(row.employees) else max(0.0, float(row.employees))
            counts["S_tangible_missing"] += math.isnan(row.tangible_assets)
            s_tangible = args.tangible_rate * ta
            if args.payroll_mode == "cost-proxy":
                counts["S_employees_missing"] += math.isnan(row.employees)
                counts["S_wage_proxy_missing"] += wp["value"] is None
                s_payroll = args.payroll_rate * emp * (wp["value"] or 0.0)
            else:  # assets-only; "external" is rejected in parse_args
                s_payroll = 0.0
            ph = phis[code2]
            unit = args.money_unit
            jurisdictions.append({
                "name": code2, "tau": tau, "S": (s_tangible + s_payroll) / unit, "D": D / unit, "phi": ph["phi"],
                "I_min": income * (1.0 - args.theta) / unit, "I_max": income * (1.0 + args.theta) / unit,
                "I_initial": income / unit,
            })
            meta_rows.append({**base, "class": "profitable", "etr_raw": etr_raw, "etr_used": etr,
                              "etr_flag": flag, "D_rule": d_rule, "D_eur": D,
                              "tangible_assets": num(row.tangible_assets), "employees": num(row.employees),
                              "S_tangible": s_tangible, "S_payroll": s_payroll,
                              "phi_A": ph["A"], "phi_qdmtt": ph["qdmtt"], "phi_utpr_group": ph["utpr_group"]})
        else:
            tax = 0.0 if math.isnan(row.tax_accrued) else float(row.tax_accrued)
            counts["nonprofit_tax_missing"] += math.isnan(row.tax_accrued)
            counts["nonprofit_zero_pbt"] += row.profit_before_tax == 0
            c_constant += tax
            nonprofit_loss += float(row.profit_before_tax)
            jurisdictions.append({"name": code2, "tau": 0.0, "S": 0.0, "D": 0.0, "phi": 0.0,
                                  "I_min": 0.0, "I_max": 0.0, "I_initial": 0.0})
            meta_rows.append({**base, "class": "nonprofit", "tau_statutory": tau})

    I_total = math.fsum(j["I_initial"] for j in jurisdictions)
    instance_id = f"{slug(company)}_{year}"
    drop_counts = pd.Series([d["reason"] for d in dropped], dtype=object).value_counts().to_dict()
    instance = {
        "schema": SCHEMA,
        "jurisdictions": jurisdictions,
        "I_total": I_total,
        "t_min": args.t_min,
        "fiscal_year_start": args.reference_date,
        "metadata": {
            "instance_id": instance_id, "company": company, "data_year": year,
            "sector": g["sector"].iloc[0], "parent_iso3": parent3, "parent_iso2": parent2,
            "parent_source": parent_source,
            "money_unit_eur": args.money_unit,
            "params": {"theta": args.theta, "reference_date": args.reference_date, "money_unit_eur": args.money_unit,
                       "payroll_mode": args.payroll_mode,
                       "tangible_rate": args.tangible_rate, "payroll_rate": args.payroll_rate,
                       "wage_share": args.wage_share, "min_profitable": args.min_profitable},
            "wage_proxy": wp | {"used_in_S": args.payroll_mode == "cost-proxy"},
            "phi_group": phi_group,
            "C_constant": c_constant / args.money_unit,
            "C_constant_eur": c_constant,
            "C_constant_note": "sum of tax_accrued over kept non-profitable jurisdictions (missing -> 0); "
                               "C_constant is in model money units: add it to the solver's covered tax C",
            "nonprofit_loss_total_eur": nonprofit_loss,
            "units_note": "jurisdictions[*] S/D/I_* and I_total are in model money units (money_unit_eur EUR); "
                          "metadata per-row values, wage_proxy and *_eur fields are raw EUR",
            "counts": {**counts, **{f"dropped_{k}": int(v) for k, v in drop_counts.items()}},
            "jurisdictions": meta_rows,
            "dropped_rows": dropped,
            "sources": {"rows": "data/taxplorer/derived/candidate_rows.csv",
                        "defaults": "globe_opt/data/jurisdiction_defaults.json",
                        "defaults_as_of": ctx["defaults_as_of"]},
        },
    }
    # Construction check: the exact path the API and solvers use.
    GlobeProblem(tuple(Jurisdiction.from_mapping(j) for j in jurisdictions), I_total, args.t_min,
                 args.reference_date)

    n_nonprofit = sum(m["class"] == "nonprofit" for m in meta_rows)
    tau_dropped = [d for d in dropped if d["reason"].startswith("tau_missing")]
    status.update({"kept": True, "drop_reason": None})
    summary = {
        "instance_id": instance_id, "company": company, "year": year, "file": f"{instance_id}.json",
        "payroll_mode": args.payroll_mode,
        "n_profitable": len(jurisdictions) - n_nonprofit, "n_nonprofit": n_nonprofit,
        "I_total_eur": I_total * args.money_unit,
        "nonprofit_loss_total_eur": nonprofit_loss, "nonprofit_tax_total_eur": c_constant,
        "n_etr_clipped_high": counts["etr_clipped_high"], "n_etr_clipped_low": counts["etr_clipped_low"],
        "wage_proxy_eur": wp["value"],
        "n_tau_missing_dropped": len(tau_dropped),
        "n_tau_missing_dropped_profitable": sum(d["class"] == "profitable" for d in tau_dropped),
        "n_tau_missing_dropped_nonprofit": sum(d["class"] == "nonprofit" for d in tau_dropped),
        "n_etr_above_tau_D0": counts["etr_above_tau_D0"], "n_tau_zero_D0": counts["tau_zero_D0"],
        "n_dropped_pbt_missing": drop_counts.get("pbt_missing", 0),
        "n_dropped_tax_missing_profitable": drop_counts.get("tax_accrued_missing_profitable", 0),
        "n_S_tangible_missing": counts["S_tangible_missing"], "n_S_employees_missing": counts["S_employees_missing"],
        "n_nonprofit_tax_missing": counts["nonprofit_tax_missing"],
        "n_D_positive": sum(j["D"] > 0 for j in jurisdictions),
        "n_jurisdictions": len(jurisdictions),
        "parent_iso2": parent2, "parent_iir": phi_group["parent_iir"], "utpr_group": phi_group["utpr_group"],
    }
    return {"status": status, "instance": instance, "summary": summary}


def build_all(args: argparse.Namespace) -> tuple[list[dict], list[dict], list[dict]]:
    """Build every group-year in memory: (instances, summaries, statuses). Writes nothing."""
    rows = load_rows()
    dataset = load_jurisdiction_defaults()
    cw = pd.read_csv(DERIVED / "iso3_iso2_crosswalk.csv", dtype=str, keep_default_na=False)
    ctx = {"args": args, "defaults": dataset["jurisdictions"], "defaults_as_of": dataset["as_of"],
           "iso2": dict(zip(cw["iso3"], cw["iso2"]))}

    instances, summaries, statuses, seen = [], [], [], set()
    for (company, year), g in rows.groupby(KEY, sort=True):
        result = build_group_year(company, int(year), g, ctx)
        statuses.append(result["status"])
        if "instance" in result:
            iid = result["summary"]["instance_id"]
            assert iid not in seen, f"duplicate instance id {iid}"
            seen.add(iid)
            instances.append(result["instance"])
            summaries.append(result["summary"])
    return instances, summaries, statuses


def main() -> None:
    args = parse_args()
    out = args.out or default_out_dir(args.theta, args.payroll_mode)
    instances, summaries, statuses = build_all(args)
    out.mkdir(parents=True, exist_ok=True)
    for instance in instances:
        (out / f"{instance['metadata']['instance_id']}.json").write_text(
            json.dumps(instance, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    summary = pd.DataFrame(summaries)
    status = pd.DataFrame(statuses)
    summary.to_csv(out / "instances_summary.csv", index=False)
    status.to_csv(out / "group_year_status.csv", index=False)

    dropped = status[~status["kept"]]
    report = {
        "params": vars(args) | {"out": str(out)},
        "group_years_in": int(len(status)),
        "instances_written": int(len(summary)),
        "group_years_dropped": int(len(dropped)),
        "group_years_dropped_by_reason": dropped["drop_reason"].value_counts().to_dict(),
        "group_years_lt_min_profitable_before_any_drop": int((status["n_profitable_before_any_drop"] < args.min_profitable).sum()),
        "group_years_lost_if_only_tau_rows_dropped": int((status["n_profitable_after_tau_drop_only"] < args.min_profitable).sum()),
        "totals_over_instances": {c: int(summary[c].sum()) for c in summary.columns
                                  if c.startswith("n_") and c != "n_jurisdictions"},
        "instances_over_api_max_jurisdictions_60": int((summary["n_jurisdictions"] > 60).sum()),
        "wage_proxy_missing_instances": int(summary["wage_proxy_eur"].isna().sum()),
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
