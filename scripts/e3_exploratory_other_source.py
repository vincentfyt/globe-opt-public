"""EXPLORATORY (post hoc, §10 of E3_CBCR_PREREGISTRATION.md): re-examine robust drops
classified 'other source'.

Not part of the preregistered tests; it changes no frozen result. Reads
data/taxplorer/e3/report.json and the per-instance sweep files, writes
data/taxplorer/e3/exploratory_other_source.json.

Definitions (fixed here, after the confirmatory results were seen):
  Q1  stage-1 retreat: some profitable j has s1_j(t_k) > I_min_j + tol_I and
      |s1_j(t_{k+1}) - I_min_j| <= tol_I in the stage-1 allocations. Reported for any j
      and for H1-eligible j (D>0, S>0, I_max>S, t*_j <= t_k).
  Q2  among jurisdictions above I_min + tol_I in the R_min solution at t_k that move down in
      the R_max solution at t_{k+1}, the one closest to its lower bound: distance
      d = I_j - I_min_j at t_{k+1}, and eps at t_{k+1} (the band used for that R_max solve).
      d is income and eps a tax-amount band (both model units): d/eps is a heuristic ratio.
  Q3  attribution recomputed with tol_I' = 10 * eps_{k+1} (same precedence as the frozen
      rule: support > same cell > non-H1 exit > other source), on each K's own defining pair.
  Q4  (a) R_max pair not at the bound but a stage-1 retreat to I_min exists (suspected rule
      artefact); (b) neither (other source in substance). Uses the K=20 stage-1 pair, the
      K=80 pair reported alongside.

Run:  python scripts/e3_exploratory_other_source.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E3 = ROOT / "data" / "taxplorer" / "e3"
GRID = tuple(round(0.05 + 0.0025 * k, 4) for k in range(121))
TOL_I = 1e-6
RELAX = 10.0


def tstar(r):
    return r["tau"] * (1 - r["D"] / r["I_max"]) if r["D"] > 0 and r["I_max"] > r["D"] else None


def eligible(r, tk):
    ts = tstar(r)
    return r["D"] > 0 and r["S"] > 0 and r["I_max"] > r["S"] and ts is not None and ts <= tk + 1e-12


def retreats(rows, a0, a1, tol0, tol1):
    return [j for j, r in enumerate(rows)
            if r["I_max"] > r["I_min"] and a0[j] > r["I_min"] + tol0 and abs(a1[j] - r["I_min"]) <= tol1]


def category(rows, A, tk, tk1):
    cats = set()
    for j in A:
        r, ts = rows[j], tstar(rows[j])
        ok = r["D"] > 0 and r["S"] > 0 and r["I_max"] > r["S"] and ts is not None
        cats.add("support" if ok and ts <= tk + 1e-12 else "same_cell" if ok and tk < ts <= tk1 + 1e-12
                 else "non_h1_exit")
    return ("support" if "support" in cats else "same_cell" if "same_cell" in cats
            else "non_h1_exit" if A else "other_source")


def quantiles(xs):
    xs = sorted(xs)
    if not xs:
        return None
    pick = lambda p: xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))]
    return {"min": xs[0], "p25": pick(.25), "median": pick(.5), "p75": pick(.75), "max": xs[-1], "n": len(xs)}


def examine(variant: str, report: dict) -> dict:
    drops = [d for d in report[variant]["drops"] if d.get("robust") and d.get("category") == "other_source"]
    cache = {}

    def load(K, iid):
        key = (K, iid)
        if key not in cache:
            cache[key] = json.loads((E3 / f"{variant}_K{K}" / f"{iid}.json").read_text(encoding="utf-8"))
        return cache[key]

    records = []
    for d in drops:
        k = GRID.index(d["t_k"])
        tk, tk1 = GRID[k], GRID[k + 1]
        rec = {"instance": d["instance"], "t_k": tk, "t_k1": tk1}
        for K in (20, 80):
            res = load(K, d["instance"])
            rows, P0, P1 = res["rows"], res["points"][k], res["points"][k + 1]
            s0, s1 = P0["stage1"]["allocation"], P1["stage1"]["allocation"]
            st1 = retreats(rows, s0, s1, TOL_I, TOL_I)
            a0, a1 = P0["rmin"]["allocation"], P1["rmax"]["allocation"]
            eps1 = P1["eps_k"]
            movers = [j for j, r in enumerate(rows) if r["I_max"] > r["I_min"] and a0[j] > r["I_min"] + TOL_I
                      and a1[j] < a0[j]]
            closest = min(movers, key=lambda j: a1[j] - rows[j]["I_min"]) if movers else None
            dist = a1[closest] - rows[closest]["I_min"] if closest is not None else None
            A_relax = retreats(rows, a0, a1, TOL_I, RELAX * eps1)
            rec[f"K{K}"] = {
                "stage1_retreat_any": bool(st1),
                "stage1_retreat_eligible": any(eligible(rows[j], tk) for j in st1),
                "stage1_retreat_names": [rows[j]["name"] for j in st1],
                "closest_name": rows[closest]["name"] if closest is not None else None,
                "closest_distance": dist, "eps_k1": eps1,
                "ratio": dist / eps1 if dist is not None and eps1 > 0 else None,
                "relaxed_tol": RELAX * eps1,
                "relaxed_category": category(rows, A_relax, tk, tk1),
            }
        k20 = rec["K20"]
        rec["class"] = ("a_suspected_rule_artefact" if k20["stage1_retreat_any"]
                        else "b_other_source_in_substance")
        rec["class_K80"] = ("a_suspected_rule_artefact" if rec["K80"]["stage1_retreat_any"]
                            else "b_other_source_in_substance")
        records.append(rec)

    n = len(records)
    summ = {"n_other_source_robust_drops": n}
    for K in (20, 80):
        R = [r[f"K{K}"] for r in records]
        summ[f"K{K}"] = {
            "Q1_stage1_retreat_any": sum(x["stage1_retreat_any"] for x in R),
            "Q1_stage1_retreat_H1_eligible": sum(x["stage1_retreat_eligible"] for x in R),
            "Q2_distance": quantiles([x["closest_distance"] for x in R if x["closest_distance"] is not None]),
            "Q2_eps_k1": quantiles([x["eps_k1"] for x in R]),
            "Q2_ratio_distance_over_eps": quantiles([x["ratio"] for x in R if x["ratio"] is not None]),
            "Q2_no_downward_mover": sum(x["closest_distance"] is None for x in R),
            "Q3_relaxed_categories": dict(Counter(x["relaxed_category"] for x in R)),
        }
    summ["Q4_classes_K20_stage1"] = dict(Counter(r["class"] for r in records))
    summ["Q4_classes_K80_stage1"] = dict(Counter(r["class_K80"] for r in records))
    summ["Q4_class_a_with_H1_eligible_retreat_K20"] = sum(
        r["class"] == "a_suspected_rule_artefact" and r["K20"]["stage1_retreat_eligible"] for r in records)
    return {"summary": summ, "records": records}


def main() -> None:
    report = json.loads((E3 / "report.json").read_text(encoding="utf-8"))
    out = {"label": "EXPLORATORY post-hoc analysis (preregistration §10); not a preregistered test. "
                    "The confirmatory results in report.json are unchanged.",
           "definitions": __doc__.split("Definitions", 1)[1].split("Run:")[0].strip(),
           "tol_I": TOL_I, "relax_factor": RELAX}
    for v in ("main", "c2"):
        out[v] = examine(v, report)
    (E3 / "exploratory_other_source.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({v: out[v]["summary"] for v in ("main", "c2")}, indent=1))


if __name__ == "__main__":
    main()
