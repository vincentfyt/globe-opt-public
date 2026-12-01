"""E3 analysis: invariants, drops, robust drops, H1b attribution, H1a and C2.

Reads the per-instance results written by scripts/e3_sweep.py under
<root>/{main,c2}_K{20,80}/ and implements the analyses of
E3_CBCR_PREREGISTRATION.md (frozen at commit 0717955). Section numbers below
refer to that document. Implementation choices for points the document leaves
open are listed in IMPLEMENTATION_NOTES (also written to the report).

Run:  python scripts/e3_analyze.py --root data/taxplorer/e3/pilot5
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from globe_opt.evaluate import evaluate_jurisdiction  # noqa: E402
from globe_opt.model import Jurisdiction  # noqa: E402

PREREG_COMMIT = "0717955718b26a25b3b29fe2e99f8933e99dc107"
LO, HI, STEP = 0.05, 0.35, 0.0025
GRID = tuple(round(0.05 + 0.0025 * k, 4) for k in range(121))
H = 2 * STEP                      # "nearby" (§4.2)
TOL_I = 1e-6                      # allocation at an endpoint (§6.2)
TOL_RHO = 1e-9                    # cured: rho >= t - tol_rho (§6.2)
SLOPE_COEF = 0.5                  # H1a descriptive slope classification (§4.2)
FALSIFY_SHARE = 0.5               # §7 condition 2
WIN_LO, WIN_HI = 0.055, 0.345     # thresholds with a 2-step window on both sides (§4.1/§4.2)
NULL_DRAWS, NULL_SEED = 10_000, 20261004
GRID_EPS = 1e-9                   # deciding whether a threshold lies exactly on a grid point

IMPLEMENTATION_NOTES = [
    "Kink events for the location comparison (§4.2, decided 2026-10-09 before any real-data run): grid point "
    "t_m (1<=m<=119) with R(t_{m+1}) - 2R(t_m) + R(t_{m-1}) > tol(R(t_m)) on both R_min and R_max.",
    "H1b attribution (§4.3, decided 2026-10-09 before any real-data run): categories use the K=20 solution pair; "
    "the K=80 category and its agreement are reported alongside.",
    "H1b category precedence: support > same-cell > non-H1 exit > other source. A_k members that are D>0 but "
    "S=0 or I_max<=S (not H1-eligible) and have t*<=t_k fall under 'non-H1 exit' with their sub-reason recorded, "
    "since §4.3 lists only D=0 and t*>t_{k+1} explicitly.",
    "H1a D=0 groups: precondition checked per member at the grid points nearest to tau-Delta and tau+Delta; the "
    "group satisfies it when every member does; the predicted increment uses I_i at the tau+Delta point.",
    "H1a windows: t_L, t_R from the §4.2 rule (threshold strictly inside a cell, or on a grid point with "
    "t_L = p - Delta, t_R = p), which spans p-2Delta..p+Delta and so lies within h of p.",
    "Instances (per variant) with an invariant violation in either K are excluded from the mechanism analysis "
    "and listed (§6.1).",
    "Drops whose two grid points lack a stage-1 or stage-2 solution are not evaluated and are counted.",
    "Stage-2 numerical robustness (added 2026-10-09 during the full run, before any analysis output was read): "
    "HiGHS presolve sometimes declared the stage-2 MILP infeasible although the stage-1 allocation satisfies "
    "every constraint (T~ <= T* on each node graph); such solves are repeated with presolve disabled "
    "(field retried_without_presolve / repaired_from_status). Model, objective, band and tolerances are unchanged.",
    "HiGHS applies its feasibility tolerance in scaled form, so the T band can be exceeded by ~1e-7 model units "
    "(band_ok / exact_T_ok flags). This widens the R interval slightly, i.e. in the conservative direction for the "
    "drop criterion; flagged points are listed, not excluded (§3.2 step 4).",
    "Location comparison (§4.2) uses the K=20 results only; the preregistration does not specify which K.",
    "Location comparison: 'nearby' is judged by the distance between the second-difference centre grid point t_m "
    "and the parameter point (|t_m - p| <= h). This is one reading of the preregistration's wording 'the grid "
    "cell in which the kink lies'.",
    "Location comparison null: each kink event is drawn independently with its instance's coverage c_i(h). "
    "Correlation between kinks at adjacent grid points has not been checked.",
    "K-sensitive drops (§6.3: present under only one K) are listed separately in k_sensitive_drops with the "
    "allocation changes of their defining pair under the K in which they occur; they enter neither the "
    "falsification judgement nor the H1b attribution.",
]


def tol(x: float) -> float:
    return 1e-8 + 1e-10 * abs(x)


def load_dir(d: Path) -> dict[str, dict]:
    if not d.exists():
        return {}
    return {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in sorted(d.glob("*.json"))}


def jur(row: dict) -> Jurisdiction:
    return Jurisdiction.from_mapping(row)


def tstar(row: dict) -> float | None:
    if row["D"] > 0.0 and row["I_max"] > row["D"]:
        return row["tau"] * (1.0 - row["D"] / row["I_max"])
    return None


def param_points(rows: list[dict]) -> dict[str, list[tuple[int, float]]]:
    """Parameter points P_i (§4.2): t* for D>0 with I_max>S; tau for D=0 with I_max>S (profitable only)."""
    tp = [(i, tstar(r)) for i, r in enumerate(rows)
          if r["I_max"] > 0 and r["D"] > 0 and r["I_max"] > r["S"] and tstar(r) is not None]
    ta = [(i, r["tau"]) for i, r in enumerate(rows) if r["I_max"] > 0 and r["D"] == 0 and r["I_max"] > r["S"]]
    return {"tstar": tp, "tau": ta, "union": tp + ta}


def window(p: float) -> tuple[int, int]:
    """Grid indices (L, R) of the §4.2 window around threshold p."""
    kf = (p - LO) / STEP
    kr = round(kf)
    if abs(kf - kr) < GRID_EPS:
        return kr - 1, kr
    return math.floor(kf), math.floor(kf) + 1


def series(res: dict):
    pts = res["points"]
    ok = [("stage1" in p and "allocation" in p.get("rmin", {}) and "allocation" in p.get("rmax", {})) for p in pts]
    rmin = [p["rmin"]["R"] if o else None for p, o in zip(pts, ok)]
    rmax = [p["rmax"]["R"] if o else None for p, o in zip(pts, ok)]
    return pts, ok, rmin, rmax


# ---------------------------------------------------------------- §6.1 invariant
def invariant(res: dict) -> dict:
    pts = res["points"]
    idx = [k for k, p in enumerate(pts) if "stage1" in p]
    bugs, noise = [], 0
    for a, k in enumerate(idx):
        lk = pts[k]["stage1"]["lower"]
        ak = pts[k]["stage1"]["T_star"]
        for l in idx[a + 1:]:
            al = pts[l]["stage1"]["T_star"]
            if lk > al + tol(max(abs(lk), abs(al))):
                bugs.append((GRID[k], GRID[l], lk, al))
            elif ak > al:
                noise += 1
    return {"bugs": bugs, "noise_pairs": noise, "stage1_errors": len(pts) - len(idx)}


# ---------------------------------------------------------------- §3.3 drops
def drops(res: dict) -> tuple[list[int], int]:
    _, ok, rmin, rmax = series(res)
    out, skipped = [], 0
    for k in range(len(GRID) - 1):
        if not (ok[k] and ok[k + 1]):
            skipped += 1
            continue
        if rmax[k + 1] < rmin[k] - tol(rmin[k]):
            out.append(k)
    return out, skipped


def flags(res: dict) -> dict:
    c = Counter()
    for p in res["points"]:
        for s in ("rmin", "rmax"):
            q = p.get(s, {})
            if "allocation" not in q:
                c[f"{s}_no_solution"] += "stage1" in p
                continue
            c[f"{s}_status_nonzero"] += q["status"] != 0
            c[f"{s}_exact_T_fail"] += not q["exact_T_ok"]
            c[f"{s}_band_fail"] += not q["band_ok"]
            if not q["exact_T_ok"]:
                excess = q["T"] - (p["stage1"]["T_star"] + p["eps_k"] + p["stage1"]["eps_sum"])
                c["max_exact_T_excess"] = max(c.get("max_exact_T_excess", 0.0), excess)
    return dict(c)


# ---------------------------------------------------------------- §4.3 attribution
def attribute(res: dict, k: int) -> dict:
    rows = res["rows"]
    a0 = res["points"][k]["rmin"]["allocation"]
    a1 = res["points"][k + 1]["rmax"]["allocation"]
    s0 = res["points"][k]["stage1"]["allocation"]
    s1 = res["points"][k + 1]["stage1"]["allocation"]
    tk, tk1 = GRID[k], GRID[k + 1]
    A = [j for j, r in enumerate(rows)
         if r["I_max"] > r["I_min"] and a0[j] > r["I_min"] + TOL_I and abs(a1[j] - r["I_min"]) <= TOL_I]
    members, cats = [], set()
    for j in A:
        r = rows[j]
        ts = tstar(r)
        eligible = r["D"] > 0 and r["S"] > 0 and r["I_max"] > r["S"] and ts is not None
        if eligible and ts <= tk + 1e-12:
            c = "support"
        elif eligible and tk < ts <= tk1 + 1e-12:
            c = "same_cell"
        else:
            c = "non_h1_exit"
        sub = ("D=0" if r["D"] == 0 else "t*>t_k+1" if ts is not None and ts > tk1 else
               "S=0" if r["S"] == 0 else "I_max<=S" if r["I_max"] <= r["S"] else "eligible")
        stage1_moved = s0[j] > r["I_min"] + TOL_I and abs(s1[j] - r["I_min"]) <= TOL_I
        members.append({"j": j, "name": r["name"], "category": c, "sub_reason": sub, "t_star": ts,
                        "stage1_pair_moved": stage1_moved})
        cats.add(c)
    cat = ("support" if "support" in cats else "same_cell" if "same_cell" in cats
           else "non_h1_exit" if A else "other_source")
    # Descriptive record of every allocation change in the defining pair (no thresholds, no categories):
    # lets the results state plainly where a jurisdiction landed, e.g. near but not at its lower bound.
    moves = [{"name": r["name"], "from": a0[j], "to": a1[j], "I_min": r["I_min"], "I_max": r["I_max"],
              "to_minus_I_min": a1[j] - r["I_min"], "tau": r["tau"], "D": r["D"], "S": r["S"], "t_star": tstar(r)}
             for j, r in enumerate(rows) if abs(a1[j] - a0[j]) > TOL_I]
    return {"category": cat, "members": members, "moves": moves}


# ---------------------------------------------------------------- §4.2 H1a
def rho_at(row: dict, income: float, t: float) -> float | None:
    return evaluate_jurisdiction(jur(row), income, t_min=t).rho


def slope_jump(seq, L, R) -> float:
    return (seq[R + 1] - seq[R]) / STEP - (seq[L] - seq[L - 1]) / STEP


def h1a_dpos(res: dict) -> list[dict]:
    rows = res["rows"]
    pts, ok, rmin, rmax = series(res)
    P = param_points(rows)["union"]
    out = []
    for j, r in enumerate(rows):
        if not (r["I_max"] > 0 and r["D"] > 0):
            continue
        rec = {"instance": res["instance_id"], "j": j, "name": r["name"]}
        ts = tstar(r)
        if r["I_max"] <= max(r["D"], r["S"]):
            rec["status"] = "boundary_I_max<=max(D,S)"
        elif not (WIN_LO <= ts <= WIN_HI):
            rec["status"] = "t*_outside_window"
            rec["t_star"] = ts
        else:
            L, R = window(ts)
            need = [L - 1, L, R, R + 1]
            rec.update({"t_star": ts, "t_L": GRID[L], "t_R": GRID[R]})
            if not all(ok[i] for i in need):
                rec["status"] = "window_unevaluable"
            else:
                al = [pts[i]["stage1"]["allocation"][j] for i in (L - 1, L)]
                ar = [pts[i]["stage1"]["allocation"][j] for i in (R, R + 1)]
                left = all(rho_at(r, a, GRID[i]) >= GRID[i] - TOL_RHO for a, i in zip(al, (L - 1, L)))
                right = all(abs(a - r["I_max"]) <= TOL_I for a in ar)
                isolated = not any(abs(p - ts) <= H + 1e-12 for i, p in P if i != j)
                rec.update({"status": "evaluated", "left_cured": left, "right_at_upper": right,
                            "isolated": isolated})
                if left and right and isolated:
                    target = SLOPE_COEF * r["phi"] * (r["I_max"] - r["S"])
                    jmin, jmax = slope_jump(rmin, L, R), slope_jump(rmax, L, R)
                    rec.update({"predicted_jump": r["phi"] * (r["I_max"] - r["S"]),
                                "jump_rmin": jmin, "jump_rmax": jmax,
                                "pattern": "identified" if jmin >= target and jmax >= target else "not_identified"})
        out.append(rec)
    return out


def nearest(t: float) -> int:
    return min(range(len(GRID)), key=lambda i: abs(GRID[i] - t))


def h1a_d0(res: dict) -> list[dict]:
    rows = res["rows"]
    pts, ok, rmin, rmax = series(res)
    P = param_points(rows)["union"]
    groups = defaultdict(list)
    for j, r in enumerate(rows):
        if r["I_max"] > 0 and r["D"] == 0 and r["I_max"] > r["S"] and WIN_LO <= r["tau"] <= WIN_HI:
            groups[round(r["tau"], 9)].append(j)
    out = []
    for tau, members in sorted(groups.items()):
        L, R = window(tau)
        km, kp = nearest(tau - STEP), nearest(tau + STEP)
        rec = {"instance": res["instance_id"], "tau": tau, "n_members": len(members), "t_L": GRID[L], "t_R": GRID[R]}
        if not all(ok[i] for i in (L - 1, L, R, R + 1, km, kp)):
            rec["status"] = "window_unevaluable"
            out.append(rec)
            continue
        member_ok = [all(pts[i]["stage1"]["allocation"][j] > rows[j]["S"] + TOL_I for i in (km, kp))
                     for j in members]
        isolated = not any(abs(p - tau) <= H + 1e-12 for i, p in P if i not in members)
        pred = sum(rows[j]["phi"] * max(pts[kp]["stage1"]["allocation"][j] - rows[j]["S"], 0.0) for j in members)
        rec.update({"status": "evaluated", "members_above_S": sum(member_ok), "precondition": all(member_ok),
                    "isolated": isolated, "predicted_jump": pred})
        if all(member_ok) and isolated:
            jmin, jmax = slope_jump(rmin, L, R), slope_jump(rmax, L, R)
            rec.update({"jump_rmin": jmin, "jump_rmax": jmax,
                        "pattern": "identified" if min(jmin, jmax) >= SLOPE_COEF * pred else "not_identified"})
        out.append(rec)
    return out


def dpos_activations(res: dict) -> list[dict]:
    """D>0 activations at rho_j(I_j(t)) along the stage-1 path, away from the upper bound (descriptive)."""
    rows = res["rows"]
    pts = res["points"]
    out = []
    for j, r in enumerate(rows):
        if not (r["I_max"] > 0 and r["D"] > 0):
            continue
        for k in range(len(GRID) - 1):
            if "stage1" not in pts[k] or "stage1" not in pts[k + 1]:
                continue
            i0, i1 = pts[k]["stage1"]["allocation"][j], pts[k + 1]["stage1"]["allocation"][j]
            if abs(i1 - r["I_max"]) <= TOL_I:
                continue
            if rho_at(r, i0, GRID[k]) >= GRID[k] - TOL_RHO and rho_at(r, i1, GRID[k + 1]) < GRID[k + 1] - TOL_RHO:
                out.append({"instance": res["instance_id"], "name": r["name"], "t_k": GRID[k]})
    return out


# ---------------------------------------------------------------- §4.2 location comparison
def kink_events(res: dict) -> list[int]:
    _, ok, rmin, rmax = series(res)
    ev = []
    for m in range(1, len(GRID) - 1):
        if not (ok[m - 1] and ok[m] and ok[m + 1]):
            continue
        if all(s[m + 1] - 2 * s[m] + s[m - 1] > tol(s[m]) for s in (rmin, rmax)):
            ev.append(m)
    return ev


def coverage(points: list[float]) -> float:
    iv = sorted((max(LO, p - H), min(HI, p + H)) for p in points if LO - H <= p <= HI + H)
    tot, cur = 0.0, None
    for a, b in iv:
        if cur is None or a > cur[1]:
            if cur:
                tot += cur[1] - cur[0]
            cur = [a, b]
        else:
            cur[1] = max(cur[1], b)
    if cur:
        tot += cur[1] - cur[0]
    return tot / (HI - LO)


def location_comparison(results: dict[str, dict]) -> dict:
    out = {}
    for name in ("tstar", "tau", "union"):
        probs, hits = [], 0
        for res in results.values():
            pts = [p for _, p in param_points(res["rows"])[name]]
            c = coverage(pts)
            for m in kink_events(res):
                probs.append(c)
                hits += any(abs(GRID[m] - p) <= H + 1e-12 for p in pts)
        rng = random.Random(NULL_SEED)
        sims = sorted(sum(rng.random() < q for q in probs) for _ in range(NULL_DRAWS))
        out[name] = {"events": len(probs), "observed_hits": hits, "expected_hits": sum(probs),
                     "null_p95": sims[int(0.95 * NULL_DRAWS) - 1] if probs else None,
                     "share_null_le_observed": sum(s <= hits for s in sims) / NULL_DRAWS if probs else None,
                     "share_null_ge_observed": sum(s >= hits for s in sims) / NULL_DRAWS if probs else None}
    return out


# ---------------------------------------------------------------- driver
def analyze_variant(r20: dict, r80: dict) -> dict:
    inv = {"K20": {i: invariant(r) for i, r in r20.items()}, "K80": {i: invariant(r) for i, r in r80.items()}}
    excluded = sorted({i for K in inv for i, v in inv[K].items() if v["bugs"]})
    d20 = {i: drops(r) for i, r in r20.items()}
    d80 = {i: drops(r) for i, r in r80.items()}
    drop_rows, robust = [], {}
    for i in sorted(set(r20) | set(r80)):
        k20 = set(d20.get(i, ([], 0))[0])
        k80 = set(d80.get(i, ([], 0))[0])
        robust[i] = sorted(k20 & k80) if i in r20 and i in r80 and i not in excluded else []
        for k in sorted(k20 | k80):
            row = {"instance": i, "t_k": GRID[k], "t_k1": GRID[k + 1], "in_K20": k in k20, "in_K80": k in k80,
                   "robust": k in robust[i], "excluded_instance": i in excluded}
            if row["in_K20"] != row["in_K80"] and i not in excluded:
                present = "K20" if row["in_K20"] else "K80"
                row.update({"k_sensitive": True, "present_in": present,
                            "moves": attribute((r20 if present == "K20" else r80)[i], k)["moves"]})
            if row["robust"]:
                a20, a80 = attribute(r20[i], k), attribute(r80[i], k)
                row.update({"category": a20["category"], "category_K80": a80["category"],
                            "K80_agrees": a20["category"] == a80["category"], "members": a20["members"],
                            "moves": a20["moves"]})
            drop_rows.append(row)
    rob = [d for d in drop_rows if d["robust"]]
    cats = Counter(d["category"] for d in rob)
    denom = len(rob) - cats.get("same_cell", 0)
    return {
        "invariant": {K: {"bug_pairs": sum(len(v["bugs"]) for v in inv[K].values()),
                          "noise_pairs": sum(v["noise_pairs"] for v in inv[K].values()),
                          "stage1_errors": sum(v["stage1_errors"] for v in inv[K].values()),
                          "bugs_by_instance": {i: v["bugs"][:5] for i, v in inv[K].items() if v["bugs"]}} for K in inv},
        "excluded_instances": excluded,
        "flags": {"K20": {i: f for i, r in r20.items() if (f := {k: v for k, v in flags(r).items() if v})},
                  "K80": {i: f for i, r in r80.items() if (f := {k: v for k, v in flags(r).items() if v})}},
        "drops_skipped_missing": {"K20": sum(v[1] for v in d20.values()), "K80": sum(v[1] for v in d80.values())},
        "drops": drop_rows,
        "robust_drop_count": len(rob),
        "k_sensitive_count": sum(1 for d in drop_rows if d["in_K20"] != d["in_K80"]),
        "k_sensitive_drops": [{k: d[k] for k in ("instance", "t_k", "t_k1", "present_in", "moves")}
                              for d in drop_rows if d.get("k_sensitive")],
        "robust_by_category": dict(cats),
        "support_share": (cats.get("support", 0) / denom) if denom else None,
        "support_share_denominator": denom,
        "robust_positions": {i: [GRID[k] for k in v] for i, v in robust.items()},
        "h1a_dpos": [x for i, r in r20.items() if i not in excluded for x in h1a_dpos(r)],
        "h1a_d0": [x for i, r in r20.items() if i not in excluded for x in h1a_d0(r)],
        "dpos_activations": [x for i, r in r20.items() if i not in excluded for x in dpos_activations(r)],
        "location": location_comparison({i: r for i, r in r20.items() if i not in excluded}),
    }


def summarize_h1a(recs: list[dict], d0: bool) -> dict:
    st = Counter(r["status"] for r in recs)
    ev = [r for r in recs if r["status"] == "evaluated"]
    if d0:
        both = [r for r in ev if r["precondition"]]
        return {"groups": len(recs), "by_status": dict(st), "evaluated": len(ev),
                "precondition_all_members": len(both),
                "members_total": sum(r["n_members"] for r in ev),
                "members_above_S": sum(r["members_above_S"] for r in ev),
                "classified": Counter(r.get("pattern", "not_classified") for r in both)}
    left = sum(r["left_cured"] for r in ev)
    right = sum(r["right_at_upper"] for r in ev)
    both = [r for r in ev if r["left_cured"] and r["right_at_upper"]]
    return {"jurisdictions": len(recs), "by_status": dict(st), "evaluated": len(ev),
            "left_cured": left, "right_at_upper": right, "both": len(both),
            "neither": sum(not r["left_cured"] and not r["right_at_upper"] for r in ev),
            "both_isolated": sum(r["isolated"] for r in both),
            "classified": Counter(r.get("pattern", "not_classified(not isolated)") for r in both)}


def c2_identical(main: dict, c2: dict) -> dict:
    per = {}
    for i in sorted(set(main["robust_positions"]) | set(c2["robust_positions"])):
        a, b = main["robust_positions"].get(i, []), c2["robust_positions"].get(i, [])
        per[i] = len(a) == len(b) and all(abs(x - y) <= H + 1e-12 for x, y in zip(sorted(a), sorted(b)))
    return {"all_identical": all(per.values()) if per else None, "per_instance": per}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()
    report = {"preregistration_commit": PREREG_COMMIT, "implementation_notes": IMPLEMENTATION_NOTES}
    for variant in ("main", "c2"):
        r20, r80 = load_dir(args.root / f"{variant}_K20"), load_dir(args.root / f"{variant}_K80")
        if not r20:
            continue
        a = analyze_variant(r20, r80)
        a["n_instances"] = {"K20": len(r20), "K80": len(r80)}
        a["h1a_dpos_summary"] = summarize_h1a(a["h1a_dpos"], d0=False)
        a["h1a_d0_summary"] = summarize_h1a(a["h1a_d0"], d0=True)
        report[variant] = a
    if "main" in report and "c2" in report:
        report["c2_vs_main"] = c2_identical(report["main"], report["c2"])
        m, c = report["main"], report["c2"]
        report["falsification"] = {
            "1_no_robust_drops_main_and_c2": m["robust_drop_count"] == 0 and c["robust_drop_count"] == 0,
            "2_support_share_main": m["support_share"],
            "2_support_share_below_50pct_main": (m["support_share"] is not None and m["support_share"] < FALSIFY_SHARE),
            "3_c2_identical_to_main": report["c2_vs_main"]["all_identical"],
        }
    (args.root / "report.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("main", "c2")}, indent=1, default=str))
    for variant in ("main", "c2"):
        if variant in report:
            a = report[variant]
            print(f"\n### {variant}")
            print(json.dumps({k: a[k] for k in ("n_instances", "invariant", "excluded_instances", "flags",
                                                "drops_skipped_missing", "robust_drop_count", "k_sensitive_count",
                                                "robust_by_category", "support_share", "support_share_denominator",
                                                "h1a_dpos_summary", "h1a_d0_summary", "location")},
                             indent=1, default=str))
            print("  dpos activations (off upper bound):", len(a["dpos_activations"]))


if __name__ == "__main__":
    main()
