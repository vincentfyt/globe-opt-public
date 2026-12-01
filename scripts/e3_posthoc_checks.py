"""Post hoc checks on the E3 results, added after a referee report (not preregistered).

1. Certified envelope for the drop criterion (Section 5.3, "Certified envelope").
   The near-optimal set {I : T(I) <= T*_k + eps_k} lies inside the stage-two feasible set,
   and on every interpolation interval 0 <= R - R~ = T - T~ <= eps_sum_k, so every
   near-optimal allocation has  R~min_k <= R <= R~max_k + eps_sum_k.  A certified drop
   between k and k+1 requires  U_{k+1} < L_k - tol(L_k), with solver error included:
   stage two stores R~ = A + f (min) or R~ = A - f (max), where A is the constant term
   (collected top-up at the lower box ends) and f the raw MILP objective.  SciPy's relative
   mip_gap g is scaled by |f|, so the dual bound is f - g|f| and
       L_k = R~min_k - g|f|,   U_{k+1} = R~max_{k+1} + g|f| + eps_sum_{k+1}.
   A is recomputed from the instance (no solve).  As a consistency check, every solve that
   enters a drop must satisfy 0 <= R - R~ <= eps_sum at its own allocation, up to a
   reconstruction tolerance of 1e-7 EUR m.  A drop is certified only if both of its solves
   pass this check, both gaps are defined, and U_{k+1} < L_k - tol(L_k).

2. Joint-cap reachability for H1b (Section 5.3, after condition 2).
   The budget and the other jurisdictions' lower bounds can cap I_j below I_max:
   I_bar_j = min(I_max_j, I_total - sum_{i != j} I_min_i).  The robust drops are
   re-attributed with t_j* evaluated at I_bar_j instead of I_max_j.

Reads data/taxplorer/e3 (results and report.json) and prints counts only; writes nothing.

Run:  python scripts/e3_posthoc_checks.py
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import e3_analyze as a
import e3_sweep as sweep
from globe_opt.evaluate import evaluate_jurisdiction

ROOT = Path(__file__).resolve().parents[1] / "data" / "taxplorer" / "e3"
CONSISTENCY_TOL = 1e-7     # EUR m; reconstruction roundoff of the stage-two allocation


def gap(rec: dict) -> float:
    """Relative MIP gap as reported by SciPy (scaled by the raw objective |f|)."""
    g = rec.get("mip_gap")
    return 0.0 if g is None else float(g)


def constant_term(inst: dict, t: float, K: int) -> float:
    """A = sum over active jurisdictions of the collected top-up at the first stage-two node."""
    problem = sweep.make_problem(inst, t)
    return math.fsum(
        evaluate_jurisdiction(j, sweep.nodes_for(j, t, K)[0], t_min=t).collected_top_up
        for j in problem.jurisdictions if j.I_max > j.I_min)


def envelope(report: dict) -> None:
    for variant in ("main", "c2"):
        base = report[variant]
        for K in ("K20", "K80"):
            Kn = int(K[1:])
            res = a.load_dir(ROOT / f"{variant}_{K}")
            certified = solves = nonzero_gap = inconsistent = 0
            undefined, margins, widenings = 0, [], []
            for inst_id, ts in base["robust_positions"].items():
                pts = res[inst_id]["points"]
                inst = sweep.load_instance(sweep.INSTANCES / f"{inst_id}.json", variant)
                for t in ts:
                    k = a.GRID.index(t)
                    p, q = pts[k], pts[k + 1]
                    rmin, rmax = p["rmin"], q["rmax"]
                    consistent = True
                    for rec, eps in ((rmin, p["stage1"]["eps_sum"]), (rmax, q["stage1"]["eps_sum"])):
                        solves += 1
                        d = rec["R"] - rec["R_tilde"]
                        ok = -CONSISTENCY_TOL <= d <= eps + CONSISTENCY_TOL
                        inconsistent += not ok
                        consistent = consistent and ok
                    g_lo, g_hi = gap(rmin), gap(rmax)
                    nonzero_gap += (g_lo != 0.0) + (g_hi != 0.0)
                    if math.isinf(g_lo) or math.isinf(g_hi):
                        undefined += 1
                        continue        # an undefined gap gives no dual bound: not certified
                    if not consistent:
                        continue        # a failed consistency check also withholds certification
                    f_lo = rmin["R_tilde"] - constant_term(inst, a.GRID[k], Kn)
                    f_hi = constant_term(inst, a.GRID[k + 1], Kn) - rmax["R_tilde"]
                    w_lo, w_hi = g_lo * abs(f_lo), g_hi * abs(f_hi)
                    widenings.append(max(w_lo, w_hi))
                    L = rmin["R_tilde"] - w_lo
                    U = rmax["R_tilde"] + w_hi + q["stage1"]["eps_sum"]
                    certified += U < L - a.tol(L)
                    margins.append((L - U) / max(abs(L), 1e-12))
            widest = f"{max(widenings):.3g} EUR m" if widenings else "N/A"
            tightest = f"{min(margins):.3g}" if margins else "N/A"
            print(f"envelope {variant} {K}: robust drops {base['robust_drop_count']}; certified {certified}; "
                  f"solves with nonzero gap {nonzero_gap}/{solves}; largest widening {widest}; "
                  f"undefined gaps {undefined}; R - R~ outside [0, eps] {inconsistent}; "
                  f"smallest relative margin {tightest}")


def joint_cap(rows: list[dict], I_total: float, j: int) -> float:
    return min(rows[j]["I_max"], I_total - math.fsum(r["I_min"] for i, r in enumerate(rows) if i != j))


def tstar_joint(rows: list[dict], I_total: float, j: int) -> float | None:
    r, cap = rows[j], joint_cap(rows, I_total, j)
    if r["D"] > 0.0 and cap > r["D"]:
        return r["tau"] * (1.0 - r["D"] / cap)
    return 0.0 if r["D"] > 0.0 else None   # cap at or below the shelter: the cure is never reachable


def h1b_joint_cap(report: dict) -> None:
    for variant in ("main", "c2"):
        res = a.load_dir(ROOT / f"{variant}_K20")
        n_prof = n_capped = n_lowered = 0
        for r in res.values():
            rows, I_total = r["rows"], r["I_total"]
            for j, row in enumerate(rows):
                if not (row.get("I_initial") or 0.0) > 0.0:
                    continue
                n_prof += 1
                if joint_cap(rows, I_total, j) < row["I_max"] - a.TOL_I:
                    n_capped += 1
                    eligible = row["D"] > 0 and row["S"] > 0 and row["I_max"] > row["S"] and a.tstar(row) is not None
                    n_lowered += eligible and a.tstar(row) - tstar_joint(rows, I_total, j) > 1e-12
        before, after, changed = Counter(), Counter(), 0
        for inst, ts in report[variant]["robust_positions"].items():
            r = res[inst]
            for t in ts:
                k = a.GRID.index(t)
                att = a.attribute(r, k)
                cats = set()
                for m in att["members"]:
                    row = r["rows"][m["j"]]
                    tj = tstar_joint(r["rows"], r["I_total"], m["j"])
                    eligible = row["D"] > 0 and row["S"] > 0 and row["I_max"] > row["S"] and tj is not None
                    if eligible and tj <= a.GRID[k] + 1e-12:
                        cats.add("support")
                    elif eligible and a.GRID[k] < tj <= a.GRID[k + 1] + 1e-12:
                        cats.add("same_cell")
                    else:
                        cats.add("non_h1_exit")
                cat = ("support" if "support" in cats else "same_cell" if "same_cell" in cats
                       else "non_h1_exit" if att["members"] else "other_source")
                before[att["category"]] += 1
                after[cat] += 1
                changed += cat != att["category"]
        print(f"joint cap {variant}: profitable {n_prof}; capped below I_max {n_capped}; "
              f"t_j* lowered for {n_lowered} eligible; categories {dict(before)} -> {dict(after)}; "
              f"changed {changed}")


def main() -> None:
    report = json.loads((ROOT / "report.json").read_text(encoding="utf-8"))
    envelope(report)
    h1b_joint_cap(report)


if __name__ == "__main__":
    main()
