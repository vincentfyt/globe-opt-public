"""E3 minimum-rate sweep on the Taxplorer CbCR instances (sweep stage).

Implements E3_CBCR_PREREGISTRATION.md (frozen at commit 0717955):
  - grid t_k = round(0.05 + 0.0025 k, 4), k = 0..120 (§1.2);
  - stage 1: globe_opt.solver.solve(problem, K) at every grid point, recording
    achieved T*, lower, eps_sum, Gamma, routes and the allocation (§1.2);
  - stage 2: with every profitable jurisdiction in an incremental piecewise-linear
    form (nodes from globe_opt's breakpoint functions, fill order enforced by
    binaries), minimise and maximise R~ subject to T~ <= T* + eps_k, where
    eps_k = eps_sum_k + tol(T*_k); report the exact evaluator T, G, R at both
    solutions and the exact-T check T <= T* + eps_k + eps_sum_k (§3.2);
  - variant "c2" sets S_j = 0.07 * I0_j for every profitable jurisdiction (§5).
All amounts are model units (EUR millions); T includes C_const (§3.1).

This script only computes and stores per-grid-point results; invariants, drops,
attribution and the descriptive analyses are in scripts/e3_analyze.py.

Run:  python scripts/e3_sweep.py --variant main --K 20 --sample 5
      python scripts/e3_sweep.py --variant main --K 80 --all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from globe_opt.evaluate import evaluate, evaluate_jurisdiction  # noqa: E402
from globe_opt._solver_common import HIGHS_THREADS  # noqa: E402
from globe_opt.milp import pwl_breakpoints  # noqa: E402
from globe_opt.model import GlobeProblem, Jurisdiction  # noqa: E402
from globe_opt.routing import route_problem, structural_breakpoints  # noqa: E402
from globe_opt.solver import solve  # noqa: E402

PREREG_COMMIT = "0717955718b26a25b3b29fe2e99f8933e99dc107"
INSTANCES = ROOT / "data" / "taxplorer" / "instances" / "theta_0.2_assets_only"
OUT_ROOT = ROOT / "data" / "taxplorer" / "e3"
GRID = tuple(round(0.05 + 0.0025 * k, 4) for k in range(121))
C2_S_RATIO = 0.07
SAMPLE_SEED = 20261004
# Stage 2 is solved to proven optimality, with the native tolerances globe_opt
# uses for its own certified MILP (HIGHS_MILP_FEASIBILITY_TOL, zero gaps).
HIGHS_OPTIONS = {"threads": HIGHS_THREADS, "mip_rel_gap": 0.0, "mip_abs_gap": 0.0, "primal_feasibility_tolerance": 1e-9,
                 "dual_feasibility_tolerance": 1e-9, "mip_feasibility_tolerance": 1e-9}
STAGE2_TIME_LIMIT = 600.0  # seconds per stage-2 MILP; a hit is recorded, never silently accepted


def tol(x: float) -> float:
    """Preregistered monetary tolerance tol(x) = 1e-8 + 1e-10 |x| (model units, §6.2)."""
    return 1e-8 + 1e-10 * abs(x)


ROUTE_CODE = {"R-convex-linear": "L", "R-convex-offset": "O", "R-pwl": "P"}


def load_instance(path: Path, variant: str) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = [dict(j) for j in doc["jurisdictions"]]
    if variant == "c2":
        for j in rows:
            if j["I_max"] > 0.0:
                j["S"] = C2_S_RATIO * j["I_initial"]
    elif variant != "main":
        raise ValueError(f"unknown variant {variant}")
    return {"id": doc["metadata"]["instance_id"], "rows": rows, "I_total": doc["I_total"],
            "C_const": doc["metadata"]["C_constant"], "fiscal_year_start": doc["fiscal_year_start"]}


def make_problem(inst: dict, t: float) -> GlobeProblem:
    return GlobeProblem(tuple(Jurisdiction.from_mapping(j) for j in inst["rows"]),
                        inst["I_total"], t, inst["fiscal_year_start"])


def nodes_for(j: Jurisdiction, t: float, K: int) -> tuple[float, ...]:
    """Stage-2 nodes (§3.2): box ends, in-box S/D/I*, and K uniform subintervals on the
    concave branch -- exactly globe_opt's pwl_breakpoints for D>0 and its structural
    partition for D=0 (no concave branch exists when D=0)."""
    if j.D > 0.0:
        return pwl_breakpoints(j, K=K, t_min=t)
    return structural_breakpoints(j, t_min=t)


def stage2(problem: GlobeProblem, t: float, K: int, cap_model: float, sense: str) -> dict:
    """Min or max R~ subject to budget, boxes and T~ <= cap_model (T excluding C_const)."""
    js = problem.jurisdictions
    active = [i for i, j in enumerate(js) if j.I_max > j.I_min]
    fixed_income = math.fsum(js[i].I_min for i in range(len(js)) if i not in set(active))
    obj, lo, hi, integ = [], [], [], []
    rows, cols, vals = [], [], []
    row_lo, row_hi = [], []
    blocks = {}
    T_const = R_const = I_const = 0.0

    def var(c, integer=False):
        obj.append(c); lo.append(0.0); hi.append(1.0); integ.append(1 if integer else 0)
        return len(obj) - 1

    for i in active:
        j = js[i]
        nodes = nodes_for(j, t, K)
        reps = [evaluate_jurisdiction(j, n, t_min=t) for n in nodes]
        Tv = [r.T_j for r in reps]
        Rv = [r.collected_top_up for r in reps]
        sign = 1.0 if sense == "min" else -1.0
        u = [var(sign * (Rv[p + 1] - Rv[p])) for p in range(len(nodes) - 1)]
        z = [var(0.0, integer=True) for _ in range(len(nodes) - 2)]
        blocks[i] = (nodes, Tv, Rv, u)
        T_const += Tv[0]; R_const += Rv[0]; I_const += nodes[0]
        # Fill order: u_{p+1} <= z_p <= u_p.
        for p, zp in enumerate(z):
            r = len(row_lo)
            rows += [r, r]; cols += [u[p + 1], zp]; vals += [1.0, -1.0]; row_lo.append(-np.inf); row_hi.append(0.0)
            r = len(row_lo)
            rows += [r, r]; cols += [zp, u[p]]; vals += [1.0, -1.0]; row_lo.append(-np.inf); row_hi.append(0.0)
    # Budget: sum_j I_j = I_total.
    r = len(row_lo)
    for i, (nodes, _, _, u) in blocks.items():
        for p, up in enumerate(u):
            rows.append(r); cols.append(up); vals.append(nodes[p + 1] - nodes[p])
    rhs = problem.I_total - I_const - fixed_income
    row_lo.append(rhs); row_hi.append(rhs)
    # Total-tax band: T~ <= cap.
    r = len(row_lo)
    for i, (_, Tv, _, u) in blocks.items():
        for p, up in enumerate(u):
            rows.append(r); cols.append(up); vals.append(Tv[p + 1] - Tv[p])
    row_lo.append(-np.inf); row_hi.append(cap_model - T_const)

    A = coo_matrix((vals, (rows, cols)), shape=(len(row_lo), len(obj))).tocsr()

    def run(presolve: bool):
        opts = dict(HIGHS_OPTIONS, time_limit=STAGE2_TIME_LIMIT, presolve=presolve)
        with warnings.catch_warnings():
            # SciPy forwards these native HiGHS options but labels them unknown (as in globe_opt.milp).
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=RuntimeWarning)
            return milp(c=np.asarray(obj), integrality=np.asarray(integ),
                        bounds=Bounds(np.asarray(lo), np.asarray(hi)),
                        constraints=LinearConstraint(A, np.asarray(row_lo), np.asarray(row_hi)), options=opts)

    start = time.perf_counter()
    res = run(True)
    retried = False
    if res.status == 2:
        # The stage-1 allocation always satisfies these constraints (T~ <= T* on every node graph), so a
        # reported infeasibility is a HiGHS presolve false positive on the tight band; re-solve without presolve.
        res, retried = run(False), True
    secs = time.perf_counter() - start
    out = {"status": int(res.status), "message": str(res.message), "seconds": secs,
           "n_binaries": int(sum(integ)), "n_vars": len(obj), "retried_without_presolve": retried}
    if res.x is None:
        return out
    alloc = [js[i].I_min for i in range(len(js))]
    T_tilde = T_const
    for i, (nodes, Tv, _, u) in blocks.items():
        x = np.clip(res.x[u], 0.0, 1.0)
        alloc[i] = nodes[0] + float(np.dot(x, np.diff(nodes)))
        T_tilde += float(np.dot(x, np.diff(Tv)))
    # Undo reconstruction roundoff on the budget only (never changes a box bound).
    resid = problem.I_total - math.fsum(alloc)
    if resid != 0.0:
        for i in sorted(active, key=lambda k: js[k].I_max - js[k].I_min, reverse=True):
            cand = alloc[i] + resid
            if js[i].I_min <= cand <= js[i].I_max:
                alloc[i] = cand
                break
    out.update({"allocation": alloc, "T_tilde_model": T_tilde,
                "R_tilde": R_const + (1.0 if sense == "min" else -1.0) * float(res.fun),
                "mip_gap": None if getattr(res, "mip_gap", None) is None else float(res.mip_gap)})
    return out


def totals(problem: GlobeProblem, alloc, C_const: float) -> dict:
    ev = evaluate(problem, alloc)
    return {"T": ev.total + C_const, "G": ev.Delta_statutory_total, "R": ev.collected_top_up_total,
            "C": ev.C_total + C_const}


def stage2_record(problem: GlobeProblem, t: float, K: int, rec: dict, C: float, sense: str) -> dict:
    """Stage 2 for one sense, with the exact evaluator totals and the §3.2 step-4 check."""
    T_star, eps_k, eps_sum = rec["stage1"]["T_star"], rec["eps_k"], rec["stage1"]["eps_sum"]
    s2 = stage2(problem, t, K, T_star + eps_k - C, sense)
    if "allocation" in s2:
        s2.update(totals(problem, s2["allocation"], C))
        s2["exact_T_ok"] = s2["T"] <= T_star + eps_k + eps_sum
        s2["band_ok"] = s2["T_tilde_model"] + C <= T_star + eps_k + 1e-9  # solver feasibility audit
    return s2


def repair_file(path: str, variant: str, K: int) -> tuple[str, int]:
    """Re-solve stage-2 points that a run without the presolve retry left infeasible; same model and options."""
    res = json.loads(Path(path).read_text(encoding="utf-8"))
    inst = load_instance(INSTANCES / f"{res['instance_id']}.json", variant)
    fixed = 0
    for rec in res["points"]:
        if "stage1" not in rec:
            continue
        for sense in ("min", "max"):
            q = rec.get(f"r{sense}", {})
            if "allocation" not in q and q.get("status") == 2:
                rec[f"r{sense}"] = stage2_record(make_problem(inst, rec["t"]), rec["t"], K, rec, inst["C_const"], sense)
                rec[f"r{sense}"]["repaired_from_status"] = 2
                fixed += 1
    if fixed:
        Path(path).write_text(json.dumps(encode_nonfinite(res), allow_nan=False), encoding="utf-8")
    return res["instance_id"], fixed


def run_instance(path: str, variant: str, K: int) -> dict:
    inst = load_instance(Path(path), variant)
    C = inst["C_const"]
    points = []
    for t in GRID:
        problem = make_problem(inst, t)
        rec = {"t": t}
        start = time.perf_counter()
        try:
            res = solve(problem, K=K)
        except Exception as exc:  # recorded, the grid point is then unusable
            rec["stage1_error"] = f"{type(exc).__name__}: {exc}"
            points.append(rec)
            continue
        routes = getattr(res, "routes", None) or route_problem(problem)
        s1 = totals(problem, res.allocation, C)
        T_star = res.total + C
        eps_sum = float(getattr(res, "eps_sum", 0.0))
        eps_k = eps_sum + tol(T_star)
        rec["stage1"] = {**s1, "T_star": T_star, "lower": res.lower + C, "eps_sum": eps_sum,
                         "gamma": res.gamma, "routes": "".join(ROUTE_CODE[r] for r in routes),
                         "allocation": list(res.allocation), "seconds": time.perf_counter() - start}
        rec["eps_k"] = eps_k
        for sense in ("min", "max"):
            rec[f"r{sense}"] = stage2_record(problem, t, K, rec, C, sense)
        points.append(rec)
    return {"instance_id": inst["id"], "variant": variant, "K": K, "C_const": C, "points": points,
            "rows": inst["rows"], "I_total": inst["I_total"]}


def nonfinite_paths(obj, path="") -> list[str]:
    if isinstance(obj, float):
        return [] if math.isfinite(obj) else [f"{path}={obj}"]
    if isinstance(obj, dict):
        return [p for k, v in obj.items() for p in nonfinite_paths(v, f"{path}.{k}")]
    if isinstance(obj, (list, tuple)):
        return [p for i, v in enumerate(obj) for p in nonfinite_paths(v, f"{path}[{i}]")]
    return []


def encode_nonfinite(obj):
    """Keep non-finite floats visible as strings ("inf", "-inf", "nan") instead of dropping them."""
    if isinstance(obj, float) and not math.isfinite(obj):
        return str(obj)
    if isinstance(obj, dict):
        return {k: encode_nonfinite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [encode_nonfinite(v) for v in obj]
    return obj


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--variant", choices=("main", "c2"), required=True)
    p.add_argument("--K", type=int, choices=(20, 80), required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--sample", type=int, help="random sample of instances (seed 20261004)")
    g.add_argument("--all", action="store_true")
    g.add_argument("--ids", nargs="+", help="explicit instance ids")
    g.add_argument("--repair", action="store_true",
                   help="re-solve stage-2 points left infeasible (status 2) by a run without the presolve retry")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--out", type=Path, default=OUT_ROOT)
    args = p.parse_args()

    files = sorted(f for f in INSTANCES.glob("*.json") if f.name != "build_report.json")
    if args.sample:
        files = random.Random(SAMPLE_SEED).sample(files, args.sample)
    elif args.ids:
        wanted = set(args.ids)
        files = [f for f in files if f.stem in wanted]
    out = args.out / f"{args.variant}_K{args.K}"
    if args.repair:
        targets = sorted(out.glob("*.json"))
        total = 0
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for fut in as_completed([pool.submit(repair_file, str(f), args.variant, args.K) for f in targets]):
                iid, fixed = fut.result()
                total += fixed
                if fixed:
                    print(f"  repaired {iid}: {fixed} point(s)", flush=True)
        print(f"{args.variant} K={args.K}: repaired {total} stage-2 point(s) in {len(targets)} files", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    (args.out / "RUN_INFO.json").write_text(json.dumps(
        {"preregistration_commit": PREREG_COMMIT, "grid": GRID, "c2_S_ratio": C2_S_RATIO,
         "highs_threads": HIGHS_THREADS,
         "highs_options": HIGHS_OPTIONS, "stage2_time_limit_s": STAGE2_TIME_LIMIT}, indent=1), encoding="utf-8")

    todo = [f for f in files if not (out / f"{f.stem}.json").exists()]
    print(f"{args.variant} K={args.K}: {len(files)} instances, {len(todo)} to run, {args.workers} workers", flush=True)
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(run_instance, str(f), args.variant, args.K): f for f in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            f = futs[fut]
            try:
                result = fut.result()
                bad = nonfinite_paths(result)
                if bad:
                    print(f"  NONFINITE {f.stem}: {len(bad)} value(s), e.g. {bad[:5]}", flush=True)
                    result = encode_nonfinite(result)
                (out / f"{f.stem}.json").write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
            except Exception as exc:
                print(f"  FAILED {f.stem}: {type(exc).__name__}: {exc}", flush=True)
                continue
            print(f"  [{n}/{len(todo)}] {f.stem}  {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
