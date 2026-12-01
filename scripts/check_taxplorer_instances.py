"""Acceptance check for Taxplorer GlobeProblem instances.

Samples instances written by scripts/build_taxplorer_instances.py and, for each:
  - constructs the GlobeProblem through Jurisdiction.from_mapping (the API path);
  - runs solve() (shape-routed dispatcher), solve_milp, solve_greedy and solve_lp.
    greedy and LP accept only all-D=0 problems; when an instance has D>0 they are
    expected to refuse, and are then also run on the same instance with every D
    set to 0 (labelled "D0 variant"), where greedy and LP must agree exactly;
  - checks every non-profitable jurisdiction has allocation 0 and T_j 0 in every
    solver result;
  - checks C reported = evaluator C_total + metadata.C_constant against an
    independent recomputation from the JSON (tau*max(I-D,0) + raw tax accrued).

Run:  python scripts/check_taxplorer_instances.py --dir data/taxplorer/instances/theta_0.2 --sample 5
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from globe_opt.baseline import evaluate_baseline  # noqa: E402
from globe_opt.greedy import solve_greedy  # noqa: E402
from globe_opt.lp import solve_lp  # noqa: E402
from globe_opt.milp import solve_milp  # noqa: E402
from globe_opt.model import GlobeProblem, Jurisdiction  # noqa: E402
from globe_opt.routing import route_problem  # noqa: E402
from globe_opt.solver import solve  # noqa: E402

REL_TOL = 1e-9


def build(doc: dict, *, zero_offsets: bool = False) -> GlobeProblem:
    rows = [dict(j, D=0.0) if zero_offsets else j for j in doc["jurisdictions"]]
    return GlobeProblem(tuple(Jurisdiction.from_mapping(j) for j in rows),
                        doc["I_total"], doc["t_min"], doc["fiscal_year_start"])


def timed(fn):
    start = time.perf_counter()
    try:
        return fn(), None, time.perf_counter() - start
    except Exception as exc:  # noqa: BLE001 - report every failure verbatim
        return None, f"{type(exc).__name__}: {exc}", time.perf_counter() - start


def close(a: float, b: float) -> bool:
    return abs(a - b) <= REL_TOL * max(1.0, abs(a), abs(b))


def check_result(doc: dict, result, *, zero_offsets: bool = False) -> dict:
    nonprofit = [i for i, j in enumerate(doc["jurisdictions"]) if j["I_max"] == 0.0]
    reports = result.evaluation.reports
    np_ok = all(result.allocation[i] == 0.0 and reports[i].T_j == 0.0 and reports[i].C == 0.0 for i in nonprofit)
    c_constant = doc["metadata"]["C_constant"]
    c_reported = result.evaluation.C_total + c_constant
    unit = doc["metadata"]["money_unit_eur"]  # metadata rows are raw EUR
    tax_np = math.fsum((m["tax_accrued"] or 0.0) for m in doc["metadata"]["jurisdictions"]
                       if m["class"] == "nonprofit") / unit
    c_independent = math.fsum(
        j["tau"] * max(income - (0.0 if zero_offsets else j["D"]), 0.0)
        for j, income in zip(doc["jurisdictions"], result.allocation) if j["I_max"] > 0.0
    ) + tax_np
    return {"T": result.total * unit, "C_reported": c_reported * unit, "nonprofit_ok": np_ok,
            "C_ok": close(c_reported, c_independent) and close(c_constant, tax_np),
            "budget_ok": close(math.fsum(result.allocation), doc["I_total"])}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--sample", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261004)
    p.add_argument("--K", type=int, default=20)
    p.add_argument("--all", action="store_true",
                   help="additionally run solve() on every instance and check the same invariants")
    args = p.parse_args()

    files = sorted(f for f in args.dir.glob("*.json") if f.name != "build_report.json")
    if args.all:
        failures = []
        for path in files:
            doc = json.loads(path.read_text(encoding="utf-8"))
            res, err, _ = timed(lambda: solve(build(doc), K=args.K))
            chk = None if err else check_result(doc, res)
            if err or not (chk["nonprofit_ok"] and chk["C_ok"] and chk["budget_ok"]):
                failures.append((path.name, err or chk))
        print(f"solve() over all {len(files)} instances: {len(failures)} failures")
        for name, why in failures:
            print(f"  {name}: {why}")
    chosen = random.Random(args.seed).sample(files, args.sample)
    all_ok = True
    for path in chosen:
        doc = json.loads(path.read_text(encoding="utf-8"))
        meta = doc["metadata"]
        print(f"\n=== {meta['instance_id']}  ({path.name})")
        problem, err, _ = timed(lambda: build(doc))
        if err:
            print(f"  construct: FAIL {err}")
            all_ok = False
            continue
        routes = route_problem(problem)
        unit = meta["money_unit_eur"]
        n_np = sum(j["I_max"] == 0.0 for j in doc["jurisdictions"])
        n_d = sum(j["D"] > 0.0 for j in doc["jurisdictions"])
        print(f"  construct: OK   profitable={len(routes) - n_np} nonprofit={n_np} D>0={n_d} "
              f"I_total={doc['I_total'] * unit:.6g} EUR  C_constant={meta['C_constant'] * unit:.6g} EUR  "
              f"(model unit = {unit:g} EUR)")
        print(f"  routes: " + ", ".join(f"{r}={routes.count(r)}" for r in sorted(set(routes))))
        base = evaluate_baseline(problem)
        print(f"  baseline (I_initial): T={base.total * unit:.6g}  C+const={(base.C_total + meta['C_constant']) * unit:.6g}  "
              f"observed tax (kept rows)={math.fsum((m['tax_accrued'] or 0.0) for m in meta['jurisdictions']):.6g}")

        runs = [("solve()", lambda: solve(problem, K=args.K), False),
                ("milp", lambda: solve_milp(problem, K=args.K), False),
                ("greedy", lambda: solve_greedy(problem), False),
                ("lp", lambda: solve_lp(problem), False)]
        if n_d:
            p0 = build(doc, zero_offsets=True)
            base0 = evaluate_baseline(p0)
            runs += [("greedy [D0 variant]", lambda: solve_greedy(p0), True),
                     ("lp [D0 variant]", lambda: solve_lp(p0), True)]
        totals = {}
        for label, fn, zero_offsets in runs:
            res, err, secs = timed(fn)
            if err:
                expected = ("requires all D_j = 0" in err and n_d) or ("requires some D_j > 0" in err and not n_d)
                print(f"  {label:<20} {'refused (expected)' if expected else 'FAIL'}: {err}  [{secs:.2f}s]")
                all_ok &= bool(expected)
                continue
            chk = check_result(doc, res, zero_offsets=zero_offsets)
            totals[label] = res.total
            extra = ""
            if hasattr(res, "gamma"):
                extra = f" gamma={res.gamma * unit:.3g} eps_sum={getattr(res, 'eps_sum', 0.0) * unit:.3g} EUR"
            ref = base0.total if zero_offsets else base.total  # each variant against its own baseline
            saving = (ref - res.total) / ref if ref else float("nan")
            print(f"  {label:<20} T={chk['T']:.6g} (saving {saving:.2%}) C+const={chk['C_reported']:.6g}{extra}  "
                  f"nonprofit=0:{chk['nonprofit_ok']} C_check:{chk['C_ok']} budget:{chk['budget_ok']}  [{secs:.2f}s]")
            all_ok &= chk["nonprofit_ok"] and chk["C_ok"] and chk["budget_ok"]
        if "greedy [D0 variant]" in totals and "lp [D0 variant]" in totals:
            agree = close(totals["greedy [D0 variant]"], totals["lp [D0 variant]"])
            print(f"  D0 variant greedy vs lp agree: {agree}")
            all_ok &= agree
        if "solve()" in totals and "milp" in totals:
            agree = close(totals["solve()"], totals["milp"])
            print(f"  solve() vs milp agree: {agree}")
    print(f"\nALL CHECKS PASSED: {all_ok}")


if __name__ == "__main__":
    main()
