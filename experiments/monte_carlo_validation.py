"""Monte Carlo validation of the paper's appendix (label app:computation),
rebuilt on the current globe_opt.

The code that produced the original appendix numbers is lost; this script
re-implements the design the appendix describes, on the current certified
solver. Where the appendix is silent, the choice made here is stated below.

Design (from the appendix)
  seed 20260711; N = 5,000 scenarios per bound width w in {0.1, 0.3, 0.5, 0.8};
  n ~ U{3..8}; statutory rates mixed below/above t_min; S_j, D_j drawn
  independently of the box bounds; phi_j = 1 with probability 0.8, else U(0,1).

Choices not stated in the appendix (made here)
  t_min = 0.15.  Scenario s of width index i uses
  numpy.random.default_rng([20260711, i, s]).
  I_j^0 ~ U(20, 200); I_j^min = (1-w) I_j^0, I_j^max = (1+w) I_j^0;
  I_total = sum_j I_j^0, and the baseline allocation is I^0 itself.
  tau_j ~ U(0, 0.15) or U(0.15, 0.35) with probability 1/2 each.
  S_j = s_j I_j^0 with s_j ~ U(0, 1.5); D_j = 0 with probability 1/2,
  else D_j = d_j I_j^0 with d_j ~ U(0, 1.5).  (Scaled by I_j^0 so the kinks
  can fall inside or outside the box; not conditioned on the box.)

Checks
  solver      globe_opt.solve(problem, K=20) on every scenario, and the exact
              corner enumeration of Cor. 3.3 on every scenario (n <= 8):
              enum <= achieved <= enum + Gamma, Gamma <= eps_sum.
  invariants  on the solver's allocation, exact evaluator:
              (a) Delta_j = 0 whenever rho_j >= t_min;  (b) Delta_j >= 0;
              (c) no positive top-up where tau_j > t_min and D_j = 0 (I_j > 0);
              (d) tau_j > t_min, D_j > 0: Delta_j > 0 only below I_j^*,
                  Delta_j = 0 at or above it;
              (e) T(optimum) <= T(baseline).
  corners     corner-push (the exchange step of Prop. 3.3's proof) applied to
              the solver allocation; count coordinates strictly inside a piece
              (pieces split at the box ends and the in-box S_j, D_j, I_j^*).
  taxonomy    eligible incentive jurisdictions (Prop. 3.2: tau_j > t_min,
              phi_j > 0, D_j > S_j > 0) with at least one of S_j, D_j, I_j^*
              inside the box, classified at the corner-pushed allocation:
              starve (I <= S), pre-D interior (S < I < D), shelter-fill
              (I = D), dilution interior (D < I < I^*), feed (I = I^*),
              pinned (I > I^*).
  kink jump   one-sided slopes of T_j at D_j for eligible jurisdictions with
              D_j inside the box, against eq. (3.20).
  flexibility relative saving (T(I^0) - T^*) / T(I^0) per scenario with
              T(I^0) > 0; OLS of saving on (w, w^2) without intercept.

Run:  python -m experiments.monte_carlo_validation --output-dir artifacts/experiments/monte-carlo-validation
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy

from globe_opt.enumeration import solve_enumeration
from globe_opt.evaluate import evaluate, evaluate_jurisdiction
from globe_opt.model import GlobeProblem, Jurisdiction
from globe_opt.routing import structural_breakpoints
from globe_opt.solver import solve

SEED = 20260711
WIDTHS = (0.1, 0.3, 0.5, 0.8)
N_PER_WIDTH = 5_000
T_MIN = 0.15
K = 20
TOL = 1e-9          # absolute, model units, for "at a point" and invariant checks
CHECK_TOL = 1e-7    # bracketing tolerance, as in tests/test_cross.py


def scenario(width_index: int, s: int) -> GlobeProblem:
    w = WIDTHS[width_index]
    rng = np.random.default_rng([SEED, width_index, s])
    n = int(rng.integers(3, 9))
    jurisdictions = []
    for j in range(n):
        u = rng.random(7)
        I0 = 20.0 + 180.0 * u[0]
        tau = 0.15 * u[1] if u[2] < 0.5 else 0.15 + 0.20 * u[1]
        S = 1.5 * u[3] * I0
        D = 0.0 if u[4] < 0.5 else 1.5 * u[5] * I0
        phi = 1.0 if u[6] < 0.8 else float(rng.random())
        jurisdictions.append(Jurisdiction(f"J{j + 1}", tau, S, D, phi, (1 - w) * I0, (1 + w) * I0, I0))
    return GlobeProblem(tuple(jurisdictions), None, T_MIN)


def tolerance(x: float) -> float:
    return TOL * max(1.0, abs(x))


def pieces(j: Jurisdiction) -> tuple[float, ...]:
    return structural_breakpoints(j, t_min=T_MIN)


def interior(j: Jurisdiction, x: float) -> bool:
    return not any(abs(x - p) <= tolerance(p) for p in pieces(j))


def piece_bounds(j: Jurisdiction, x: float) -> tuple[float, float]:
    bp = pieces(j)
    left = max(p for p in bp if p < x)
    right = min(p for p in bp if p > x)
    return left, right


def corner_push(problem: GlobeProblem, allocation: list[float]) -> list[float]:
    """Prop. 3.3's exchange step until at most one coordinate is piece-interior."""
    js = problem.jurisdictions
    alloc = list(allocation)
    for _ in range(4 * len(js)):
        inside = [i for i, j in enumerate(js) if interior(j, alloc[i])]
        if len(inside) < 2:
            break
        i, k = inside[0], inside[1]
        li, ri = piece_bounds(js[i], alloc[i])
        lk, rk = piece_bounds(js[k], alloc[k])
        t_plus = min(ri - alloc[i], alloc[k] - lk)      # move income from k to i
        t_minus = -min(alloc[i] - li, rk - alloc[k])    # move income from i to k

        def g(t: float) -> float:
            return (evaluate_jurisdiction(js[i], alloc[i] + t, t_min=T_MIN).T_j
                    + evaluate_jurisdiction(js[k], alloc[k] - t, t_min=T_MIN).T_j)

        t = t_plus if g(t_plus) <= g(t_minus) else t_minus
        alloc[i] += t
        alloc[k] -= t
    return alloc


def eligible(j: Jurisdiction) -> bool:
    if not (j.tau > T_MIN and j.phi > 0 and j.D > j.S > 0):
        return False
    return any(j.I_min <= p <= j.I_max for p in (j.S, j.D, j.istar_at(T_MIN)))


def strategy(j: Jurisdiction, x: float) -> str:
    istar = j.istar_at(T_MIN)
    if x <= j.S + tolerance(j.S):
        return "starve"
    if abs(x - j.D) <= tolerance(j.D):
        return "shelter_fill"
    if x < j.D:
        return "pre_D_interior"
    if abs(x - istar) <= tolerance(istar):
        return "feed"
    if x < istar:
        return "dilution_interior"
    return "pinned"


def slope(j: Jurisdiction, x: float, h: float) -> float:
    return (evaluate_jurisdiction(j, x + h, t_min=T_MIN).T_j - evaluate_jurisdiction(j, x, t_min=T_MIN).T_j) / h


def run_one(args: tuple[int, int]) -> dict:
    width_index, s = args
    problem = scenario(width_index, s)
    js = problem.jurisdictions
    result = solve(problem, K=K)
    enum = solve_enumeration(problem)
    alloc = list(result.allocation)
    ev = evaluate(problem, alloc)
    base = evaluate(problem, [j.I_initial for j in js])

    bracket_ok = (enum.achieved <= result.achieved + CHECK_TOL
                  and result.achieved <= enum.achieved + result.gamma + CHECK_TOL
                  and result.gamma <= result.eps_sum + CHECK_TOL)

    violations = Counter()
    for j, rep in zip(js, ev.reports):
        if rep.rho is not None and rep.rho >= T_MIN and rep.Delta_statutory > TOL:
            violations["a"] += 1
        if rep.Delta_statutory < -TOL:
            violations["b"] += 1
        if j.tau > T_MIN and j.D == 0.0 and rep.I > 0 and rep.Delta_statutory > TOL:
            violations["c"] += 1
        if j.tau > T_MIN and j.D > 0.0 and rep.I > 0:
            istar = j.istar_at(T_MIN)
            if rep.I >= istar - tolerance(istar) and rep.Delta_statutory > TOL:
                violations["d"] += 1
    if ev.total > base.total + tolerance(base.total):
        violations["e"] += 1

    pushed = corner_push(problem, alloc)
    pushed_total = evaluate(problem, pushed).total
    interior_count = sum(interior(j, x) for j, x in zip(js, pushed))
    push_cost_ok = pushed_total <= ev.total + CHECK_TOL

    strategies = Counter(strategy(j, x) for j, x in zip(js, pushed) if eligible(j))

    jump_errors = []
    for j in js:
        if eligible(j) and j.I_min < j.D < j.I_max:
            h = 1e-6 * max(1.0, j.D)
            measured = slope(j, j.D, h) - slope(j, j.D - h, h)
            predicted = j.tau * ((1 - j.phi) + j.phi * j.S / j.D)
            jump_errors.append(abs(measured - predicted) / predicted)

    saving = (base.total - ev.total) / base.total if base.total > 0 else None
    return {"w": WIDTHS[width_index], "scenario": s, "n": len(js), "method": type(result).__name__,
            "achieved": result.achieved, "enum": enum.achieved, "gamma": result.gamma, "eps_sum": result.eps_sum,
            "bracket_ok": bracket_ok, "violations": dict(violations), "interior_after_push": interior_count,
            "push_cost_ok": push_cost_ok, "strategies": dict(strategies), "jump_errors": jump_errors,
            "baseline": base.total, "saving": saving}


def summarize(rows: list[dict]) -> dict:
    out = {"per_width": {}}
    for w in WIDTHS:
        r = [x for x in rows if x["w"] == w]
        strat = Counter()
        for x in r:
            strat.update(x["strategies"])
        sf = strat["starve"] + strat["shelter_fill"] + strat["feed"]
        cured = strat["feed"] + strat["pinned"]
        sav = [x["saving"] for x in r if x["saving"] is not None]
        interior = Counter(x["interior_after_push"] for x in r)
        out["per_width"][str(w)] = {
            "scenarios": len(r),
            "bracket_failures": sum(not x["bracket_ok"] for x in r),
            "invariant_violations": dict(sum((Counter(x["violations"]) for x in r), Counter())),
            "push_cost_increases": sum(not x["push_cost_ok"] for x in r),
            "interior_after_push": {str(k): v for k, v in sorted(interior.items())},
            "mean_interior_after_push": sum(x["interior_after_push"] for x in r) / len(r),
            "strategies": dict(strat),
            "shelter_fill_share_of_starve_shelter_feed": strat["shelter_fill"] / sf if sf else None,
            "feed_exact_share_of_cured": strat["feed"] / cured if cured else None,
            "mean_relative_saving": sum(sav) / len(sav),
            "saving_scenarios": len(sav),
            "milp_share": sum(x["method"] == "MILPResult" for x in r) / len(r),
        }
    jumps = [e for x in rows for e in x["jump_errors"]]
    out["kink_jump_checks"] = len(jumps)
    out["kink_jump_max_rel_error"] = max(jumps) if jumps else None
    pts = [(x["w"], x["saving"]) for x in rows if x["saving"] is not None]
    w = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    X = np.column_stack([w, w ** 2])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sigma2 = resid @ resid / (len(y) - 2)
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    out["flexibility_fit"] = {"a_w": beta[0], "b_w2": beta[1], "se_a": se[0], "se_b": se[1],
                              "t_b": beta[1] / se[1], "n": len(y)}
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--per-width", type=int, default=N_PER_WIDTH)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)
    a.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(i, s) for i in range(len(WIDTHS)) for s in range(a.per_width)]
    started = time.perf_counter()
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as pool:
            rows = list(pool.map(run_one, jobs, chunksize=50))
    else:
        rows = [run_one(job) for job in jobs]
    summary = summarize(rows)
    summary["run"] = {"seed": SEED, "widths": WIDTHS, "per_width": a.per_width, "K": K, "t_min": T_MIN,
                      "seconds": time.perf_counter() - started, "python": platform.python_version(),
                      "numpy": np.__version__, "scipy": scipy.__version__}
    (a.output_dir / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (a.output_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()
