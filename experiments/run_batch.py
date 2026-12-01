"""Seeded batch runner with optional Section 4 instance summaries.

The default retains the legacy generator and jurisdiction CSV. Summary mode
adds QDMTT and zero-S sampling and a second CSV; see EXPERIMENTS_SPEC.md.
This module does not fit regressions or implement the E1/E2/E3 designs.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
from typing import Sequence

import numpy as np
import scipy

from globe_opt.baseline import evaluate_baseline
from globe_opt.classify import classify_allocation
from globe_opt.milp import MILPResult
from globe_opt.model import T_MIN, GlobeProblem, Jurisdiction, validate_t_min
from globe_opt.routing import R_CONVEX_OFFSET
from globe_opt.solver import solve


DEFAULT_SEED = 20240316
"""Seed used for the paper's deterministic batch stub."""

CARVE_OUT_MIN_FRACTION = 3 / 20
"""Smallest carve-out drawn for an offset jurisdiction, as a share of ``D``.

This is a *share of the offset*, not a tax rate.  It happens to equal the
paper's default minimum rate, and that coincidence is exactly what made the
old hardcoded generator hard to sweep safely: it is named here so the two can
never again be confused for one another.
"""

CARVE_OUT_MAX_FRACTION = 0.8
"""Largest carve-out drawn for an offset jurisdiction, as a share of ``D``."""

QDMTT_PROBABILITY = 0.2
"""Independent per-jurisdiction probability in opt-in summary mode."""

ZERO_S_PROBABILITY = 0.25
"""Independent probability of zero carve-out in opt-in summary mode."""

INSTANCE_FIELDS = [
    "seed", "instance_count", "instance", "t_min", "K", "python_version",
    "numpy_version", "scipy_version", "generator_version", "runner_sha256",
    "parameter_ranges", "excluded_zero_baseline_count",
    "n", "I_total", "T_baseline", "T_opt", "saving",
    "collected_top_up_baseline", "collected_top_up_opt", "aggregate_width",
    "width_to_income", "tau_dispersion", "n_qdmtt", "qdmtt_income_share",
    "carve_out_income_share", "solver_route", "eps_sum", "gamma",
    "carve_out_intensity", "sheltered_share",
]


def summary_path(output: str | Path) -> Path:
    """Name the second CSV beside the jurisdiction-level output."""
    path = Path(output)
    return path.with_name(path.stem + "_instances.csv")


def _summary_metadata(seed: int, instances: int, K: int, n_min: int, n_max: int) -> dict:
    return {
        "seed": seed, "instance_count": instances, "K": K,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "generator_version": "batch-summary-v2",
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "parameter_ranges": json.dumps({
            "rng": "random.Random / MT19937; one sequential stream",
            "n_inclusive": [n_min, n_max],
            "offset_count": "0 on even instance IDs; uniform 1..min(2,n) on odd IDs; first rows",
            "I_min_uniform": [0.0, 8.0],
            "offset_tau_uniform": [0.18, 0.35], "offset_D_uniform": [8.0, 35.0],
            "offset_S_fraction_uniform": [CARVE_OUT_MIN_FRACTION, CARVE_OUT_MAX_FRACTION],
            "nonoffset_tau_uniform": [0.0, 0.35], "nonoffset_D": 0.0,
            "nonoffset_S_uniform": [0.0, 50.0],
            "zero_S_probability": ZERO_S_PROBABILITY,
            "zero_S_draw_order": "one uniform draw after each raw S draw, before I_max",
            "offset_upper": "max(I_min, finite istar_at(t_min) else D) + uniform(5,60)",
            "nonoffset_upper": "I_min + uniform(10,100)",
            "phi_uniform": [0.0, 1.0], "qdmtt_probability": QDMTT_PROBABILITY,
            "qdmtt_phi": 1.0,
            "qdmtt_draw_order": "one uniform draw after each raw phi draw",
            "I_total": "uniform(sum(I_min), sum(I_max)); drawn after all jurisdictions",
            "baseline": "globe_opt.baseline.evaluate_baseline; derived_width_proportional",
            "income_share_weights": "baseline income / I_total",
            "tau_dispersion": "unweighted population standard deviation (ddof=0)",
        }, sort_keys=True, separators=(",", ":")),
    }


def _instance_summary(problem: GlobeProblem, result, baseline) -> dict:
    jurisdictions = problem.jurisdictions
    width = math.fsum(j.I_max - j.I_min for j in jurisdictions)
    # For this generator, raw random() is strictly below 1. Only the QDMTT
    # override can produce phi=1; this is not a rule for arbitrary user inputs.
    qdmtt = tuple(j.phi == 1.0 for j in jurisdictions)
    if isinstance(result, MILPResult):
        route = "pwl"
    elif R_CONVEX_OFFSET in result.routes:
        route = "convex-offset"
    else:
        route = "linear"
    return {
        "t_min": problem.t_min, "n": len(jurisdictions), "I_total": problem.I_total,
        "T_baseline": baseline.total, "T_opt": result.evaluation.total,
        "saving": ((baseline.total - result.evaluation.total) / baseline.total
                   if baseline.total != 0 else None),
        "collected_top_up_baseline": baseline.collected_top_up_total,
        "collected_top_up_opt": result.evaluation.collected_top_up_total,
        "aggregate_width": width, "width_to_income": width / problem.I_total,
        "tau_dispersion": statistics.pstdev(j.tau for j in jurisdictions),
        "n_qdmtt": sum(qdmtt),
        "qdmtt_income_share": math.fsum(r.I for r, flag in zip(baseline.reports, qdmtt, strict=True) if flag) / problem.I_total,
        "carve_out_income_share": math.fsum(r.I for r, j in zip(baseline.reports, jurisdictions, strict=True) if j.S > 0) / problem.I_total,
        "carve_out_intensity": math.fsum(j.S for j in jurisdictions) / problem.I_total,
        "sheltered_share": math.fsum(min(j.S, r.I) for j, r in zip(jurisdictions, baseline.reports, strict=True)) / problem.I_total,
        "solver_route": route, "eps_sum": result.eps_sum, "gamma": result.gamma,
    }


def _validate_n_range(n_min: int, n_max: int) -> None:
    if (any(isinstance(n, bool) or not isinstance(n, int) for n in (n_min, n_max))
            or not 2 <= n_min <= n_max):
        raise ValueError("jurisdiction counts must be integers satisfying 2 <= n_min <= n_max")



def sample_income_upper(rng: random.Random, jurisdiction: Jurisdiction, t_min: float) -> float:
    """Draw the original upper-bound law; also used by the opt-in E2 design."""
    if jurisdiction.D > 0:
        cure = jurisdiction.istar_at(t_min)
        anchor = cure if math.isfinite(cure) else jurisdiction.D
        return max(jurisdiction.I_min, anchor) + rng.uniform(5.0, 60.0)
    return jurisdiction.I_min + rng.uniform(10.0, 100.0)


def generate_seeded_problem(
    rng: random.Random,
    instance: int,
    *,
    t_min: float = T_MIN,
    sample_qdmtt: bool = False,
    sample_zero_s: bool = False,
    n_min: int = 2,
    n_max: int = 4,
) -> GlobeProblem:
    """Generate one seeded, feasible input for the paper's solver benchmark.

    The offset jurisdictions are sized so their box straddles the cure
    threshold at ``t_min``.  That threshold is read off the jurisdiction
    itself via :meth:`Jurisdiction.istar_at`, never re-derived here, so a
    swept rate cannot leave generation and solving disagreeing. Opting into
    QDMTT adds one draw after each raw phi draw; the default consumes no extra
    draws and preserves the legacy stream exactly. Opt-in zero-S sampling
    adds a draw after raw S and replaces it by zero with probability 1/4.
    """

    minimum_rate = validate_t_min(t_min)
    _validate_n_range(n_min, n_max)
    n = rng.randint(n_min, n_max)
    with_offsets = instance % 2 == 1
    incentive_count = rng.randint(1, min(2, n)) if with_offsets else 0
    jurisdictions: list[Jurisdiction] = []
    for index in range(n):
        lower = rng.uniform(0.0, 8.0)
        if index < incentive_count:
            tau = rng.uniform(0.18, 0.35)
            offset = rng.uniform(8.0, 35.0)
            carve_out = rng.uniform(
                CARVE_OUT_MIN_FRACTION * offset,
                CARVE_OUT_MAX_FRACTION * offset,
            )
        else:
            tau = rng.uniform(0.0, 0.35)
            offset = 0.0
            carve_out = rng.uniform(0.0, 50.0)

        if sample_zero_s and rng.random() < ZERO_S_PROBABILITY:
            carve_out = 0.0

        # I_max is the only primitive that depends on the cure threshold, so
        # the jurisdiction is built with a provisional box and then asked for
        # its own threshold.  Draw order is unchanged: I_max then phi.
        provisional = Jurisdiction(
            name=f"instance_{instance}_J{index + 1}",
            tau=tau,
            S=carve_out,
            D=offset,
            phi=0.0,
            I_min=lower,
            I_max=lower,
        )
        upper = sample_income_upper(rng, provisional, minimum_rate)
        phi = rng.random()
        qdmtt = sample_qdmtt and rng.random() < QDMTT_PROBABILITY
        jurisdictions.append(replace(provisional, phi=1.0 if qdmtt else phi, I_max=upper))

    total_min = sum(jurisdiction.I_min for jurisdiction in jurisdictions)
    total_max = sum(jurisdiction.I_max for jurisdiction in jurisdictions)
    total = rng.uniform(total_min, total_max)
    return GlobeProblem(tuple(jurisdictions), total, minimum_rate)


def run_batch(
    output: str | Path,
    *,
    seed: int = DEFAULT_SEED,
    instances: int = 10,
    K: int = 20,
    t_min: float = T_MIN,
    emit_instance_summary: bool = False,
    n_min: int = 2,
    n_max: int = 4,
) -> Path:
    """Write seeded per-jurisdiction rows and paper certificates to CSV.

    ``t_min`` is recorded on every row so a results file says which minimum
    rate produced it, and the same rate drives both generation and solving.
    Summary mode enables QDMTT/zero-S sampling and adds an instance CSV. The return
    value remains the jurisdiction CSV path for existing callers.
    """

    if isinstance(instances, bool) or not isinstance(instances, int) or instances < 0:
        raise ValueError("instances must satisfy instances >= 0")
    if emit_instance_summary and instances == 0:
        raise ValueError("instance summary requires instances >= 1 so run metadata can be recorded")
    if isinstance(K, bool) or not isinstance(K, int) or K < 1:
        raise ValueError("K must be a positive integer number of subintervals")
    minimum_rate = validate_t_min(t_min)
    _validate_n_range(n_min, n_max)
    rng = random.Random(seed)
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "seed",
        "t_min",
        "instance",
        "numpy_version",
        "scipy_version",
        "method",
        "name",
        "tau",
        "S",
        "D",
        "phi",
        "I_min",
        "I_max",
        "I_total",
        "I",
        "C",
        "rho",
        "E",
        "Delta_statutory",
        "collected_top_up",
        "T_j",
        "tags",
        "lower",
        "achieved",
        "gamma",
        "eps_sum",
    ]
    summaries = []
    if emit_instance_summary:
        fieldnames.extend(("qdmtt", "I_baseline"))
        metadata = _summary_metadata(seed, instances, K, n_min, n_max)
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for instance in range(instances):
            problem = generate_seeded_problem(rng, instance, t_min=minimum_rate,
                                              sample_qdmtt=emit_instance_summary,
                                              sample_zero_s=emit_instance_summary,
                                              n_min=n_min, n_max=n_max)
            # ``solve`` reads the rate off the instance, so carrying it on the
            # problem is what keeps the solver and the generator in step.
            assert problem.t_min == minimum_rate
            result = solve(problem, K=K)
            baseline = evaluate_baseline(problem) if emit_instance_summary else None
            if emit_instance_summary:
                summaries.append({**metadata, "instance": instance,
                                  **_instance_summary(problem, result, baseline)})
            method = "milp" if isinstance(result, MILPResult) else "lp"
            tags = classify_allocation(problem, result.allocation)
            for index, (jurisdiction, report, report_tags) in enumerate(zip(
                problem.jurisdictions,
                result.evaluation.reports,
                tags,
                strict=True,
            )):
                writer.writerow(
                    {
                        "seed": seed,
                        "t_min": problem.t_min,
                        "instance": instance,
                        "numpy_version": np.__version__,
                        "scipy_version": scipy.__version__,
                        "method": method,
                        "name": jurisdiction.name,
                        "tau": jurisdiction.tau,
                        "S": jurisdiction.S,
                        "D": jurisdiction.D,
                        "phi": jurisdiction.phi,
                        "I_min": jurisdiction.I_min,
                        "I_max": jurisdiction.I_max,
                        "I_total": problem.I_total,
                        "I": report.I,
                        "C": report.C,
                        "rho": report.rho,
                        "E": report.E,
                        "Delta_statutory": report.Delta_statutory,
                        "collected_top_up": report.collected_top_up,
                        "T_j": report.T_j,
                        "tags": "|".join(report_tags),
                        "lower": result.lower,
                        "achieved": result.achieved,
                        "gamma": result.gamma,
                        "eps_sum": result.eps_sum,
                        **({"qdmtt": jurisdiction.phi == 1.0,
                            "I_baseline": baseline.reports[index].I}
                           if emit_instance_summary else {}),
                    }
                )
    if emit_instance_summary:
        excluded = sum(row["T_baseline"] == 0 for row in summaries)
        with summary_path(destination).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=INSTANCE_FIELDS)
            writer.writeheader()
            for row in summaries:
                writer.writerow({**row, "excluded_zero_baseline_count": excluded})
        print(f"Instance summary: {summary_path(destination)}; instances={instances}; excluded_zero_baseline={excluded}")
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    """Run the paper's seeded CSV batch stub from the command line."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="batch_results.csv")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--instances", type=int, default=10)
    parser.add_argument("--K", type=int, default=20)
    parser.add_argument("--n-min", type=int, default=2)
    parser.add_argument("--n-max", type=int, default=4)
    parser.add_argument("--emit-instance-summary", action="store_true",
                        help="Enable QDMTT/zero-S sampling and write <output-stem>_instances.csv")
    parser.add_argument(
        "--t-min",
        type=float,
        default=T_MIN,
        help="GloBE minimum rate driving both generation and solving",
    )
    arguments = parser.parse_args(argv)
    run_batch(
        arguments.output,
        seed=arguments.seed,
        instances=arguments.instances,
        K=arguments.K,
        t_min=arguments.t_min,
        emit_instance_summary=arguments.emit_instance_summary,
        n_min=arguments.n_min, n_max=arguments.n_max,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
