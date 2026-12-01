"""Distribution-free E1 tables from saved CSVs; no fitting or new solves.

python -m experiments.e1_distribution --input artifacts/experiments/e1/jurisdictions_instances.csv --jurisdictions artifacts/experiments/e1/jurisdictions.csv
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

# Fixed IDs identified in the archived original-fit residual report, in rank order.
# Selecting them here never re-fits that rejected model.
CASE_IDS = (1239, 1, 1535, 688, 1542)
RUN_FIELDS = ("seed", "instance_count", "t_min", "K", "python_version", "numpy_version",
              "scipy_version", "generator_version", "runner_sha256", "parameter_ranges")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def saving_summary(values):
    if not values:
        return dict(n=0, min=None, q25=None, median=None, q75=None, max=None)
    quantiles = np.quantile(values, [0, .25, .5, .75, 1], method="linear")
    return {"n": len(values), **dict(zip(("min", "q25", "median", "q75", "max"), map(float, quantiles)))}


def quantile_bins(values, count):
    """Empirical quantile cutpoints; ties stay together in the lower bin.

    Bin 1 includes both endpoints; others are (lower, upper]. Repeated
    cutpoints may produce empty bins, which are retained and reported.
    """
    if not values or count < 1 or not all(math.isfinite(v) for v in values):
        raise ValueError("Quantile bins require finite data and a positive count")
    edges = np.quantile(values, np.linspace(0, 1, count + 1), method="linear")
    labels = np.searchsorted(edges[1:-1], values, side="left")
    return edges, labels


def decile_table(rows, predictor):
    edges, labels = quantile_bins([r[predictor] for r in rows], 10)
    bins = []
    for index in range(10):
        members = [r for r, label in zip(rows, labels, strict=True) if label == index]
        bins.append({"decile": index + 1, "lower": float(edges[index]), "upper": float(edges[index + 1]),
                     **saving_summary([r["saving"] for r in members])})
    medians = [b["median"] for b in bins]
    adjacent = [b - a if a is not None and b is not None else None for a, b in zip(medians, medians[1:])]
    nonempty = [b for b in bins if b["n"]]
    return {"predictor": predictor, "bins": bins,
            "median_shift": {"last_minus_first_nonempty": nonempty[-1]["median"] - nonempty[0]["median"],
                             "adjacent_changes": adjacent,
                             "strict_decreases": sum(v < 0 for v in adjacent if v is not None),
                             "peak_decile": max(nonempty, key=lambda b: b["median"])["decile"]}}


def two_way_table(rows):
    width_edges, widths = quantile_bins([r["width_to_income"] for r in rows], 3)
    tau_edges, taus = quantile_bins([r["tau_dispersion"] for r in rows], 3)
    cells = []
    for w in range(3):
        for t in range(3):
            values = [r["saving"] for r, a, b in zip(rows, widths, taus, strict=True) if a == w and b == t]
            cells.append({"width_tercile": w + 1, "tau_tercile": t + 1, **saving_summary(values)})
    return {"width_edges": width_edges.tolist(), "tau_edges": tau_edges.tolist(), "cells": cells}


def load_data(input_path, jurisdiction_path):
    summaries, jurisdictions = read_csv(input_path), read_csv(jurisdiction_path)
    if not summaries:
        raise ValueError("Empty instance CSV")
    metadata = {k: summaries[0][k] for k in RUN_FIELDS}
    if any(any(r[k] != metadata[k] for k in RUN_FIELDS) for r in summaries):
        raise ValueError("Mixed run metadata")
    if len(summaries) != int(metadata["instance_count"]) or len({r["instance"] for r in summaries}) != len(summaries):
        raise ValueError("Instance counts/IDs disagree")
    grouped = defaultdict(list)
    for row in jurisdictions:
        grouped[row["instance"]].append(row)
    if set(grouped) != {r["instance"] for r in summaries}:
        raise ValueError("Jurisdiction and summary IDs disagree")
    included, excluded = [], 0
    for r in summaries:
        children = grouped[r["instance"]]
        if len(children) != int(r["n"]) or len({c["name"] for c in children}) != len(children):
            raise ValueError("Jurisdiction count/names disagree")
        if any(any(c[k] != r[k] for k in ("seed", "t_min", "numpy_version", "scipy_version")) for c in children):
            raise ValueError("Jurisdiction metadata disagree")
        for field, total in (("I", "I_total"), ("I_baseline", "I_total"), ("T_j", "T_opt")):
            if not math.isclose(math.fsum(float(c[field]) for c in children), float(r[total]), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("Saved allocation/tax totals disagree")
        baseline, optimized = float(r["T_baseline"]), float(r["T_opt"])
        if not math.isfinite(baseline) or not math.isfinite(optimized) or baseline < 0:
            raise ValueError("Invalid total tax")
        if baseline == 0:
            if r["saving"] != "":
                raise ValueError("Zero baseline must have undefined saving")
            excluded += 1
            continue
        row = {k: float(r[k]) for k in ("saving", "width_to_income", "tau_dispersion", "sheltered_share")}
        if not all(math.isfinite(v) for v in row.values()):
            raise ValueError("Nonfinite analysis value")
        if not math.isclose(row["saving"], (baseline - optimized) / baseline, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Saving identity disagrees")
        if sum(c["qdmtt"] == "True" for c in children) != int(r["n_qdmtt"]):
            raise ValueError("QDMTT counts disagree")
        included.append({**row, "instance": int(r["instance"]), "has_qdmtt": int(r["n_qdmtt"]) > 0})
    if {int(r["excluded_zero_baseline_count"]) for r in summaries} != {excluded}:
        raise ValueError("Exclusion count disagrees")
    return metadata, included, excluded, summaries, grouped


def analyze_distribution(input_path, jurisdiction_path):
    metadata, rows, excluded, summaries, grouped = load_data(input_path, jurisdiction_path)
    tables = {key: decile_table(rows, key) for key in ("width_to_income", "tau_dispersion", "sheltered_share")}
    for name, flag in (("width_no_qdmtt", False), ("width_has_qdmtt", True)):
        tables[name] = decile_table([r for r in rows if r["has_qdmtt"] == flag], "width_to_income")
    lookup = {int(r["instance"]): r for r in summaries}
    if not all(i in lookup for i in CASE_IDS):
        raise ValueError("Recorded case-study IDs absent; use the original E1 CSV")
    cases = []
    for i in CASE_IDS:
        children = grouped[str(i)]
        lower = math.fsum(float(r["I_min"]) for r in children)
        width = math.fsum(float(r["I_max"]) - float(r["I_min"]) for r in children)
        total = float(lookup[i]["I_total"])
        cases.append({"instance": i, "summary": lookup[i], "jurisdictions": children,
                      "allocation_context": {"sum_I_min": lower, "sum_width": width,
                                             "income_above_lower_bounds": total - lower,
                                             "income_above_lower_bounds_share": (total - lower)/total,
                                             "theta": (total - lower)/width if width else None}})
    return {"run_metadata": metadata, "included": len(rows), "excluded_zero_baseline": excluded,
            "input_sha256": {str(p): sha(p) for p in (input_path, jurisdiction_path)},
            "script_sha256": sha(Path(__file__)), "analysis_numpy_version": np.__version__,
            "conventions": {"quantiles": "numpy linear interpolation; ties stay in lower bin; empty bins retained",
                            "intervals": "First bin [lower,upper], subsequent bins (lower,upper]",
                            "subsamples": "Width deciles recomputed within each QDMTT subsample; boundaries differ",
                            "interpretation": "Empirical distributions, no fitted model, coefficients, significance test or causal claim",
                            "cases": "IDs fixed from the archived original residual ranking; raw CSV strings retained without rounding",
                            "saving": "Fraction of baseline total tax; only T_baseline=0 excluded; no clipping"},
            "deciles": tables, "width_x_tau_terciles": two_way_table(rows), "case_studies": cases}


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def render_report(report):
    lines = ["# E1: empirical distributions", "", f"Seed {report['run_metadata']['seed']}; {report['included']} included; {report['excluded_zero_baseline']} zero-baseline exclusions.",
             "", "Saving is shown as percent of baseline total tax. No fitted model or coefficients.", "",
             "Re-run (one command):", "", "```sh",
             "python -m experiments.e1_distribution --input artifacts/experiments/e1/jurisdictions_instances.csv --jurisdictions artifacts/experiments/e1/jurisdictions.csv",
             "```", ""]
    def table(headers, rows):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
        lines.append("")
    def pct(value):
        return "NA" if value is None else f"{100*value:.3f}"
    for name, data in report["deciles"].items():
        lines += ["## " + name, ""]
        table(["Decile", "Lower", "Upper", "N", "Min %", "Q25 %", "Median %", "Q75 %", "Max %"],
              [[b['decile'], f"{b['lower']:.6f}", f"{b['upper']:.6f}", b['n'],
                *[pct(b[k]) for k in ('min','q25','median','q75','max')]] for b in data['bins']])
        shift=data['median_shift']
        lines += [f"Last-minus-first median: {100*shift['last_minus_first_nonempty']:.3f} pp; peak decile: {shift['peak_decile']}; adjacent decreases: {shift['strict_decreases']}.", ""]
    two=report['width_x_tau_terciles']
    lines += ["## Width x tau dispersion", "", "Cell = median saving % (count). Tercile cutpoints are full-sample empirical quantiles.", ""]
    table(["Width tercile", "Low tau dispersion", "Middle tau dispersion", "High tau dispersion"],
          [[w, *[f"{pct(c['median'])} ({c['n']})" for c in two['cells'] if c['width_tercile']==w]] for w in (1,2,3)])
    lines += ["Width cutpoints: " + str(two['width_edges']), "", "Tau-dispersion cutpoints: " + str(two['tau_edges']), ""]
    lines += ["## Five previously identified cases", "", "Primitive parameters and allocations below are rounded to six decimals for display only. report.json and case_jurisdictions.csv preserve every raw field and full CSV precision. QDMTT is the saved generator flag.", ""]
    for case in report['case_studies']:
        r=case['summary']
        context=case["allocation_context"]
        lines += [f"### Instance {case['instance']}", "",
                  f"n={r['n']}; t_min={r['t_min']}; K={r['K']}; I_total={r['I_total']}; route={r['solver_route']}.", "",
                  f"T_baseline={r['T_baseline']}; T_opt={r['T_opt']}; saving={100*float(r['saving']):.6f}%; eps_sum={r['eps_sum']}; gamma={r['gamma']}.", "",
                  f"Sum I_min={context['sum_I_min']}; income above lower bounds={context['income_above_lower_bounds']} ({100*context['income_above_lower_bounds_share']:.6f}% of total); baseline theta={context['theta']}.", "",
                  f"Collected top-up: baseline={r['collected_top_up_baseline']}, optimized={r['collected_top_up_opt']}.", ""]
        table(["Jurisdiction", "tau", "S", "D", "phi", "I_min", "I_max", "I_baseline", "I_opt", "QDMTT"],
              [[r['name'], *[f"{float(r[k]):.6f}" for k in ('tau','S','D','phi','I_min','I_max','I_baseline','I')],r['qdmtt']]
               for r in case['jurisdictions']])
    lines += ["## Conventions", "", *[f"- {k}: {v}" for k,v in report['conventions'].items()], ""]
    return "\n".join(lines)


def write_outputs(report, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (output_dir/'report.md').write_text(render_report(report),encoding='utf-8')
    write_csv(output_dir/'deciles.csv',[{"table":name,**b} for name,t in report['deciles'].items() for b in t['bins']])
    write_csv(output_dir/'terciles.csv',report['width_x_tau_terciles']['cells'])
    write_csv(output_dir/'case_jurisdictions.csv',[r for c in report['case_studies'] for r in c['jurisdictions']])
    write_csv(output_dir/'case_summaries.csv',[c['summary'] for c in report['case_studies']])
    print(f"Distribution-free E1 report: {output_dir}; included={report['included']}; excluded={report['excluded_zero_baseline']}")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--jurisdictions',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('artifacts/experiments/e1/distribution'))
    args=parser.parse_args(argv)
    write_outputs(analyze_distribution(args.input,args.jurisdictions),args.output_dir)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
