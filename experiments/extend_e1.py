"""Analyze existing E1 CSVs: interactions, distributions and residual diagnostics.

python -m experiments.extend_e1 --input artifacts/experiments/e1/jurisdictions_instances.csv --jurisdictions artifacts/experiments/e1/jurisdictions.csv
No generation, optimization, or modification of the input CSVs occurs.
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
from scipy.stats import norm

from experiments.analyze_e1 import PREDICTORS, analyze, ols_hc3

INTERACTION = "width_x_tau_dispersion"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(values):
    values = np.asarray(values, dtype=float)
    quantiles = np.quantile(values, [0, .25, .5, .75, 1], method="linear")
    return {"n": len(values), **dict(zip(("min", "q25", "median", "q75", "max"), map(float, quantiles))),
            "zero_count": int(np.sum(values == 0)), "zero_share": float(np.mean(values == 0)),
            "negative_count": int(np.sum(values < 0))}


def join_saved_rows(summaries, jurisdictions):
    """Join saved classifier tags; no duplicate cure-threshold formula."""
    grouped = defaultdict(list)
    for row in jurisdictions:
        grouped[row["instance"]].append(row)
    if set(grouped) != {r["instance"] for r in summaries}:
        raise ValueError("Jurisdiction and summary instance IDs differ")
    result = []
    for summary in summaries:
        children = grouped[summary["instance"]]
        if len(children) != int(summary["n"]) or len({r["name"] for r in children}) != len(children):
            raise ValueError("Jurisdiction count/names do not match summary")
        for row in children:
            if any(row[k] != summary[k] for k in ("seed", "t_min", "numpy_version", "scipy_version")):
                raise ValueError("Jurisdiction metadata do not match summary")
        for field, expected in (("I", "I_total"), ("T_j", "T_opt")):
            if not math.isclose(math.fsum(float(r[field]) for r in children), float(summary[expected]), rel_tol=1e-9, abs_tol=1e-9):
                raise ValueError("Saved allocation/tax does not match summary")
        if float(summary["T_baseline"]) == 0:
            continue
        result.append({"instance": int(summary["instance"]), "solver_route": summary["solver_route"],
                       "any_at_I_star": any("feed" in r["tags"].split("|") for r in children),
                       "has_qdmtt": int(summary["n_qdmtt"]) > 0,
                       **{key: float(summary[key]) for key in (*PREDICTORS, "saving")}})
    return result


def design(rows, interaction):
    terms = ["intercept", *PREDICTORS]
    if all(r["qdmtt_income_share"] == 0 for r in rows):
        terms.remove("qdmtt_income_share")
    if interaction:
        terms.append(INTERACTION)
    x = np.array([[1 if key == "intercept" else r["width_to_income"] * r["tau_dispersion"]
                   if key == INTERACTION else r[key] for key in terms] for r in rows], dtype=float)
    return terms, x


def marginal_effect(beta, covariance, terms, dispersion):
    # Delta method includes Cov(beta_width, beta_interaction), not only variances.
    contrast = np.zeros(len(terms))
    contrast[terms.index("width_to_income")] = 1
    contrast[terms.index(INTERACTION)] = dispersion
    effect = float(contrast @ beta)
    se = math.sqrt(max(0, float(contrast @ covariance @ contrast)))
    return {"tau_dispersion": float(dispersion), "saving_pp_per_one_pp_width": effect,
            "standard_error_pp": se, "normal_95_percent_interval_pp": [effect - 1.96 * se, effect + 1.96 * se]}


def fit(rows, interaction):
    terms, x = design(rows, interaction)
    y = np.array([r["saving"] for r in rows])
    result = ols_hc3(x, y)
    coefficients = {}
    for term, beta, se in zip(terms, result["beta"], result["se"], strict=True):
        z = float(beta / se) if se > 0 else None
        coefficients[term] = {"estimate": float(beta), "standard_error": float(se),
                              "normal_two_sided_p": float(2 * norm.sf(abs(z))) if z is not None else None}
    prediction = x @ result["beta"]
    residual = y - prediction
    report = {"n": len(rows), "coefficients": coefficients, "r_squared": result["r_squared"],
              "rmse": float(np.sqrt(np.mean(residual ** 2))),
              "negative_prediction_count": int(np.sum(prediction < 0)),
              "negative_prediction_share": float(np.mean(prediction < 0)),
              "prediction_distribution": distribution(prediction), "max_leverage": result["max_leverage"]}
    if interaction:
        quantiles = np.quantile([r["tau_dispersion"] for r in rows], [.25, .5, .75], method="linear")
        report["width_marginal_effects"] = {label: marginal_effect(result["beta"], result["covariance"], terms, value)
                                           for label, value in zip(("q25", "q50", "q75"), quantiles, strict=True)}
    return report, prediction, residual


def residual_summary(values):
    values = np.asarray(values, dtype=float)
    return {"n": len(values), "mean_residual": float(values.mean()),
            "mae": float(np.mean(np.abs(values))), "rmse": float(np.sqrt(np.mean(values ** 2))),
            "q95_absolute_residual": float(np.quantile(np.abs(values), .95)),
            "max_absolute_residual": float(np.max(np.abs(values)))}


def correlation(rows, include_interaction=False):
    keys = list(PREDICTORS) + ([INTERACTION] if include_interaction else [])
    x = np.array([[r["width_to_income"] * r["tau_dispersion"] if k == INTERACTION else r[k]
                   for k in keys] for r in rows])
    corr = np.corrcoef(x, rowvar=False)
    return {key: dict(zip(keys, map(float, values))) for key, values in zip(keys, corr, strict=True)}


def analyze_extension(input_path, jurisdiction_path):
    original = analyze(input_path)  # Reuse existing metadata, exclusion and saving-identity checks.
    rows = join_saved_rows(read_csv(input_path), read_csv(jurisdiction_path))
    groups = {"all": rows, "no_qdmtt": [r for r in rows if not r["has_qdmtt"]],
              "has_qdmtt": [r for r in rows if r["has_qdmtt"]]}
    fits, residual_rows, residual_groups, worst = {}, [], {}, {}
    for name, interaction in (("original", False), ("interaction", True)):
        report, predicted, residuals = fit(rows, interaction)
        fits[name] = report
        for i, row in enumerate(rows):
            if name == "original":
                residual_rows.append(dict(row))
            residual_rows[i][name + "_predicted"] = float(predicted[i])
            residual_rows[i][name + "_residual"] = float(residuals[i])
        residual_groups[name] = {}
        for key in ("n", "solver_route", "any_at_I_star"):
            labels = sorted({r[key] for r in rows})
            residual_groups[name][key] = {str(label): residual_summary([residuals[i] for i, r in enumerate(rows) if r[key] == label])
                                           for label in labels}
        indexes = sorted(range(len(rows)), key=lambda i: (-abs(residuals[i]), rows[i]["instance"]))[:10]
        worst[name] = [{**rows[i], "predicted": float(predicted[i]), "residual": float(residuals[i])} for i in indexes]
    if not math.isclose(fits["original"]["r_squared"], original["fits"]["all"]["r_squared"], abs_tol=1e-12):
        raise ValueError("Original model was not reproduced")
    return {"run_metadata": original["run_metadata"], "excluded_zero_baseline": original["excluded_zero_baseline"],
            "input_hashes": {str(path): sha(path) for path in (input_path, jurisdiction_path)},
            "source_hashes": {str(path): sha(path) for path in (Path(__file__), Path(__file__).with_name("analyze_e1.py"))},
            "conventions": {"residual": "observed saving minus predicted saving; in-sample, fraction units",
                            "I_star": "Any saved jurisdiction tag includes feed: finite cure threshold within CLASSIFICATION_TOL=1e-6, from classify_jurisdiction; returned allocation, not an assertion of exact MILP optimality",
                            "inference": "HC3 covariance; two-sided normal Wald p-values; alpha=0.05; conditional delta-method marginal effects with empirical quantiles held fixed",
                            "quantiles": "numpy linear interpolation; zero means exactly 0, no tolerance or clipping",
                            "correlation": "Pearson, complete full sample",
                            "scope": "Conditional association under this generator; not causal. Equal tau alone need not equalize tax costs when D, S or phi differ."},
            "saving_distributions": {name: distribution([r["saving"] for r in sample]) for name, sample in groups.items()},
            "fits": fits,
            "interaction_subsamples": {name: fit(sample, True)[0] for name, sample in groups.items() if name != "all"},
            "predictor_correlations": correlation(rows), "expanded_correlations": correlation(rows, True),
            "residual_groups": residual_groups, "worst_absolute_residuals": worst}, residual_rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_outputs(report, residual_rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(output_dir / "residuals.csv", residual_rows)
    coefficients = [{"model": name, "term": key, **value} for name, model in report["fits"].items()
                    for key, value in model["coefficients"].items()]
    write_csv(output_dir / "coefficients.csv", coefficients)
    summaries = [{"model": model, "group_by": key, "group": label, **values}
                 for model, groups in report["residual_groups"].items()
                 for key, labels in groups.items() for label, values in labels.items()]
    write_csv(output_dir / "residual_groups.csv", summaries)
    write_csv(output_dir / "predictor_correlations.csv", [{"predictor": k, **v} for k, v in report["predictor_correlations"].items()])
    lines = ["# E1 extension", "", f"Same {report['run_metadata']['instance_count']} instances, seed {report['run_metadata']['seed']}; no new solves. HC3 robust standard errors.", "",
             "Re-run from the saved E1 CSVs:", "", "```sh",
             "python -m experiments.extend_e1 --input artifacts/experiments/e1/jurisdictions_instances.csv --jurisdictions artifacts/experiments/e1/jurisdictions.csv",
             "```", ""]

    def table(headers, data):
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join("---" for _ in headers) + " |")
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in data)
        lines.append("")

    lines += ["## Interaction fit", ""]
    table(["Term", "Coefficient", "HC3 SE", "Two-sided p"],
          [[k, f"{v['estimate']:.6f}", f"{v['standard_error']:.6f}", f"{v['normal_two_sided_p']:.6g}"]
           for k, v in report["fits"]["interaction"]["coefficients"].items()])
    table(["Model", "R squared", "Negative predictions", "RMSE (pp)"],
          [[k, f"{v['r_squared']:.9f}", f"{v['negative_prediction_count']}/{v['n']}", f"{100*v['rmse']:.4f}"]
           for k, v in report["fits"].items()])
    lines += ["Marginal effects are percentage points of saving per one percentage point of width/income.", ""]
    table(["Dispersion percentile", "Dispersion", "Marginal effect", "HC3 SE", "95% interval"],
          [[k, f"{v['tau_dispersion']:.6f}", f"{v['saving_pp_per_one_pp_width']:.6f}",
            f"{v['standard_error_pp']:.6f}", str(v['normal_95_percent_interval_pp'])]
           for k, v in report["fits"]["interaction"]["width_marginal_effects"].items()])
    lines += ["## Saving distribution", "", "Saving in percent; zero is tested exactly without tolerance.", ""]
    table(["Sample", "N", "Min", "Q25", "Median", "Q75", "Max", "Exactly zero"],
          [[k, v['n'], *[f"{100*v[q]:.4f}" for q in ('min','q25','median','q75','max')],
            f"{v['zero_count']} ({100*v['zero_share']:.2f}%)"] for k, v in report["saving_distributions"].items()])
    lines += ["A negative intercept refers to all regressors being zero, outside this design (n is 3 to 12).",
              "Negative fitted values at observed inputs are the relevant lower-bound violation; counts are above.", "",
              "## Residuals", "", "Observed minus fitted saving, in percentage points; positive means underprediction. In-sample errors.", ""]
    for model, groups in report["residual_groups"].items():
        lines += ["### " + model, ""]
        table(["Group", "Value", "N", "Mean residual", "MAE", "RMSE", "95th absolute residual"],
              [[key, label, v['n'], *[f"{100*v[q]:.3f}" for q in ('mean_residual','mae','rmse','q95_absolute_residual')]]
               for key, labels in groups.items() for label, v in labels.items()])
    lines += [report["conventions"]["I_star"], "", "## Worst predictions (original fit)", ""]
    table(["Instance ID", "n", "Route", "At I_star", "Saving %", "Predicted %", "Residual pp"],
          [[v['instance'], int(v['n']), v['solver_route'], v['any_at_I_star'],
            *[f"{100*v[q]:.3f}" for q in ('saving','predicted','residual')]]
           for v in report["worst_absolute_residuals"]["original"]])
    lines += ["## Pearson predictor correlations", ""]
    table(["Predictor", *PREDICTORS], [[k, *[f"{v[q]:.4f}" for q in PREDICTORS]]
                                     for k, v in report["predictor_correlations"].items()])
    lines += ["## Conventions and provenance", "", *[f"- {k}: {v}" for k, v in report['conventions'].items()], "",
              "Input hashes:", "", "```json", json.dumps(report['input_hashes'], indent=2), "```", "",
              "Subsample interaction fits and the correlation matrix including the interaction are in report.json."]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"E1 extension written to {output_dir}; included={len(residual_rows)}")



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--jurisdictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/experiments/e1/extension"))
    args = parser.parse_args(argv)
    report, rows = analyze_extension(args.input, args.jurisdictions)
    write_outputs(report, rows, args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
