"""E1 OLS/HC3 analysis of saved instance CSVs; never generates or solves inputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
import scipy

PREDICTORS = ("width_to_income", "tau_dispersion", "qdmtt_income_share", "sheltered_share", "n")
TERMS = ("intercept", *PREDICTORS)
RUN_FIELDS = ("seed", "instance_count", "t_min", "K", "python_version", "numpy_version",
              "scipy_version", "generator_version", "runner_sha256", "parameter_ranges")


def ols_hc3(x: np.ndarray, y: np.ndarray) -> dict:
    """OLS by SVD, with HC3 sandwich covariance and no outcome truncation."""
    if len(y) <= x.shape[1]:
        raise ValueError("Insufficient observations for residual degrees of freedom")
    beta, _, rank, singular = np.linalg.lstsq(x, y, rcond=None)
    if rank != x.shape[1]:
        raise ValueError("Non-identifiable regression design")
    inverse = np.linalg.pinv(x)
    residual = y - x @ beta
    leverage = np.sum(x * inverse.T, axis=1)
    if np.any(leverage >= 1 - 1e-12):
        raise ValueError("HC3 undefined at unit leverage")
    adjusted = inverse * (residual / (1 - leverage))[None, :]
    covariance = adjusted @ adjusted.T
    se = np.sqrt(np.maximum(np.diag(covariance), 0))
    sst = float(np.sum((y - y.mean()) ** 2))
    return {"beta": beta, "se": se, "covariance": covariance,
            "r_squared": 1 - float(residual @ residual) / sst if sst > 0 else None,
            "max_leverage": float(leverage.max()),
            "condition_number": float(singular[0] / singular[-1])}


def fit_group(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Regression subsample is empty")
    active = list(PREDICTORS)
    dropped = []
    if all(r["qdmtt_income_share"] == 0 for r in rows):
        active.remove("qdmtt_income_share")
        dropped.append("qdmtt_income_share")
    x = np.array([[1.0, *(r[k] for k in active)] for r in rows], dtype=float)
    y = np.array([r["saving"] for r in rows], dtype=float)
    fitted = ols_hc3(x, y)
    coefficients = {term: {"estimate": float(b), "standard_error": float(s)}
                    for term, b, s in zip(("intercept", *active), fitted["beta"], fitted["se"], strict=True)}
    for term in dropped:
        coefficients[term] = {"estimate": None, "standard_error": None,
                              "reason": "Identically zero in this subsample; not estimable"}
    width = coefficients["width_to_income"]
    return {"n": len(rows), "coefficients": coefficients,
            "standard_errors": "HC3 (heteroskedasticity robust)",
            "r_squared": fitted["r_squared"], "max_leverage": fitted["max_leverage"],
            "condition_number": fitted["condition_number"],
            "one_pp_width_increase": {
                "saving_fraction_change": .01 * width["estimate"],
                "saving_percentage_point_change": width["estimate"],
                "standard_error_percentage_points": width["standard_error"],
            }}


def _describe(values: list[float]) -> dict:
    return {"min": min(values), "median": float(np.median(values)), "max": max(values),
            "zero_share": values.count(0.0) / len(values)}


def analyze(input_path: Path) -> dict:
    with input_path.open(encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    if not raw:
        raise ValueError("Instance CSV is empty")
    metadata = {}
    for key in RUN_FIELDS:
        values = {r[key] for r in raw}
        if len(values) != 1:
            raise ValueError(f"Mixed run metadata: {key}")
        metadata[key] = raw[0][key]
    if int(metadata["instance_count"]) != len(raw) or len({r["instance"] for r in raw}) != len(raw):
        raise ValueError("Instance count or unique IDs do not match the run metadata")
    groups = {name: [] for name in ("all", "no_qdmtt", "has_qdmtt")}
    excluded = dict.fromkeys(groups, 0)
    intensities, widths, ns, allowances = [], [], [], []
    for raw_row in raw:
        keys = (*PREDICTORS, "n_qdmtt", "T_baseline", "T_opt", "carve_out_intensity", "eps_sum")
        row = {k: float(raw_row[k]) for k in keys}
        if not all(math.isfinite(v) for v in row.values()):
            raise ValueError(f"Nonfinite input at instance {raw_row['instance']}")
        subgroup = "no_qdmtt" if row["n_qdmtt"] == 0 else "has_qdmtt"
        if not row["n_qdmtt"].is_integer() or not 0 <= row["n_qdmtt"] <= row["n"]:
            raise ValueError("Invalid QDMTT count")
        if subgroup == "no_qdmtt" and row["qdmtt_income_share"] != 0:
            raise ValueError("Nonzero QDMTT share in a no-QDMTT instance")
        intensities.append(row["carve_out_intensity"])
        if row["T_baseline"] == 0:
            if raw_row["saving"] != "":
                raise ValueError("Zero baseline must have undefined saving")
            excluded["all"] += 1
            excluded[subgroup] += 1
            continue
        if row["T_baseline"] < 0:
            raise ValueError("Negative baseline tax")
        row["saving"] = float(raw_row["saving"])
        expected = (row["T_baseline"] - row["T_opt"]) / row["T_baseline"]
        if not math.isfinite(row["saving"]) or not math.isclose(row["saving"], expected, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Saving is inconsistent with total-tax columns")
        groups["all"].append(row)
        groups[subgroup].append(row)
        widths.append(row["width_to_income"])
        ns.append(int(row["n"]))
        allowances.append(row["eps_sum"] / row["T_baseline"])
    if {int(r["excluded_zero_baseline_count"]) for r in raw} != {excluded["all"]}:
        raise ValueError("Exclusion count disagrees with CSV metadata")
    fits = {name: fit_group(rows) for name, rows in groups.items()}
    no, yes = (fits[name]["coefficients"]["width_to_income"] for name in ("no_qdmtt", "has_qdmtt"))
    difference = yes["estimate"] - no["estimate"]
    diff_se = math.hypot(yes["standard_error"], no["standard_error"])
    return {
        "input": str(input_path), "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "analysis_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "run_metadata": metadata,
        "analysis_versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "formula": "saving ~ 1 + width_to_income + tau_dispersion + qdmtt_income_share + sheltered_share + n",
        "interpretation": "Conditional linear association within this generator; not a causal estimate from widening fixed instances",
        "excluded_zero_baseline": excluded, "fits": fits,
        "qdmtt_comparison": {"has_minus_no_width_coefficient": difference,
                            "standard_error": diff_se,
                            "normal_95_percent_interval": [difference - 1.96 * diff_se, difference + 1.96 * diff_se],
                            "has_qdmtt_point_estimate_lower": difference < 0},
        "descriptive_only_carve_out_intensity": _describe(intensities),
        "width_to_income": _describe(widths),
        "n_counts": {str(n): ns.count(n) for n in sorted(set(ns))},
        "saving_approximation_allowance": _describe(allowances),
        "filters": "Only T_baseline=0 excluded; no trimming, winsorization or clipping",
    }


def write_results(report: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output_dir / "coefficients.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample", "n", "term", "estimate", "standard_error", "se_method"])
        writer.writeheader()
        for name, fit in report["fits"].items():
            for term in TERMS:
                coef = fit["coefficients"][term]
                writer.writerow({"sample": name, "n": fit["n"], "term": term,
                                 "estimate": coef["estimate"], "standard_error": coef["standard_error"], "se_method": "HC3"})
    lines = ["# E1: interval width and saving", "", report["interpretation"], "",
             "Coefficients with HC3 standard errors in parentheses. Fractions are unscaled.", "",
             "| Term | All | No QDMTT | Has QDMTT |", "|---|---:|---:|---:|"]
    for term in TERMS:
        cells = []
        for fit in report["fits"].values():
            coef = fit["coefficients"][term]
            cells.append("Not estimable (constant zero)" if coef["estimate"] is None else f"{coef['estimate']:.6f} ({coef['standard_error']:.6f})")
        lines.append("| " + " | ".join((term, *cells)) + " |")
    for label, key in (("N", "n"), ("R squared", "r_squared")):
        lines.append("| " + " | ".join((label, *(str(fit[key]) for fit in report["fits"].values()))) + " |")
    lines += ["", "A one-percentage-point increase in width/income changes predicted saving by:", ""]
    for name, fit in report["fits"].items():
        effect = fit["one_pp_width_increase"]
        lines.append(f"- {name}: {effect['saving_percentage_point_change']:.6f} percentage points (SE {effect['standard_error_percentage_points']:.6f}).")
    lines += ["", "Zero-baseline exclusions: " + json.dumps(report["excluded_zero_baseline"]), "",
              "QDMTT comparison: " + json.dumps(report["qdmtt_comparison"]), "",
              "Carve-out intensity (descriptive only): " + json.dumps(report["descriptive_only_carve_out_intensity"]), "",
              "Input SHA-256: " + report["input_sha256"], "Analysis SHA-256: " + report["analysis_sha256"]]
    rendered = "\n".join(lines) + "\n"
    (output_dir / "report.md").write_text(rendered, encoding="utf-8")
    print(rendered)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/experiments/e1/analysis"))
    args = parser.parse_args(argv)
    write_results(analyze(args.input), args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
