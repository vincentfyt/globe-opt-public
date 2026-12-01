"""E1 sampling, independent HC3 arithmetic, and CSV analysis contracts."""
import csv
import json
import math
import random

import numpy as np
import pytest

from experiments import analyze_e1 as e1
from experiments import run_batch as batch


def test_e1_n_range_is_seeded_and_covers_three_through_twelve():
    def sample():
        rng = random.Random(20260915)
        return [batch.generate_seeded_problem(rng, i, n_min=3, n_max=12,
                                             sample_qdmtt=True, sample_zero_s=True)
                for i in range(100)]
    first = sample()
    assert first == sample()
    assert {len(p.jurisdictions) for p in first} == set(range(3, 13))
    assert all(p.t_min == .15 for p in first)


@pytest.mark.parametrize("low,high", [(1, 12), (12, 3), (3.5, 12), (True, 12)])
def test_invalid_n_range_rejected_before_writing(tmp_path, low, high):
    output = tmp_path / "invalid.csv"
    with pytest.raises(ValueError, match="2 <= n_min <= n_max"):
        batch.run_batch(output, n_min=low, n_max=high)
    assert not output.exists()


def test_e1_cli_records_actual_n_range(tmp_path):
    output = tmp_path / "rows.csv"
    assert batch.main(["--output", str(output), "--seed", "20260915", "--instances", "12",
                       "--n-min", "3", "--n-max", "12", "--emit-instance-summary"]) == 0
    with batch.summary_path(output).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 12
    assert all(3 <= int(r["n"]) <= 12 for r in rows)
    assert all(json.loads(r["parameter_ranges"])["n_inclusive"] == [3, 12] for r in rows)


def test_hc3_matches_hand_calculated_covariance():
    # X'X = diag(4,2), beta=(1/4,3/2), h=(3/4,1/4,1/4,3/4).
    # Residual/(1-h)=(1,1,-5/3,1). The HC3 sandwich gives
    # diagonal (13/36,1/2), off-diagonal 0.
    x = np.array([[1, -1], [1, 0], [1, 0], [1, 1]], dtype=float)
    y = np.array([-1, 1, -1, 2], dtype=float)
    result = e1.ols_hc3(x, y)
    np.testing.assert_allclose(result["beta"], [.25, 1.5], atol=1e-12, rtol=0)
    np.testing.assert_allclose(result["covariance"], [[13 / 36, 0], [0, .5]], atol=1e-12, rtol=0)
    np.testing.assert_allclose(result["se"], [math.sqrt(13) / 6, math.sqrt(.5)], atol=1e-12, rtol=0)


def test_csv_analysis_exclusions_controls_subsamples_and_outputs(tmp_path):
    # Synthetic statistical fixture, not an economic generator. Independent
    # covariates identify the known response; huge intensity must not enter X.
    rng = random.Random(19)
    rows = []
    metadata = {key: "test" for key in e1.RUN_FIELDS}
    metadata["instance_count"] = "81"
    for i in range(81):
        qdmtt = i % 2
        row = dict(metadata, instance=i, n=rng.randint(3, 12),
                   width_to_income=rng.uniform(1, 5), tau_dispersion=rng.uniform(.02, .1),
                   qdmtt_income_share=rng.uniform(.1, .5) if qdmtt else 0,
                   sheltered_share=rng.random(), carve_out_intensity=1000000 + i,
                   n_qdmtt=qdmtt, eps_sum=0, excluded_zero_baseline_count=1)
        saving = (.02 + .04 * row["width_to_income"] + .3 * row["tau_dispersion"]
                  - .05 * row["qdmtt_income_share"] + .1 * row["sheltered_share"] + .002 * row["n"])
        row.update(T_baseline=100, T_opt=100 * (1 - saving), saving=saving)
        if i == 80:
            row.update(T_baseline=0, T_opt=0, saving="")
        rows.append(row)
    path = tmp_path / "instances.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = e1.analyze(path)
    assert report["excluded_zero_baseline"] == {"all": 1, "no_qdmtt": 1, "has_qdmtt": 0}
    assert [fit["n"] for fit in report["fits"].values()] == [80, 40, 40]
    expected = dict(intercept=.02, width_to_income=.04, tau_dispersion=.3,
                    qdmtt_income_share=-.05, sheltered_share=.1, n=.002)
    for name, fit in report["fits"].items():
        assert set(fit["coefficients"]) == set(expected)
        for term, value in expected.items():
            coef = fit["coefficients"][term]
            if name == "no_qdmtt" and term == "qdmtt_income_share":
                assert coef["estimate"] is None and coef["standard_error"] is None
            else:
                assert coef["estimate"] == pytest.approx(value, abs=1e-12, rel=0)
        effect = fit["one_pp_width_increase"]
        assert effect["saving_fraction_change"] == pytest.approx(.0004, abs=1e-12, rel=0)
        assert effect["saving_percentage_point_change"] == pytest.approx(.04, abs=1e-12, rel=0)
    assert report["descriptive_only_carve_out_intensity"]["max"] == 1000080
    output = tmp_path / "analysis"
    assert e1.main(["--input", str(path), "--output-dir", str(output)]) == 0
    assert {p.name for p in output.iterdir()} == {"report.json", "report.md", "coefficients.csv"}
    assert json.loads((output / "report.json").read_text())["input_sha256"] == report["input_sha256"]
    with (output / "coefficients.csv").open(newline="", encoding="utf-8") as stream:
        coefficients = list(csv.DictReader(stream))
    assert len(coefficients) == 18
    assert {r["se_method"] for r in coefficients} == {"HC3"}


def test_unidentifiable_design_is_rejected():
    with pytest.raises(ValueError, match="Non-identifiable"):
        e1.ols_hc3(np.ones((10, 2)), np.arange(10.0))
    with pytest.raises(ValueError, match="subsample is empty"):
        e1.fit_group([])
