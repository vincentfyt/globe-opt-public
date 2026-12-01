"""Section 4 summary semantics and opt-in QDMTT generation."""

import csv
import hashlib
import json
from pathlib import Path
import random

import pytest

from experiments import run_batch as batch
from globe_opt.model import GlobeProblem, Jurisdiction


def _rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("explicit_false", [False, True])
def test_summary_off_preserves_legacy_csv_bytes(tmp_path, explicit_false):
    output = tmp_path / "legacy.csv"
    options = {"emit_instance_summary": False} if explicit_false else {}
    assert batch.run_batch(output, **options) == output
    # The historical fixture is LF; the pre-change csv writer emits CRLF.
    # Only encode that authorized line-ending distinction: all values, columns
    # and row order are compared as exact bytes, without numeric tolerances.
    fixture = Path("tests/fixtures/run_batch_default.csv").read_text(encoding="utf-8")
    assert output.read_bytes() == fixture.replace("\n", "\r\n").encode("utf-8")
    assert not batch.summary_path(output).exists()


def test_empty_summary_run_is_rejected_without_changing_legacy_empty_export(tmp_path):
    output = tmp_path / "empty.csv"
    with pytest.raises(ValueError, match="instance summary requires instances >= 1"):
        batch.run_batch(output, instances=0, emit_instance_summary=True)
    assert not output.exists()
    assert not batch.summary_path(output).exists()
    batch.run_batch(output, instances=0)
    assert _rows(output) == []


def test_summary_cli_has_exact_documented_columns_and_reproducibility_metadata(tmp_path):
    output = tmp_path / "jurisdictions.csv"
    assert batch.main(["--output", str(output), "--instances", "6", "--seed", "71",
                       "--t-min", "0.2", "--K", "8", "--emit-instance-summary"]) == 0
    rows = _rows(batch.summary_path(output))
    assert len(rows) == 6
    assert list(rows[0]) == [
        "seed", "instance_count", "instance", "t_min", "K", "python_version",
        "numpy_version", "scipy_version", "generator_version", "runner_sha256",
        "parameter_ranges", "excluded_zero_baseline_count", "n", "I_total",
        "T_baseline", "T_opt", "saving", "collected_top_up_baseline",
        "collected_top_up_opt", "aggregate_width", "width_to_income", "tau_dispersion",
        "n_qdmtt", "qdmtt_income_share", "carve_out_income_share", "solver_route",
        "eps_sum", "gamma", "carve_out_intensity", "sheltered_share",
    ]
    assert {r["solver_route"] for r in rows} == {"linear", "pwl", "convex-offset"}
    assert {r["seed"] for r in rows} == {"71"}
    assert {r["instance_count"] for r in rows} == {"6"}
    assert {r["t_min"] for r in rows} == {"0.2"}
    assert {r["K"] for r in rows} == {"8"}
    assert all(r[k] for r in rows for k in ("python_version", "numpy_version", "scipy_version"))
    assert {r["runner_sha256"] for r in rows} == {hashlib.sha256(Path(batch.__file__).read_bytes()).hexdigest()}
    ranges = json.loads(rows[0]["parameter_ranges"])
    assert ranges["qdmtt_probability"] == 0.2
    assert ranges["zero_S_probability"] == 0.25
    assert {r["generator_version"] for r in rows} == {"batch-summary-v2"}
    assert ranges["n_inclusive"] == [2, 4]
    assert ranges["offset_S_fraction_uniform"] == [0.15, 0.8]
    assert ranges["income_share_weights"] == "baseline income / I_total"
    assert set(_rows(output)[0]) - set(_rows(Path("tests/fixtures/run_batch_default.csv"))[0]) == {"qdmtt", "I_baseline"}


def test_summary_uses_total_tax_and_baseline_income_weights(tmp_path, monkeypatch):
    # theta=120/300=0.4, so the derived baseline is (40,80), not midpoint.
    # T0=6+20=26; the optimum (100,20) has T=15+5=20.
    # Collected top-up rises 4 -> 10 while TOTAL tax falls by 6.
    problem = GlobeProblem((Jurisdiction("A", .05, 0, 0, 1, 0, 100),
                            Jurisdiction("B", .25, 10, 0, 0, 0, 200)), 120)
    monkeypatch.setattr(batch, "generate_seeded_problem", lambda *a, **k: problem)
    output = batch.run_batch(tmp_path / "hand.csv", instances=1, emit_instance_summary=True)
    row = _rows(batch.summary_path(output))[0]
    expected = {"T_baseline": 26, "T_opt": 20, "saving": 6 / 26,
                "collected_top_up_baseline": 4, "collected_top_up_opt": 10,
                "aggregate_width": 300, "width_to_income": 2.5,
                "tau_dispersion": .1, "qdmtt_income_share": 1 / 3,
                "carve_out_income_share": 2 / 3, "n_qdmtt": 1,
                "carve_out_intensity": 1 / 12, "sheltered_share": 1 / 12}
    assert {k: float(row[k]) for k in expected} == pytest.approx(expected, abs=1e-12, rel=0)
    assert row["solver_route"] == "linear"
    assert [float(r["I_baseline"]) for r in _rows(output)] == [40, 80]
    assert [r["qdmtt"] for r in _rows(output)] == ["True", "False"]


def test_zero_baseline_is_undefined_and_exclusion_count_is_reported(tmp_path, monkeypatch, capsys):
    zero = GlobeProblem((Jurisdiction("A", 0, 0, 0, 0, 0, 100),
                         Jurisdiction("B", 0, 0, 0, 0, 0, 100)), 60)
    positive = GlobeProblem((Jurisdiction("A", .1, 0, 0, 0, 0, 100),
                             Jurisdiction("B", .2, 0, 0, 0, 0, 100)), 60)
    problems = iter((zero, positive))
    monkeypatch.setattr(batch, "generate_seeded_problem", lambda *a, **k: next(problems))
    output = batch.run_batch(tmp_path / "zero.csv", instances=2, emit_instance_summary=True)
    rows = _rows(batch.summary_path(output))
    assert rows[0]["T_baseline"] == "0.0"
    assert rows[0]["saving"] == ""
    assert rows[0]["carve_out_intensity"] == rows[0]["sheltered_share"] == "0.0"
    assert rows[1]["saving"] != ""
    assert [r["excluded_zero_baseline_count"] for r in rows] == ["1", "1"]
    assert "excluded_zero_baseline=1" in capsys.readouterr().out


def test_summary_distinguishes_convex_offset_route(tmp_path, monkeypatch):
    problem = GlobeProblem((Jurisdiction("A", .25, 0, 30, .5, 0, 150),
                            Jurisdiction("B", .3, 0, 20, .25, 0, 150)), 120)
    monkeypatch.setattr(batch, "generate_seeded_problem", lambda *a, **k: problem)
    output = batch.run_batch(tmp_path / "offset.csv", instances=1, emit_instance_summary=True)
    row = _rows(batch.summary_path(output))[0]
    assert row["solver_route"] == "convex-offset"
    assert row["T_opt"] == "18.25"
    assert row["eps_sum"] == "0.0"


def test_qdmtt_sampling_and_both_outputs_repeat_under_a_fixed_seed(tmp_path):
    first = batch.run_batch(tmp_path / "first.csv", seed=20260914, instances=12, emit_instance_summary=True)
    second = batch.run_batch(tmp_path / "second.csv", seed=20260914, instances=12, emit_instance_summary=True)
    assert first.read_bytes() == second.read_bytes()
    first_summary = _rows(batch.summary_path(first))
    second_summary = _rows(batch.summary_path(second))
    for column in ("carve_out_intensity", "sheltered_share"):
        assert [r[column] for r in first_summary] == [r[column] for r in second_summary]
        assert len({r[column] for r in first_summary}) > 1
    assert batch.summary_path(first).read_bytes() == batch.summary_path(second).read_bytes()
    rows = _rows(first)
    assert {r["qdmtt"] for r in rows} == {"True", "False"}
    assert all(float(r["phi"]) == 1 if r["qdmtt"] == "True" else float(r["phi"]) < 1 for r in rows)
    problems = [batch.generate_seeded_problem(rng, i, sample_qdmtt=True, sample_zero_s=True)
                for rng in [random.Random(20260914)] for i in range(12)]
    expected = [j.phi == 1 for p in problems for j in p.jurisdictions]
    assert [r["qdmtt"] == "True" for r in rows] == expected
    assert all(p.baseline_source == "derived_width_proportional" for p in problems)
    assert all(p.I_total != sum((j.I_min + j.I_max) / 2 for j in p.jurisdictions) for p in problems)


@pytest.mark.parametrize("draw,expected", [(0.0, True), (0.199999, True), (0.2, False), (0.999999, False)])
def test_qdmtt_probability_boundary_and_phi_override(draw, expected):
    class ControlledRng:
        def randint(self, low, high):
            return low

        def uniform(self, low, high):
            return low + .3 * (high - low)

        def random(self):
            self.draws += 1
            return .4 if self.draws % 2 else draw

        draws = 0

    problem = batch.generate_seeded_problem(ControlledRng(), 0, sample_qdmtt=True)
    assert [j.phi for j in problem.jurisdictions] == ([1.0, 1.0] if expected else [.4, .4])


def test_continuous_carveout_controls_cap_shelter_at_each_baseline_income(tmp_path, monkeypatch):
    # Derived baseline=(40,80). A has S=100, so only 40 of its baseline
    # income is sheltered; B shelters 10. Intensity=110/120; shelter=50/120.
    problem = GlobeProblem((Jurisdiction("A", .05, 100, 0, 1, 0, 100),
                            Jurisdiction("B", .25, 10, 0, 0, 0, 200)), 120)
    monkeypatch.setattr(batch, "generate_seeded_problem", lambda *a, **k: problem)
    output = batch.run_batch(tmp_path / "shelter.csv", instances=1, emit_instance_summary=True)
    row = _rows(batch.summary_path(output))[0]
    assert float(row["carve_out_intensity"]) == pytest.approx(11 / 12, abs=1e-12, rel=0)
    assert float(row["sheltered_share"]) == pytest.approx(5 / 12, abs=1e-12, rel=0)
    assert float(row["carve_out_income_share"]) == 1.0


@pytest.mark.parametrize("draw,zero", [(0.0, True), (0.249999, True), (0.25, False), (0.999999, False)])
def test_zero_s_mass_boundary_in_both_generator_branches(draw, zero):
    class ControlledRng:
        def randint(self, low, high):
            return low

        def uniform(self, low, high):
            return low + .3 * (high - low)

        def random(self):
            return draw

    for instance in (0, 1):
        problem = batch.generate_seeded_problem(ControlledRng(), instance, sample_zero_s=True)
        assert all((j.S == 0) is zero for j in problem.jurisdictions)


def test_seeded_zero_s_mass_is_approximately_one_quarter():
    rng = random.Random(20260914)
    problems = [batch.generate_seeded_problem(rng, i, sample_qdmtt=True, sample_zero_s=True)
                for i in range(2000)]
    jurisdictions = [j for p in problems for j in p.jurisdictions]
    fraction = sum(j.S == 0 for j in jurisdictions) / len(jurisdictions)
    assert fraction == pytest.approx(.25, abs=.03, rel=0)
    assert any(all(j.S == 0 for j in p.jurisdictions) for p in problems)
    assert any(all(j.S > 0 for j in p.jurisdictions) for p in problems)
