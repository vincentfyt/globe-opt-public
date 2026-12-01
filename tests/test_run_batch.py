"""The batch runner must generate and solve at the same minimum rate.

The bug these guard against is silent: instance generation sizing boxes by a
hardcoded rate while the solver uses a swept one, producing experiment data
that looks fine and means nothing.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import random

import pytest

from experiments.run_batch import (
    DEFAULT_SEED,
    generate_seeded_problem,
    main,
    run_batch,
)
from globe_opt.model import T_MIN


RUNNER_SOURCE = Path(__file__).resolve().parent.parent / "experiments" / "run_batch.py"
DEFAULT_REFERENCE = Path(__file__).resolve().parent / "fixtures" / "run_batch_default.csv"

# The runner draws an offset jurisdiction's upper bound as
# ``max(I_min, anchor) + rng.uniform(5.0, 60.0)``.  The largest tail it can
# ever add is what makes the discrimination test below strict.
MAX_UPPER_BOUND_TAIL = 60.0

EXCLUDED_REFERENCE_FIELDS = {"t_min", "numpy_version", "scipy_version"}
EXACT_REFERENCE_FIELDS = {"seed", "instance", "method", "name", "tags"}
NUMERIC_REFERENCE_FIELDS = {
    "tau", "S", "D", "phi", "I_min", "I_max", "I_total", "I", "C",
    "rho", "E", "Delta_statutory", "collected_top_up", "T_j", "lower",
    "achieved", "gamma", "eps_sum",
}
REFERENCE_RTOL = 1e-9
REFERENCE_ATOL = 1e-12


def _rows(path: Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _generated(rate: float, instances: int = 10):
    rng = random.Random(DEFAULT_SEED)
    return [
        generate_seeded_problem(rng, instance, t_min=rate)
        for instance in range(instances)
    ]


# ------------------------------------------------------------------
# The literal is gone
# ------------------------------------------------------------------


def test_no_minimum_rate_literal_remains_in_the_runner() -> None:
    """The rate must come from globe_opt, never from a digit sequence here."""

    source = RUNNER_SOURCE.read_text(encoding="utf-8")
    assert "0.15" not in source
    assert "T_MIN" in source
    assert "istar_at" in source


def test_the_cure_threshold_is_never_re_derived_in_the_runner() -> None:
    """Re-deriving ``tau * D / (tau - t_min)`` is what let the two diverge."""

    source = RUNNER_SOURCE.read_text(encoding="utf-8")
    # The closed form is ``tau * D / (tau - t_min)``; neither the subtraction
    # nor the division by it may appear outside globe_opt.
    assert "tau - " not in source
    assert "/ (tau" not in source
    assert "(tau -" not in source


# ------------------------------------------------------------------
# The default run is unchanged
# ------------------------------------------------------------------


def test_the_default_run_matches_the_readable_pre_change_reference(
    tmp_path: Path,
) -> None:
    actual = _rows(run_batch(tmp_path / "default.csv", instances=10))
    reference = _rows(DEFAULT_REFERENCE)

    assert len(actual) == len(reference) == 26
    assert list(actual[0]) == list(reference[0])
    assert (
        set(actual[0])
        == EXCLUDED_REFERENCE_FIELDS | EXACT_REFERENCE_FIELDS | NUMERIC_REFERENCE_FIELDS
    )

    for index, (expected, observed) in enumerate(
        zip(reference, actual, strict=True)
    ):
        for field in EXACT_REFERENCE_FIELDS:
            assert observed[field] == expected[field], (
                f"row {index} field {field}: expected {expected[field]!r}, "
                f"observed {observed[field]!r}"
            )
        for field in NUMERIC_REFERENCE_FIELDS:
            expected_number = float(expected[field])
            observed_number = float(observed[field])
            assert math.isclose(
                observed_number,
                expected_number,
                rel_tol=REFERENCE_RTOL,
                abs_tol=REFERENCE_ATOL,
            ), (
                f"row {index} field {field}: expected {expected_number!r}, "
                f"observed {observed_number!r}"
            )


def test_the_default_run_records_the_paper_rate(tmp_path: Path) -> None:
    rows = _rows(run_batch(tmp_path / "default.csv", instances=10))
    assert {row["t_min"] for row in rows} == {str(T_MIN)}
    assert list(rows[0])[:3] == ["seed", "t_min", "instance"]


def test_the_default_generator_is_unchanged_without_an_explicit_rate() -> None:
    """Omitting the rate and stating the default must generate identically."""

    implicit = random.Random(DEFAULT_SEED)
    explicit = random.Random(DEFAULT_SEED)
    for instance in range(10):
        left = generate_seeded_problem(implicit, instance)
        right = generate_seeded_problem(explicit, instance, t_min=T_MIN)
        assert left == right


# ------------------------------------------------------------------
# A swept rate reaches generation
# ------------------------------------------------------------------


def test_a_swept_rate_sizes_boxes_by_that_rates_cure_threshold() -> None:
    """Every offset box must straddle the cure point at the rate in force."""

    rate = 0.20
    checked = 0
    for problem in _generated(rate):
        assert problem.t_min == rate
        for jurisdiction in problem.jurisdictions:
            if jurisdiction.D == 0.0:
                continue
            cure = jurisdiction.istar_at(rate)
            if math.isfinite(cure):
                assert jurisdiction.I_max >= cure
                checked += 1
    assert checked > 0


def test_the_swept_boxes_could_not_have_come_from_the_old_formula() -> None:
    """Proves the assertion above is load-bearing, not vacuously satisfied.

    At least one offset jurisdiction's cure threshold at 0.20 sits beyond
    anything the hardcoded-0.15 generator could have produced, even if it had
    drawn its largest possible tail.
    """

    rate = 0.20
    unreachable = 0
    for problem in _generated(rate):
        for jurisdiction in problem.jurisdictions:
            if jurisdiction.D == 0.0:
                continue
            cure = jurisdiction.istar_at(rate)
            if not math.isfinite(cure):
                continue
            stale_anchor = max(jurisdiction.I_min, jurisdiction.istar_at(T_MIN))
            if stale_anchor + MAX_UPPER_BOUND_TAIL < cure:
                unreachable += 1
    assert unreachable >= 1


def test_a_rate_at_or_above_tau_anchors_the_box_on_the_offset() -> None:
    """No finite cure point exists, so the box must stay finite and valid."""

    rate = 0.30
    permanently_low_taxed = 0
    for problem in _generated(rate):
        for jurisdiction in problem.jurisdictions:
            if jurisdiction.D == 0.0:
                continue
            if math.isfinite(jurisdiction.istar_at(rate)):
                continue
            permanently_low_taxed += 1
            assert math.isfinite(jurisdiction.I_max)
            assert jurisdiction.I_max >= jurisdiction.D
    assert permanently_low_taxed >= 1


# ------------------------------------------------------------------
# A swept rate reaches the CSV and the solver
# ------------------------------------------------------------------


def test_the_csv_records_the_rate_actually_used(tmp_path: Path) -> None:
    rows = _rows(run_batch(tmp_path / "swept.csv", instances=6, t_min=0.20))
    assert {row["t_min"] for row in rows} == {"0.2"}


def test_a_swept_run_differs_from_the_default_run(tmp_path: Path) -> None:
    """A results file at a different rate must not be the default one."""

    default = _rows(run_batch(tmp_path / "a.csv", instances=6))
    swept = _rows(run_batch(tmp_path / "b.csv", instances=6, t_min=0.20))
    assert [row["I_max"] for row in swept] != [row["I_max"] for row in default]
    assert [row["T_j"] for row in swept] != [row["T_j"] for row in default]


def test_generation_and_solving_never_disagree_on_the_rate(
    tmp_path: Path,
) -> None:
    """The whole point: one rate drives the boxes and the objective alike."""

    for rate in (0.0, T_MIN, 0.20, 0.30):
        rows = _rows(run_batch(tmp_path / f"r{rate}.csv", instances=4, t_min=rate))
        assert {row["t_min"] for row in rows} == {str(rate)}
        for problem in _generated(rate, instances=4):
            assert problem.t_min == rate
        if rate == 0.0:
            # No minimum rate means no top-up anywhere, whatever the boxes.
            assert {row["collected_top_up"] for row in rows} == {"0.0"}


def test_the_cli_threads_the_rate(tmp_path: Path) -> None:
    destination = tmp_path / "cli.csv"
    assert main(
        ["--output", str(destination), "--instances", "4", "--t-min", "0.2"]
    ) == 0
    assert {row["t_min"] for row in _rows(destination)} == {"0.2"}


def test_the_cli_defaults_to_the_paper_rate(tmp_path: Path) -> None:
    destination = tmp_path / "cli-default.csv"
    assert main(["--output", str(destination), "--instances", "4"]) == 0
    assert {row["t_min"] for row in _rows(destination)} == {str(T_MIN)}


@pytest.mark.parametrize("bad", [-0.01, 1.0, 2.0])
def test_an_inadmissible_rate_is_rejected(tmp_path: Path, bad: float) -> None:
    with pytest.raises(ValueError, match="t_min"):
        run_batch(tmp_path / "bad.csv", instances=1, t_min=bad)
    with pytest.raises(ValueError, match="t_min"):
        generate_seeded_problem(random.Random(0), 0, t_min=bad)
