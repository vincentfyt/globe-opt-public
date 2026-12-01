"""Baseline allocation and total-tax comparison using the exact evaluator."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

from .classify import CLASSIFICATION_TOL, classify_jurisdiction
from .evaluate import Evaluation, evaluate
from .model import BASELINE_TOL, GlobeProblem, Jurisdiction, T_MIN


def classify_breakpoint(
    jurisdiction: Jurisdiction, income: float, *, t_min: float = T_MIN,
) -> str:
    """Return the first match in I_star, D, S, I_min, I_max priority order.

    This annotation is separate from the existing strategy classifier.
    Infinite cure thresholds are skipped, and distance is absolute.
    """

    for label, point in (
        ("I_star", jurisdiction.istar_at(t_min)),
        ("D", jurisdiction.D),
        ("S", jurisdiction.S),
        ("I_min", jurisdiction.I_min),
        ("I_max", jurisdiction.I_max),
    ):
        if math.isfinite(point) and abs(income - point) <= CLASSIFICATION_TOL:
            return label
    return "interior"


def derive_width_proportional(
    jurisdictions: Sequence[Jurisdiction], I_total: float,
) -> tuple[float, ...]:
    """Interpolate every box by the same clipped fraction of total width.

    This helper also accepts totals outside the boxes for testing the clip.
    A validated GlobeProblem always supplies a feasible total.
    """

    lower = sum(j.I_min for j in jurisdictions)
    widths = tuple(j.I_max - j.I_min for j in jurisdictions)
    width = sum(widths)
    if width == 0.0:
        return tuple(j.I_min for j in jurisdictions)
    theta = min(1.0, max(0.0, (I_total - lower) / width))
    return tuple(
        min(j.I_max, max(j.I_min, j.I_min + theta * w))
        for j, w in zip(jurisdictions, widths, strict=True)
    )


def baseline_allocation(problem: GlobeProblem) -> tuple[float, ...]:
    """Return the validated user allocation, or the width-based baseline."""

    if problem.baseline_source == "partial":
        raise ValueError("no baseline: I_initial is given for only some jurisdictions")
    if problem.baseline_source == "user":
        return tuple(float(j.I_initial) for j in problem.jurisdictions)
    return derive_width_proportional(problem.jurisdictions, problem.I_total)


def evaluate_baseline(problem: GlobeProblem) -> Evaluation:
    """Evaluate the baseline on the same instance, including its minimum rate."""

    return evaluate(problem, baseline_allocation(problem))


def evaluation_totals(evaluation: Evaluation) -> dict[str, float]:
    """Mirror the existing solve response's aggregate names and arithmetic."""

    return {
        "I": evaluation.I_total,
        "C": evaluation.C_total,
        "Delta_statutory": evaluation.Delta_statutory_total,
        "collected_top_up": evaluation.collected_top_up_total,
        "T": evaluation.total,
    }


def _evaluation_rows(problem: GlobeProblem, evaluation: Evaluation) -> list[dict[str, Any]]:
    rows = []
    for j, report in zip(problem.jurisdictions, evaluation.reports, strict=True):
        tags = list(classify_jurisdiction(j, report.I, t_min=problem.t_min))
        rows.append({
            **report.as_dict(),
            "tags": tags,
            "strategy_tags": list(tags),
            "breakpoint": classify_breakpoint(j, report.I, t_min=problem.t_min),
        })
    return rows


def compare_allocation(
    problem: GlobeProblem, allocation: Sequence[float],
) -> dict[str, Any]:
    """Build additive baseline/comparison fields for an existing allocation.

    Pass the solver result's allocation. This function neither solves nor
    changes the allocation. All numerical tax fields come from evaluate().
    Deltas are optimized minus initial; a delta involving undefined rho is
    None. Strategy tags and breakpoint on comparison rows describe the
    optimized allocation; both allocations retain their own full reports.
    A partial baseline has nothing to compare: baseline and comparison are None.
    """

    if problem.baseline_source == "partial":
        return {
            "baseline": None,
            "comparison": None,
            "baseline_source": problem.baseline_source,
            "i_total_source": problem.i_total_source,
        }
    initial = evaluate_baseline(problem)
    optimized = evaluate(problem, allocation)
    initial_rows = _evaluation_rows(problem, initial)
    optimized_rows = _evaluation_rows(problem, optimized)
    initial_totals = evaluation_totals(initial)
    optimized_totals = evaluation_totals(optimized)
    rows = []
    for j, before, after in zip(
        problem.jurisdictions, initial_rows, optimized_rows, strict=True,
    ):
        delta_I = after["I"] - before["I"]
        row = {
            "name": j.name,
            "I_initial": before["I"],
            "I_opt": after["I"],
            "initial": before,
            "optimized": after,
            "moved": abs(delta_I) > BASELINE_TOL * max(1.0, j.I_max - j.I_min),
            "strategy_tags": after["strategy_tags"],
            "breakpoint": after["breakpoint"],
        }
        for field in ("I", "C", "rho", "E", "Delta_statutory", "collected_top_up", "T_j"):
            delta_name = "delta_T" if field == "T_j" else f"delta_{field}"
            row[delta_name] = (
                None if before[field] is None or after[field] is None
                else after[field] - before[field]
            )
        rows.append(row)

    saving = initial.total - optimized.total
    return {
        "baseline": {"jurisdictions": initial_rows, "totals": initial_totals},
        "comparison": {
            "T_baseline": initial.total,
            "T_optimized": optimized.total,
            "saving": saving,
            "saving_pct": saving / initial.total if initial.total != 0.0 else None,
            "moved_count": sum(row["moved"] for row in rows),
            "totals": {
                "baseline": initial_totals,
                "optimized": optimized_totals,
                "deltas": {
                    f"delta_{field}": optimized_totals[field] - initial_totals[field]
                    for field in initial_totals
                },
            },
            "jurisdictions": rows,
        },
        "baseline_source": problem.baseline_source,
        "i_total_source": problem.i_total_source,
    }
