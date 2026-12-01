"""Closed-form greedy solver for the all-``D_j = 0`` case."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .evaluate import Evaluation, evaluate
from .model import GlobeProblem


GREEDY_TOL = 1e-9
"""Numerical tolerance used only to audit greedy feasibility."""

GREEDY_BUDGET_ULP_FACTOR = 8.0
"""ULP multiplier used only to undo allocation reconstruction roundoff."""


def _repair_budget_roundoff(
    problem: GlobeProblem,
    allocation: tuple[float, ...],
) -> tuple[float, ...]:
    tolerance = max(
        GREEDY_TOL,
        GREEDY_BUDGET_ULP_FACTOR
        * len(problem.jurisdictions)
        * math.ulp(problem.I_total),
    )
    values = list(allocation)
    for _ in range(2):
        residual = problem.I_total - sum(values)
        if residual == 0.0 or abs(residual) > tolerance:
            break
        for index in range(len(values) - 1, -1, -1):
            jurisdiction = problem.jurisdictions[index]
            candidate = values[index] + residual
            if jurisdiction.I_min <= candidate <= jurisdiction.I_max:
                values[index] = candidate
                break
    return tuple(values)


@dataclass(frozen=True, slots=True)
class GreedyResult:
    """Allocation and threshold rate returned by paper Prop. 3.1."""

    allocation: tuple[float, ...]
    m_star: float | None
    evaluation: Evaluation

    @property
    def achieved(self) -> float:
        """Return exact paper objective ``T(I)`` at the greedy allocation."""

        return self.evaluation.total

    @property
    def total(self) -> float:
        """Return exact paper objective ``T(I)`` at the greedy allocation."""

        return self.evaluation.total


def solve_greedy(problem: GlobeProblem) -> GreedyResult:
    """Solve the all-``D_j=0`` model by paper Prop. 3.1's segment rule."""

    if any(jurisdiction.D != 0.0 for jurisdiction in problem.jurisdictions):
        raise ValueError("greedy solver requires all D_j = 0")

    t_min = problem.t_min
    allocation = [jurisdiction.I_min for jurisdiction in problem.jurisdictions]
    remaining = problem.I_total - sum(allocation)
    feasibility_tolerance = max(
        GREEDY_TOL,
        GREEDY_BUDGET_ULP_FACTOR
        * len(problem.jurisdictions)
        * math.ulp(problem.I_total),
    )
    segments: list[tuple[float, int, int, float]] = []
    for index, jurisdiction in enumerate(problem.jurisdictions):
        breakpoint = min(max(jurisdiction.S, jurisdiction.I_min), jurisdiction.I_max)
        first_capacity = breakpoint - jurisdiction.I_min
        second_capacity = jurisdiction.I_max - breakpoint
        if first_capacity > 0.0:
            segments.append((jurisdiction.tau, index, 1, first_capacity))
        if second_capacity > 0.0:
            rate = (
                jurisdiction.tau
                + jurisdiction.phi * jurisdiction.kappa_at(t_min)
            )
            segments.append((rate, index, 2, second_capacity))

    # Rate is the mathematical key.  The remaining keys only make ties reproducible
    # and ensure a jurisdiction's first segment precedes its second at equal rates.
    segments.sort(key=lambda item: (item[0], item[1], item[2]))
    threshold: float | None = None
    for rate, index, _segment, capacity in segments:
        if remaining <= 0.0:
            break
        amount = min(capacity, remaining)
        allocation[index] += amount
        remaining -= amount
        if amount > 0.0:
            threshold = rate

    if abs(remaining) <= feasibility_tolerance:
        remaining = 0.0
    if remaining != 0.0:
        raise RuntimeError("greedy segment capacities did not satisfy the validated budget")

    result_allocation = _repair_budget_roundoff(problem, tuple(allocation))
    if abs(sum(result_allocation) - problem.I_total) > feasibility_tolerance:
        raise RuntimeError("greedy allocation does not satisfy the budget")
    exact = evaluate(problem, result_allocation)
    return GreedyResult(result_allocation, threshold, exact)


greedy_solve = solve_greedy
