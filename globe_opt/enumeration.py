"""Exact corner-enumeration benchmark for the frozen GloBE model."""

from __future__ import annotations

from dataclasses import dataclass
import math

from .evaluate import Evaluation, JurisdictionReport, evaluate, evaluate_jurisdiction
from .model import GlobeProblem, Jurisdiction, T_MIN


ENUMERATION_TOL = 1e-9
"""Feasibility tolerance in the paper's Cor. 3.3 benchmark."""

ENUM_TOL = ENUMERATION_TOL
"""Concise alias for the Cor. 3.3 enumeration tolerance."""

MAX_ENUMERATION_JURISDICTIONS = 10
"""Complexity guard imposed on the exact Cor. 3.3 benchmark."""


@dataclass(frozen=True, slots=True)
class EnumerationResult:
    """An exact allocation and evaluation from the paper's Cor. 3.3 benchmark."""

    allocation: tuple[float, ...]
    evaluation: Evaluation

    @property
    def achieved(self) -> float:
        """Return exact ``T(I)`` attained by the Cor. 3.3 benchmark."""

        return self.evaluation.total

    @property
    def objective(self) -> float:
        """Return the exact objective value of the Cor. 3.3 benchmark."""

        return self.evaluation.total

    @property
    def total(self) -> float:
        """Return aggregate tax in the Cor. 3.3 benchmark evaluation."""

        return self.evaluation.total

    @property
    def reports(self) -> tuple[JurisdictionReport, ...]:
        """Return exact reports (paper eqs. (3.3)-(3.6) and (3.9)) at the Cor. 3.3 optimum."""

        return self.evaluation.reports


def candidate_set(
    jurisdiction: Jurisdiction,
    *,
    t_min: float = T_MIN,
) -> tuple[float, ...]:
    """Return ``Cand_j`` used by the paper's Cor. 3.3 exact benchmark."""

    candidates = {jurisdiction.I_min, jurisdiction.I_max}
    for value in (jurisdiction.S, jurisdiction.D):
        if jurisdiction.I_min <= value <= jurisdiction.I_max:
            candidates.add(value)
    cure = jurisdiction.istar_at(t_min)
    if math.isfinite(cure) and jurisdiction.I_min <= cure <= jurisdiction.I_max:
        candidates.add(cure)
    return tuple(sorted(candidates))


def solve_enumeration(
    problem: GlobeProblem,
    *,
    max_jurisdictions: int = MAX_ENUMERATION_JURISDICTIONS,
) -> EnumerationResult:
    """Solve exactly by the corner enumeration in paper Cor. 3.3 benchmark.

    The default retains the reference implementation's ``n <= 10`` safety
    guard.  A caller running a deliberately pruned benchmark, such as stress
    case D4, may opt into a larger explicit limit.
    """

    jurisdictions = problem.jurisdictions
    n = len(jurisdictions)
    if (
        isinstance(max_jurisdictions, bool)
        or not isinstance(max_jurisdictions, int)
        or max_jurisdictions < 1
    ):
        raise ValueError("max_jurisdictions must be a positive integer")
    if n > max_jurisdictions:
        raise ValueError(
            "exact enumeration requires n <= "
            f"{max_jurisdictions}; got n={n}"
        )

    candidates = tuple(
        candidate_set(jurisdiction, t_min=problem.t_min)
        for jurisdiction in jurisdictions
    )
    candidate_costs = tuple(
        tuple(
            evaluate_jurisdiction(
                jurisdiction,
                income,
                t_min=problem.t_min,
            ).T_j
            for income in values
        )
        for jurisdiction, values in zip(jurisdictions, candidates, strict=True)
    )

    best_total = math.inf
    best_allocation: tuple[float, ...] | None = None
    best_evaluation: Evaluation | None = None
    allocation = [0.0] * n

    for free_index, free_jurisdiction in enumerate(jurisdictions):
        fixed_indices = tuple(index for index in range(n) if index != free_index)
        count = len(fixed_indices)

        # Suffix extrema reject partial assignments that cannot leave a feasible
        # residual for the free jurisdiction.  Endpoints belong to every Cand_j,
        # so these are also the exact candidate-sum extrema.
        suffix_min = [0.0] * (count + 1)
        suffix_max = [0.0] * (count + 1)
        suffix_cost_min = [0.0] * (count + 1)
        for position in range(count - 1, -1, -1):
            index = fixed_indices[position]
            suffix_min[position] = suffix_min[position + 1] + candidates[index][0]
            suffix_max[position] = suffix_max[position + 1] + candidates[index][-1]
            suffix_cost_min[position] = (
                suffix_cost_min[position + 1] + min(candidate_costs[index])
            )

        fixed_sum_lower = problem.I_total - free_jurisdiction.I_max
        fixed_sum_upper = problem.I_total - free_jurisdiction.I_min
        free_cost_lower = min(candidate_costs[free_index])

        def visit(position: int, fixed_income: float, fixed_cost: float) -> None:
            nonlocal best_allocation, best_evaluation, best_total

            smallest_sum = fixed_income + suffix_min[position]
            largest_sum = fixed_income + suffix_max[position]
            if smallest_sum > fixed_sum_upper + ENUMERATION_TOL:
                return
            if largest_sum < fixed_sum_lower - ENUMERATION_TOL:
                return
            # Every jurisdiction contribution is nonnegative.  Candidate-wise
            # suffix minima strengthen D4 pruning without changing the exact
            # corner set or deterministic first-minimizer rule.
            if (
                fixed_cost
                + suffix_cost_min[position]
                + free_cost_lower
                >= best_total
            ):
                return

            if position == count:
                residual = problem.I_total - fixed_income
                if residual < free_jurisdiction.I_min - ENUMERATION_TOL:
                    return
                if residual > free_jurisdiction.I_max + ENUMERATION_TOL:
                    return

                allocation[free_index] = residual
                free_cost = evaluate_jurisdiction(
                    free_jurisdiction,
                    residual,
                    t_min=problem.t_min,
                ).T_j
                candidate_total = fixed_cost + free_cost
                if candidate_total < best_total:
                    candidate_allocation = tuple(allocation)
                    exact = evaluate(problem, candidate_allocation)
                    if exact.total < best_total:
                        best_total = exact.total
                        best_allocation = candidate_allocation
                        best_evaluation = exact
                return

            index = fixed_indices[position]
            for income, cost in zip(
                candidates[index],
                candidate_costs[index],
                strict=True,
            ):
                allocation[index] = income
                visit(position + 1, fixed_income + income, fixed_cost + cost)

        visit(0, 0.0, 0.0)

    if best_allocation is None or best_evaluation is None:
        raise RuntimeError(
            "Cor. 3.3 enumeration found no corner for a validated feasible problem"
        )
    return EnumerationResult(best_allocation, best_evaluation)


enumeration_solve = solve_enumeration
enumerate_exact = solve_enumeration
