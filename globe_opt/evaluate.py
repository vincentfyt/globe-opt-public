"""Single source of truth for exact GloBE tax evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Mapping, Sequence

from .model import GlobeProblem, Jurisdiction, T_MIN, validate_t_min


@dataclass(frozen=True, slots=True)
class JurisdictionReport:
    """The complete per-jurisdiction report produced by paper eqs. (3.3)-(3.6) and (3.9)."""

    name: str
    I: float
    C: float
    rho: float | None
    E: float
    Delta_statutory: float
    collected_top_up: float
    T_j: float

    def as_dict(self) -> dict[str, float | str | None]:
        """Serialize the quantities in paper eqs. (3.3)-(3.6) and (3.9)."""

        return {
            "name": self.name,
            "I": self.I,
            "C": self.C,
            "rho": self.rho,
            "E": self.E,
            "Delta_statutory": self.Delta_statutory,
            "collected_top_up": self.collected_top_up,
            "T_j": self.T_j,
        }

    @property
    def Delta_collected(self) -> float:
        """Return the collected top-up component in paper eqs. (3.3)-(3.6) and (3.9)."""

        return self.collected_top_up


@dataclass(frozen=True, slots=True)
class Evaluation:
    """Exact aggregate and jurisdiction reports for paper eqs. (3.3)-(3.6) and (3.9)."""

    reports: tuple[JurisdictionReport, ...]
    total: float

    @property
    def T(self) -> float:
        """Return aggregate tax ``T(I)`` in paper eqs. (3.3)-(3.6) and (3.9)."""

        return self.total

    @property
    def jurisdictions(self) -> tuple[JurisdictionReport, ...]:
        """Return the per-jurisdiction reports for paper eqs. (3.3)-(3.6) and (3.9)."""

        return self.reports

    @property
    def I_total(self) -> float:
        """Return total allocated income in paper eqs. (3.3)-(3.6) and (3.9)."""

        return sum(report.I for report in self.reports)

    @property
    def C_total(self) -> float:
        """Return aggregate covered tax in paper eqs. (3.3)-(3.6) and (3.9)."""

        return sum(report.C for report in self.reports)

    @property
    def Delta_statutory_total(self) -> float:
        """Return aggregate statutory top-up in paper eqs. (3.3)-(3.6) and (3.9)."""

        return sum(report.Delta_statutory for report in self.reports)

    @property
    def collected_top_up_total(self) -> float:
        """Return aggregate collected top-up in paper eqs. (3.3)-(3.6) and (3.9)."""

        return sum(report.collected_top_up for report in self.reports)


def evaluate_jurisdiction(
    jurisdiction: Jurisdiction,
    I: float,
    *,
    t_min: float = T_MIN,
) -> JurisdictionReport:
    """Evaluate one jurisdiction exactly according to paper eqs. (3.3)-(3.6) and (3.9)."""

    if isinstance(I, bool) or not isinstance(I, Real):
        raise ValueError("I must be a finite real number")
    try:
        income = float(I)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("I must be a finite real number") from exc
    if not math.isfinite(income):
        raise ValueError("I must be a finite real number")
    minimum_rate = validate_t_min(t_min)

    covered_tax = jurisdiction.tau * max(income - jurisdiction.D, 0.0)
    excess_profit = max(income - jurisdiction.S, 0.0)
    if income > 0.0:
        effective_rate: float | None = covered_tax / income
        statutory_top_up = max(minimum_rate - effective_rate, 0.0) * excess_profit
    else:
        effective_rate = None
        statutory_top_up = 0.0
    collected = jurisdiction.phi * statutory_top_up
    contribution = covered_tax + collected
    return JurisdictionReport(
        name=jurisdiction.name,
        I=income,
        C=covered_tax,
        rho=effective_rate,
        E=excess_profit,
        Delta_statutory=statutory_top_up,
        collected_top_up=collected,
        T_j=contribution,
    )


def _coerce_allocation(
    problem: GlobeProblem,
    allocation: Sequence[float] | Mapping[str, float],
) -> tuple[float, ...]:
    if isinstance(allocation, Mapping):
        missing = [j.name for j in problem.jurisdictions if j.name not in allocation]
        if missing:
            raise ValueError(f"allocation is missing jurisdiction(s): {', '.join(missing)}")
        values = tuple(allocation[j.name] for j in problem.jurisdictions)
    else:
        values = tuple(allocation)
    if len(values) != len(problem.jurisdictions):
        raise ValueError("allocation length must equal the number of jurisdictions")
    converted: list[float] = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError("allocation values must be finite real numbers")
        try:
            income = float(value)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("allocation values must be finite real numbers") from exc
        if not math.isfinite(income):
            raise ValueError("allocation values must be finite real numbers")
        converted.append(income)
    return tuple(converted)


def evaluate(
    problem: GlobeProblem,
    allocation: Sequence[float] | Mapping[str, float],
) -> Evaluation:
    """Evaluate an allocation with the exact objective in paper eqs. (3.3)-(3.6) and (3.9)."""

    values = _coerce_allocation(problem, allocation)
    reports = tuple(
        evaluate_jurisdiction(jurisdiction, income, t_min=problem.t_min)
        for jurisdiction, income in zip(problem.jurisdictions, values, strict=True)
    )
    return Evaluation(reports=reports, total=sum(report.T_j for report in reports))


evaluate_allocation = evaluate
