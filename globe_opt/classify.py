"""Allocation classification and screening map from the frozen paper model."""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Mapping, Sequence

from .evaluate import evaluate
from .model import GlobeProblem, Jurisdiction, T_MIN, validate_t_min


CLASSIFICATION_TOL = 1e-6
"""Tolerance for every allocation tag in the paper's classification rule."""

CLASSIFY_TOL = CLASSIFICATION_TOL
"""Concise alias for the paper's classification tolerance."""


@dataclass(frozen=True, slots=True)
class ScreeningResult:
    """Ratio and reachability returned by the paper's screening map."""

    ratio: float
    reachable: bool

    def as_dict(self) -> dict[str, float | bool]:
        """Serialize the ratio and reachability in the paper's screening map."""

        return {"ratio": self.ratio, "reachable": self.reachable}


def bears_no_top_up(jurisdiction: Jurisdiction, *, t_min: float = T_MIN) -> bool:
    """Return whether a jurisdiction can never bear top-up tax.

    With no offset (``D_j == 0``) and a statutory rate at or above the
    minimum, the jurisdiction's ETR is its statutory rate at every
    allocation, so ``Delta_j`` is zero everywhere and ``T_j`` is linear.
    Its carve-out is then no breakpoint of ``T_j`` and it has no offset or
    cure threshold: the strategies of the paper's Corollary 3.3 (starve,
    shelter-fill, feed) are not defined for it.
    """

    return jurisdiction.D == 0.0 and jurisdiction.tau >= validate_t_min(t_min)


def classify_jurisdiction(
    jurisdiction: Jurisdiction,
    I: float,
    *,
    t_min: float = T_MIN,
) -> tuple[str, ...]:
    """Return all tags matching one allocation in the paper's classification.

    The strategy tags (starve, shelter-fill, feed) are given only where they
    are defined; a jurisdiction that can never bear top-up tax (see
    :func:`bears_no_top_up`) gets the neutral tags alone: the box bound it
    sits on, or ``interior (budget-pinned)``.
    """

    if isinstance(I, bool) or not isinstance(I, Real):
        raise ValueError("I must be a finite real number")
    try:
        income = float(I)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError("I must be a finite real number") from exc
    if not math.isfinite(income):
        raise ValueError("I must be a finite real number")

    tags: list[str] = []
    if not bears_no_top_up(jurisdiction, t_min=t_min):
        if income <= jurisdiction.S + CLASSIFICATION_TOL:
            tags.append("starve")
        if abs(income - jurisdiction.D) <= CLASSIFICATION_TOL:
            tags.append("shelter-fill")
        cure = jurisdiction.istar_at(t_min)
        if math.isfinite(cure) and abs(income - cure) <= CLASSIFICATION_TOL:
            tags.append("feed")
    if abs(income - jurisdiction.I_min) <= CLASSIFICATION_TOL:
        tags.append("box-lower")
    if abs(income - jurisdiction.I_max) <= CLASSIFICATION_TOL:
        tags.append("box-upper")
    if not tags:
        tags.append("interior (budget-pinned)")
    return tuple(tags)


def classify_allocation(
    problem: GlobeProblem,
    allocation: Sequence[float] | Mapping[str, float],
) -> tuple[tuple[str, ...], ...]:
    """Classify an allocation jurisdiction-wise by the paper's tag rule."""

    exact = evaluate(problem, allocation)
    return tuple(
        classify_jurisdiction(jurisdiction, report.I, t_min=problem.t_min)
        for jurisdiction, report in zip(
            problem.jurisdictions,
            exact.reports,
            strict=True,
        )
    )


def _finite_number(value: float, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite real number")
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite real number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{field} must be a finite real number")
    return converted


def screening_map(
    tau: float,
    rho0: float,
    w: float,
    *,
    t_min: float = T_MIN,
) -> ScreeningResult:
    """Evaluate the ratio and reachability in the paper's screening map."""

    statutory_rate = _finite_number(tau, "tau")
    initial_rate = _finite_number(rho0, "rho0")
    weight = _finite_number(w, "w")
    minimum_rate = validate_t_min(t_min)
    # The strict guard is also what keeps the ratio's denominator away from
    # zero: tau == t_min is rejected rather than divided by.
    if statutory_rate <= minimum_rate:
        raise ValueError(f"tau must satisfy tau > t_min ({minimum_rate})")
    if initial_rate >= minimum_rate:
        raise ValueError(f"rho0 must satisfy rho0 < t_min ({minimum_rate})")
    if weight < 0.0:
        raise ValueError("w must satisfy w >= 0")

    ratio = (statutory_rate - initial_rate) / (statutory_rate - minimum_rate)
    reachable = initial_rate >= minimum_rate - weight * (
        statutory_rate - minimum_rate
    )
    return ScreeningResult(ratio=ratio, reachable=reachable)


classify = classify_allocation
screen = screening_map
