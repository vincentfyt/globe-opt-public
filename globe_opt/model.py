"""Validated data model for the paper's frozen GloBE optimization problem."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
import math
from numbers import Real
from typing import Iterable, Mapping, TypeAlias


T_MIN = 0.15
"""Default GloBE minimum rate: the value the paper's frozen model uses.

This is a *default*, never a source of truth.  Every quantity that depends on
the minimum rate takes it as a parameter; this constant only supplies the
value when a caller does not choose one.  Read the rate off the instance
(``GlobeProblem.t_min``) rather than importing this name.
"""

FEASIBILITY_CONDITION = "sum(I_min) <= I_total <= sum(I_max)"
"""The exact box-and-budget feasibility condition."""

T_MIN_CONDITION = "0 <= t_min < 1"
"""The admissible range for an instance's minimum rate."""

BASELINE_TOL = 1e-6
"""Relative tolerance for baseline bounds, budget agreement, and movement."""

_MISSING_INPUT = object()


def _finite_number(value: float, field: str) -> float:
    """Validate one finite scalar appearing in the paper's model data."""

    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite real number")
    try:
        converted = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite real number") from exc
    if not math.isfinite(converted):
        raise ValueError(f"{field} must be a finite real number")
    return converted


def validate_t_min(value: float, field: str = "t_min") -> float:
    """Validate one minimum rate and return it as a float.

    The admissible range matches ``tau``'s: a rate is a finite fraction in
    ``[0, 1)``.  ``t_min = 0`` is meaningful (it switches the top-up off
    entirely) and is therefore allowed.
    """

    converted = _finite_number(value, field)
    if not 0.0 <= converted < 1.0:
        raise ValueError(f"{field} must satisfy {T_MIN_CONDITION}")
    return converted


@dataclass(frozen=True, slots=True, init=False)
class Jurisdiction:
    """One jurisdiction's primitives in the paper's firm-side model."""

    name: str
    tau: float
    S: float
    D: float
    phi: float
    I_min: float
    I_max: float
    I_initial: float | None = None
    D_source: str = field(default="user", init=False)

    def __init__(
        self, name: str, tau: float, S: float,
        D: object = _MISSING_INPUT, phi: object = _MISSING_INPUT,
        I_min: object = _MISSING_INPUT, I_max: object = _MISSING_INPUT,
        I_initial: float | None = None, *, etr_initial: object = _MISSING_INPUT,
    ) -> None:
        """Keep positional inputs compatible while allowing ETR instead of D.

        ETR is a construction input; the resolved offset and its source are
        stored. A sentinel distinguishes an omitted D from an invalid null.
        """

        values = dict(name=name, tau=tau, S=S, D=D, phi=phi,
                      I_min=I_min, I_max=I_max, I_initial=I_initial)
        missing = [key for key in ("phi", "I_min", "I_max")
                   if values[key] is _MISSING_INPUT]
        if missing:
            raise TypeError(f"missing jurisdiction argument(s): {', '.join(missing)}")
        for key, value in values.items():
            object.__setattr__(self, key, value)
        self.__post_init__(etr_initial)

    def __post_init__(self, etr_initial: object = _MISSING_INPUT) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("name must be a non-empty string")

        derive_D = etr_initial is not _MISSING_INPUT
        if derive_D and self.D is not _MISSING_INPUT:
            raise ValueError(f"{self.name}: supply exactly one of D or etr_initial; both are ambiguous")
        if self.D is _MISSING_INPUT:
            if not derive_D:
                raise ValueError("missing jurisdiction field(s): D")
            # Resolve the offset only after normal primitive/baseline validation.
            object.__setattr__(self, "D", 0.0)

        for field in ("tau", "S", "D", "phi", "I_min", "I_max"):
            object.__setattr__(self, field, _finite_number(getattr(self, field), field))

        if not 0.0 <= self.tau < 1.0:
            raise ValueError("tau must satisfy 0 <= tau < 1")
        if self.S < 0.0:
            raise ValueError("S must satisfy S >= 0")
        if self.D < 0.0:
            raise ValueError("D must satisfy D >= 0")
        if not 0.0 <= self.phi <= 1.0:
            raise ValueError("phi must satisfy 0 <= phi <= 1")
        if self.I_min < 0.0:
            raise ValueError("I_min must satisfy I_min >= 0")
        if self.I_min > self.I_max:
            raise ValueError("bounds must satisfy I_min <= I_max")

        if self.I_initial is not None:
            initial = _finite_number(self.I_initial, f"{self.name}.I_initial")
            tolerance = BASELINE_TOL * max(1.0, self.I_max - self.I_min)
            if initial < self.I_min - tolerance or initial > self.I_max + tolerance:
                raise ValueError(
                    f"{self.name}: I_initial={initial} must lie inside "
                    f"[I_min={self.I_min}, I_max={self.I_max}]"
                )
            # Clip outside roundoff only; preserve every feasible value.
            object.__setattr__(self, "I_initial", min(self.I_max, max(self.I_min, initial)))

        if derive_D:
            rate = _finite_number(etr_initial, f"{self.name}.etr_initial")
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"{self.name}.etr_initial must satisfy 0 <= etr_initial <= 1")
            if self.tau == 0.0:
                raise ValueError(
                    f"{self.name}: with tau = 0, D is unidentified (C = 0 for any D); "
                    "the jurisdiction must supply D directly"
                )
            if self.I_initial is None or self.I_initial <= 0.0:
                raise ValueError(f"{self.name}: etr_initial requires I_initial > 0")
            if rate > self.tau + BASELINE_TOL:
                raise ValueError(
                    f"{self.name}: etr_initial={rate} exceeds tau={self.tau}; "
                    "covered taxes exceeding tau * income are outside the model's covered-tax function"
                )
            offset = 0.0 if rate >= self.tau else self.I_initial * (1.0 - rate / self.tau)
            object.__setattr__(self, "D", offset)
        object.__setattr__(self, "D_source", "derived_from_etr" if derive_D else "user")

    def kappa_at(self, t_min: float) -> float:
        """Return the positive-part rate gap ``(t_min - tau_j)^+``.

        This is the S2 epigraph's collected-top-up rate and is exact only
        where ``D_j = 0``; with an offset the effective rate depends on
        income and the gap is not a constant.
        """

        return max(validate_t_min(t_min) - self.tau, 0.0)

    def istar_at(self, t_min: float) -> float:
        """Return the cure threshold ``Istar_j`` at one minimum rate.

        The threshold is the income at which the effective rate climbs back
        to ``t_min``.  It exists only when there is an offset to dilute and
        the statutory rate strictly exceeds the minimum; otherwise the
        jurisdiction is never cured and the threshold is ``+inf``.  In
        particular ``tau_j == t_min`` returns ``+inf`` rather than dividing
        by zero, and so does ``tau_j < t_min``.
        """

        rate = validate_t_min(t_min)
        if self.D > 0.0 and self.tau > rate:
            return self.tau * self.D / (self.tau - rate)
        return math.inf

    @property
    def kappa(self) -> float:
        """Return ``kappa_j`` at the default minimum rate ``T_MIN``.

        Convenience for callers holding no instance.  Code that has a
        ``GlobeProblem`` must use :meth:`kappa_at` with ``problem.t_min``.
        """

        return self.kappa_at(T_MIN)

    @property
    def Istar(self) -> float:
        """Return ``Istar_j`` at the default minimum rate ``T_MIN``.

        Convenience for callers holding no instance.  Code that has a
        ``GlobeProblem`` must use :meth:`istar_at` with ``problem.t_min``.
        """

        return self.istar_at(T_MIN)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> Jurisdiction:
        """Construct one paper jurisdiction from an API-style mapping."""

        required = ("name", "tau", "S", "D", "phi", "I_min", "I_max")
        if "etr_initial" in data:
            required = tuple(key for key in required if key != "D")
        missing = [key for key in required if key not in data]
        if missing:
            raise ValueError(f"missing jurisdiction field(s): {', '.join(missing)}")
        values = {key: data[key] for key in required}
        if "etr_initial" in data:
            values["etr_initial"] = data["etr_initial"]
            if "D" in data:
                values["D"] = data["D"]
        if "I_initial" in data:
            values["I_initial"] = _finite_number(
                data["I_initial"], f"{data['name']}.I_initial",
            )
        return cls(**values)  # type: ignore[arg-type]


def validate_fiscal_year_start(value: object) -> str:
    """Validate the group's modelled fiscal-year start without reading a clock."""
    try:
        if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
            raise ValueError
    except ValueError as exc:
        raise ValueError("fiscal_year_start must be a valid YYYY-MM-DD date") from exc
    return value


@dataclass(frozen=True, slots=True)
class GlobeProblem:
    """The paper's box-constrained allocation problem.

    ``t_min`` is a scalar property of the instance, not of a jurisdiction.
    It defaults to the paper's :data:`T_MIN` so existing callers are
    unaffected, and is the single source of truth for every rate-dependent
    quantity derived from this problem.

    ``fiscal_year_start`` is the group's ISO calendar date for this instance.
    Defaults callers use it as their reference date; the solver itself never
    looks up legal rules. None preserves legacy callers without consulting a clock.
    """

    jurisdictions: tuple[Jurisdiction, ...]
    I_total: float | None = None
    t_min: float = T_MIN
    fiscal_year_start: str | None = None
    i_total_source: str = field(default="user", init=False)

    @property
    def baseline_source(self) -> str:
        """Distinguish entered baselines from the derived comparison point.

        "partial" means only some jurisdictions carry I_initial (an ETR row's
        observation, say): those are inputs, but there is no baseline.
        """

        entered = [j.I_initial is not None for j in self.jurisdictions]
        if not any(entered):
            return "derived_width_proportional"
        return "user" if all(entered) else "partial"

    def __post_init__(self) -> None:
        if self.fiscal_year_start is not None:
            validate_fiscal_year_start(self.fiscal_year_start)
        jurisdictions = tuple(self.jurisdictions)
        object.__setattr__(self, "jurisdictions", jurisdictions)
        if not all(isinstance(j, Jurisdiction) for j in jurisdictions):
            raise ValueError("jurisdictions must contain Jurisdiction objects")

        # Only a complete baseline fixes or checks the total; I_initial on
        # some jurisdictions alone is allowed and gives no baseline.
        has_initial = bool(jurisdictions) and all(j.I_initial is not None for j in jurisdictions)
        if has_initial:
            initial_total = sum(j.I_initial for j in jurisdictions)
        derived = self.I_total is None and has_initial
        if derived:
            object.__setattr__(self, "I_total", initial_total)
            object.__setattr__(self, "i_total_source", "derived_from_I_initial")

        object.__setattr__(self, "I_total", _finite_number(self.I_total, "I_total"))
        object.__setattr__(self, "t_min", validate_t_min(self.t_min))
        if self.I_total <= 0.0:
            raise ValueError("I_total must satisfy I_total > 0")

        if has_initial and not derived:
            tolerance = BASELINE_TOL * max(1.0, abs(self.I_total))
            if abs(initial_total - self.I_total) > tolerance:
                raise ValueError(
                    f"sum(I_initial)={initial_total} must equal I_total={self.I_total}"
                )

        if derived:
            # Each baseline income has already been checked and clipped.
            return

        lower = sum(j.I_min for j in jurisdictions)
        upper = sum(j.I_max for j in jurisdictions)
        if not lower <= self.I_total <= upper:
            raise ValueError(
                f"infeasible allocation: required {FEASIBILITY_CONDITION}; "
                f"got {lower} <= {self.I_total} <= {upper}"
            )

    @classmethod
    def from_iterable(
        cls,
        jurisdictions: Iterable[Jurisdiction],
        I_total: float | None = None,
        t_min: float = T_MIN,
        fiscal_year_start: str | None = None,
    ) -> GlobeProblem:
        """Build the paper's allocation problem from any jurisdiction iterable."""

        return cls(tuple(jurisdictions), I_total, t_min, fiscal_year_start)


# Concise aliases are useful in mathematical experiment scripts.
Problem: TypeAlias = GlobeProblem
Model: TypeAlias = GlobeProblem


@dataclass(frozen=True, slots=True)
class Certificate:
    """Lower-bound certificate used by the paper's solver comparisons."""

    lower: float
    achieved: float
    gamma: float
    eps_sum: float

    @property
    def Gamma(self) -> float:
        """Return the paper's capital-``Gamma`` certificate quantity."""

        return self.gamma

    @property
    def epsilon_sum(self) -> float:
        """Return the summed interpolation-error allowance of paper eq. (3.17)."""

        return self.eps_sum

    def as_dict(self) -> dict[str, float]:
        """Serialize the paper's lower/achieved/error certificate."""

        return {
            "lower": self.lower,
            "achieved": self.achieved,
            "gamma": self.gamma,
            "eps_sum": self.eps_sum,
        }


def kappa_j(jurisdiction: Jurisdiction, t_min: float = T_MIN) -> float:
    """Return ``(t_min - tau_j)^+`` (paper Lemma 3.2; used in the epigraph LP (3.16))."""

    return jurisdiction.kappa_at(t_min)


def cure_threshold(jurisdiction: Jurisdiction, t_min: float = T_MIN) -> float:
    """Return the cure threshold ``Istar_j`` at one minimum rate."""

    return jurisdiction.istar_at(t_min)


def validate_problem(problem: GlobeProblem) -> GlobeProblem:
    """Validate and return the paper's allocation problem unchanged."""

    if not isinstance(problem, GlobeProblem):
        raise ValueError("problem must be a GlobeProblem")
    return problem
