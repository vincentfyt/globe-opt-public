"""Optional wall-clock limits on solves, activated only by the web API.

The limits live in a context variable, so they apply to the request (thread or
task) that activates them and to nothing else.  Library and CLI callers never
activate one: for them :func:`checkpoint` is a no-op and
:func:`highs_time_limit` returns ``None``, so their solves are unlimited.

Under an active limit, every HiGHS call receives the smaller of its per-solve
allowance and the time left before the request deadline, and model and grid
construction stops at the next :func:`checkpoint` once the deadline passes.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import time

LP = "lp"
MILP = "milp"


class SolverTimeLimit(Exception):
    """A solve or a scan ran out of its configured time; nothing is returned.

    Deliberately not a ``RuntimeError``: no solver code may treat a time limit
    as an ordinary failure, and a time-limited MILP incumbent is never a result.
    ``deadline_reached`` is true when the request deadline (for a scan, its
    whole budget) was the binding limit, false when a per-solve limit was.
    """

    def __init__(self, message: str, *, deadline_reached: bool) -> None:
        super().__init__(message)
        self.deadline_reached = deadline_reached


@dataclass(frozen=True)
class _ActiveLimits:
    deadline: float
    per_solve: dict[str, float]


_ACTIVE: ContextVar[_ActiveLimits | None] = ContextVar(
    "globe_opt_time_limits", default=None
)


def _clock() -> float:
    """Monotonic clock; a module-level function so tests can substitute it."""

    return time.monotonic()


@contextmanager
def time_limits(
    *, allowance: float, lp_limit: float, milp_limit: float,
) -> Iterator[None]:
    """Bound everything solved inside the block.

    ``allowance`` runs from entry and covers construction as well as solving;
    ``lp_limit`` and ``milp_limit`` cap each individual HiGHS call.
    """

    for name, value in (("allowance", allowance), ("lp_limit", lp_limit),
                        ("milp_limit", milp_limit)):
        if not value > 0.0:
            raise ValueError(f"{name} must be positive")
    token = _ACTIVE.set(_ActiveLimits(
        deadline=_clock() + allowance,
        per_solve={LP: lp_limit, MILP: milp_limit},
    ))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def checkpoint() -> None:
    """Stop construction once the active deadline has passed."""

    active = _ACTIVE.get()
    if active is not None and _clock() >= active.deadline:
        raise SolverTimeLimit(
            "time limit reached while building the model",
            deadline_reached=True,
        )


def highs_time_limit(kind: str) -> float | None:
    """Return the HiGHS ``time_limit`` for the next call, or ``None`` if unlimited.

    The value is the remaining time to the deadline, capped at the per-solve
    limit for ``kind``.  With no time left the call is not made at all.
    """

    active = _ACTIVE.get()
    if active is None:
        return None
    remaining = active.deadline - _clock()
    if remaining <= 0.0:
        raise SolverTimeLimit(
            "time limit reached before the solver started",
            deadline_reached=True,
        )
    return min(active.per_solve[kind], remaining)


def raise_if_time_limited(kind: str, status: int, time_limit: float | None) -> None:
    """Turn a HiGHS time-limit stop into :class:`SolverTimeLimit`.

    SciPy reports HiGHS's time limit as status 1.  No other HiGHS limit is set
    by globe_opt, so with a time limit in force status 1 means that limit was
    hit; whatever the solver holds at that point is discarded.
    """

    if time_limit is None or status != 1:
        return
    active = _ACTIVE.get()
    raise SolverTimeLimit(
        f"the {kind.upper()} solver stopped at its time limit of {time_limit:.3g} s",
        deadline_reached=active is not None and _clock() >= active.deadline,
    )


__all__ = [
    "LP",
    "MILP",
    "SolverTimeLimit",
    "checkpoint",
    "highs_time_limit",
    "raise_if_time_limited",
    "time_limits",
]
