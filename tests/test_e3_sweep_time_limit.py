"""The E3 sweep script passes its own HiGHS time limit to the stage-two MILP."""

import random

from globe_opt.model import GlobeProblem, Jurisdiction
import scripts.e3_sweep as e3_sweep
from scripts.e3_sweep import STAGE2_TIME_LIMIT, stage2


def incentive_jurisdictions(n: int, seed: int = 7) -> list[dict]:
    """Every jurisdiction has a concave piece, so the solve takes the MILP route."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        tau = rng.uniform(0.25, 0.35)
        D = rng.uniform(8.0, 35.0)
        S = rng.uniform(0.15, 0.8) * D
        I_min = rng.uniform(0.0, 8.0)
        cure = tau * D / (tau - 0.15)
        rows.append({"name": f"M{i}", "tau": tau, "S": S, "D": D, "phi": 0.5,
                     "I_min": I_min, "I_max": max(I_min, cure) + rng.uniform(5.0, 60.0)})
    return rows


def test_e3_sweep_keeps_its_own_time_limit(monkeypatch):
    rows = incentive_jurisdictions(2)
    low = sum(row["I_min"] for row in rows)
    high = sum(row["I_max"] for row in rows)
    problem = GlobeProblem(tuple(Jurisdiction.from_mapping(row) for row in rows),
                           low + 0.5 * (high - low))
    seen = []
    original = e3_sweep.milp

    def recorded(*args, **kwargs):
        seen.append(kwargs["options"]["time_limit"])
        return original(*args, **kwargs)

    monkeypatch.setattr(e3_sweep, "milp", recorded)
    assert stage2(problem, t=0.15, K=20, cap_model=1e6, sense="min")["status"] == 0
    assert seen == [STAGE2_TIME_LIMIT]
