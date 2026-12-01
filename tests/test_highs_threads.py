"""Verify the undocumented SciPy thread option reaches the native solver.

Observe HiGHS immediately before run(), after SciPy has validated and forwarded
its options. A future SciPy that drops or ignores threads must fail these tests.
"""

import pytest
from scipy.optimize._highspy import _core

from globe_opt.lp import solve_lp
from globe_opt.milp import solve_milp
from globe_opt.model import GlobeProblem, Jurisdiction
from globe_opt.solver import solve
from scripts.e3_sweep import stage2


@pytest.mark.parametrize("route,method", [
    ("lp", "highs"), ("lp", "highs-ds"), ("lp", "highs-ipm"),
    ("convex", "highs"), ("convex", "highs-ds"), ("convex", "highs-ipm"),
    ("milp", None), ("e3", None),
])
def test_scipy_forwards_single_thread_to_native_highs(monkeypatch, route, method):
    observed = []
    native_highs = _core._Highs

    class CheckedHighs(native_highs):
        def run(self):
            status, threads = self.getOptionValue("threads")
            assert status == _core.HighsStatus.kOk
            assert threads == 1, "SciPy did not deliver threads=1 to native HiGHS"
            observed.append(threads)
            return super().run()

    monkeypatch.setattr(_core, "_Highs", CheckedHighs)
    # Two free jurisdictions and an interior budget require a native solve.
    if route == "lp":
        first = Jurisdiction("J1", 0.25, 10, 0, 1, 0, 120)
    elif route == "convex":
        first = Jurisdiction("J1", 0.25, 0, 30, 1, 0, 120)
    else:
        first = Jurisdiction("J1", 0.25, 10, 40, 1, 0, 120)
    problem = GlobeProblem((first, Jurisdiction("J2", 0.16, 0, 0, 1, 0, 200)), 160)
    if route == "lp":
        solve_lp(problem, method=method)
    elif route == "convex":
        solve(problem, method=method)
    elif route == "milp":
        solve_milp(problem)
    else:
        result = stage2(problem, t=0.15, K=20, cap_model=100, sense="min")
        assert result["status"] == 0
    assert observed, "The native HiGHS run hook was not exercised"


def test_e3_run_info_records_threads(monkeypatch, tmp_path):
    import json
    import sys
    from scripts import e3_sweep

    monkeypatch.setattr(e3_sweep, "INSTANCES", tmp_path / "empty-instances")
    output = tmp_path / "output"
    monkeypatch.setattr(sys, "argv", ["e3_sweep", "--variant", "main", "--K", "20",
                                     "--all", "--workers", "1", "--out", str(output)])
    e3_sweep.main()
    info = json.loads((output / "RUN_INFO.json").read_text(encoding="utf-8"))
    assert info["highs_threads"] == info["highs_options"]["threads"] == 1
