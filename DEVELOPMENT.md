# Development notes: GloBE firm-side optimization reference implementation

This repository implements the frozen firm-side OECD Pillar Two GloBE model
specified for the paper.  `globe_opt/` is a pure Python computation layer
used directly by the experiments in `experiments/` and `scripts/`.

## Install and test

Python 3.11 or newer is required.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# POSIX: source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
```

The remaining commands assume that this virtual environment is active.

The locked model minimum rate is `t_min = 0.15`.  Solver outputs are always
re-evaluated by the exact evaluator before they are returned.

The public `solve()` dispatcher applies the paper's P1-rev2 shape audit.  It
uses the exact convex LP when every jurisdiction is `R-convex-linear` or
`R-convex-offset`, and the certified incremental MILP when any jurisdiction is
`R-pwl`.  `solve_lp()` remains frozen to paper equation (3.16): it accepts only
all-`D=0` problems.

Under P1-rev2, each convex-offset jurisdiction has one total-cost `vartheta`
epigraph built from evaluator-audited affine pieces.  It has no solver `c/y`
split: `c` and `y` are populated only for literal D=0 S2 blocks, while covered
tax and collected top-up for every route are reported through the exact
evaluator.

Standing specification rule: the implementation does not silently alter or
"improve" frozen mathematics.  A discrepancy stops the build and is reported;
any change to the mathematical formulation must arrive as a paper-side patch.

## Gold cases

Each frozen paper case has a direct pytest entry point:

```bash
# Cases A, B, B-prime, and C (including continuity and kink slopes)
python -m pytest -q tests/test_evaluator_cases.py

# Case D greedy solution and feasibility checks
python -m pytest -q tests/test_greedy.py

# Cases B-prime, D under both HiGHS LP algorithms, and E
python -m pytest -q tests/test_lp.py

# Case F MILP certificate
python -m pytest -q tests/test_milp.py

# Case F enumeration/classification and both seeded cross-checks
python -m pytest -q tests/test_cross.py

# P1-rev2 routing and corrected Cases G, H, H-prime, and I
python -m pytest -q tests/test_routing.py

# Stage 5.5 seeded stress and degeneracy suite D1--D6
python -m pytest -q tests/test_stress.py
```

The deterministic cross-check seeds are `20240316` (all-`D=0`) and `20240317`
(MILP versus enumeration).  The greedy feasibility test uses seed `316`.  The
batch stub defaults to `20240316` and records the NumPy and SciPy versions in
every CSV row.

Stage 5.5 uses `0xD200 + seed` for its 100 tied-rate cases,
`0xD400 + seed` for its 30 many-incentive cases, and `0xD500` for the n=50
scale case.  The D4 test records its maximum observed `Gamma` through pytest's
`record_property` fixture.
The supported numerical stack is NumPy with SciPy >=1.18,<1.19; the exact
versions used for the final verification run are recorded below.

All HiGHS calls force `threads=1`, including the E3 sweep, to avoid Windows
native thread-exit faults. E3 records this setting
in `RUN_INFO.json`. HiGHS's scheduler may be fixed by the first solve in a
process: any future non-`globe_opt` HiGHS caller in the same process must also
use `threads=1`.

## Seeded batch stub

The batch runner generates feasible seeded instances and writes one CSV row per
jurisdiction, including the exact evaluator breakdown and solver certificate.
It intentionally contains no experimental design.

```bash
python -m experiments.run_batch --seed 20240316 --instances 10 --K 20 \
  --output batch_results.csv
```

Reproducibility record for this implementation:

- greedy feasibility-test seed: `316`
- all-`D=0` cross-test seed: `20240316`
- MILP/enumeration cross-test seed: `20240317`
- P1-rev2 Case H two-route seed: `0x482026`
- P1-rev2 Case H-prime two-route seed: `0x482027`
- tied-rate stress seeds: `0xD200 + 0..99`
- many-incentive stress seeds: `0xD400 + 0..29`
- n=50 scale-stress seed: `0xD500`
- batch default seed: `20240316`
- Python: `3.13` in the local verification environment (package floor: `3.11`)
- NumPy: `2.5.2`
- SciPy: `1.18.0` (minimum supported version: `1.11`)
