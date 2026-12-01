# Section 4 experiment infrastructure

Stage 1 implements export and sampling. Stage 2 reports empirical E1 distributions;
the rejected linear specification is retained below as a negative result.
E2 fixed-income jurisdiction curves, the minimum-rate sweep and QDMTT adoption
counterfactuals are now implemented; their final designs and run commands appear below. The historical root-level scripts
and their numerical results are not used.

## Entry point and compatibility

```sh
python -m experiments.run_batch --seed 20260914 --instances 10 --K 20 \
  --t-min 0.15 --emit-instance-summary --output artifacts/experiments/jurisdictions.csv
```

This writes jurisdiction rows to the requested path and instance rows to
`artifacts/experiments/jurisdictions_instances.csv`. The Python equivalent is
`run_batch(..., emit_instance_summary=True)`, which still returns the primary
CSV path. No analysis coefficient or frequency estimate is computed here.
Summary mode requires at least one instance so the CSV can carry run metadata;
the legacy header-only export with zero instances remains available without
the flag.

The flag also opts into QDMTT sampling and an independent 25% point mass at S=0. Without it, the existing generator
consumes exactly the legacy random draws and emits the existing jurisdiction
columns. The regression fixture is not edited. With the flag, two jurisdiction
columns are added: `qdmtt` (boolean) and `I_baseline` (derived baseline income).

The existing run_batch reproduction test reproduces the fixture values.
It parses CSV rows, compares selected string fields exactly, and compares
numeric fields with math.isclose (relative tolerance 1e-9, absolute tolerance
1e-12). It does not compare file bytes. Text-mode reading normalizes LF/CRLF.
The fixture and that test are unchanged; the runner retains its CRLF output.

## Generator

Extend `experiments.run_batch.generate_seeded_problem`; do not use a parallel
generator or evaluator. Its `sample_qdmtt=False` and `sample_zero_s=False`
defaults preserve existing Python callers. Summary mode sets both to True.

There is one sequential `random.Random(seed)` / MT19937 stream. For each
instance, draw n uniformly from the inclusive --n-min/--n-max range (defaults
2 through 4). E1 uses 3 through 12. Even instance IDs have
no offsets; odd IDs draw an offset count uniformly from 1 through min(2,n),
assigning those offsets to the first jurisdictions. For each jurisdiction:

| Parameter | Offset row | Non-offset row |
|---|---|---|
| I_min | Uniform(0,8) | Uniform(0,8) |
| tau | Uniform(0.18,0.35) | Uniform(0,0.35) |
| D | Uniform(8,35) | 0 |
| Raw S | Uniform(0.15D,0.8D) | Uniform(0,50) |
| Final S (summary mode) | 0 with probability 0.25; otherwise raw S | Same |
| I_max | max(I_min,anchor) + Uniform(5,60) | I_min + Uniform(10,100) |
| Raw phi | random(), in [0,1) | random(), in [0,1) |

`anchor` is the jurisdiction's existing `istar_at(t_min)` if finite, otherwise
D. Draw order is I_min, tau, D if offset, raw S, the optional zero-S draw,
I_max, raw phi, then the optional QDMTT draw. Zero-S sampling always consumes
one extra draw after raw S; values strictly below 0.25 replace S with zero.
Both generator branches use the same zero-S probability. QDMTT is true when that extra draw is strictly less than 0.2 and
sets phi to 1; otherwise raw phi is retained. For these generated inputs only,
phi=1 identifies exactly the QDMTT rows because raw random() cannot equal 1.
This identification must not be applied to arbitrary user-supplied phi values.

After all jurisdictions, draw total income uniformly between aggregate lower
and upper bounds. No midpoint total is imposed. Zero-S and QDMTT draws change subsequent
draw positions relative to the legacy stream; equal seeds in the two modes do
not imply matched instances. The parameter ranges and random-stream convention
are repeated as JSON in every summary row.

## Evaluation and summary columns

Every optimization goes through public `globe_opt.solver.solve()`. Baselines
come from `globe_opt.baseline.evaluate_baseline(problem)`, which uses the
existing width-proportional derived allocation when I_initial is absent, as
it is in this generator. Tax economics are not reimplemented in the runner.

The instance CSV has the following columns, in this order:

```text
seed,instance_count,instance,t_min,K,python_version,numpy_version,scipy_version,
generator_version,runner_sha256,parameter_ranges,excluded_zero_baseline_count,
n,I_total,T_baseline,T_opt,saving,collected_top_up_baseline,collected_top_up_opt,
aggregate_width,width_to_income,tau_dispersion,n_qdmtt,qdmtt_income_share,
carve_out_income_share,solver_route,eps_sum,gamma,carve_out_intensity,sheltered_share
```

| Column(s) | Definition |
|---|---|
| seed, instance_count, instance | Run seed, requested count, zero-based instance ID |
| t_min, K | Minimum rate used by generation and solving; requested PWL subdivision count |
| python_version, numpy_version, scipy_version | Actual runtime versions |
| generator_version | `batch-summary-v2` |
| runner_sha256 | SHA-256 of the runner source used for this run |
| parameter_ranges | JSON specifying the ranges, generator branches, RNG and draw order, QDMTT probability, baseline and statistic conventions |
| excluded_zero_baseline_count | Total rows in this run with T_baseline=0, repeated on every row |
| n, I_total | Jurisdiction count and total income |
| T_baseline, T_opt | Total tax C + collected top-up at baseline and returned optimized allocation |
| saving | (T_baseline-T_opt)/T_baseline, as a fraction; empty when T_baseline=0 |
| collected_top_up_baseline, collected_top_up_opt | Existing evaluator's collected-top-up aggregates for the two allocations |
| aggregate_width | sum(I_max-I_min) |
| width_to_income | aggregate_width/I_total, as a fraction |
| tau_dispersion | Unweighted population standard deviation of tau, ddof=0 |
| n_qdmtt | Number of generated QDMTT jurisdictions, including those receiving no income |
| qdmtt_income_share | Baseline income in QDMTT jurisdictions divided by I_total |
| carve_out_income_share | Baseline income in jurisdictions with S>0 divided by I_total; retained for continuity, not a regression control |
| carve_out_intensity | sum(S)/I_total; can exceed 1 and is not clipped |
| sheltered_share | sum(min(S,I_baseline))/I_total; shelter is capped separately in each jurisdiction |
| solver_route | `linear`, `pwl`, or `convex-offset`; any PWL row selects PWL, otherwise any offset-convex row selects the mixed convex LP |
| eps_sum, gamma | Existing solver approximation allowance and achieved-minus-lower gap |

Income shares and sheltered_share use the baseline allocation, making their weights
independent of optimization decisions. Fractions are not multiplied by 100.
Zero-baseline rows are retained as evidence, with undefined saving; analyses
must exclude their empty saving values. The runner also prints the exclusion
count. It does not silently clip negative saving or call an approximate MILP
allocation an independently certified exact optimum.

## Continuous carve-out controls

The original S>0 indicator was almost surely constant. E1 uses `sheltered_share`
as its carve-out control. Report `carve_out_intensity` descriptively only: it
can greatly exceed 1. Do not use the retained indicator-based income share as
a regression control. The explicit
zero-S mass also permits instances with no carve-out anywhere. This changes
summary-mode sampling only, with generator version bumped to v2.

The calibration command is `python -m experiments.run_batch --seed 20260914
--instances 2000 --K 20 --emit-instance-summary --output
artifacts/experiments/carveout-check/jurisdictions.csv` (one command, default
minimum rate). It uses the default n=2..4 range, not the E1 n=3..12 design.
The output CSVs retain all run metadata. `summarize.py` beside them reads those
CSVs and writes `distribution.json`; no result numbers are hand-entered.

## Stage 2: E1 empirical distributions (current analysis)

Recorded seed: **20260915**, 2,000 instances, n drawn uniformly from integers
3 through 12, t_min=0.15, K=20. The shared summary-mode generator uses QDMTT
probability 0.2 and zero-S probability 0.25. All original optimizations went
through public solve(). The current analysis uses those saved CSVs unchanged.
No new solves, generated instances, trimming, or replacement models are used.

To reproduce the data from the recorded seed, run:

```sh
python -m experiments.run_batch --seed 20260915 --instances 2000 --n-min 3 --n-max 12 --K 20 --t-min 0.15 --emit-instance-summary --output artifacts/experiments/e1/jurisdictions.csv
```

To analyze the existing data without regenerating it, run:

```sh
python -m experiments.e1_distribution --input artifacts/experiments/e1/jurisdictions_instances.csv --jurisdictions artifacts/experiments/e1/jurisdictions.csv
```

`experiments/e1_distribution.py` is the current E1 analysis entry point. It
writes report.md, report.json, deciles.csv, terciles.csv,
case_jurisdictions.csv and case_summaries.csv under
`artifacts/experiments/e1/distribution/`. It records input and source hashes,
generator metadata and analysis NumPy version. The analysis checks matching
instance IDs, metadata, allocations, totals, QDMTT counts and saving identity.
Only T_baseline=0 is excluded; there were no exclusions in this run.

For width_to_income, tau_dispersion and sheltered_share, divide the full
sample into empirical deciles and report bin boundaries, N and the minimum,
25th percentile, median, 75th percentile and maximum of saving. Repeat width
deciles independently within the no-QDMTT and has-QDMTT subsamples. Thus their
boundaries differ, and equal-numbered bins are not matched-width causal
comparisons. The width-by-tau table uses full-sample terciles of each predictor
and reports median saving and N in all nine cells.

All quantiles use NumPy's linear interpolation. The first bin is closed at
both ends; later bins are (lower, upper]. Ties remain together in the lower
bin. Repeated boundaries may produce empty bins, which are retained with
N=0 and null saving quantiles rather than silently dropped. Report top-minus-
bottom median differences, adjacent decreases and the peak decile. These are
empirical patterns, not marginal effects, significance tests, or causal claims.
Carve-out intensity remains descriptive only and is not a binning variable.

The five fixed case-study IDs are 1239, 1, 1535, 688 and 1542, in the order
identified by the archived original-fit absolute residual ranking. They are
selected without refitting. Every original jurisdiction CSV field and every
summary field is retained at full precision in the case exports. The report
also shows total income above aggregate lower bounds and the baseline theta
as descriptive context: large aggregate width need not mean that much income
can actually be reallocated at the sampled budget.

## Rejected E1 linear specification (negative result retained)

The initial analysis fitted saving to width/income, tau dispersion, QDMTT
income share, sheltered share and n, with an intercept and HC3 robust standard
errors. It also fitted QDMTT subsamples and then added width x tau dispersion.
This specification was tried and **rejected as the E1 empirical summary**.
Do not report its regression coefficients as substantive findings.

Diagnostics from the same 2,000-instance sample motivating rejection:

- Original in-sample R squared: 0.331387; RMSE: 12.0859 percentage points,
  against median saving of 20.2032%.
- Six fitted savings were negative (0.30% of instances), with a minimum of
  -6.9064%, despite every observed saving being positive. There was no mass
  exactly at zero in this sample. The negative intercept alone is not the
  diagnostic: all-zero covariates lie outside the n=3..12 design.
- The largest positive and negative residuals were +49.8053 and -44.8242
  percentage points. The five largest absolute errors are the case IDs above.
- Adding the interaction left R squared effectively unchanged (0.331389);
  its two-sided HC3 normal-Wald p-value was 0.967. Seven fitted savings then
  became negative (0.35%).

Threshold mechanisms (cure reachability, carve-out exhaustion and top-up
collection through phi) motivate inspecting distributions and concrete
allocations. These diagnostics reject this particular linear summary; they
do not by themselves prove which mechanism causes each residual. A
uniform-rate restriction alone also need not equalize costs when D, S or phi
differ. Solver approximation certificates remain relevant for K=20 PWL
allocations; the tables summarize the returned allocations.

Preserve the negative-result evidence at `artifacts/experiments/e1/analysis/`
and `artifacts/experiments/e1/extension/`, including coefficients, residuals,
input/source hashes and verification records. The historical source scripts
remain `experiments/analyze_e1.py` and `experiments/extend_e1.py`. These commands
reproduce the archived analyses if needed for the paper's methods record:

```sh
python -m experiments.analyze_e1 --input artifacts/experiments/e1/jurisdictions_instances.csv --output-dir artifacts/experiments/e1/analysis
python -m experiments.extend_e1 --input artifacts/experiments/e1/jurisdictions_instances.csv --jurisdictions artifacts/experiments/e1/jurisdictions.csv
```

E2 remains deferred. E3 is run next as the priority experiment below.

## E3: minimum-rate sweep (priority after E1)

The E1 distributions remain descriptive background. The next experiment is
the previously specified Stage 4, now run before E2. Reproduce it with:

```sh
python -m experiments.t_min_sweep --seed 20260916 --instances 2000 --n-min 3 --n-max 12 --K 20 --output-dir artifacts/experiments/t-min
```

Generate 2,000 inputs through the shared extended generator, one sequential
random.Random stream, at generation rate 0.15. Each input has n uniform in
3..12, the existing offset mixture, QDMTT probability 0.2 and zero-S probability
0.25. Generate once and hold every primitive, every box, and total income
fixed across rates 0.15, 0.175, 0.20, 0.225 and 0.25. In particular, do NOT
regenerate rate-dependent cure-straddling boxes at each rate: that would
change the feasible set and invalidate the comparison.

Every sweep optimization calls public globe_opt.solver.solve(problem,K=20).
Record exact evaluator T, covered tax and collected top-up, the allocation,
route, lower bound, gamma and eps_sum at every rate. Also save full input
parameters, the source hashes and library versions. Results are in inputs.json,
rates.csv, instances.csv, allocations.csv, report.json and report.md beneath
the output directory. These files do not replace E1 evidence.

Two frequency definitions are reported: at least one adjacent collected-top-up
decrease (failure of nondecreasing behavior), and at least one increase AND
one decrease (non-monotone in either direction). An event exceeds the numeric
tolerance 1e-8 + 1e-10*max(abs(compared values)), in original tax units. The
comparison group has no decrease. Describe both groups with min, quartiles,
median and max of QDMTT income share, sheltered_share, tau dispersion,
effective_width and n. Income weights are the fixed width-proportional
baseline; none is recomputed at the optimizing allocation. No regression is
fit and no causal claim is made from these descriptive differences.

At every instance and every rate transition, check achieved total tax is
nondecreasing using only that numerical tolerance, with NO approximation-gap
allowance. Check all ordered pairs as well. A violation aborts immediately,
writes bug.json and available partial evidence, exits nonzero, and is reported
as a solver bug rather than an economic finding. Separately check whether
high-rate lower >= low-rate achieved - tolerance: disjoint certificate
intervals establish the ordering of true optima even when an individual PWL
allocation has a nonzero approximation gap.

Cross-check every generated n<=4 instance at every rate with the existing
solve_enumeration structural-corner benchmark; selection is independent of
the outcome. Report exact objective agreement within numerical tolerance,
top-up component agreement, and whether each method's chosen allocations
produce the same event classification. Differences in top-up at equal optimal
T are possible because the minimizing allocation need not be unique; do not
hide them or impose a new secondary objective. Re-evaluate both allocations
for these cases. Report the frequency as dependent on public solve() choices,
with the independent small-n result alongside it. PWL rates not tightly
certified or enumerated retain approximation uncertainty; record the count
of individually verified objectives and verified decrease witnesses.

Report the largest absolute decrease over all ordered rate pairs and over
adjacent rates, including that instance's full primitives and all five
allocations and tax decompositions. Independently enumerate the largest case
at all rates as an additional outcome-selected audit (separate from the
preselected n<=4 subset).

The finding must be stated exactly, with the verification scope above:

collected top-up at the total-tax-minimising allocation can fall as t_min rises, while optimal total tax is non-decreasing.

This is an existence statement for collected top-up, not a claim that all
optimal-allocation selections produce the same top-up sequence. E2 remains
deferred; no jurisdiction-count experiment is run in this stage.

## QDMTT adoption counterfactuals

After the rate sweep, run an independent adoption experiment at fixed
 t_min=0.15, with seed 20260917, 2,000 generated instances, n uniform in 3..12,
K=20, and the same extended generator's distributions. Reproduce with:

```sh
python -m experiments.qdmtt_adoption --seed 20260917 --instances 2000 --n-min 3 --n-max 12 --K 20 --output-dir artifacts/experiments/qdmtt-adoption
```

Solve each original instance once through public solve(). For every row with
phi<1 and defined evaluator ETR rho < t_min-1e-10 at that optimum, set only
that jurisdiction's phi to 1 and solve again. Each adoption starts from the
original instance; they are not cumulative. Keep all other primitives, bounds,
income and the rate unchanged. The ETR margin excludes numerical cure-point
noise. Low-ETR rows sheltered entirely by S remain eligible: their zero-cost
adoption outcomes are part of the question.

The observation is a pair (instance,j), equally weighted. Instances can
contribute multiple observations. Record before/after T, C and collected
top-up, the relative total-tax increase (undefined if before-T=0), the
adopter's income and loss, every jurisdiction's income change, and the largest
material positive net gain among the other jurisdictions. Record gross income
reallocated as half the sum of absolute income changes. Net allocation
changes do not establish bilateral transfer flows from a particular donor.
The raw data and each source/library version are retained in inputs.json,
cases.json, cases.csv, before.csv and income_changes.csv, with report.json
and report.md in the output directory. Prior experiment data are untouched.

A material adopter collapse is income loss exceeding
max(0.01*I_before_j,1e-6*max(1,I_max_j-I_min_j)). Changes within the same
symmetric threshold are 'stays_put'; material income gains are separate.
Compare these groups by adopter tau, adopter share of before income,
group sheltered_share measured at the BEFORE OPTIMUM, and the number of other
jurisdictions whose statutory tau<t_min. That alternative count does not
condition on phi, substance or spare capacity; it is a simple availability
proxy, not a count of guaranteed cheaper feasible destinations.

A changed optimizer allocation is not necessarily a necessary change in the
current arrangement. Evaluate the before allocation under the new phi. If its
cost matches the after enumeration optimum or lower certificate within tax
tolerance, the original arrangement remains optimal. If the returned after
allocation is strictly cheaper, the original is strictly suboptimal.
Otherwise a certificate gap leaves the question unresolved. Report these
counts, including material 'collapse' rows whose original allocation remains
optimal. Also record the reoptimization benefit versus keeping that original
allocation. Do not describe all movements among tied optima as economic
collapse.

Enumerate all n<=4 before instances and all adoption pairs selected by their
PUBLIC before optima. Report objective, top-up, allocation, eligibility-set
and collapse-classification differences. Equal total-tax optima may have
different top-up and allocation components. Selection differences are
reported; no additional unselected counterfactual is silently substituted.
Independently enumerate the largest absolute-income-loss case and the largest
proportional-income-loss case, each before and after, as separate
outcome-selected audits. Full parameters and both allocations are reported.

The cost distribution is (T_after-T_before)/T_before, with no clipping and
zero-before-T exclusions counted. Tiny negative roundoff is disclosed;
negative changes beyond tax tolerance are flagged, and a negative change
contradicting the before lower bound aborts as a solver bug. Tax tolerance is
1e-8+1e-10*max(abs(values)). Retain lower, gamma and eps_sum and report how
many pairs have both objectives verified by tight certificates or enumeration.
No solver, evaluator, ownership, API, preset or frontend changes are part of
this experiment. E2 remains deferred.


## E2: fixed-income jurisdiction-count experiment

This section supersedes the earlier deferred E2 design. Run:

```sh
python -m experiments.e2_fixed_income --seed 20260918 --panels 200 --bootstrap 10000 --output-dir artifacts/experiments/e2
```

Use 200 independent matched growth panels, each solved at n=2..20, t_min=0.15,
K=20: 3,800 public solve() calls. Draw all 200 total incomes FIRST from
Uniform(100,120) using random.Random(20260918). Reuse the EXACT budget vector
at every n, without rejecting or redrawing income for feasibility. Total income
therefore has the same empirical distribution at every n and never scales
with jurisdiction count. This replaces the extended generator's aggregate-bound
budget law for E2 only; its originally generated budget is discarded and logged.

Generate 20 jurisdictions per panel using the existing extended generator
(sample_qdmtt=True, sample_zero_s=True), then shuffle their order. Use prefixes
of the same panel. Each existing jurisdiction retains its tau, D, S, phi and
bounds as n grows. The original offset mixture is sampled at n=20: no offsets
on even panel IDs, one or two on odd IDs, then shuffled. This is a fixed
population composition with an n-independent per-entry S distribution, not
the old n-specific offset proportion. In particular, do not redraw each
prefix or scale its S to its share of total income.

Feasibility requires a bounds-only conditioning step: sum of all twenty lower
bounds <= total income, and sum of the first two upper bounds >= total income.
Together these guarantee every prefix is feasible. If the former fails,
redraw lower bounds from their original Uniform(0,8) law and associated upper
bounds. If the latter fails, redraw only the first two upper bounds from their
original laws. Never reject tax/S draws or budgets. Log all redraw counts.
The runner's unchanged upper-bound law is factored into sample_income_upper;
it still calls Jurisdiction.istar_at, without copying the cure formula.
No default runner flags or draw order change. The pre-change and post-change
default CSV bytes, 20 default generated inputs and RNG state are compared in
artifacts/experiments/e2/legacy_verification.json. This is separate from the
existing run_batch fixture test, which reproduces fixture values numerically.

The box conditioning is part of the sampling design and must be disclosed.
The first two jurisdictions are conditioned to have enough aggregate capacity.
Positive I_min values are retained, so adding jurisdictions introduces minimum
income commitments; the feasible sets are not nested by assigning zero to new
jurisdictions. This can offset benefits from additional tax-planning options.

Saving is (T_baseline - T_opt)/T_baseline, with the existing width-proportional
derived baseline recalculated for each prefix. Count undefined zero-baseline
ratios rather than replacing them with zero. The change between median saving
ratios is not the marginal change in optimal total tax, since the baseline
changes too. Raw baseline/optimized T and allocations are retained for audit.

Report quartiles, median and counts by n, overall and conditional on any
phi=1 jurisdiction. These subgroup memberships change with n and do not
identify a QDMTT treatment effect. Flag subgroup counts below 30 as sparse.
Do not claim stable tail medians for a subgroup with only a few observations.
Report median I_total/n (the per-instance mean jurisdiction income), the
pooled median of actual optimized jurisdiction incomes, median baseline sheltered_share, median optimum sheltered_share, and both lower/upper
and union bound counts. Bound proximity uses CLASSIFICATION_TOL. Record
slack_share, effective_width, carve_out_intensity and bound fraction alongside.

Bootstrap independent panel IDs, carrying all 19 values together, for 10,000
resamples using NumPy default_rng(seed+1), i.e. 20260919. Use the difference
between the two sample medians, not the median of paired differences. Retain
pointwise 95% intervals. The distinguishability decision uses Bonferroni 95%
family coverage across the 18 transitions (percentile tails .05/(2*18)).
The first interval containing zero is not a saturation point. Check whether
later distinguishable changes resume; call a terminal interval sequence
indistinguishable only when every subsequent interval includes zero. Failure
to distinguish is not evidence of equivalence or proof of a zero effect.
Overall median bootstrap intervals describe sampling precision at 200 panels;
no universal claim of median stability is made.

Cross-check every n=2,3,4 instance (600 optima) against solve_enumeration's
structural-corner enumeration. Compare total tax to the solver certificate,
and report objective disagreements, differing allocations, collected top-up
and bound counts. Equal-cost optima may differ on those latter quantities;
these are allocation-selection qualifications, not failed objective checks.
Retain all gamma values and the savings upper bound from the solver's lower
objective bound; disclose their effect on reported medians.

Outputs in artifacts/experiments/e2/: inputs.json (all 20-jurisdiction panel
parameters, seed, library versions, source hashes and conditioning records),
instances.csv, allocations.csv, enumeration.json, curves.csv, increments.csv,
report.json and report.md. All outputs are reproducible from the script and
recorded seed; earlier experiments remain untouched.

Interpretation: holding total income fixed while S has an n-independent law
makes each jurisdiction's carve-out cover more of a smaller allocation.
A flattening or reversal may reflect this sheltering, changing usable low-tax
capacity, accumulating lower commitments, and the changing baseline. This
single experiment cannot separate those effects. Report sheltering and
freedom/bound diagnostics and do not claim exhaustion of low-tax capacity
as an identified mechanism. No solver, evaluator, ownership, API, preset,
frontend, or existing-test changes are part of E2.
