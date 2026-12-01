# CbCR calibration note — what the public data supports

Source: OECD *Corporate Tax Statistics*. Use the **2026 edition** (latest):
~9,400 MNEs headquartered in 60+ jurisdictions, with improved geographical
breakdowns. The 2025 edition covers FY2022 data on 8,700+ MNEs and was the
first to disaggregate by MNE group size (measured by unrelated-party
revenues) crossed with jurisdiction.

## 1. What the dataset contains

Per jurisdiction: unrelated and related party revenues (and total), profit or
loss before income tax, income tax paid (cash basis), current-year income tax
accrued, stated capital, accumulated earnings, **number of employees**,
**tangible assets other than cash**, and main business activity.

Table structure:
- **Table 1A** — aggregate totals by jurisdiction, in three panels (all
  sub-groups / positive-profit sub-groups / negative-profit sub-groups)
- **Table 1B** — interquartile *mean* values by jurisdiction (outlier-robust;
  prefer this for calibration)
- **Table 2** — aggregate totals by MNE group size

## 2. Observed figures worth anchoring to (FY2022)

**Distribution of foreign activity across jurisdiction groups**

| Group | Employees | Tangible assets | Profits | Tax accrued |
|---|---|---|---|---|
| High income | 33% | 35% | 28% | 35% |
| Middle income | 31% | 27% | 20% | 22% |
| Investment hubs | 4% | 12% | 18% | 11% |

(Investment hub = inward FDI position above 150% of GDP.)

**Per-employee medians**

- Profits per employee: investment hubs USD 85,000; all other jurisdictions
  USD 18,000
- Revenues per employee: investment hubs USD 1,729,000; high income
  USD 460,000; middle income USD 245,000; low income USD 170,000
- Trend: median profits per employee in hubs down 18–19% vs 2017; median
  related-party revenue share down 9%

**Statutory and effective rates**

- Statutory CIT: mean ~21.1%, median ~24.5%, middle 50% between 16.9% and
  27.1%
- EATR: median 22.8% (2017) → 22.2% (2025); distribution top/bottom
  28.0%/16.2% (2017) → 26.7%/16.1% (2025)
- EATR on tangible assets: middle 50% between 14.8% and 25.6%

## 3. What this can and cannot calibrate

**Can calibrate (marginal distributions, jurisdiction level):**
- ETR distribution — accrued tax ÷ profit before tax, per jurisdiction
- Tangible assets relative to profit, per jurisdiction group
- Employees relative to profit, per jurisdiction group
- Relative jurisdiction scale (use Table 1B to avoid hub outliers)

**Cannot calibrate:**
- **The within-group distribution.** CbCR aggregates across all MNEs, so it
  gives "what share of global profit sits in jurisdiction j", not "within one
  group, how is profit split across its jurisdictions". Instance generation
  for an n-jurisdiction group needs the latter.
- **Payroll.** The carve-out takes payroll cost; CbCR reports employee
  *counts* only. Payroll must be imputed via an assumed average wage.
- **D_j.** Jurisdiction ETR is observable, but splitting the statutory-to-ETR
  gap into a fixed base offset versus a rate-channel incentive is exactly the
  partial identification problem. Not resolvable from this data.

## 4. Implication for S_j — the important one

Rough order-of-magnitude, using the SBIE rates in force (transitioning from
10% payroll / 8% tangible assets in 2023 down to 5% / 5% by 2033; around
9% / 7% in the mid-2020s) and the per-employee figures above:

- **Non-hub jurisdictions**: profit per employee ≈ USD 18k. With an assumed
  average wage of USD 30–60k, payroll ≈ 1.7–3.3 × profit, so the payroll leg
  of the carve-out alone is ≈ 15–30% of profit. Adding the tangible-asset leg
  (TA/profit ≈ 1.2–1.4 in high/middle income) gives another ≈ 8–10%.
  **S_j / I_j on the order of 25–40%.**
- **Investment hubs**: profit per employee ≈ USD 85k, so the payroll leg is
  proportionally much smaller; TA/profit ≈ 0.67. **S_j / I_j on the order of
  5–10%.**

(The wage assumption is mine, not data — state it explicitly wherever these
figures are used.)

Two consequences for the experiment design:

1. The earlier suggestion of drawing S_j ~ U(0.8, 1.3) × I_j — to force the
   carve-out inside the feasible band — is **not realistic**. Carve-out
   exceeding allocated income requires very low margin per unit of substance.
2. Therefore the **starve branch is structurally rare**, and that is a
   finding rather than a defect in the parameterization. It should be
   reported as such: under empirically anchored substance ratios, holding a
   jurisdiction at or below its carve-out is feasible only for
   labour-and-asset-heavy, low-margin jurisdictions. The earlier experiments
   that never reached the carve-out were wrong in their construction but may
   have been right in their conclusion.

## 5. Framing to use in the paper

Do not claim to sample real MNE groups — the data does not support it.
Instead: **instances are constructed, not sampled; each parameter's marginal
range is anchored to CbCR-observed values, and the dimensions that cannot be
anchored (D_j, band width w, incentive prevalence) are swept as sensitivity
dimensions rather than fixed at a guess.**

This answers the "your parameters are unrealistic" objection without
overclaiming: the claim is that parameters lie within empirically observed
ranges, and that results are reported across the full range of what is
uncertain.

## Sources

- OECD, *Corporate Tax Statistics 2026*, chapters on corporate effective tax
  rates and country-by-country reporting statistics
- OECD, *Corporate Tax Statistics 2025*, chapter 7 (CbCR statistics) and
  chapter 4 (corporate effective tax rates)
- OECD, *Corporate Tax Statistics — CbCR FAQs*
