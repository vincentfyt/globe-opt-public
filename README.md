# globe-opt

A reference implementation of a firm-side model of the OECD Pillar Two
Global Anti-Base Erosion (GloBE) rules, with the computational experiments
and the LaTeX source of the paper *Income Allocation under the OECD Pillar
Two Global Minimum Tax: Endogenous Covered Taxes within Arm's-Length Ranges*.
Given arm's-length ranges for each jurisdiction's income, the model chooses
the allocation of a fixed group income that minimizes total tax, with covered
taxes, effective tax rates and top-up tax all responding to the allocation.

The repository contains:

- `globe_opt/`: the model in pure Python (evaluator, linear and
  mixed-integer solvers, ownership pre-processing);
- `experiments/` and `scripts/`: the computational experiments of the paper;
- `tests/`: the tests of the model and the experiment scripts;
- `pillar_2_version_2/`: the LaTeX source of the paper.

`E3_CBCR_PREREGISTRATION.md` is the preregistration of the experiment in
Section 5 of the paper, and `EXPERIMENTS_SPEC.md` and
`cbcr-calibration-note.md` document the experiments and the calibration.
Technical notes on the solver are in `DEVELOPMENT.md`.

The web tool described in Section 4 of the paper is not part of this
repository.

## Install and test

Python 3.11 or newer is required.

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# POSIX: source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
```

## Jurisdiction reference data

The instances of Section 5 take each jurisdiction's statutory rate and the
status of the IIR, UTPR and QDMTT from a reference dataset compiled from the
OECD Corporate Tax Statistics and the PwC Pillar Two Country Tracker. The
dataset is **not included** in the repository. To generate it locally:

```bash
python scripts/build_jurisdiction_defaults.py --publish
```

The script downloads the tracker's public data file and the OECD rate
workbook, validates the result and writes
`globe_opt/data/jurisdiction_defaults.json` (ignored by git). Reports go to
`artifacts/defaults-build/`. Check the PwC website's terms of use before
running it; at the time of writing the PwC site refuses automated requests
(HTTP 403), in which case the script stops without writing anything.

Without the dataset the tests that need it are skipped.

## Section 5 experiment

The experiment uses the public country-by-country reports in the Taxplorer
database of the EU Tax Observatory, which is not redistributed here. The
scripts expect a local download in `data/taxplorer/` (ignored by git):

- `scripts/taxplorer_screen.py` screens the group-years;
- `scripts/build_taxplorer_instances.py` builds the instances;
- `scripts/e3_sweep.py` and `scripts/e3_analyze.py` run and analyse the
  minimum-rate sweep;
- `scripts/e3_posthoc_checks.py` runs the post hoc checks of Section 5.3;
- `scripts/e3_latex_tables.py` writes `pillar_2_version_2/e3_cbcr_tables.tex`.

## Data sources and licences

| Source | In this repository | Terms |
|---|---|---|
| PwC Pillar Two Country Tracker | No. Each user generates the dataset locally (see above). | PwC's terms of use. This project is not affiliated with or endorsed by PwC. |
| OECD Corporate Tax Statistics, combined statutory corporate income tax rates, 2026 | `globe_opt/data/oecd_statutory_cit_rates_2026.json` (extracted rates only) | Source: OECD (2026), *Corporate Tax Statistics*, <https://stat.link/mstq82>. Reused under the OECD's terms and conditions; not endorsed by the OECD. |
| Taxplorer public country-by-country reporting database, EU Tax Observatory | No. The scripts expect a local download in `data/taxplorer/`; the paper reports aggregate results only. | Licensed by the EU Tax Observatory under CC BY-NC-ND. |

## The paper

The paper is available on SSRN:
<https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5285353>.

`pillar_2_version_2/` holds the LaTeX source of the paper. `main-ssrn.tex`
builds the version posted on SSRN (single line spacing); `main.tex` builds
the journal-submission layout (1.5 line spacing). Both use the same text. The
source in this repository is the SSRN version of 1 December 2026.

```bash
cd pillar_2_version_2
latexmk -pdf -outdir=build main-ssrn.tex
```

The build needs the `elsarticle` class, `biblatex` and `biber`.

## Licence

The code is licensed under the Apache License 2.0 (`LICENSE`), copyright 2026
Yuteng Feng. The Apache License does not apply to the paper: the text and
LaTeX source in `pillar_2_version_2/` are copyright 2026 Yuteng Feng, all
rights reserved, and may not be reused or adapted without permission (see
`pillar_2_version_2/README.md`). Third-party data keep their own terms,
listed above.
