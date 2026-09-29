# Reproduction Guide

## Colab (recommended)

Open the relevant notebook and follow its setup cells before selecting `Runtime → Run all`.
Supply the SEERA workbook manually for notebook 04 and configure the output location
required by notebook 06. Use notebook 06 for the final CESAW analysis; notebook 05 is exploratory.

| Notebook | Produces | Runtime |
|---|---|---|
| `01_classical_benchmarks.ipynb` | calibration levels, interval-construction comparison, base learners, subgroup coverage, leakage ablation | 25-35 min |
| `02_large_datasets.ipynb` | SiP and Huijgens across three split protocols and two calibration windows | 20-30 min |
| `03_adaptive_conformal.ipynb` | adaptive conformal on the temporal streams, γ sweep, α-floor failure mode | 10-15 min |
| `04_seera.ipynb` | SEERA across three protocols and two calibration windows | ~10 min |
| `05_cesaw.ipynb` | exploratory CESAW analysis | 30 min (subsample) / hours (full) |
| `06_cesaw_final_run.ipynb` | final CESAW analysis with categorical identifiers | ~2 h |

Set `REPEATS = 4` for a first pass; use 10 or 20 before quoting any figure.

## Locally

```bash
pip install -r requirements.txt
jupyter notebook notebooks/
```

Point `DATA_DIR` at `data/raw` for notebook 01. Notebooks 02 and 03 need the SiP and
Huijgens files, which are cloned from upstream:

```bash
git clone https://github.com/Derek-Jones/software-estimation-datasets.git /tmp/ds
git -C /tmp/ds checkout e3fbd4faa2a5aec94b06535369664c3ebbcbac39
```

The checkout is not optional. Notebooks 01, 02, 03 and 05 pin the same commit in their
setup cell, because a shallow clone of the default branch tracks upstream changes and could
alter the published numbers without any warning. `UPSTREAM-DATA-COMMIT.txt` records the
commit and its date.

## Expected output

Coverage should land within roughly two percentage points of these values. Exact figures
depend on the scikit-learn version, since tree tie-breaking is not stable across releases.

| Dataset | Cov@80 | Cov@90 | Cov@95 | k@90 |
|---|---|---|---|---|
| China | 81.12 | 90.24 | 95.08 | 4.47 |
| Desharnais | 81.19 | 91.19 | 93.57 | 2.79 |
| COCOMO81 | 75.31 | 93.13 | n/a | 6.76 |
| Maxwell | 83.44 | 95.94 | n/a | 3.40 |

**Interpreting coverage:** the marginal guarantee does not require empirical coverage
on every finite test set to equal or exceed the nominal level. Compare results using
the recorded seeds and software environment, and investigate substantial discrepancies.
Ensure that the target is not log-transformed twice.

**What will vary:** the interval factor on small datasets. On COCOMO81 a test fold holds
sixteen projects and the SVR factor varies by ±18.83 across repeats. Always report the
standard deviation.

The two cells reading n/a at the 95% level are not results: the calibration set is too
small to support that level, so the interval is unbounded. At α = 0.05 split conformal needs 19
calibration points; COCOMO81 and Maxwell supply 15, so no finite quantile exists and the
interval is unbounded. The code warns; do not read those cells as coverage.

## Known behavior that looks like a bug but is not

- **`k_iqr` is exactly 0.0 for split and cross-conformal.** Both produce constant-width
  intervals in log space. Only CQR and CV+ have adaptive per-point width.
- **Some temporal rows have a coverage standard deviation of 0.00.** The chronological
  partition is deterministic, but model fitting and calibration draws can still vary.
  Zero variation in a deterministic configuration does not imply statistical precision.
- **Small Mondrian strata fall back to the pooled quantile.** Group-specific calibration
  requires enough calibration observations in each band. See `results/controlled/README.md`
  for the controlled comparison; the largest-project group on China benefits from calibration.
- **Huijgens reports cost, not effort hours.** `Actual_effort_hours` is populated for 22 of
  492 rows.

## Still open


- ISBSG (~13,000 projects, paid license) has not been evaluated.
- Group-wise calibration improves largest-project coverage on China, but remains
  largely unavailable on the smaller benchmarks because their calibration strata are too small.

