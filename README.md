# Guaranteed Effort Intervals

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22729123.svg)](https://doi.org/10.5281/zenodo.22729123)

Distribution-free conformal prediction intervals for software effort estimation.

Replication package for the manuscript *Conformal Effort Intervals: Distribution-Free Prediction Intervals for Software Effort and Their Empirical Reliability under Deployment Shift*. Everything reported in the paper is
reproducible from the notebooks here, including the two hypotheses that were tested
and rejected and the two analysis defects that were found and corrected.

---

## What this does

Estimation models output a number. A budget is a bound. This package wraps any regression
model in a conformal calibration layer that converts a point estimate into an interval with
a coverage guarantee that is distribution-free and finite-sample:

```
Estimate: 2,400 person-hours
90% prediction interval: 990 … 5,830 person-hours   (factor of 2.43)
```

Because the nonconformity score is computed on log(y), the interval is **multiplicative**, ŷ×[1/k, k], which fits the right-skewed geometry of effort and matches the "within a
factor of k" idiom of the cone of uncertainty.

The guarantee is **marginal**: under exchangeability, coverage is at least the nominal level over the joint draw of the calibration sample and a new observation. It is not a per-project probability, and it does
not survive an arbitrary distribution shift. Measuring where it holds and where it fails is
half of what this package is for.

## Headline results

| | |
|---|---|
| Coverage on the largest classical benchmark | 90.24% against a 90% target |
| Guarantee across four base learners, four datasets | all 16 cells within 89.6-97.2% |
| Interval factor spread at equal coverage | 2.79 (Random Forest, Desharnais) to 25.53 (SVR, COCOMO81) |
| Coverage on 10,266 commercial tasks | 87.07–90.73% across random, grouped and temporal splits |
| Coverage under genuine population shift | falls from 88.5% to 75.6% (492 projects, 4 organizations) |
| Static interval on a chronological stream | covers 51.6% of projects in the later half |
| Adaptive conformal inference recovers | 61.8% → 87.8%, at ~3× the interval factor |
| Withholding the human estimate | raises the interval factor on all three datasets; the near-doubling occurs on SiP |
| Cross-company deployment (leave-one-organization-out, CESAW) | model-only coverage 72.14%, worst fold **62.07%**; the expert arm holds at 90.06% |
| Generalization beyond PROMISE (SEERA, 42 organizations) | recent calibration raises grouped model+expert coverage 86.43% → 90.80% |
| Target leakage in China | one column moves Pred(25) from 24% to 96% and k from 4.47 to 1.20 |

## Notebooks

Run them in order on a free Colab CPU instance. Each notebook obtains the data it needs; the SEERA workbook is the exception and must be supplied by hand, as noted in the table below.

| Notebook | Contents | Runtime |
|---|---|---|
| `01_classical_benchmarks.ipynb` | China, Desharnais, COCOMO81, Maxwell: calibration levels, four interval constructions, base-learner comparison, subgroup coverage, leakage ablation | 25-35 min |
| `02_large_datasets.ipynb` | SiP (10,266 tasks) and Huijgens (492 projects): random, grouped and temporal splits; expert / model / model+expert arms; calibration-window comparison | 20-30 min |
| `03_adaptive_conformal.ipynb` | Adaptive conformal inference on the temporal streams, γ sweep, and the α-floor failure mode | 10-15 min |
| `04_seera.ipynb` | SEERA: 120 projects from 42 organizations, 1993-2019. Needs the workbook from Zenodo | ~10 min |
| `05_cesaw.ipynb` | CESAW exploration: subsample runs and the split protocols | 30 min |
| `06_cesaw_final_run.ipynb` | the definitive CESAW run: 59,934 assignable tasks, 200 trees, categorical identifiers | ~2 h |

Each notebook writes its modules to disk with `%%writefile`, so the code in the repository
and the code that runs are the same text, and each pins the dataset repository to the commit
recorded in `UPSTREAM-DATA-COMMIT.txt` rather than cloning whatever is current. Results are written to CSV and packaged into a
downloadable zip by the last cell.

## Using the wrapper on your own data

```python
from src.conformal_see import SplitConformal
from sklearn.ensemble import RandomForestRegressor

cp = SplitConformal(
        RandomForestRegressor(n_estimators=400),
        alpha=0.10,          # 90% intervals
     ).fit(X_train, y_train) # y in person-hours, strictly positive, NOT log-transformed

point, lower, upper, k = cp.predict_interval(X_test)
```

Any estimator with `fit` / `predict` works, including a `Pipeline`. The wrapper applies
`log` on the way in and `exp` on the way out; do not transform the target yourself.

Under temporal deployment, pass an ordering so calibration is drawn from the most recent
part of the training period rather than at random from all of it:

```python
cp = SplitConformal(model, alpha=0.10, cal_order=dates_of_training_rows)
```

Four constructions are provided, each reported with the guarantee it actually carries:

| Class | Guarantee | Notes |
|---|---|---|
| `SplitConformal` | ≥ 1−α | exactly multiplicative; needs m ≥ ⌈1/α⌉−1 calibration points |
| `CrossConformal` | not established at 1−α | efficient on small data; reported as a baseline, not as guaranteed |
| `CVPlus` | K-fold bound includes a finite-sample correction | evaluated empirically at α/2; this does not establish an exact 1−α guarantee |
| `CQR` | ≥ 1−α | locally adaptive width |

### The calibration-size limit

A calibration set of m points supports a finite quantile only when m ≥ ⌈1/α⌉ − 1: four
points at 80%, nine at 90%, nineteen at 95%, ninety-nine at 99%. Below that the interval is
unbounded; it covers everything and says nothing. `min_calibration_size(alpha)` reports the
threshold and the code raises a warning rather than returning an unbounded interval
silently. This is why a 95% interval is unattainable on COCOMO81 or Maxwell under split
conformal.

## Layout

```
src/                 the conformal module, identical to the copy the notebooks write
data/raw/            five classical benchmarks, with provenance and leakage notes
notebooks/           the six executable notebooks
results/classical/   interval-construction comparison, leakage ablation, coverage simulation
results/large-datasets/  SiP and Huijgens tables and figure
results/adaptive/    adaptive conformal results, including the unclamped failure mode
results/figures/     manuscript figures, rebuilt from the CSVs by make_figures.py
exploratory/         an approach that did not work, kept for the record
docs/                reproduction guide
```

## The expert-arm result, three times over

The comparison between a conformalized human estimate, a model without it, and a model
given it was run on three datasets with different units of analysis and different
estimation cultures.

| Dataset | Unit | Scope | Human estimate |
|---|---|---|---|
| SiP | tasks | one commercial vendor | recorded at task creation |
| SEERA | projects | 42 organizations | organizational estimate |
| CESAW | tasks | 4 organizations, PSP/TSP process | planner estimate |

Withholding the human estimate increases the interval factor on all three datasets.
Pred(25) decreases on SiP and CESAW but increases slightly on SEERA. Adding a model
to the estimate improves the interval score on SiP and CESAW but worsens it on SEERA. The strongest
version is CESAW's cross-company split, where a model without the planner estimate covers
72.14% against a 90% target, 62.07% on the worst fold, while the expert arm holds at
90.06%. In the datasets evaluated here, human-estimate residuals showed more stable empirical coverage across organizational
splits than model-only residuals.

## Data notes

**China leakage.** The distributed file contains `N_effort` and four productivity ratios.
Each productivity ratio divides effort by a size measure; `N_effort` is a normalized restatement of the target. All notebooks drop them. Retaining `N_effort` alone
moves Pred(25) from 24% to 96% and the interval factor from 4.47 to 1.20, a 90% interval
extending from approximately −16.7% to +20% of the point prediction. This unusually narrow interval warrants investigation. See `results/classical/leakage_ablation.csv`.

**SiP duplication.** The SiP dates file `est-act-dates.csv`, cloned at runtime, contains 2,033 exactly duplicated rows, and
the SiP task file `Sip-task-info.csv` records 1,384 TaskNumbers across several per-developer rows repeating
the same target. Merging naively inflates 10,266 tasks to 18,995 and places identical
targets on both sides of a split. The loader de-duplicates and validates the join as
many-to-one.

**Albrecht** is shipped for completeness but excluded from every analysis: 24 projects leave
six test points per split.

**SiP and Huijgens** are not committed here; they are cloned by the notebooks from the
upstream distribution.

## Negative results

Kept deliberately, because the record is more useful than a tidy story.

**Seriation-based feature reordering.** A 1D convolution assumes neighboring inputs are
related while column order in these files is arbitrary. Reordering by hierarchical
clustering of the feature correlation matrix raised adjacent-feature coherence as predicted
(Maxwell 0.215 → 0.353) but made the interval factor worse on all four datasets (COCOMO81
−52.7%). Hypothesis rejected.

**Conformal calibration of LLM story-point estimates.** The original plan targeted
LLM-based story point estimation. A pilot over published predictions from four LLMs across
16 projects found coverage trivially attainable but the intervals vacuous, wider than the
project's entire story-point range in 67% of cases, because Standardized Accuracy was at
or below zero in 42% of project-model pairs. Conformal prediction is a wrapper, not a
model. See `exploratory/pilot-findings.md`.

## Corrections

Two defects were found after results had been produced. Both changed conclusions, and the
corrected numbers are the ones reported.

**Preprocessing leakage and log1p.** Column medians and encodings were initially fitted on
the whole dataset before splitting; every transformer now sits inside the estimator and is
fitted per split and per fold. The score initially used log1p, for which the
back-transformed interval is (ŷ+1)/k − 1 rather than ŷ/k; log(y) is now used and the
multiplicative form is exact.

**SiP duplication.** On the inflated data, temporal coverage of the model+expert arm read
69.13%, which looked like a severe failure of exchangeability. On the de-duplicated data it
reads 88.38% and no such failure occurs. The temporal collapse is real on Huijgens and was
an artifact on SiP.

## Verification

`VERIFICATION.md` lists the four check scripts, what each one covers and what it
does not. The number of passing assertions is not offered as evidence that the
conclusions are correct.

## Citation

This release is archived at [10.5281/zenodo.22729123](https://doi.org/10.5281/zenodo.22729123).
See `CITATION.cff` for machine-readable metadata. The accompanying manuscript is under
review; this repository holds the code, data and results.

## License

MIT for the code. The datasets retain their original terms; see `data/README.md`.
