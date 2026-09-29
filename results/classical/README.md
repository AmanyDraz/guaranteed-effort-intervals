# Classical benchmark results

All tables here come from the 20-repeat run of `notebooks/01_classical_benchmarks.ipynb`.

| File | Contents |
|---|---|
| `datasets_overview.csv` | dataset sizes and effort ranges |
| `calibration_summary.csv` | coverage and interval factor at 80/90/95%, with 95% CIs |
| `learners_summary.csv` | four base learners on four datasets |
| `learners_statistics.csv` | dataset-level cluster bootstrap, Random Forest as reference, with Holm-adjusted p-values over the three comparisons |
| `methods_summary.csv` | split conformal, cross-conformal, CV+ and CQR |
| `methods_statistics.csv` | cluster bootstrap across interval constructions, with Holm-adjusted p-values |
| `subgroup_coverage.csv` | coverage within project-size terciles, under marginal and Mondrian calibration. Table 9 of the manuscript reports the marginal rows |
| `leakage_ablation.csv` | the four China feature groups |
| `simulation_coverage.csv` | 28 conditions testing whether the conservative bias tracks 1/(m+1); it does not. Produced by `simulate_coverage.py` in this folder, which reproduces it in about two minutes |

`check_reproduction.py` re-runs the pipeline and compares every deposited table against
what the code produces, so the reproduction claim can be tested rather than asserted:

```bash
python check_reproduction.py --data /path/to/software-estimation-datasets
```

It was last run against the pinned upstream commit at 20 repeats with xgboost installed,
and all six tables matched with a maximum difference of 0.000000.

`simulate_coverage.py` regenerates the simulation behind Section 4.2 of the manuscript.
`rebuild_classical_tables.py` regenerates the summary tables from the recorded run output, so
the repository is self-consistent without a 35-minute run. Re-running the notebook
reproduces them from scratch.

## Two entries that are not results

`calibration_summary.csv` reports coverage of exactly 100.00 with a missing interval
factor for COCOMO81 and Maxwell at the 95% level. Split conformal needs 19 calibration
points at that level and both supply 15, so no finite quantile exists and the interval is
unbounded. Read those cells as "unsupported", not as perfect coverage.

COCOMO81 at the 80% level reads 75.31, below nominal. The 95% interval across repeats is
[69.19, 81.44] and contains 80, so this is small-sample noise rather than a violation: the
test fold holds 16 projects, so one uncovered project moves coverage by 6.25 points.

## Reading the statistics columns

`mean_diff_k` is the mean over datasets of the paired difference in interval factor, and
`boot_lo95` / `boot_hi95` are percentiles of a cluster bootstrap over the four datasets.
They are descriptive: with four resampling units they summarize spread, not population-level
inference.

`datasets_favouring_reference` counts how many of the four datasets fall on the reference
side. `sign_test_p_exact` is an exact two-sided paired sign test, and `min_attainable_p`
records its floor, 2/2^4 = 0.125. No comparison at this scale can reach a conventional
threshold however large the effect, which is why the manuscript reports direction and
magnitude rather than significance.

An earlier version of these files carried a bootstrap p-value computed as twice the
proportion of resamples falling on the opposite side of zero. That construction is not a
valid test: bootstrap resamples are centred on the observed effect rather than drawn under
the null, so the proportion is not a tail probability. Those columns, and the
Holm-adjusted values derived from them, have been removed.

## A note on rounding

These files carry full precision; the manuscript prints two decimals. Three cells sit
close enough to a half-way boundary that a difference in the fourth decimal, of the kind
that arises between library versions, flips the printed value. The manuscript was
corrected against a fresh run so that all three now agree with these files:
COCOMO81/XGBoost interval-factor standard deviation 3.33, Maxwell cross-conformal factor
2.71, and Desharnais cross-conformal coverage 91.90.

If a future run differs in the second decimal anywhere else, treat it as a real change
rather than rounding, and re-check with `check_reproduction.py`.
