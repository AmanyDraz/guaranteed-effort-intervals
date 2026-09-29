# Controlled experiments

Three comparisons added during internal methodological checks, each isolating a variable the
main experiments confound. Produced by `controlled_experiments.py` at the
repository root.

## 1. Mondrian calibration with the prediction model held fixed

`mondrian_controlled.csv`

The subgroup experiment in `results/classical/experiments_classical.py` builds a
fresh `SplitConformal` inside each size band, which refits the regressor on that
band's rows. Any difference it reports therefore mixes a calibration change with
a model change and a training-size change.

Here one model is fitted per repeat on the whole fitting set, and only the
calibration differs: pooled quantile against one quantile per band.

**This changes the conclusion, and the improvement is not free.** On China, where the
bands are large enough for all three to be calibrated separately in every repeat,
group-wise calibration raises coverage in the largest-project band from 89.99% to 91.89%.
It also widens the interval, from a mean factor of 4.72 to 5.01, and the interval score
worsens from 17,494 to 18,360. The main experiment reported no improvement on China; that
reading was an artifact of refitting the model inside each band.

On the three smaller datasets no repeat has all three bands eligible, but individual bands
do qualify: at least one band is calibrated separately in 15 of 20 repeats on Desharnais,
4 of 20 on COCOMO81 and 3 of 20 on Maxwell. The two schemes therefore differ slightly
there rather than coinciding exactly, and only Maxwell is identical across all reported
cells. Where a band is not eligible it falls back to the pooled quantile.

| Dataset | Pooled overall | Mondrian overall | Repeats with any band calibrated |
|---|---|---|---|
| China | 90.20 | 90.97 | 20 of 20 |
| Desharnais | 89.50 | 88.25 | 15 of 20 |
| COCOMO81 | 94.33 | 93.67 | 4 of 20 |
| Maxwell | 92.67 | 92.67 | 3 of 20 |

## 2. A common calibration sample across the predictor arms

`common_calibration_sip.csv`

In the arm comparison the expert arm needs no training, so its scores are computed
on the whole fitting set while the model arms reserve part of it. Here every arm
receives the same 2,541 calibration rows.

The result holds: expert k = 4.01 against model k = 7.91 at comparable coverage.
The advantage is not an artifact of calibration-sample size.

## 3. Coding of person and team identifiers in CESAW

This check has been superseded. It was a single-draw sensitivity analysis run before the
tasks with no known organization were excluded and before the seed derivation was fixed.

The question is now answered directly by two complete runs of the main experiment that
differ only in the coding, at identical settings of 200 trees and 10 repeats:

| Split, model arm | Numeric | Categorical |
|---|---|---|
| random | 90.04 | 90.13 |
| grouped-project | 85.73 | 87.10 |
| grouped-org | 55.67 | 72.14 |
| temporal | 85.56 | 87.84 |

See `results/cesaw/cesaw_main.csv` and `results/cesaw/cesaw_main_numeric.csv`. The earlier
file is in `results/superseded/`.

These two runs answer the effect of the coding. They do **not** substitute for the
common-calibration control in section 2 above, which was run on SiP: on CESAW the expert
arm is still calibrated on the whole fitting set while the model arms reserve part of it.
The expert advantage on CESAW should be read with that difference in mind.

## Settings

The Mondrian and common-calibration runs above use 20 and 10 repeats respectively, one
draw per fold, and are sensitivity analyses rather than replacements for the main tables.

## 4. Calibrating on a sample from the target organization

`target_calibration_cesaw.csv`

Leave-one-organization-out calibrates on the source companies, so both the model and its
calibration are foreign to the test company. A deployment could usually collect a few
completed tasks from the target organization itself. This varies that local calibration
sample and measures what it buys. Local tasks are the earliest in the target stream and
are excluded from its test set.

| Local calibration tasks | Expert coverage | Expert k | Model coverage | Model k |
|---|---|---|---|---|
| 0, as in Table 15 | 89.64 | 6.13 | 70.95 | 6.54 |
| 50 | 95.14 | 17.36 | 90.56 | 26.48 |
| 200 | 92.97 | 10.58 | 89.48 | 20.23 |
| 1000 | 91.17 | 7.14 | 90.22 | 18.12 |

**A local calibration sample recovers the coverage the cross-company split loses.** The
model arm moves from 70.95% to 90.22%, and the remaining gap to the expert arm closes
almost entirely. The price is width: the model interval factor rises from 6.54 to 18.12,
because the calibration now reflects how badly a foreign model actually performs on the
target company rather than how it performed at home.

Small local samples overshoot. At 50 tasks both arms over-cover with very wide intervals,
which is the finite-sample quantile being conservative on a short score list. The useful
operating region here is a few hundred tasks upward.

This is the practically important finding of the cross-company analysis: the failure in
Table 15 is a calibration-transfer failure, not an irreducible limit, and it is repairable
with target-company data that a deploying organization would normally have.

## 5. Conformal against a historical empirical quantile

`historical_baseline_sip.csv`

The closest predecessor to the expert arm is an interval built from the empirical
distribution of past estimation accuracy. The two differ in one respect: the conformal
quantile sits at the ceil((m+1)(1-alpha))-th score, while the historical baseline takes the
plain empirical quantile at 1-alpha. On SiP, 10 repeats:

| Calibration size | Conformal | Historical quantile |
|---|---|---|
| 20 | 90.34 | 85.51 |
| 50 | 88.84 | 86.63 |
| 100 | 89.92 | 89.45 |
| 500 | 90.07 | 90.02 |
| 2000 | 90.80 | 90.64 |

**The finite-sample correction is the whole contribution, and it matters only when the
calibration set is small.** At 20 calibration points the historical quantile under-covers
by 4.5 points; by 500 the two are indistinguishable. On the classical benchmarks, where
calibration sets hold 15 to 30 points, that difference is the difference between a
guarantee and an approximation. On large task datasets, conformalizing a recorded estimate
adds little over the historical approach beyond the formal guarantee itself.
