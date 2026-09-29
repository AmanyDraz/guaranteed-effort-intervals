# Datasets

## Committed here

Redistributed from `https://github.com/Derek-Jones/software-estimation-datasets`, commit
`e3fbd4faa2a5aec94b06535369664c3ebbcbac39` (2025-05-07). See `UPSTREAM-DATA-COMMIT.txt`.

| File | Projects | Target | Used |
|---|---|---|---|
| `china.arff` | 499 | person-hours | yes |
| `Desharnais.csv` | 81 | person-hours | yes |
| `COCOMO-81.csv` | 63 | person-months | yes |
| `maxwell.arff` | 62 | person-months | yes |
| `albrecht.arff` | 24 | person-months | **excluded**, six test points per split |

## Cloned at runtime

`SiP/` (10,266 tasks after de-duplication) and `Huijgens492.zip` (492 projects) come from
the same upstream distribution and are cloned by notebooks 02 and 03 rather than committed.

## China: five target-derived columns

`N_effort` is normalized effort. `PDR_AFP`, `PDR_UFP`, `NPDR_AFP` and `NPDU_UFP` are each
effort divided by a size measure. All are dropped by every notebook.

| Feature group | Coverage | k | MAE | Pred(25) |
|---|---|---|---|---|
| clean (12 features) | 90.24 | 4.47 | 2,536 | 24.24 |
| plus `N_effort` only | 89.20 | 1.20 | 487 | 96.04 |
| plus productivity ratios only | 90.60 | 1.57 | 1,047 | 78.52 |
| all five | 89.32 | 1.20 | 492 | 96.00 |

`N_effort` alone accounts for most of the observed effect. Anyone benchmarking on China should state
which feature set was used.

## SiP: two duplication issues

The SiP dates file `est-act-dates.csv`, cloned at runtime, contains 2,033 exactly duplicated rows. The SiP task file `Sip-task-info.csv` records
1,384 TaskNumbers across several rows, which are per-developer entries for one task
repeating the same `HoursEstimate` and `HoursActual`. A naive merge yields 18,995 rows from
10,266 tasks. The loader de-duplicates the dates file, collapses to one row per TaskNumber
using the deterministic TaskNumber ordering, and validates the join as many-to-one.

## Huijgens: the usable target is cost

`Actual_effort_hours` is populated for 22 of 492 rows; `Actual_cost_EUR` for 492, in
European number format. All post-completion attributes, realized duration, defect counts,
satisfaction and perceived value, are dropped, since none is available at estimation time.
