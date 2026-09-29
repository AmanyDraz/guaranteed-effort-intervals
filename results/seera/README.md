# SEERA

120 projects, 42 organizations, 1993-2019. Produced by `notebooks/04_seera.ipynb`,
20 repeats at a 90% target.

The dataset itself is not redistributed here. Download it from Zenodo
(doi 10.5281/zenodo.4066438) and upload the workbook to the session.

`seera_main.csv` columns follow the SiP convention: one row per (split, calibration
window, arm).

Note on the temporal rows: with 30 test projects and an interval factor of 3.67 the expert
arm reads 100.00% coverage with zero variance. Read that as a small sample absorbing
everything, not as calibration.

## Regenerated

`seera_main.csv` was regenerated from the Zenodo workbook (doi 10.5281/zenodo.4066438,
version 1.1) at 20 repeats, alongside the corrections applied to SiP and CESAW.

The expert arm is identical to the previous deposit in every cell, which is expected: it
uses no features and no fitted model. The model arms move by at most 1.16 coverage points,
which is seed variation across 20 repeats on 120 projects rather than a change in method.
None of the SiP corrections applies here, and SEERA carries no identifier columns of the
kind that affected CESAW.
