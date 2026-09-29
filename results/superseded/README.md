# Superseded results

Files kept for provenance only. **None of them backs a number in the manuscript.**
They were produced by code that has since been corrected, and are retained so the
history of the corrections can be traced.

| File | Why it was superseded |
|---|---|
| `cesaw_main_categorical__100trees_with_unassigned.csv` | 100 trees rather than the 200 stated in Section 3.7, and 389 tasks with no known organization were still present in the fitting sets. Replaced by `results/cesaw/cesaw_main.csv`. |
| `cesaw_identifier_sensitivity__superseded.csv` | Produced before the unassigned tasks were dropped and before the process-salted `hash()` seed was replaced. Its question is now answered directly by the two full runs, `results/cesaw/cesaw_main.csv` and `cesaw_main_numeric.csv`, at identical settings. |

The identifier-coding question these files were written to answer is now settled by two
complete runs that differ only in the coding: 72.14% categorical against 55.67% numeric on
the cross-company fold.
