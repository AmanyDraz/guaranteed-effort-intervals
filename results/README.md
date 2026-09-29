# Results

| Directory | Produced by |
|---|---|
| `classical/` | notebook 01, four benchmark datasets |
| `large-datasets/` | notebook 02, SiP (10,266 tasks) and Huijgens (492 projects) |
| `adaptive/` | notebook 03, adaptive conformal inference on the temporal streams |

## Which script produced which file

| File | Produced by |
|---|---|
| `classical/*.csv` | notebook 01, or `classical/rebuild_classical_tables.py` |
| `classical/simulation_coverage.csv` | `classical/simulate_coverage.py` |
| `large-datasets/*.csv`, `fig_splits.png` | notebook 02 |
| `adaptive/aci_*.csv`, `fig_aci.png` | notebook 03. Filenames carry the `--tag` argument, so `aci_huijgens.csv` and `aci_sip_gammasweep.csv` do not appear literally in the source |
| `seera/seera_main.csv` | notebook 04, or `seera/experiments_seera.py` |
| `cesaw/cesaw_main.csv`, `fig_cesaw.png` | notebook 06 for the final run, or `cesaw/experiments_cesaw.py` |
| `figures/*.png` | `make_figures.py` at the repository root, which draws them from the CSVs in this tree |

## Reading the adaptive results

`aci_all_runs.csv` is the cumulative log; the per-run files are the authoritative ones.
`aci_huijgens_noclamp.csv` is a deliberate failure demonstration, not a result: without the
α floor, 17.9% of intervals become unbounded at γ = 0.05 and coverage reads 0.8 points
higher precisely because of them.

Columns worth knowing:

- `k_gmean`, geometric interval factor; the interval is ŷ×[1/k, k]
- `interval_score`, Winkler score, penalizing both width and misses; lower is better
- `frac_at_floor`, fraction of steps where α was held at 1/(m+1)
- `unbounded`, fraction of intervals with no finite upper bound
- `cov_first_half` / `cov_second_half`, coverage over the two halves of the test stream;
  a gap between them is what distribution shift looks like
