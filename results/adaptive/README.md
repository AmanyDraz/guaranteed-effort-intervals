# Adaptive conformal inference

Produced by `notebooks/03_adaptive_conformal.ipynb`, or by `aci_temporal.py` in this
folder. Filenames carry the `--tag` argument, so `aci_huijgens.csv` and
`aci_sip_gammasweep.csv` do not appear literally in the source.

| File | Contents |
|---|---|
| `aci_huijgens.csv` | the shifting stream: static against adaptive variants |
| `aci_sip.csv` | the comparatively stable stream |
| `aci_sip_gammasweep.csv` | six step sizes on SiP |
| `aci_huijgens_noclamp.csv` | what happens without the floor on alpha |
| `aci_all_runs.csv` | cumulative log; the per-run files are authoritative |

## Feedback timing

The stream is ordered by estimate date on SiP and by go-live year on Huijgens, and each
realized value updates alpha before the next item is scored. That is immediate feedback.
A deployment would release an outcome only at completion, so these runs do not evaluate
behavior under delayed feedback.

## Regenerated after the SiP corrections

`aci_sip.csv`, `aci_sip_gammasweep.csv` and the SiP rows of `aci_all_runs.csv` were
regenerated after three corrections to the SiP loader: de-duplication, selecting the
surviving row by TaskNumber rather than by realized developer hours, and excluding
StatusCode and DeveloperID as unavailable at estimation time.

The Huijgens files are unchanged to the last decimal, because Huijgens has no
per-developer duplication and none of the three corrections touches it.

On the corrected SiP data the static method reaches 89.48% against a 90% target, and
adaptation at gamma = 0.01 with a rolling window reaches 90.11%: a gain of 0.6 points for
6% additional width. The earlier figures were 89.13% and 90.14%, a gain of 1.0 point at
12%. The conclusion is unchanged and slightly weaker. On a comparatively stable stream,
adaptation buys little and is not free.
