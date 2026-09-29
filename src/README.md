# src

`conformal_see.py` is the core module: four interval constructions, the evaluation
helpers, and the calibration-size guard.

| Class | Guarantee | Notes |
|---|---|---|
| `SplitConformal` | coverage >= 1 - alpha | exactly multiplicative; needs m >= ceil(1/alpha) - 1 calibration points |
| `CrossConformal` | not established at 1 - alpha | efficient on small data; reported as a baseline, not as guaranteed |
| `CVPlus` | K-fold bound includes a finite-sample correction | evaluated empirically at alpha/2; this does not establish an exact 1 - alpha guarantee |
| `CQR` | coverage >= 1 - alpha | locally adaptive width |

The notebooks write an identical copy of this file at runtime with `%%writefile`, so the
code in the repository and the code that runs are the same text. A check that they have not
drifted:

```python
import json, hashlib
nb = json.load(open("notebooks/01_classical_benchmarks.ipynb"))
emb = [ "".join(c["source"]).split("\n", 1)[1] for c in nb["cells"]
        if c["cell_type"] == "code"
        and "".join(c["source"]).startswith("%%writefile")
        and "conformal_see.py" in "".join(c["source"]).split("\n")[0] ][0]
assert emb.strip() == open("src/conformal_see.py").read().strip()
```

The same holds for the experiment modules, which live beside the results they produce:

| Module | Location |
|---|---|
| `experiments_classical.py` | `results/classical/` |
| `experiments_sip.py` | `results/large-datasets/` |
| `aci_temporal.py` | `results/adaptive/` |
| `experiments_seera.py` | `results/seera/` |
| `experiments_cesaw.py` | `results/cesaw/` |
