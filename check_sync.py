#!/usr/bin/env python3
"""Check that every module a notebook writes matches its committed copy.

Each notebook writes its modules to disk with %%writefile, so the code in the
repository and the code that runs are meant to be the same text. That held until
a fix was applied to the scripts and not to the notebook cells, leaving two
notebooks writing a superseded loader. This script fails if that happens again.

    python check_sync.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODULES = {
    "conformal_see": ROOT / "src" / "conformal_see.py",
    "experiments_classical": ROOT / "results" / "classical" / "experiments_classical.py",
    "experiments_sip": ROOT / "results" / "large-datasets" / "experiments_sip.py",
    "aci_temporal": ROOT / "results" / "adaptive" / "aci_temporal.py",
    "experiments_seera": ROOT / "results" / "seera" / "experiments_seera.py",
    "experiments_cesaw": ROOT / "results" / "cesaw" / "experiments_cesaw.py",
}

failures = []
print("Embedded modules against their committed copies:\n")
for nb_path in sorted((ROOT / "notebooks").glob("*.ipynb")):
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if not src.startswith("%%writefile"):
            continue
        head, body = src.split("\n", 1)
        for name, disk in MODULES.items():
            if f"{name}.py" not in head:
                continue
            if not disk.exists():
                failures.append(f"{nb_path.name}: {name} has no committed copy")
                print(f"  {nb_path.name:<32}{name:<24}NO COMMITTED COPY")
                continue
            same = body.strip() == disk.read_text(encoding="utf-8").strip()
            print(f"  {nb_path.name:<32}{name:<24}{'identical' if same else 'STALE'}")
            if not same:
                failures.append(f"{nb_path.name} writes a stale copy of {name}")

print()
if failures:
    print(f"{len(failures)} problem(s):")
    for f in failures:
        print("  - " + f)
    print("\nRefresh the %%writefile cells from the committed modules before running "
          "any notebook, or its results will not match the released code.")
    sys.exit(1)
print("Every notebook writes the committed version of each module.")
