# What the checks do, and what they do not

Three scripts run in this repository. Each answers one narrow question. None of
them establishes that the research conclusions are correct, and the count of
passing assertions is not evidence of that. This file records what each command
covers so the numbers are not quoted as a general warrant.

## Manuscript number checking is not part of this package

Two further scripts live with the manuscript sources rather than here: one reads every
table cell of the submitted Word file and compares it against the CSVs in `results/`, and
one checks that withdrawn claims have not reappeared in the text. Neither is included in
this repository, because the manuscript is not. What this package guarantees is that the
stored result files are the ones the code produces; whether a given table cell transcribes
them correctly is checked on the authoring side.

## `python check_docs.py`

Scans the Markdown documentation for a fixed list of superseded values.

**Covers:** a specific figure that has been replaced reappearing somewhere.
**Does not cover:** whether a claim in the documentation is true. A statement can
be wrong while containing no forbidden number, and one was: an earlier version of
`results/controlled/README.md` said two calibration schemes coincided on three
datasets while the CSV beside it showed otherwise. This script passed.

## `python check_sync.py`

Compares each module a notebook writes with `%%writefile` against its committed
copy.

**Covers:** a notebook running code other than the released version. This has
happened twice.
**Does not cover:** whether either version is correct.

## `python results/classical/check_reproduction.py --data <datasets>`

Re-runs the classical pipeline and compares column names, row counts and values
against the deposited tables.

**Covers:** that the classical tables regenerate from the code, at 20 repeats and
with xgboost installed.
**Does not cover:** SiP, Huijgens, SEERA or CESAW. Those are reproduced by running
notebooks 02, 03, 04 and 06, which takes hours for CESAW at full size.

## What no script covers

Whether a comparison is confounded. Three were, and were found by review rather
than by these checks: the subgroup experiment refit the model inside each band,
the arm comparison gave the arms different calibration sizes, and the CESAW
features encoded identifiers as numbers. The controlled reruns are in
`results/controlled/`.
