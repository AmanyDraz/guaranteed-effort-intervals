# Project summary

One page on what this project contains, for anyone opening it cold.

## The idea

Effort estimation research reports a number. A manager needs a bound. This project turns
any effort estimator into one that outputs a **prediction interval with a coverage
guarantee**, then measures the conditions under which that guarantee actually holds.

The interval is multiplicative, `ŷ × [1/k, k]`, because effort is right-skewed and
because "within a factor of k" is how practitioners already talk about estimation risk.

## The two halves

**Part I, building it.** On four classical benchmarks: the guarantee holds across four
base learners and three confidence levels; interval width becomes a fair way to compare
models held to the same reliability standard; and an implausibly narrow interval turns out
to flag target leakage in a benchmark the field has used for twenty years.

**Part II, breaking it.** On 10,266 commercial tasks, 492 industrial projects, 120
projects from 42 organizations, and 59,934 tasks with a planner estimate: the guarantee
survives on a stable process and fails under population shift. Holding out an entire
organization, a model without a human estimate covers 72.14% against a 90% target, 62.07%
on the worst fold. A conformalized human estimate holds at 90.06% on the same folds.

## The headline result

Replicated on three datasets with different units of analysis:

> Withholding the human estimate increases the interval factor on all three datasets.
> The near-doubling occurs on SiP; the effect is smaller on SEERA and CESAW.
> Human-estimate calibration is more stable across organizational splits in these datasets,
> but adding a model improves the interval score only on SiP and CESAW.

## Where everything is

| | |
|---|---|
| `notebooks/` | six executable notebooks, one per experiment group |
| `src/` | the conformal module, byte-identical to the copy each notebook writes at runtime |
| `results/` | every table and figure in the paper, as produced |
| `data/raw/` | the four classical benchmarks; the large datasets are cloned at runtime |
| `exploratory/` | an approach that did not work, kept for the record |
| `docs/reproduce.md` | how to re-run everything, and what looks like a bug but is not |

`results/classical/check_reproduction.py` re-runs the classical pipeline and compares
every stored table against what the code produces, so the reproduction claim can be
tested rather than asserted.

## Three defects worth knowing about

Each was invisible at small scale and changed conclusions when fixed. Two of them changed reported results and are documented in Section 6.7 of the manuscript;
the third was an implementation fault caught before it reached any reported figure and is
recorded here and in `results/cesaw/README.md`.

1. **Preprocessing leakage**, column medians fitted before splitting; every transformer now
   sits inside the estimator.
2. **Duplicated SiP rows**, a naive merge inflated 10,266 tasks to 18,995 and manufactured
   an apparent temporal collapse that does not exist.
3. **MySQL null markers in CESAW**, one row containing `\N` made a numeric column parse as
   text. A 15,000-row subsample missed that row entirely.

## Two negative results

Kept deliberately. Conformal calibration of LLM story-point estimates produced vacuous
intervals because the base predictors carried no usable signal; and reordering features by
seriation to help a convolutional model raised the intended metric while making the
intervals worse on all four datasets.

## Still open

- group-wise calibration improves largest-project coverage on China but is largely unavailable on the smaller benchmarks
- ISBSG (~13,000 projects, paid license) has not been evaluated
