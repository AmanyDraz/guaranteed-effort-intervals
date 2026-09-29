# Pilot Result, Conformal Calibration of LLM Story-Point Estimates

**Verdict: the paper as designed does not work. Recommend reframing before any further investment.**

## What was actually run

No new LLM calls were needed. The replication package of Shetty et al. (arXiv 2603.06276, `github.com/hil-se/LLM_Story_Point`) publishes **per-issue predictions** for 4 LLMs (DeepSeek-V3.2, Kimi-K2, Gemini-2.5-Flash-Lite, GPT-5-nano) across 16-17 projects, with the original train/val/test split marks.

Protocol: `val` split as the conformal calibration set, `test` split for evaluation, target coverage 90%, split conformal with three nonconformity scores (absolute residual, rank-on-Fibonacci-scale, and Mondrian bucket-conditional). 64 project-model pairs.

## Finding 1, the miscalibration signature replicates

| | DeepSeek | Kimi | Gemini | OpenAI |
|---|---|---|---|---|
| Pearson | 0.404 | 0.380 | 0.299 | 0.333 |
| Spearman | 0.401 | 0.418 | 0.366 | 0.364 |
| Mean bias (SP) | −0.17 | +0.31 | +0.83 | +0.85 |
| MAE | 2.86 | 3.13 | 3.58 | 3.36 |
| **Standardized Accuracy** | **−0.06** | **−0.22** | **−0.45** | **−0.35** |

- Spearman exceeds Pearson in **48/64** pairs, the rank-vs-magnitude gap is real.
- |mean bias| > 1 story point in **50/64** pairs, systematic scale error is real.
- **Standardized Accuracy ≤ 0 in 27/64 pairs.** In 42% of project-model pairs, the zero-shot LLM is *no better than random guessing* against a shuffled-labels baseline. Average SA is negative for three of the four models.

That last line is the one that matters, and it is not visible in the original paper because it reports only ρ and Spearman, correlation can look respectable while the predictor carries almost no usable information about magnitude.

## Finding 2, coverage is free, and that is the bad news

| | Marginal CP | Rank-based CP | Naive Gaussian |
|---|---|---|---|
| Mean coverage | 93.5% | 95.3% | 93.6% |
| Mean width (SP) | 17.2 | 18.9 | ~102 (one pathological project) |

Every method **over-covers** the 90% target, because the nonconformity scores are discrete (Fibonacci-valued), the quantile rounds up and the guarantee is met with room to spare. The original hypothesis ("naive intervals under-cover, conformal fixes them") is **wrong on this data**.

## Finding 3, the intervals are vacuous

- Mean interval width: **17.2 story points**
- Mean project 5th-95th percentile story-point range: **13.6 story points**
- **The interval is wider than the project's entire story-point range in 43/64 pairs (67%).**
- Mean width / scale-range ratio: **1.63**

An estimate of "3 story points, 90% interval ±8.6" tells a sprint planner nothing they did not already know.

## Finding 4, the obvious fixes do not fix it

| Attempted fix | Width reduction | Outcome |
|---|---|---|
| Mondrian (bucket-conditional) CP | 1.6% mean, 3.9% median | No |
| Few-shot instead of zero-shot base predictor | no improvement; the exact figure is withheld because the column mapping across four inconsistent CSV schemas was never resolved | No |
| Selective prediction (abstain unless width ≤ ½ scale range) | Retains only **9.9%** of items; **46/64** pairs retain nothing at all | No |

## Root cause

Conformal prediction is a wrapper, not a model. It converts whatever accuracy the base predictor has into an honest interval. When the base predictor sits at or below random guessing, as it does in 42% of these pairs, the honest interval is necessarily the whole scale. The guarantee holds; the information does not exist.

This is consistent with, and strengthens, the ceiling finding from the replication literature: Deep-SE, GPT2SP, and RAG all fail to beat trivial baselines. Calibration cannot rescue a task where nothing beats the median.

## Three live paths forward

**(a) Publish the negative result, recommended.**
*"Calibration Is Not the Missing Piece: Uncertainty Quantification for LLM-Based Effort Estimation."* The headline is Finding 1 (SA ≤ 0 in 42% of pairs, invisible under correlation-only reporting) plus Finding 3 (guaranteed intervals are vacuous). This is a measurement-and-methodology contribution against a subfield that currently reports correlations without baselines. It fits EMSE, IST, or MSR, and it is defensible precisely because the result is negative and the protocol is reproducible from public artifacts.

**(b) Change the prediction target.**
Story points are ordinal, project-specific and human-noisy. Two better targets: **time-to-resolution in hours** (continuous, has real signal, and the TAWOS dataset carries the timestamps), or **effort bands** as a classification task where a conformal *prediction set* is naturally actionable, "this is a 3 or a 5, at 90% confidence" is a usable sentence in a planning meeting in a way that "3 ± 8.6" is not. Conformal classification is also where the SE community's existing conformal work already lives (MSR '24/'25), so the framing lands on familiar ground.

**(c) Fix the base predictor first.** Highest risk. Seven years and four architectures have failed at this; do not enter that race without a genuinely new signal source (commit history, linked PRs, developer identity, acceptance criteria).

## Caveats on this pilot

1. The val/test splits in this dataset are chronological, so the exchangeability assumption underlying split conformal is not strictly satisfied. Adaptive conformal inference would be the correct treatment, but it addresses coverage, not width, so it will not change Finding 3.
2. The few-shot comparison depended on column selection across four inconsistent CSV schemas, which was never resolved. The associated figure has been removed from the table above rather than published unverified.
3. Only the RQ1/RQ2 direct-estimation results were used; the comparative-judgment conditions (RQ3/RQ4) were not analyzed.
4. Coverage was evaluated marginally per project-model pair; conditional coverage by story-point value was not assessed beyond the five Mondrian buckets.

## Artifacts

