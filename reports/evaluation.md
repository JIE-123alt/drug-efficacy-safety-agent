# OutcomeCheck held-out evaluation

**The encoder with verification obtained the higher observed fully correct pair rate at matched answer coverage.**

The verified-minus-unverified difference was **+0.31 percentage points** (article-cluster bootstrap 95% interval -0.07 to +0.89). The matched worklists each contained 131 of 3214 outcome predictions.
The interval includes zero, so these articles do not establish a reliable advantage for either approach.

The learned system uses a 64-dimensional supervised convolutional encoder with outcome-conditioned pooling and two heads. Its initialization is WordPiece embedding PCA from microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext@e1354b7a3a09615f6aba48dfad4b7a613eef7062. The two encoder modes share the same fitted weights (SHA-256 `5c02b5f5386420aa7fe3b1aca8b91ca1418aed6b73eb37d6e6f0fb83d80c7351`).

## Primary comparison on unseen articles

Both outcomes must have the correct direction and separately match human supporting evidence. Any review counts as a failed pair in the primary denominator. “Partner-only” denotes a citation that matches only the other selected outcome’s annotated evidence.

| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 4/1607 (0.2%) | 131/3214 (4.1%) | 5/1607 (0.3%) | 4/5 (80.0%) | 1/131 (0.8%) | 3083/3214 (95.9%) |
| encoder | 1/1607 (0.1%) | 131/3214 (4.1%) | 7/1607 (0.4%) | 1/7 (14.3%) | 4/131 (3.1%) | 3083/3214 (95.9%) |
| verified | 6/1607 (0.4%) | 131/3214 (4.1%) | 33/1607 (2.1%) | 6/33 (18.2%) | 5/131 (3.8%) | 3083/3214 (95.9%) |

The target answer fraction from validation was 4.83%. The main comparison ranked test answers by confidence without using reference labels and preserved hard review decisions. The prospective and native results below show how this analytical coverage adjustment affects performance.

## Eligible data and pair counts

| Split | Eligible articles | Eligible prompts | Paired articles | Paired prompts | All pairs | Drug-trial articles | Drug-trial pairs | Unclassified articles | Unclassified pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 2634 | 9723 | 2062 | 8089 | 13557 | 512 | 4084 | 1550 | 9473 |
| validation | 333 | 1187 | 255 | 982 | 1523 | 63 | 331 | 192 | 1192 |
| test | 330 | 1187 | 252 | 975 | 1607 | 58 | 295 | 194 | 1312 |

These are eligible counts after preparation. Drug-trial articles contain at least one pair whose intervention matched a drug ingredient in the preparation pipeline. This gives a conservative drug subgroup. An unclassified article contains only unclassified pairs. All eligible articles remain in the all-trial analysis. PMC4015540 appears only in training.

## Drug-trial subset at the same operating points

| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0/295 (0.0%) | 10/590 (1.7%) | 0/295 (0.0%) | 0/0 (undefined) | 0/10 (0.0%) | 580/590 (98.3%) |
| encoder | 0/295 (0.0%) | 14/590 (2.4%) | 1/295 (0.3%) | 0/1 (0.0%) | 1/14 (7.1%) | 576/590 (97.6%) |
| verified | 0/295 (0.0%) | 13/590 (2.2%) | 1/295 (0.3%) | 0/1 (0.0%) | 1/13 (7.7%) | 577/590 (97.8%) |

## Operational outputs

### Native predictions

| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 117/1607 (7.3%) | 3214/3214 (100.0%) | 1607/1607 (100.0%) | 117/1607 (7.3%) | 19/3214 (0.6%) | 0/3214 (0.0%) |
| encoder | 258/1607 (16.1%) | 3214/3214 (100.0%) | 1607/1607 (100.0%) | 258/1607 (16.1%) | 90/3214 (2.8%) | 0/3214 (0.0%) |
| verified | 6/1607 (0.4%) | 131/3214 (4.1%) | 33/1607 (2.1%) | 6/33 (18.2%) | 5/131 (3.8%) | 3083/3214 (95.9%) |

### Confidence cutoffs frozen on validation

| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 3/1607 (0.2%) | 123/3214 (3.8%) | 4/1607 (0.2%) | 3/4 (75.0%) | 1/123 (0.8%) | 3091/3214 (96.2%) |
| encoder | 1/1607 (0.1%) | 151/3214 (4.7%) | 7/1607 (0.4%) | 1/7 (14.3%) | 4/151 (2.6%) | 3063/3214 (95.3%) |
| verified | 6/1607 (0.4%) | 131/3214 (4.1%) | 33/1607 (2.1%) | 6/33 (18.2%) | 5/131 (3.8%) | 3083/3214 (95.9%) |

## Evidence retrieval

Denominators include all requested outcomes in eligible test pairs. A hit requires at least 0.50 character intersection-over-union with any accepted human evidence span. Each column uses the first available candidates up to the stated rank. The hit rates describe the candidates logged by each mode, before selective answering.

| Mode | Recall@1 | Recall@5 | Recall@10 | Maximum logged depth |
|---|---:|---:|---:|---:|
| baseline | 999/3214 (31.1%) | 1953/3214 (60.8%) | 2412/3214 (75.0%) | 10 |
| encoder | 999/3214 (31.1%) | 1953/3214 (60.8%) | 2412/3214 (75.0%) | 10 |
| verified | 999/3214 (31.1%) | 1953/3214 (60.8%) | 2412/3214 (75.0%) | 10 |

Verification triggered a second search for 3153/3214 (98.1%) directed outcomes. The second search produced an answer in 70/3153 (2.2%) of the retried cases. Among these answers, 21/70 (30.0%) had both a matching citation and the correct result. Across all directions, first-pass plus retry candidate recall was 2719/3214 (84.6%).

## Sensitivity to citation length

The following counts reuse the exact matched worklists and vary only the minimum character intersection-over-union against human evidence. A large change across thresholds indicates sensitivity to how sentences and spans were delimited.

| Minimum overlap | Baseline, both correct | Encoder, both correct | Verified, both correct |
|---|---:|---:|---:|
| 0.25 | 4/1607 (0.2%) | 2/1607 (0.1%) | 6/1607 (0.4%) |
| 0.5 | 4/1607 (0.2%) | 1/1607 (0.1%) | 6/1607 (0.4%) |
| 0.75 | 3/1607 (0.2%) | 1/1607 (0.1%) | 6/1607 (0.4%) |

## Scope and audit

A reference miss can include an alternative valid source span. The evaluation measures agreement with the validated Evidence Inference annotations. It does not establish clinical readiness, causal effects beyond the cited trials, or generalization to patient-specific prescribing. The bootstrap conditions on these models and operating points. Publication-level sampling preserves dependence between questions sharing a report.

The machine-readable result includes artifact fingerprints, coverage cutoffs and count denominators. The linked analysis shows actual errors from the held-out reports. [Scoring protocol](protocol.md) · [Error analysis](error-analysis.md) · [Raw counts and fingerprints](evaluation.json)
