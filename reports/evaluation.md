# OutcomeCheck held-out evaluation

**The encoder modes tied on fully correct pairs at matched answer coverage.**

The verified-minus-unverified difference was **+0.00 percentage points** (article-cluster bootstrap 95% interval -0.99 to +1.06). The matched worklists each contained 753 of 3214 outcome predictions.
The interval includes zero, so these articles do not establish a reliable advantage for either approach.

The learned system uses a 64-dimensional supervised convolutional encoder with outcome-conditioned pooling and two heads. Its initialization is WordPiece embedding PCA from microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext@e1354b7a3a09615f6aba48dfad4b7a613eef7062. The two encoder modes share the same fitted weights (SHA-256 `5c02b5f5386420aa7fe3b1aca8b91ca1418aed6b73eb37d6e6f0fb83d80c7351`).

## Primary comparison on unseen articles

Both outcomes must have the correct direction and separately match human supporting evidence. Any review counts as a failed pair in the primary denominator. “Partner-only” denotes a citation that matches only the other selected outcome’s annotated evidence.

| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 39/1607 (2.4%) | 753/3214 (23.4%) | 124/1607 (7.7%) | 39/124 (31.5%) | 6/753 (0.8%) | 2461/3214 (76.6%) |
| encoder | 47/1607 (2.9%) | 753/3214 (23.4%) | 125/1607 (7.8%) | 47/125 (37.6%) | 19/753 (2.5%) | 2461/3214 (76.6%) |
| verified | 47/1607 (2.9%) | 753/3214 (23.4%) | 109/1607 (6.8%) | 47/109 (43.1%) | 12/753 (1.6%) | 2461/3214 (76.6%) |

The target answer fraction from validation was 23.44%. The main comparison ranked test answers by confidence without using reference labels and preserved hard review decisions. The prospective and native results below show how this analytical coverage adjustment affects performance.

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
| baseline | 2/295 (0.7%) | 138/590 (23.4%) | 23/295 (7.8%) | 2/23 (8.7%) | 3/138 (2.2%) | 452/590 (76.6%) |
| encoder | 3/295 (1.0%) | 119/590 (20.2%) | 18/295 (6.1%) | 3/18 (16.7%) | 1/119 (0.8%) | 471/590 (79.8%) |
| verified | 5/295 (1.7%) | 143/590 (24.2%) | 20/295 (6.8%) | 5/20 (25.0%) | 2/143 (1.4%) | 447/590 (75.8%) |

## Operational outputs

### Native predictions

| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 117/1607 (7.3%) | 3214/3214 (100.0%) | 1607/1607 (100.0%) | 117/1607 (7.3%) | 19/3214 (0.6%) | 0/3214 (0.0%) |
| encoder | 258/1607 (16.1%) | 3214/3214 (100.0%) | 1607/1607 (100.0%) | 258/1607 (16.1%) | 90/3214 (2.8%) | 0/3214 (0.0%) |
| verified | 55/1607 (3.4%) | 874/3214 (27.2%) | 144/1607 (9.0%) | 55/144 (38.2%) | 14/874 (1.6%) | 2340/3214 (72.8%) |

### Confidence cutoffs frozen on validation

| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 37/1607 (2.3%) | 709/3214 (22.1%) | 107/1607 (6.7%) | 37/107 (34.6%) | 6/709 (0.8%) | 2505/3214 (77.9%) |
| encoder | 52/1607 (3.2%) | 808/3214 (25.1%) | 141/1607 (8.8%) | 52/141 (36.9%) | 20/808 (2.5%) | 2406/3214 (74.9%) |
| verified | 55/1607 (3.4%) | 874/3214 (27.2%) | 144/1607 (9.0%) | 55/144 (38.2%) | 14/874 (1.6%) | 2340/3214 (72.8%) |

## Evidence retrieval

Denominators include all requested outcomes in eligible test pairs. A hit requires at least 0.50 character intersection-over-union with any accepted human evidence span. Each column uses the first available candidates up to the stated rank. The hit rates describe the candidates logged by each mode, before selective answering.

| Mode | Recall@1 | Recall@5 | Recall@10 | Maximum logged depth |
|---|---:|---:|---:|---:|
| baseline | 999/3214 (31.1%) | 1953/3214 (60.8%) | 2412/3214 (75.0%) | 10 |
| encoder | 999/3214 (31.1%) | 1953/3214 (60.8%) | 2412/3214 (75.0%) | 10 |
| verified | 999/3214 (31.1%) | 1953/3214 (60.8%) | 2412/3214 (75.0%) | 10 |

## Verification policy

The verified mode cites the encoder's most relevant sentence only when the sentence is a result that names the requested outcome rather than the paired outcome, and when the predicted class probability reaches a threshold fitted on validation labels for at least 90% label precision. The thresholds were 0.849 for no-significant-difference findings and 0.904 for increased or decreased findings. Test labels played no part in fitting them.

| Validation fit | Passed evidence checks | Answered | Label correct / answered |
|---|---:|---:|---:|
| No significant difference | 1007 | 530 | 477/530 (90.0%) |
| Increased or decreased | 1367 | 184 | 166/184 (90.2%) |

| Test review reason | Directed outcomes |
|---|---:|
| The model's probability for this result is below the level calibrated on validation for this kind of finding. | 1602 |
| The cited sentence does not identify the selected outcome clearly enough. | 551 |
| The passage describes methods, an objective or earlier research. | 123 |
| The other selected outcome matches this passage more closely. | 34 |
| The sentence appears to report the other selected outcome. | 30 |

## Sensitivity to citation length

The following counts reuse the exact matched worklists and vary only the minimum character intersection-over-union against human evidence. A large change across thresholds indicates sensitivity to how sentences and spans were delimited.

| Minimum overlap | Baseline, both correct | Encoder, both correct | Verified, both correct |
|---|---:|---:|---:|
| 0.25 | 42/1607 (2.6%) | 57/1607 (3.5%) | 49/1607 (3.0%) |
| 0.5 | 39/1607 (2.4%) | 47/1607 (2.9%) | 47/1607 (2.9%) |
| 0.75 | 36/1607 (2.2%) | 43/1607 (2.7%) | 41/1607 (2.6%) |

## Scope and audit

A reference miss can include an alternative valid source span. The evaluation measures agreement with the validated Evidence Inference annotations. It does not establish clinical readiness, causal effects beyond the cited trials, or generalization to patient-specific prescribing. The bootstrap conditions on these models and operating points. Publication-level sampling preserves dependence between questions sharing a report.

The machine-readable result includes artifact fingerprints, coverage cutoffs and count denominators. The linked analysis shows actual errors from the held-out reports. [Scoring protocol](protocol.md) · [Error analysis](error-analysis.md) · [Raw counts and fingerprints](evaluation.json)
