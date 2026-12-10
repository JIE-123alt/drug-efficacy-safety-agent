# OutcomeCheck held-out evaluation

**The encoder with verification obtained the higher observed fully correct pair rate at matched answer coverage.**

The verified-minus-unverified difference was **+1.93 percentage points** (article-cluster bootstrap 95% interval +0.26 to +3.78). The matched worklists each contained 1033 of 3214 outcome predictions.

The learned system uses a 64-dimensional supervised convolutional encoder with outcome-conditioned pooling and two heads. Its initialization is WordPiece embedding PCA from microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext@e1354b7a3a09615f6aba48dfad4b7a613eef7062. The two encoder modes share the same fitted weights (SHA-256 `5c02b5f5386420aa7fe3b1aca8b91ca1418aed6b73eb37d6e6f0fb83d80c7351`).

## Primary comparison on unseen articles

Both outcomes must have the correct direction and separately match human supporting evidence. Any review counts as a failed pair in the primary denominator. “Partner-only” denotes a citation that matches only the other selected outcome’s annotated evidence.

| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 50/1607 (3.1%) | 1033/3214 (32.1%) | 215/1607 (13.4%) | 50/215 (23.3%) | 9/1033 (0.9%) | 2181/3214 (67.9%) |
| encoder | 73/1607 (4.5%) | 1033/3214 (32.1%) | 193/1607 (12.0%) | 73/193 (37.8%) | 23/1033 (2.2%) | 2181/3214 (67.9%) |
| verified | 104/1607 (6.5%) | 1033/3214 (32.1%) | 208/1607 (12.9%) | 104/208 (50.0%) | 14/1033 (1.4%) | 2181/3214 (67.9%) |

The target answer fraction from validation was 33.29%. The main comparison ranked test answers by confidence without using reference labels and preserved hard review decisions. The prospective and native results below show how this analytical coverage adjustment affects performance.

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
| baseline | 8/295 (2.7%) | 206/590 (34.9%) | 51/295 (17.3%) | 8/51 (15.7%) | 4/206 (1.9%) | 384/590 (65.1%) |
| encoder | 5/295 (1.7%) | 188/590 (31.9%) | 33/295 (11.2%) | 5/33 (15.2%) | 3/188 (1.6%) | 402/590 (68.1%) |
| verified | 15/295 (5.1%) | 150/590 (25.4%) | 32/295 (10.8%) | 15/32 (46.9%) | 2/150 (1.3%) | 440/590 (74.6%) |

## Operational outputs

### Native predictions

| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 117/1607 (7.3%) | 3214/3214 (100.0%) | 1607/1607 (100.0%) | 117/1607 (7.3%) | 19/3214 (0.6%) | 0/3214 (0.0%) |
| encoder | 258/1607 (16.1%) | 3214/3214 (100.0%) | 1607/1607 (100.0%) | 258/1607 (16.1%) | 90/3214 (2.8%) | 0/3214 (0.0%) |
| verified | 104/1607 (6.5%) | 1033/3214 (32.1%) | 208/1607 (12.9%) | 104/208 (50.0%) | 14/1033 (1.4%) | 2181/3214 (67.9%) |

### Confidence cutoffs frozen on validation

| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 51/1607 (3.2%) | 1045/3214 (32.5%) | 218/1607 (13.6%) | 51/218 (23.4%) | 9/1045 (0.9%) | 2169/3214 (67.5%) |
| encoder | 92/1607 (5.7%) | 1144/3214 (35.6%) | 233/1607 (14.5%) | 92/233 (39.5%) | 24/1144 (2.1%) | 2070/3214 (64.4%) |
| verified | 104/1607 (6.5%) | 1033/3214 (32.1%) | 208/1607 (12.9%) | 104/208 (50.0%) | 14/1033 (1.4%) | 2181/3214 (67.9%) |

## Evidence retrieval

Denominators include all requested outcomes in eligible test pairs. A hit requires at least 0.50 character intersection-over-union with any accepted human evidence span. Each column uses the first available candidates up to the stated rank. The hit rates describe the candidates logged by each mode, before selective answering.

| Mode | Recall@1 | Recall@5 | Recall@10 | Maximum logged depth |
|---|---:|---:|---:|---:|
| baseline | 999/3214 (31.1%) | 1953/3214 (60.8%) | 2412/3214 (75.0%) | 10 |
| encoder | 999/3214 (31.1%) | 1953/3214 (60.8%) | 2412/3214 (75.0%) | 10 |
| verified | 999/3214 (31.1%) | 1953/3214 (60.8%) | 2412/3214 (75.0%) | 10 |

## Verification policy

The verified mode cites the encoder's most relevant sentence only when the sentence is a result that names the requested outcome rather than the paired outcome, and when the predicted class probability, from the arm-masked direction reader averaged with the encoder's effect head, reaches a threshold fitted on validation labels for at least 90% label precision. The thresholds were 0.702 for no-significant-difference findings and 0.757 for increased or decreased findings. Test labels played no part in fitting them.

| Validation fit | Passed evidence checks | Answered | Label correct / answered |
|---|---:|---:|---:|
| No significant difference | 1048 | 693 | 624/693 (90.0%) |
| Increased or decreased | 1326 | 321 | 292/321 (91.0%) |

| Test review reason | Directed outcomes |
|---|---:|
| The model's probability for this result is below the level calibrated on validation for this kind of finding. | 1443 |
| The cited sentence does not identify the selected outcome clearly enough. | 551 |
| The passage describes methods, an objective or earlier research. | 123 |
| The other selected outcome matches this passage more closely. | 34 |
| The sentence appears to report the other selected outcome. | 30 |

## Sensitivity to citation length

The following counts reuse the exact matched worklists and vary only the minimum character intersection-over-union against human evidence. A large change across thresholds indicates sensitivity to how sentences and spans were delimited.

| Minimum overlap | Baseline, both correct | Encoder, both correct | Verified, both correct |
|---|---:|---:|---:|
| 0.25 | 54/1607 (3.4%) | 86/1607 (5.4%) | 110/1607 (6.8%) |
| 0.5 | 50/1607 (3.1%) | 73/1607 (4.5%) | 104/1607 (6.5%) |
| 0.75 | 46/1607 (2.9%) | 63/1607 (3.9%) | 93/1607 (5.8%) |

## Scope and audit

A reference miss can include an alternative valid source span. The evaluation measures agreement with the validated Evidence Inference annotations. It does not establish clinical readiness, causal effects beyond the cited trials, or generalization to patient-specific prescribing. The bootstrap conditions on these models and operating points. Publication-level sampling preserves dependence between questions sharing a report.

The machine-readable result includes artifact fingerprints, coverage cutoffs and count denominators. The linked analysis shows actual errors from the held-out reports. [Scoring protocol](protocol.md) · [Error analysis](error-analysis.md) · [Raw counts and fingerprints](evaluation.json)
