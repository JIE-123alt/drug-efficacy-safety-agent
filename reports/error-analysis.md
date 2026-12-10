# Held-out error analysis

The unit here is one requested outcome within a pair. The table uses each mode’s native decisions, before coverage matching. Counts include repeated prompts used with different partners. Classifications are based on the released human annotations.

| Native outcome | Baseline | Encoder | Encoder + verification |
|---|---:|---:|---:|
| Citation matches only the other outcome | 19 | 90 | 14 |
| Correct finding and evidence | 755 | 1208 | 699 |
| Incorrect result despite matching evidence | 244 | 487 | 29 |
| No reference match among the first ten candidates | 797 | 762 | 130 |
| Pharmacist review | 0 | 0 | 2181 |
| Reference retrieved but citation misses the matched span | 1399 | 667 | 161 |

## Verified system by reference class

Each cell counts a directed outcome in an eligible pair, using the native verification policy. The review column remains separate from the three trial findings.

| Human finding | Increased | Decreased | No significant difference | Review |
|---|---:|---:|---:|---:|
| significantly increased | 138 | 5 | 40 | 828 |
| significantly decreased | 17 | 99 | 34 | 573 |
| no significant difference | 13 | 9 | 678 | 780 |

## Examples from unseen publications

The examples below take one case per observed error type, preferring different publications and verified-mode predictions. Short source excerpts are accompanied by offsets into the dataset’s original plain text. The linked article provides the full context.

### Citation matches only the other outcome

**PMC1794625 · prompts 11215 and 11214 · verified**

The requested outcome was **respiratory indices** for autoadjusting CPAP (APAP) and Expiratory pressure relief (C-Flex) compared with standard CPAP. The second question concerned **sleep latency**.

The human result was **no significant difference**. The agent returned **no significant difference**.

Reference evidence begins “respiratory indices (AHI of 4.2 ± 2 vs 2.4 ± 0.7…” (characters 1194–1262).

The model citation was “APAP with C-Flex was as effective as CPAP, with no differences…” (characters 1067–1262).
It matches the human span at characters 1067–1190 for **sleep latency**.

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1794625/)

### Incorrect result despite matching evidence

**PMC1968524 · prompts 11405 and 11404 · verified**

The requested outcome was **mucositis** for continuous infusion (CI) pump compared with bolus therapy. The second question concerned **nausea**.

The human result was **significantly increased**. The agent returned **significantly decreased**.

Reference evidence begins “There was significantly less nausea (P = 0.037) but more mucositis…” (characters 1410–1502).

The model citation was “There was significantly less nausea (P = 0.037) but more mucositis…” (characters 1410–1502).

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1968524/)

### No reference match among the first ten candidates

**PMC1713262 · prompts 11480 and 11482 · verified**

The requested outcome was **Vomiting** for Cotrifazid compared with mefloquine. The second question concerned **shortness of breath**.

The human result was **significantly decreased**. The agent returned **significantly decreased**.

Reference evidence begins “Vomiting was reported significantly less often in the Cotrifazid group than…” (characters 24143–24255).

The model citation was “Vomiting was reported significantly less often in the Cotrifazid group than…” (characters 24143–24414).

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1713262/)

### Pharmacist review

**PMC1434781 · prompts 13381 and 13382 · verified**

The requested outcome was **The mean size of the posterior capsulorhexis** for trypan blue dye compared with no dye. The second question concerned **The mean size of the anterior capsulorhexis**.

The human result was **significantly increased**. The agent returned **needs pharmacist review**.

Reference evidence begins “The mean size of the posterior capsulorhexis was 4.6 ± 1.77…” (characters 7376–7512).

The model citation was no mapped source span.

The recorded review reason was “The model's probability for this result is below the level calibrated on validation for this kind of finding.”

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1434781/)

### Reference retrieved but citation misses the matched span

**PMC1705528 · prompts 11513 and 11514 · verified**

The requested outcome was **Median time (days) to lesion healing** for Acyclovir compared with placebo. The second question concerned **Percent of aborted episodes**.

The human result was **significantly decreased**. The agent returned **significantly decreased**.

Reference evidence begins “Acyclovir [13, 19] 800 mg tid × 2 days versus placebo200…” (characters 7413–7563).

The model citation was “The trial results showed that a single-day regimen of famciclovir significantly…” (characters 6234–6439).

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1705528/)

## Interpretation

A retrieval miss can reflect a failed search or text boundaries that differ from the annotated span. A citation that overlaps only the partner’s annotation is a measurable wrong-outcome signal. A passage that overlaps neither annotation needs inspection to distinguish an unsupported claim from valid alternative evidence. The companion case review compares individual outputs with the publications. [Source-level case review](held-out-case-review.md)
