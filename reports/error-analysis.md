# Held-out error analysis

The unit here is one requested outcome within a pair. The table uses each mode’s native decisions, before coverage matching. Counts include repeated prompts used with different partners. Classifications are based on the released human annotations.

| Native outcome | Baseline | Encoder | Encoder + verification |
|---|---:|---:|---:|
| Citation matches only the other outcome | 19 | 90 | 14 |
| Correct finding and evidence | 755 | 1208 | 503 |
| Incorrect result despite matching evidence | 244 | 487 | 44 |
| No reference match among the first ten candidates | 797 | 762 | 172 |
| Pharmacist review | 0 | 0 | 2340 |
| Reference retrieved but citation misses the matched span | 1399 | 667 | 141 |

## Verified system by reference class

Each cell counts a directed outcome in an eligible pair, using the native verification policy. The review column remains separate from the three trial findings.

| Human finding | Increased | Decreased | No significant difference | Review |
|---|---:|---:|---:|---:|
| significantly increased | 95 | 12 | 40 | 864 |
| significantly decreased | 29 | 43 | 45 | 606 |
| no significant difference | 32 | 10 | 568 | 870 |

## Examples from unseen publications

The examples below take one case per observed error type, preferring different publications and verified-mode predictions. Short source excerpts are accompanied by offsets into the dataset’s original plain text. The linked article provides the full context.

### Citation matches only the other outcome

**PMC1871574 · prompts 298 and 300 · verified**

The requested outcome was **Smoking cessation at 6 months** for Smoking cessation advice and NRT offered compared with Usual care. The second question concerned **Smoking habits at 6 months**.

The human result was **no significant difference**. The agent returned **no significant difference**.

Reference evidence begins “there was no statistically significant difference between the intervention and control…” (characters 19921–20317).

The model citation was “There were no statistically significant differences between the groups, at 6…” (characters 21468–21604).
It matches the human span at characters 21468–21604 for **Smoking habits at 6 months**.

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1871574/)

### Incorrect result despite matching evidence

**PMC1968524 · prompts 11405 and 11404 · verified**

The requested outcome was **mucositis** for continuous infusion (CI) pump compared with bolus therapy. The second question concerned **nausea**.

The human result was **significantly increased**. The agent returned **significantly decreased**.

Reference evidence begins “There was significantly less nausea (P = 0.037) but more mucositis…” (characters 1410–1502).

The model citation was “There was significantly less nausea (P = 0.037) but more mucositis…” (characters 1410–1502).

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1968524/)

### No reference match among the first ten candidates

**PMC1705528 · prompts 11514 and 11513 · verified**

The requested outcome was **Percent of aborted episodes** for Acyclovir compared with placebo. The second question concerned **Median time (days) to lesion healing**.

The human result was **significantly increased**. The agent returned **significantly decreased**.

Reference evidence begins “Acyclovir [13, 19] 800 mg tid × 2 days versus placebo200…” (characters 7413–7613).

The model citation was “DrugTreatment regimenMedian time (days) to lesion healing (treatment vs control)Percent of…” (characters 7283–7431).

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1705528/)

### Pharmacist review

**PMC1434781 · prompts 13381 and 13382 · verified**

The requested outcome was **The mean size of the posterior capsulorhexis** for trypan blue dye compared with no dye. The second question concerned **The mean size of the anterior capsulorhexis**.

The human result was **significantly increased**. The agent returned **needs pharmacist review**.

Reference evidence begins “The mean size of the posterior capsulorhexis was 4.6 ± 1.77…” (characters 7376–7512).

The model citation was no mapped source span.

The recorded review reason was “The model's probability for this result is below the level calibrated on validation for this kind of finding.”

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1434781/)

### Reference retrieved but citation misses the matched span

**PMC1931598 · prompts 11263 and 11262 · verified**

The requested outcome was **Second process half lifes** for with hot compresses on the right upper abdomen over 40 minutes compared with without hot compresses on the right upper abdomen over 40 minutes. The second question concerned **analyses the area under the curves (AUC)**.

The human result was **no significant difference**. The agent returned **no significant difference**.

Reference evidence begins “Second process half lifes were smaller with hot compresses, although not…” (characters 8866–8963).

The model citation was “Within the two compartment model, however, first process half lifes were…” (characters 8752–8865).

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1931598/)

## Interpretation

A retrieval miss can reflect a failed search or text boundaries that differ from the annotated span. A citation that overlaps only the partner’s annotation is a measurable wrong-outcome signal. A passage that overlaps neither annotation needs inspection to distinguish an unsupported claim from valid alternative evidence. The companion case review compares individual outputs with the publications. [Source-level case review](held-out-case-review.md)
