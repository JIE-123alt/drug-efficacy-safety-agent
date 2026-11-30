# Held-out error analysis

The unit here is one requested outcome within a pair. The table uses each mode’s native decisions, before coverage matching. Counts include repeated prompts used with different partners. Classifications are based on the released human annotations.

| Native outcome | Baseline | Encoder | Encoder + verification |
|---|---:|---:|---:|
| Citation matches only the other outcome | 19 | 90 | 5 |
| Correct finding and evidence | 755 | 1208 | 55 |
| Incorrect result despite matching evidence | 244 | 487 | 8 |
| No reference match among the first ten candidates | 797 | 762 | 13 |
| Pharmacist review | 0 | 0 | 3083 |
| Reference retrieved but citation misses the matched span | 1399 | 667 | 50 |

## Verified system by reference class

Each cell counts a directed outcome in an eligible pair, using the native verification policy. The review column remains separate from the three trial findings.

| Human finding | Increased | Decreased | No significant difference | Review |
|---|---:|---:|---:|---:|
| significantly increased | 26 | 14 | 5 | 966 |
| significantly decreased | 12 | 12 | 2 | 697 |
| no significant difference | 3 | 0 | 57 | 1420 |

## Examples from unseen publications

The examples below take one case per observed error type, preferring different publications and verified-mode predictions. Short source excerpts are accompanied by offsets into the dataset’s original plain text. The linked article provides the full context.

### Citation matches only the other outcome

**PMC3137438 · prompts 6394 and 6395 · verified**

The requested outcome was **Microleakage after three months** for Calcium hydroxide compared with No medication. The second question concerned **Microleakage after one week**.

The human result was **no significant difference**. The agent returned **no significant difference**.

Reference evidence begins “In both group 1 and group 2, microleakage increased after three…” (characters 1107–1238).

The model citation was “Analysis of the results in both evaluation periods (one week and…” (characters 8067–8292).
It matches the human span at characters 8067–8292 for **Microleakage after one week**.

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC3137438/)

### Incorrect result despite matching evidence

**PMC3329820 · prompts 9714 and 9715 · verified**

The requested outcome was **Postbreakfast plasma glucose** for Daily exercise compared with Non-daily exercise. The second question concerned **Postbreakfast plasma insulin**.

The human result was **significantly decreased**. The agent returned **significantly increased**.

Reference evidence begins “Postbreakfast plasma glucose and insulin concentrations on day 2 were lower…” (characters 17207–17423).

The model citation was “Postbreakfast plasma glucose and insulin concentrations on day 2 were lower…” (characters 17207–17419).

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC3329820/)

### No reference match among the first ten candidates

**PMC4336131 · prompts 7209 and 7206 · verified**

The requested outcome was **Portion of enteral nutrition** for Rikkunshito compared with Metoclopramide. The second question concerned **50% of the target enteral nutrition speed**.

The human result was **no significant difference**. The agent returned **no significant difference**.

Reference evidence begins “The portion of enteral nutrition provided to the patients. No differences…” (characters 11163–11304).

The model citation was “The portions of enteral nutrition provided to the target amount and…” (characters 1355–1527).

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC4336131/)

### Pharmacist review

**PMC1434781 · prompts 13381 and 13382 · verified**

The requested outcome was **The mean size of the posterior capsulorhexis** for trypan blue dye compared with no dye. The second question concerned **The mean size of the anterior capsulorhexis**.

The human result was **significantly increased**. The agent returned **needs pharmacist review**.

Reference evidence begins “The mean size of the posterior capsulorhexis was 4.6 ± 1.77…” (characters 7376–7512).

The model citation was no mapped source span.

The recorded review reason was “The intervention cannot be matched in the local report context. The results-section search did not establish support.”

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1434781/)

### Reference retrieved but citation misses the matched span

**PMC1713262 · prompts 11485 and 11483 · verified**

The requested outcome was **the prevalence of asexual blood stage–positive patients** for Cotrifazid compared with mefloquine, standard treatment of quinine with sulfadoxine–pyrimethamine (SP). The second question concerned **the clinical cure rate**.

The human result was **significantly increased**. The agent returned **significantly increased**.

Reference evidence begins “on day 14, the prevalence of asexual blood-stage Plasmodium-positive patients was…” (characters 26401–26657).

The model citation was “Among the efficacy analysis population (72 Cotrifazid, 71 mefloquine, and 75…” (characters 1491–1934).

[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC1713262/)

## Interpretation

A retrieval miss can reflect a failed search or text boundaries that differ from the annotated span. A citation that overlaps only the partner’s annotation is a measurable wrong-outcome signal. A passage that overlaps neither annotation needs inspection to distinguish an unsupported claim from valid alternative evidence. The companion case review compares individual outputs with the publications. [Source-level case review](held-out-case-review.md)
