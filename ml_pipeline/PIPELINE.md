# Direction classifier pipeline

**Goal.** The verified agent's main remaining error is reading the direction of a result: given the
annotated sentence, the encoder's classifier reverses increased and decreased for 12.9% of validation
outcomes, and its directional answers were correct for 62.4% of test outcomes. This pipeline builds
and tests a classifier that reads which treatment arm is higher, to replace the encoder's direction
head inside the verified mode. Retrieval, the evidence checks and the protocol stay as they are.

Workbench: `ml_pipeline/01_eda.py` (steps 1-3), later `02_prep.py`, `03_model.py`, `04_eval.py`
(marimo notebooks; open with `marimo edit ml_pipeline/<file>`). Install with
`python -m pip install -r requirements-pipeline.txt`.

## Status

| # | Step | Status | Result |
|---|---|---|---|
| 1 | Data inspection | done | See below |
| 2 | Exploratory data analysis | done | See below |
| 3 | Define the prediction problem | approved-gate | Contract below; Gate A approved 2026-12-10 |
| 4 | Data cleaning | done (existing) | `outcomecheck.prepare` exclusions, `reports/data-methods.md`, `data/prepared/audit/` |
| 5 | Data engineering | done (existing) | Prompt, pair and reference files in `data/prepared/` |
| 6 | Train / validation / test split | proposed | Official Evidence Inference article-level splits; see Decisions |
| 7 | Feature engineering | todo | |
| 8 | Preprocessing | todo | |
| 9 | Baseline model | todo | |
| 10 | Model training | todo | |
| 11 | Hyperparameter tuning | todo | |
| 12 | Model evaluation | todo | |
| 13 | Error analysis | todo | |
| 14 | Final test | todo | |
| 15 | Deployment | todo | |
| 16 | Monitoring and retraining plan | todo | |

## Step 1: data inspection

- Source: `data/prepared/runtime/{train,validation}.jsonl` (prompts), `data/prepared/gold/` (consensus
  labels and evidence offsets), `data/prepared/runtime/articles/` (article text). Read only.
- Manifest built in `01_eda.py`: one row per prompt, **10,910 rows x 14 columns** (9,723 train,
  1,187 validation). The 1,187 test prompts were counted and not read.
- Profile (`data_profile.json`): 3-class target, no missing values, no duplicate rows, no leakage
  suspects. Groups: 2,634 train, 333 validation and 330 test articles; no article is in two splits.
- Label shares (train): no significant difference 45.2%, significantly increased 30.4%,
  significantly decreased 24.3%. Not imbalanced (minority over 10%).

## Step 2: exploratory analysis

Figures are listed with their explanations under Figures. What they mean for the design:

1. **Direction depends on arm order, not on words alone.** 55% of increased evidence uses only
   raising words, but 6% of increased and 11% of decreased evidence uses only the opposite words, and
   a further 10-15% use both. The classifier needs to know which arm a sentence puts first.
2. **Arm masking has a ceiling.** Only 40% of directional evidence names both arms with words unique
   to each; 26% names neither. Masking arms can at best fix reversals in the first group.
3. **The arms often share words.** In 46% of prompts the intervention and comparator share a word
   (for example "insulin plus metformin" against "insulin"), so masks must use the words unique to
   each arm.
4. **P values carry the null/significant split.** 65% of evidence states a P value, and only 5% of
   no-difference evidence reports a significant one.
5. **Articles cluster prompts** (median 4, max 71 per article), so any resampling keeps articles
   together.
6. **Evidence is short and often split.** Median 259 characters; 53% of prompts have more than one
   annotated span.

## Step 3: prediction contract (approved at Gate A, 2026-12-10)

- **Target.** For one prompt (intervention, comparator, outcome) and one evidence passage, the
  consensus result for the intervention arm relative to the comparator: significantly increased,
  significantly decreased or no significant difference.
- **Prediction unit and population.** One prompt with one passage, from Evidence Inference 2.0 RCT
  articles after the existing exclusions in `outcomecheck.prepare`. Training uses the annotated
  evidence. Validation and the app use the passage the agent actually cites (retrieval plus the
  encoder's relevance head), so the classifier is judged on the passages it will receive.
- **Information available at prediction time.** The prompt, the article text and the cited passage.
  Labels, annotator spans and annotator agreement are never inputs.
- **Objective.** Fewer wrong increase/decrease claims in the verified mode, without answering fewer
  outcomes.
- **Primary metric.** Macro-F1 over the three classes, on validation prompts whose cited passage
  overlaps the annotated evidence (character IoU of at least 0.5, the pair metric's evidence rule).
  This isolates reading direction from finding the sentence.
- **Secondary metrics.** Reversal rate (increased read as decreased or the reverse) on the same
  prompts; verified-mode coverage, directional precision and pair metric on validation, with
  thresholds fitted by article-level cross-validation so the same prompts do not both fit and judge.
- **Adoption rule (fixed now, before any model is trained).** The new classifier replaces the
  encoder's direction head only if, on validation, it (a) has higher macro-F1 than the encoder head,
  (b) has a lower reversal rate, and (c) does not lower the cross-validated pair metric. Otherwise
  it is reported as a negative result and the app is left unchanged.
- **Baselines.** Majority-class dummy; the encoder's current effect head; the existing unmasked
  TF-IDF plus logistic regression baseline.
- **Candidates.** Arm-masked TF-IDF (1-2 grams) plus logistic regression; the same with arm-swap
  augmentation (swap the masked arms and flip the label) and a symmetric prediction (average the
  original and swapped readings); each optionally averaged with the encoder's probabilities.
- **Constraints.** CPU-only laptop, offline in the local app, a model a reviewer can read, model and
  threshold choices made on validation only.

## Decisions

- **Split: keep the official article-level split (proposed deviation).** `guard.split()` would draw
  a new random split. The project, its reports and prior work all use the published Evidence
  Inference split, which keeps each article in one split (checked: no overlap). At step 6 the
  official test set will be frozen with the guard's own fingerprint and overlap check, so
  `guard.final_test()` still allows exactly one scoring.
- **Steps 4-5 reuse the existing preparation.** Cleaning rules and exclusions are already applied
  and documented in `reports/data-methods.md`; no new cleaning.
- **The held-out test set has been scored twice already** (November 2026, first policy; 10 December
  2026, calibrated policy frozen in `c2c755a`). Scoring it at step 14 would be its third use, so it
  happens only if the user agrees at the evaluation gate and that agreement is written here.
  Without it, only validation results are reported.

## Gate log

- Gate A: approved 2026-12-10
- Split: user approved keeping the official article-level split instead of guard.split() 2026-12-10

## Figures
- Figure 01_missingness.png: No column has missing values.
- Figure 02_target_balance.png: label=no significant difference is 45.1% of 10,910 rows, so a majority-class dummy scores 45.1%; the minority share is 24.3%.
- Figure 02_distributions.png: Histograms of 5 numeric features; 5 are strongly skewed (n_spans, evidence_chars, endpoint_words, intervention_words, comparator_words), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with label: evidence_chars (0.08); anything above 0.95 is a leakage suspect.
- Figure 02_arm_names_in_evidence.png: In 40% of directional training examples the evidence names both arms with words unique to each, and in 26% it names neither. Replacing arm names with placeholders can only teach direction where arms are named, so this caps what masking can add.
- Figure 02_pvalues_by_label.png: 35% of training evidence states no P value, so significance must often be read from wording. Only 5% of no-difference evidence reports a significant P value, so mapping P values to placeholder tokens should help separate null from significant findings.
- Figure 02_direction_words_by_label.png: 6% of 'increased' evidence uses only lowering words and 11% of 'decreased' evidence uses only raising words, because direction depends on which arm the sentence puts first. A word list cannot read direction; arm order has to be part of the input.
- Figure 02_prompts_per_article.png: Training articles carry a median of 4 prompts (max 71). Prompts from one article share wording and arms, so any validation resampling must keep articles together, as the official article-level splits already do.
