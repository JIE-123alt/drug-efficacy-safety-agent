# Direction classifier pipeline

**Goal.** The verified agent's main remaining error is reading the direction of a result: given the
annotated sentence, the encoder's classifier reverses increased and decreased for 12.9% of validation
outcomes, and its directional answers were correct for 62.4% of test outcomes. This pipeline builds
and tests a classifier that reads which treatment arm is higher, to replace the encoder's direction
head inside the verified mode. Retrieval, the evidence checks and the protocol stay as they are.

Workbench: `ml_pipeline/01_eda.py` (steps 1-3), `02_prep.py` (steps 4-8), later `03_model.py`, `04_eval.py`
(marimo notebooks; open with `marimo edit ml_pipeline/<file>`). Install with
`python -m pip install -r requirements-pipeline.txt`.

## Status

| # | Step | Status | Result |
|---|---|---|---|
| 1 | Data inspection | done | See below |
| 2 | Exploratory data analysis | done | See below |
| 3 | Define the prediction problem | approved-gate | Contract below; Gate A approved 2026-12-10 |
| 4 | Data cleaning | done | Existing audited exclusions reused (768 prompts); no new rule |
| 5 | Data engineering | done | Train 19,018 rows; validation 982 prompts (472 with matching cited evidence) |
| 6 | Train / validation / test split | done | Official article-level split; test population frozen (fingerprint, 0 touches) |
| 7 | Feature engineering | done | Arm and P value masking, arm-anchored features, arm swap |
| 8 | Preprocessing | approved-gate | TF-IDF over anchored features, fitted on train only (78,803 features); Gate B approved 2026-12-10 |
| 9 | Baseline model | done | Encoder head macro-F1 0.701, 24.4% reversals; unmasked TF-IDF 0.752 |
| 10 | Model training | done | 11 configurations, 5 article folds each, on train only |
| 11 | Hyperparameter tuning | done | C=3, outcome kept, spans plus sentences, no swap (CV macro-F1 0.762) |
| 12 | Model evaluation | overridden | Average with encoder: macro-F1 0.794, 20.1% reversals; adopted; Gate C waived by the user |
| 13 | Error analysis | done | Gains where 0-1 arm is named; both-arm passages unchanged (31% reversals) |
| 14 | Final test | done | 498 frozen test prompts, scored once (touch 1): macro-F1 0.749 against the encoder head's 0.670; reversals 23.4% against 27.6% |
| 15 | Deployment | done | `outcomecheck/train_direction.py`, `DirectionReader` in the verified mode; reproduces step 12 exactly |
| 16 | Monitoring and retraining plan | done | See below |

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
  could happen only if the user agreed and that agreement was written here. The user agreed on
  10 December 2026, after the reader was frozen in `cf68fa1` (see the gate log).

## Step 4: data cleaning

Reused the audited preparation (`outcomecheck.prepare`, `reports/data-methods.md`). It removed 768
prompts, most often for having no verified matching evidence span (355) or no valid independent
annotator votes (257), and 2,269 individual annotator rows whose offsets or labels failed checks
(figure 04). Every remaining prompt has a consensus label and verified offsets, so no new rule was
added and no row was removed here.

## Step 5: data engineering (`02_prep.py`, tables in `ml_pipeline/work/`, not in git)

- **Train:** 19,018 rows from all 9,723 training prompts in 2,634 articles: one row per distinct
  annotated span (15,345) plus the narrative sentence that best covers the annotation when it differs
  from the span (3,673), because the app passes whole sentences.
- **Validation:** the 982 prompts that are evaluated in pairs, each with the passage the frozen agent
  cites and the encoder's three class probabilities. The cited passage matches the annotation (50%
  IoU) for 472 prompts (48.1%): the primary-metric population. Also 3,046 pair directions with the
  evidence-check result, for the downstream verified-mode evaluation.
- Arm word lists include short forms the article defines, such as "dexmedetomidine (DEX)".

## Step 6: split

Official article-level split, as approved at Gate A. Train, validation and test share no article
(checked with `guard.check_no_overlap`). The test population (paired test prompts whose cited passage
matches the annotation) was built blind, fingerprinted with the guard's own function into
`.guard_state.json` with 0 touches, and rebuilds to the same fingerprint. Nothing about it was printed.

## Step 7: feature engineering (`outcomecheck/direction.py`, tested in `tests/test_direction_features.py`)

1. **Arm masking.** Words unique to the intervention become `xxinterv`, words unique to the comparator
   `xxcompar`; shared words stay. Fires in 58% of validation cited passages, both arms in 27%
   (figure 07 coverage). Short forms add 3.0 points.
2. **P value tokens.** Reported P values become `xxpsig`, `xxpns` or `xxpother` at the 0.05 level.
3. **Arm-anchored features.** Words within 3 tokens of an arm are tied to it (`xxinterv>lower`,
   `higher<xxcompar`), and a word before an arm also keeps the arm's neighbouring word
   (`higher~the<xxcompar`). Tied to the intervention, direction words move the share of 'increased'
   results much further from the base rate than the same words anywhere; tied to the comparator they
   are ambiguous unless the neighbouring word is kept (figures 07 anchored, 08).
4. **Arm swap.** Exchanging `xxinterv` and `xxcompar` and flipping increased/decreased gives a second,
   equally valid training example; 74% of directional training rows name an arm and can be swapped.
   Swapping a text that names no arm would only add a contradiction, so those rows are not swapped.
5. **Optional outcome masking** (`xxoutcome`), to be kept or dropped by cross-validation.

**Risk found:** one dose-comparison article (PMC3580134, 34 prompts, 51 rows) produces all rows with
`xxinterv>dosages`, which look 100% 'increased'. A model can memorise one article's wording, so all
tuning uses article-grouped cross-validation, and training rows are weighted so each prompt counts once.

## Step 8: preprocessing

`TfidfVectorizer(analyzer=anchored_terms, min_df=2, sublinear_tf=True)` fitted on training text only:
78,803 features, 11,023 tied to an arm. Masking runs through the same functions in training and in the
app; the vectorizer and the classifier will be one scikit-learn pipeline object.

## Model rationale (approved at Gate B, 2026-12-10)

Model rationale:
- traits: multiclass (3 labels), 19,018 training rows of text from 9,723 prompts (not small), minority 24.3% (not imbalanced), no datetime, groups = articles (2,634)
- baseline: majority-class dummy; the encoder's current effect head; the existing unmasked TF-IDF plus logistic regression, all scored on the same 472 validation cited passages
- candidates: logistic regression on masked anchored TF-IDF features; the same with arm-swap augmentation and symmetric prediction; the best of these averaged with the encoder's probabilities. Tuned by 5-fold article-grouped cross-validation on train (C in 0.3, 1, 3, 10; outcome masking on or off; spans only or spans plus sentences); validation used once to compare the tuned models with the baselines
- ruled out: fine-tuned transformer (no GPU, and the app must run offline on a laptop); gradient boosting on sparse n-grams (slower, no gain expected over linear models on text); random or prompt-level splits (prompts cluster in articles, see PMC3580134)
- metric: macro-F1 on the validation prompts whose cited passage matches the annotation (primary); reversal rate on the same prompts; verified-mode coverage, directional precision and pair metric with article-grouped cross-validated thresholds

## Steps 9-12 procedure (written before any model was trained)

1. Baselines on the 472 validation prompts: majority class, encoder effect head, unmasked TF-IDF baseline.
2. Article-grouped 5-fold cross-validation on train, one held-out text per prompt (the covering
   sentence when there is one, otherwise the first span). Stage 1 at C=3: outcome masking (off/on) x
   training text (spans / spans plus sentences) x arm swap with symmetric prediction (off/on).
   Stage 2: C in 0.3, 1, 10 for the stage 1 winner. Winner = highest cross-validated macro-F1.
3. The winner is refitted on all of train. On validation it is compared with its equal-weight average
   with the encoder probabilities; the one with the higher validation macro-F1 is the candidate.
4. The candidate is adopted only under the Gate A rule: validation macro-F1 above the encoder head,
   reversal rate below it, and an article-grouped cross-validated verified-mode pair count not below it
   (thresholds fitted with `calibrate.fit`, 90% target, 20 minimum, on the other folds).
5. If it is not adopted, steps 13-16 document a negative result and the test set is not used.

## Step 9: baselines (`03_model.py`, figure 09)

On the 472 validation prompts whose cited passage matches the annotation: majority class macro-F1
0.193; encoder effect head 0.701 with 24.4% of directional results reversed; the existing unmasked
TF-IDF baseline 0.752 with 23.3% reversed. The encoder head, which the verified mode used, was the
weaker of the two trained readers.

## Steps 10-11: training and tuning (figure 11)

Article-grouped 5-fold cross-validation on train. Winner: C=3, outcome words kept, spans plus covering
sentences, no arm swap: macro-F1 0.762 (fold SD 0.007), reversal rate 19.1%. Outcome masking and the
training-text choice changed macro-F1 by less than one fold SD.

**Arm swap failed.** It lowered cross-validated macro-F1 from 0.759 to 0.668 and raised reversals from
19.5% to 32.2%. In 65.9% of directional training rows that name an arm, no direction word lies within
3 tokens of an arm, so the linear model reads direction from words like "lower" anywhere in the
sentence, relying on the usual pattern that the sentence's subject is the intervention. Swapping
makes those words carry both labels equally and removes that prior, while the short-range anchored
features cannot replace it. The idea needs a reader that links distant words to arms.

## Step 12: validation comparison (figures 12)

| Reader (472 validation prompts) | Macro-F1 | Accuracy | Reversals |
|---|---:|---:|---:|
| Majority class | 0.193 | 40.9% | 0.0% |
| Encoder effect head (previous) | 0.701 | 71.6% | 24.4% |
| Unmasked TF-IDF baseline | 0.752 | 76.9% | 23.3% |
| Masked text model | 0.792 | 80.5% | 19.7% |
| **Average with encoder (adopted)** | **0.794** | **80.7%** | **20.1%** |

- Candidate chosen by the rule written before training (higher validation macro-F1), although the margin
  over the masked text model alone is 0.001 and the text model alone had more cross-validated pairs (97
  against 82). Choosing it now would be selection on validation, so the rule stands.
- Against the encoder head (article-cluster bootstrap, 2,000 resamples): macro-F1 +0.093 (95% CI
  +0.058 to +0.128); reversals -4.3 points (CI -8.6 to 0.0, so not clearly below); increased and
  decreased swapped 56 times against 68; directional results read as no difference 16 against 32.
- Verified mode with article-grouped cross-validated thresholds: pairs with both outcomes correct 82
  against 31 (difference CI +31 to +75), answered directions 30.8% against 17.4%, directional precision
  88.3% against 87.6%.
- **Adoption rule met** (a, b and c all true; `step12_results.json`).

## Step 13: error analysis on validation (`04_eval.py`, figures 13)

- Accuracy rises in every slice, but reversals fall only where the cited passage names one arm (23% to
  14%) or none (20% to 16%). Where it names both arms (n=128) reversals stay at 31%, the same as the
  encoder: the anchored features do not yet tell which of two named arms is higher.
- Passages with no P value gain most (reversals 28% to 18%); passages with a non-significant P value are
  read correctly 98.5% of the time.
- Calibration error 0.081; the 100 most confident readings are all correct, so probability ranks
  answers well for the verified thresholds.
- Confident mistakes show three causes: an arm named by a letter ("group R"), which masking skips as a
  single character; a direction word four or more tokens from the arm ("lower in the group placebo"),
  outside the 3-token window; and wording that reverses meaning ("fewer days with no household work",
  "in favor of"). These are the next improvements, to be designed on validation only.

## Step 15: deployment

`python -m outcomecheck.train_direction` refits the adopted configuration from the training split alone
(19,018 rows, 78,803 features) into `artifacts/models/direction.joblib` with a fingerprinted manifest.
The verified mode keeps the encoder's sentence choice and evidence checks, and reads direction with
`DirectionReader` (masked reader averaged with the encoder head). The production artifact reproduces
the step 12 probabilities for all 982 validation prompts (largest difference 3.6e-10, same class for
all). Thresholds were refitted on validation (null 0.702, directional 0.757); the calibration, the
predictions and the evaluation all check the reader's SHA-256. Baseline and encoder modes are unchanged.

## Step 14: final test (`04_eval.py`, run once on 2026-12-10)

The deployed agent read the 498 frozen test prompts (206 articles) through `guard.final_test`, which
checked the fingerprint and recorded one touch; the encoder head's readings of the same passages were
recorded in the same pass (`step14_results.json`). Then `outcomecheck.inference --splits test` and
`outcomecheck.evaluate` produced the system metrics once. This was the test split's third use
(November and 10 December 2026 before it), agreed by the user after the reader was frozen in `cf68fa1`.

| Reader (498 test prompts) | Macro-F1 | Accuracy | Reversals | Increased/decreased swaps |
|---|---:|---:|---:|---:|
| Encoder effect head (previous) | 0.670 | 68.9% | 27.6% | 79 |
| **Average with encoder (adopted)** | **0.749** | **76.9%** | **23.4%** | **67** |

- Difference, article-cluster bootstrap: macro-F1 +0.048 to +0.113; reversals -8.9 to +0.3 points, so
  the reversal gain is not established on test. Both readers score lower than on validation.
- Verified mode on all 1,607 test pairs: answered 1,033 of 3,214 outcomes (32.1%, previously 27.2%);
  88.6% of answers correct (80.8%); directional answers 84.3% correct (62.4%), still below the 90%
  target; 2.1% reversed (4.7%); pairs with both findings and evidence correct 104 (55). At matched
  coverage the verified mode now beats the unverified encoder by +1.93 points (CI +0.26 to +3.78);
  the previous policy tied it.
- No change was made after seeing these numbers. The next model needs a fresh held-out set.

## Step 16: monitoring and retraining plan

- **Inputs to watch:** share of cited sentences that name an arm (validation 58%) and both arms (27%);
  share with a P value token; arm short forms found per article. A drop means imported trials are
  written differently from Evidence Inference and the reader's features fire less often.
- **Predictions to watch:** share of verified answers by class and the referral rate (validation: 33.3%
  answered; 693 null, 202 increased, 119 decreased). A shift of more than 10 points in either, over at
  least 200 outcomes, triggers a review of recent pharmacist corrections.
- **Outcome signal:** pharmacist review records already store the agent's label and the pharmacist's
  result. Directional answers the pharmacist reverses are the metric that matters; if more than 10% of
  directional answers in a 100-answer window are reversed (calibrated target: 90% precision), refer all
  directional findings until recalibrated.
- **Retraining:** rerun this pipeline from step 1 with any new labelled data added to train only:
  `outcomecheck.train_direction`, then `outcomecheck.calibrate` on validation, then a fresh held-out set
  for testing. The current test split has been used enough that a new one is needed for the next model.
- **Next improvements found in step 13:** a longer anchor window or dependency links for direction words
  far from an arm; arm names written as single letters ("group R"); phrases that invert meaning ("in
  favor of", "fewer days with no"). Design them on validation only.

## Gate log

- Gate A: approved 2026-12-10
- Split: user approved keeping the official article-level split instead of guard.split() 2026-12-10
- Gate B: approved 2026-12-10 (user: "anything else to fix, fix once, dont split anymore" - run steps 9-16 in one pass)
- Override: Gate C - user approved continuing to steps 13-16 without a stop at Gate C 2026-12-10 - reason: the user asked to fix everything in one pass and not split the work
- Test split third use: user agreed 2026-12-10 ("make the outdated file up-to-date"), after the reader was frozen in cf68fa1; scored once

## Figures
- Figure 01_missingness.png: No column has missing values.
- Figure 02_target_balance.png: label=no significant difference is 45.1% of 10,910 rows, so a majority-class dummy scores 45.1%; the minority share is 24.3%.
- Figure 02_distributions.png: Histograms of 5 numeric features; 5 are strongly skewed (n_spans, evidence_chars, endpoint_words, intervention_words, comparator_words), which matters for scaling and outliers.
- Figure 02_correlations.png: Strongest correlation with label: evidence_chars (0.08); anything above 0.95 is a leakage suspect.
- Figure 02_arm_names_in_evidence.png: In 40% of directional training examples the evidence names both arms with words unique to each, and in 26% it names neither. Replacing arm names with placeholders can only teach direction where arms are named, so this caps what masking can add.
- Figure 02_pvalues_by_label.png: 35% of training evidence states no P value, so significance must often be read from wording. Only 5% of no-difference evidence reports a significant P value, so mapping P values to placeholder tokens should help separate null from significant findings.
- Figure 02_direction_words_by_label.png: 6% of 'increased' evidence uses only lowering words and 11% of 'decreased' evidence uses only raising words, because direction depends on which arm the sentence puts first. A word list cannot read direction; arm order has to be part of the input.
- Figure 02_prompts_per_article.png: Training articles carry a median of 4 prompts (max 71). Prompts from one article share wording and arms, so any validation resampling must keep articles together, as the official article-level splits already do.
- Figure 04_exclusions_by_rule.png: The audited preparation removed 768 prompts, most often for 'no verified matching span' (355), and dropped individual annotator rows whose offsets or labels failed checks. Every remaining prompt has a consensus label and verified evidence offsets, so no new cleaning rule is needed.
- Figure 07_masking_coverage.png: Arm placeholders appear in 58% of validation cited passages and both arms in 27%; short forms defined in the article add 3.0% points. Only texts that name an arm can teach or use arm order (74% of directional training rows can be arm-swapped).
- Figure 07_anchored_direction_words.png: A direction word anywhere in the evidence moves the share of 'increased' results 30% from the base rate on average; tied to the intervention (within 3 words) it moves 38%, and tied to the comparator 12%, because 'higher than placebo' and 'higher in the placebo group' point opposite ways. The features keep the arm's neighbouring word for this reason.
- Figure 08_anchored_features_by_direction.png: The TF-IDF vocabulary fitted on training text has 78,803 features, 11,023 of them tied to an arm. The strongest frequent ones put 'increased' at 3% to 100% against a base rate of 56%, while the 20 most common move it only 4% on average: the signal is concentrated in a minority of rows, as the coverage figure predicts.
- Figure 09_baselines.png: The majority class ('no significant difference') scores macro-F1 0.19. The encoder head scores 0.70 and reverses 24.4% of directional results; the unmasked TF-IDF baseline scores 0.75 and reverses 23.3%. These are the lines to beat.
- Figure 11_cv_configurations.png: Best cross-validated configuration: C=3 | outcome kept | spans+sentences | swap off (macro-F1 0.762, reversal rate 19.1%). Averaged over the C=3 grid, arm swap changes macro-F1 from 0.759 to 0.668 and the reversal rate from 19.5% to 32.2%. Differences under one fold SD are not meaningful.
- Figure 12_validation_comparison.png: On 472 validation prompts, the candidate (average with encoder) scores macro-F1 0.794 against the encoder's 0.701 (difference 95% CI +0.058 to +0.128) and reverses 20.1% of directional results against 24.4% (CI -8.6% to +0.0%). Adoption rule met.
- Figure 12_confusion_matrices.png: Increased and decreased swapped places 68 times for the encoder and 56 times for the candidate; directional results read as no difference: 32 against 16.
- Figure 13_calibration.png: Expected calibration error 0.081. The 100 most confident readings are 100% correct, so probability ranks answers usefully; the verified mode's thresholds are fitted on validation per finding group, which absorbs the remaining miscalibration.
- Figure 13_slices.png: Accuracy rises in every slice, but reversals fall only where the cited passage names one arm (23% to 14%) or none (20% to 16%); where it names both arms they stay at 31% (n=128). The arm-anchored features do not yet tell which of two named arms is higher. Passages without a P value gain most (28% to 18%).
- Step 14 final test: macro_f1=0.7492 (touch 1, 2026-12-10)
