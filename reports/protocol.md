# OutcomeCheck evaluation protocol

## Population and unit of analysis

Use the authors’ combined article-level splits. Construct all unordered pairs of eligible human-written prompts from the same article with matching intervention and comparator in the same direction and different outcome text. Report the article, unique prompt and pair counts for each split. Report explicitly identified drug-trial counts separately, including the number with unknown status. The duloxetine walkthrough, PMC4015540, belongs to training. The performance report uses the test articles. Prompt grouping and exclusions are recorded in the preparation audit. Distinct outcome strings can describe related measures or synonyms. All pair counts are counts of eligible prompt pairs, and longer multi-outcome reports contribute more pairs.

Each member of a pair is a separate, directed prediction. A prompt shared by several pairs can have a different partner each time. This reflects the selected two-outcome workflow. The generator receives the publication and the two questions. The scorer reads its saved predictions before loading the private reference labels and spans. Never fit the model, change verification rules, or select thresholds using test correctness.

## What counts as a correct pair

The numerator counts pairs for which **both** predictions were answered, both class labels match the human reference, and both citations match a validated human evidence span for their respective outcome. The denominator includes **all** eligible pairs, including reviews. A missing prediction fails validation of the evaluation run. A correct class without a traceable citation cannot earn credit.

Match half-open character offsets in the same unmodified article. For evidence matching, divide the intersection length by the union length of the predicted span and each accepted human span. At least one match must reach 0.50. This is an explicit project scoring rule inspired by rationale overlap evaluation. It is sensitive to passage boundaries. A separate, correct passage that annotators did not mark can be missed. A numerical table citation without a mapped reference span cannot earn automated overlap credit. The result is agreement with the available annotations, not a pharmacist-adjudicated measure of every valid citation. [ERASER benchmark](https://aclanthology.org/2020.acl-main.408/)

Repeat the matched-worklist primary calculation at minimum overlaps of 0.25 and 0.75 as a prespecified sensitivity analysis.

Additional metrics are reported at the following denominators.

- A wrong-outcome citation matches the partner outcome’s evidence and misses every span for the requested outcome. Report the count per answered directed prediction. If the same passage supports both outcomes, it does not count as a wrong-outcome citation.
- Retrieval recall at ranks 1, 5 and 10 is the fraction of all directed predictions whose ranked candidates include a reference match up to that depth. For runs that supply fewer candidates, inspect all candidates actually returned. The prediction artifact defines the order of the recorded candidate list. Also record the maximum depth actually available.
- Review rate is the fraction of all directed predictions left unanswered. Answer coverage is its complement. Pair coverage is the fraction of all pairs with both members answered. Report selective pair accuracy among those fully answered in addition to the primary all-pair rate.

## Verification comparison

Freeze one trained encoder and run it with and without verification. The verified mode's answer thresholds are fitted on validation labels by `outcomecheck.calibrate` and stored with the encoder and validation fingerprints before test predictions are generated. The baseline uses BM25 and TF-IDF/logistic regression. Report the operational outputs with every hard review preserved. For a threshold calibrated solely on validation, take the lower of the two encoder modes’ native validation answer coverages as the target. For each mode find the lowest retained confidence needed to nominate that fraction of validation sides. Apply the thresholds unchanged to test. Confidence ties at the validation cutoff are broken by a stable hash of the article, prompt and partner IDs.

For the main comparison, use an additional exact coverage match on the test predictions. Answer the same number of directed test questions per encoder mode, using the earlier validation target and capping the quota at the lower number of eligible test answers. Rank solely by that mode’s confidence, with the same deterministic tie-breaker. The evaluator reads no test labels or passages to select this quota. This is a retrospective comparison of two fixed-size worklists. The resulting quota is distinct from a prospective online threshold. Report both achieved pair coverages because matching single-answer coverage does not guarantee matching pair coverage. A system that refers every case cannot establish a winner at positive matched coverage.

Report the difference as verified minus unverified primary accuracy. Resample articles with replacement in lockstep across modes, preserving all within-article pairs. Use 2,000 fixed-seed bootstrap replicates for a descriptive 95% percentile interval on the matched difference, conditional on the trained models and selected worklists. Identify the observed higher score or a tie. If the interval includes zero, indicate that the observed ordering is uncertain. Stratified drug-trial results use the same global operating points as the primary comparison. Real held-out errors are selected deterministically by failure type. They illustrate individual errors and their frequency is quantified separately.

## Revision history

The first verification policy was scored on the test split in November 2026, with 6 of 1,607 pairs fully correct at 4.1% answer coverage. Its low coverage, visible in both the validation and test reports, prompted a revision in December 2026. The revision's design choices used validation predictions and labels only: which checks to keep, the probability score, the 90% precision target and the thresholds. The revised policy, its thresholds and the validation predictions were committed (c2c755a) before test predictions were generated, and the test split was then scored once. The test split had therefore been examined once before the revision, which a fresh held-out set would avoid. [Revision details](model-methods.md#revision-december-2026)

A second revision replaced the encoder's effect head in the verified mode with an arm-masked direction reader. Its configuration was chosen by article-grouped cross-validation on the training split, and a rule written before training chose and accepted it on validation. The reader, its refitted thresholds and the validation predictions were committed (cf68fa1) before any test prediction for it. The test population for its single scoring was frozen by fingerprint in `ml_pipeline/.guard_state.json`. With the project owner's agreement the test split was then used a third time, once, on 10 December 2026: the guard recorded one touch, and the system predictions were generated and scored once. Three uses weaken the test split's independence, so the next model should be tested on a fresh held-out set. [Revision 2 details](model-methods.md#revision-2-direction-reader-december-2026)

## Original resources

Evidence Inference 2.0 supplies annotated questions and reference spans for comparative treatment findings. The paired outcome protocol and the primary metric above are specific to OutcomeCheck. [Dataset and implementation](https://github.com/jayded/evidence-inference) · [Evidence Inference 2.0 paper](https://arxiv.org/abs/2005.04177)
