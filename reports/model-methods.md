# OutcomeCheck model and verification methods

## The prediction task

For a human-written intervention, comparator and outcome, the model selects a passage and predicts the reported direction of the between-group difference. The three classes are significantly increased, significantly decreased and no significant difference. A smaller numerical value can represent a clinical benefit or harm depending on the outcome. The model reports the numerical direction described in the trial. The Evidence Inference corpus supplies the training questions, significance labels and supporting spans. [Lehman et al., 2019](https://aclanthology.org/N19-1371/)

## Retrieval and supervision

The retriever indexes narrative sentences independently within each trial. It retains character offsets in the original publication text. BM25 uses k1 of 1.2 and b of 0.75. Terms from the outcome receive three times the query weight of terms from either arm. The initial search returns up to ten sentences. Sentence-length and numeric-grid checks exclude long table fragments whose original column structure was lost in the plain text. The document reader can display structured tables directly from the source XML.

The baseline selects the first BM25 result. A multinomial logistic regression classifier uses unigram and bigram TF-IDF features from the question and selected text. Training uses the accepted annotator spans for all three effect labels.

The neural model uses the vocabulary and word embeddings from Microsoft's published BiomedBERT checkpoint. The upstream model was pretrained on PubMed abstracts and PMC full text. Principal component analysis reduces the input embeddings from 768 to 64 dimensions. The compact downstream model learns its own one-dimensional convolution, outcome-conditioned attention pooling and shared prediction layer. Its input includes each ordered arm, the outcome and the candidate sentence. Eight additional features describe overlap, section, comparative language and passage length. Separate output heads score evidence relevance and the reported result. This experiment trains the compressed embeddings and the convolutional model. It does not run the 12-layer BiomedBERT transformer. Membership of the upstream pretraining corpus cannot be audited article by article here. [Microsoft model card](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext)

For each eligible training prompt, the highest-overlap narrative sentence must reach a character intersection-over-union of at least 0.25 with a human evidence span. Three competing sentences come from the same paper and have zero overlap with all accepted spans. They include the strongest available lexical distractor. These are retrieval alternatives. Some could contain valid unannotated evidence. No effect label is assigned to a competing sentence. Cross-entropy ranks the annotated evidence over the four candidates. A second cross-entropy loss classifies the human label only on the selected evidence. Each prompt contributes once per epoch. The setup preserves each question's original outcome and arm order.

The fitted baseline used 15,345 distinct within-prompt evidence spans. The encoder used 9,552 of the 9,723 eligible training prompts. For the remaining 171 prompts, an annotated span did not align closely enough to an eligible sentence. The evaluation retains eligible prompts with table or multi-sentence references, including those that the sentence retriever cannot match.

## Verification and evidence boundaries

The initial neural prediction reranks ten BM25 candidates, and the verified mode considers only the most relevant one. Four evidence checks must pass. The sentence must not come from a methods, design or background section or describe an objective or earlier research. It must name the selected outcome, with at least 45% of the outcome's content words and one non-numeric term. It must not name only the paired outcome's distinguishing words, and the paired outcome must not match it more closely by more than 0.20 coverage.

The verified mode reads the cited sentence's result with the arm-masked direction reader described in [Revision 2](#revision-2-direction-reader-december-2026), averaged with the encoder's effect head. It then compares the probability of the predicted class with a threshold for that kind of finding. One threshold covers no-significant-difference findings and one covers increased or decreased findings. `outcomecheck.calibrate` fits both on validation labels only. It ranks validation answers that pass the evidence checks by probability and takes the lowest probability at which the ranked answers still reach 90% label precision, counting at least 20 answers. Answers with tied probabilities are kept together. The fitted thresholds are 0.702 for null findings and 0.757 for directional findings. They are stored in `artifacts/models/verification.json` with fingerprints of the encoder, the direction reader and the validation files, and the agent refuses to apply thresholds fitted for another checkpoint. An answer's confidence is this class probability. A finding that fails either step returns “needs pharmacist review” with the reason. The prediction artifact records the classifier's label and probability for referred findings as well. The evaluated algorithm cites narrative sentences. Table-only findings can therefore trigger review. Numerical cells in the publication reader retain their source table headings.

The no-verification experiment uses the same encoder weights, initial candidates and reranking. It returns the most relevant sentence and the classifier's most likely label. Its confidence score multiplies the softmax relevance of the chosen sentence within its candidate pool by the predicted class probability. This product is a ranking score for comparing answer coverage. It has no established clinical probability interpretation.

Lexical checks can miss synonyms, acronyms, cross-paragraph references and discontinuous evidence. The thresholds control how often the classifier's own probability is trusted. They cannot correct a confident misreading. Distinct dose schedules, complex subgroup analyses, multiplicity-adjusted thresholds, mixed-direction statements and within-group changes remain difficult. The strict pair analysis measures reference agreement on unseen publications.

## Revision (December 2026)

The first verifier applied hand-written checks for outcome, arm names, dose, timing, comparative wording and an explicit statistical claim, retried a results-section search when its first citation failed, and could replace the classifier's direction with one read from comparative wording. It answered 4.1% of test outcomes. A validation-only analysis of its decisions found three problems.

- It rejected 1,058 of the 1,093 validation answers the encoder had fully correct (96.8%). Its answers were fully correct 36.7% of the time, while the encoder's own most confident 4.8% were fully correct 78.2% of the time.
- Several checks did not separate right from wrong answers. Encoder answers passing the arm-name check were fully correct 31.0% of the time, against 38.2% for those failing it. Timing (35.9% against 35.2%) and dose (36.2% against 32.8%) barely differed. Only the four checks described above showed clear separation, for example 40.5% against 15.9% for naming the outcome.
- The comparative-wording direction reader, used to override the classifier on retry, agreed with the annotation for 69.2% of the encoder's first choices where it applied.

Repeated split-half cross-validation over validation articles estimated that the revised policy would answer 21.0% of outcomes at 87.7% label precision, with 1.9% reversing a significant direction. The comparable figures for the first verifier on validation were 4.8%, 70.7% and 8.2%. The same estimate put directional label precision at 82.8%, below the 90% fitted on all of validation. The policy, thresholds (0.849 null, 0.904 directional, read from the encoder's effect head) and validation predictions were committed (c2c755a) before test predictions were generated, and the test split was scored once.

| Held-out test, native decisions | First verifier | Revised policy |
|---|---:|---:|
| Outcomes answered | 131/3214 (4.1%) | 874/3214 (27.2%) |
| Answers stating the annotated result | 95/131 (72.5%) | 706/874 (80.8%) |
| Answers reversing a significant direction | 26/131 (19.8%) | 41/874 (4.7%) |
| Directional answers stating the annotated result | 38/67 (56.7%) | 138/221 (62.4%) |
| Null answers stating the annotated result | 57/64 (89.1%) | 568/653 (87.0%) |
| Pairs with both findings and evidence correct | 6/1607 (0.4%) | 55/1607 (3.4%) |

Directional answers fell far short of the 90% calibration target on test. Those thresholds rest on 184 validation answers, and the classifier's probabilities for increased and decreased findings did not transfer. At matched answer coverage the revised policy tied the unverified encoder ranked by its own confidence. Its gains over the first verifier therefore come mainly from answering more often with fewer wrong directions, not from evidence checks that beat the classifier's confidence. The remaining limit is the direction classifier: given the annotated sentence, it predicts the reverse direction for 12.9% of validation outcomes. On the duloxetine walkthrough it reverses both outcomes, which the first verifier's direction override had masked.

## Revision 2: direction reader (December 2026)

On the 472 validation outcomes whose cited sentence matches the annotated evidence, the encoder's effect head reversed 24.4% of significant increases and decreases, and the existing TF-IDF baseline (macro-F1 0.752) read results better than the encoder head (0.701). Direction depends on which arm a sentence names first: "lower" anywhere in the evidence leaves 17% of results annotated as increases, and "lower" within three words of the intervention 7%. The full pipeline, with figures, is in [ml_pipeline/PIPELINE.md](../ml_pipeline/PIPELINE.md).

The direction reader replaces the words unique to each arm with placeholders, including short forms the article defines, and reported P values with significance tokens. It ties words within three tokens of an arm to that arm, keeping the arm's neighbouring word so that "higher than placebo" and "higher in the placebo group" stay distinct. A multinomial logistic regression over TF-IDF of these features is trained on 19,018 training rows, the 15,345 annotated spans plus 3,673 covering sentences, weighted so each prompt counts once. Its configuration was chosen by five-fold article-grouped cross-validation on the training split. A validation rule written before training chose between the reader alone and its equal-weight average with the encoder's probabilities (the average, by 0.001 macro-F1), and required the chosen reader to beat the encoder head on macro-F1 and reversals without lowering cross-validated verified pairs.

| Validation, 472 outcomes with matching cited evidence | Encoder effect head | Direction reader averaged with encoder |
|---|---:|---:|
| Macro-F1 | 0.701 | 0.794 (difference +0.058 to +0.128) |
| Accuracy | 71.6% | 80.7% |
| Significant directions reversed | 24.4% | 20.1% (difference −8.6 to 0.0 points) |
| Verified pairs fully correct, article-grouped cross-validated thresholds | 31/1523 | 82/1523 (difference +31 to +75) |

Intervals are article-cluster bootstrap 95% intervals. Two findings limit the claim. Augmenting training with arm-swapped copies lowered cross-validated macro-F1 from 0.759 to 0.668, because in 65.9% of directional training rows no direction word lies within three tokens of an arm, so swapping removed the usual reading that a sentence's subject is the intervention. And reversals fell only where the cited sentence names one arm (23% to 14%) or none (20% to 16%); where it names both arms they stayed at 31%. The duloxetine walkthrough remains referred: somnolence is now read correctly, below threshold, and pain is still reversed. The reader, its thresholds and the validation predictions were committed (cf68fa1) before any test prediction for it was generated. The test split was then used a third time, once.

On the 498 frozen test outcomes whose cited sentence matches the annotation, scored once through the pipeline's test guard, the reader's macro-F1 was 0.749 against the encoder head's 0.670 (difference +0.048 to +0.113) and it reversed 23.4% of significant directions against 27.6% (difference −8.9 to +0.3 points, so the reversal gain is not established). Both are lower than on validation.

| Held-out test, native decisions | Calibrated policy, encoder head | Calibrated policy, direction reader |
|---|---:|---:|
| Outcomes answered | 874/3214 (27.2%) | 1033/3214 (32.1%) |
| Answers stating the annotated result | 706/874 (80.8%) | 915/1033 (88.6%) |
| Answers reversing a significant direction | 41/874 (4.7%) | 22/1033 (2.1%) |
| Directional answers stating the annotated result | 138/221 (62.4%) | 237/281 (84.3%) |
| Null answers stating the annotated result | 568/653 (87.0%) | 678/752 (90.2%) |
| Pairs with both findings and evidence correct | 55/1607 (3.4%) | 104/1607 (6.5%) |
| Matched coverage, verified minus unverified encoder | +0.00 points (−0.99 to +1.06) | +1.93 points (+0.26 to +3.78) |

Directional answers remain below the 90% calibration target. Unlike the first revision, the verified mode now beats the unverified encoder at matched coverage, because its answers are read by a more accurate reader rather than ranked by the encoder's own confidence.

## Reproduction

Run from the repository root after preparing the datasets. The training manifest records the accepted training counts, loss history, fingerprints of the source records and fitted model fingerprints.

```sh
python -m pip install -r requirements-model.txt
python -m outcomecheck.train --seed 2026 --epochs 6 --threads 3
python -m outcomecheck.train_direction --threads 4
python -m outcomecheck.calibrate --target-percent 90 --minimum 20
python -m outcomecheck.inference --splits validation test
```

`outcomecheck.train_direction` reads only the training split and writes `artifacts/models/direction.joblib` with its manifest `direction.json`. Calibration reads validation labels and writes `artifacts/models/verification.json`. It never opens test labels.

The first training run downloads the published WordPiece vocabulary and 420 MiB checkpoint at revision `e1354b7a3a09615f6aba48dfad4b7a613eef7062` and validates SHA-256 digests. Checkpoints and the fitted manifest are written to `artifacts/models`. Prediction generation reads the prepared runtime questions, published text, pair IDs and trained models. The scorer is a separate command with access to the reference labels and evidence offsets.
