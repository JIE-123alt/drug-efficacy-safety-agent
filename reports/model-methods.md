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

The initial neural prediction reranks ten BM25 candidates. The verifier checks that the sentence identifies the selected outcome, that nearby sentences in the same paragraph identify the arms and that specified doses and assessment times are traceable. It looks for comparative language and checks the statistical claim in the outcome clause. Multiple P values require a local match to the requested outcome. A positive directional finding requires an explicit direction and evidence of significance. A null finding requires an explicit statistical comparison or a compatible reported P value. Detecting an unqualified word such as “similar” cannot establish a null finding.

When the first citation fails, a second BM25 search considers up to sixteen sentences from results, efficacy, safety or related sections. The same trained encoder ranks them. The verifier first tests the model's highest-probability class. On retry it can select a different direction from the same three-class distribution when explicit comparative wording ties that direction to the named arms. For example, a higher event frequency in the comparator arm indicates a decrease relative to the comparator. Magnitude expressions such as “greater improvement” cannot establish the direction of a numerical score. The selected class must pass every evidence check. The prediction artifact retains the classifier's original class when the verifier overrides it. The first sentence passing verification becomes the citation. If none qualifies, the agent returns “needs pharmacist review.” The evaluated algorithm cites narrative sentences. Table-only findings can therefore trigger review. Numerical cells in the publication reader retain their source table headings.

The no-verification experiment uses the same encoder weights, initial candidates and reranking. It returns the most relevant sentence and the classifier's most likely label. The confidence score multiplies the softmax relevance of the chosen sentence within its candidate pool by the predicted class probability. This product is a ranking score for comparing answer coverage. It has no established clinical probability interpretation.

Lexical checks can miss synonyms, acronyms, cross-paragraph references and discontinuous evidence. Distinct dose schedules, complex subgroup analyses, multiplicity-adjusted thresholds, mixed-direction statements and within-group changes remain difficult. The verifier can also reject valid findings lacking explicit significance language. The strict pair analysis measures reference agreement on unseen publications.

## Reproduction

Run from the repository root after preparing the datasets. The training manifest records the accepted training counts, loss history, fingerprints of the source records and fitted model fingerprints.

```sh
python -m pip install -r requirements-model.txt
python -m outcomecheck.train --seed 2026 --epochs 6 --threads 3
python -m outcomecheck.inference --splits validation test
```

The first training run downloads the published WordPiece vocabulary and 420 MiB checkpoint at revision `e1354b7a3a09615f6aba48dfad4b7a613eef7062` and validates SHA-256 digests. Checkpoints and the fitted manifest are written to `artifacts/models`. Prediction generation reads the prepared runtime questions, published text, pair IDs and trained models. The scorer is a separate command with access to the reference labels and evidence offsets.
