# OutcomeCheck

OutcomeCheck is an evidence verification agent for hospital drug information pharmacists. Select a trial, its intervention and comparator, and two outcomes. The reader shows what that publication reported and lets the pharmacist inspect each finding in context.

**[Held-out evaluation](reports/evaluation.md)** · **[Error analysis](reports/error-analysis.md)** · **[Manual held-out source review](reports/held-out-case-review.md)** · **[Evaluation protocol](reports/protocol.md)** · **[Data audit](reports/data-audit.json)**

Code is licensed under MIT. Check the notices in [resources/licenses](resources/licenses) and original dataset sources when redistributing their annotations, excerpts or trained artifacts.

> **Current status:** local pharmacist-review research prototype. On the held-out test set, the agent answered 874 of 3,214 requested outcomes (27.2%) and referred the rest to pharmacist review. Of its answers, 80.8% stated the annotated result and 4.7% reversed the direction of a significant finding. Its answers claiming a significant increase or decrease were correct only 62.4% of the time, well below the 90% calibrated on validation, so every finding needs source review. 55 of 1,607 pairs (3.4%) had both findings correct with matching evidence. At matched answer coverage it tied the unverified encoder ranked by its own confidence (+0.00 percentage points, 95% article-cluster interval −0.99 to +1.06). The verification policy was revised in December 2026 using validation data only. [Revision details](reports/model-methods.md#revision-december-2026) Those test results describe the encoder's direction head. The verified mode now reads direction with an arm-masked reader. On validation it raised macro-F1 on correctly cited sentences from 0.701 to 0.794 and lowered reversed directions from 24.4% to 20.1%. It has not yet been scored on the test split. [Direction reader](reports/model-methods.md#revision-2-direction-reader-december-2026) OutcomeCheck has not been evaluated in a live hospital workflow.

## Open the reader

Clone the repository and open [the local reader](http://127.0.0.1:8765) after starting it. The walkthrough needs only Python 3.12. Install the dependencies to run live inference using the included trained models.

```shell
git clone https://github.com/JIE-123alt/drug-efficacy-safety-agent.git
cd drug-efficacy-safety-agent
python -m pip install -r requirements.txt
python -m outcomecheck.demo
```

**Walkthrough** runs the fitted agent on the two original duloxetine questions and displays the published table cells with each finding. The direction reader reads somnolence correctly but below its calibrated threshold, and still reverses the pain result at low probability, so the agent refers both to pharmacist review instead of stating them. Select **Inspect supporting evidence** to see the retrieved passage, surrounding prose and nested group headings. Without ML dependencies, the same screen opens a clearly labelled publication reading guide. **Run agent** lets you select a different pair from the human-written prompt catalogue. The reader caches the selected paper’s original text and XML from the pinned upstream release on first use. **Evaluation** opens the held-out report and error analysis.

| Human prompt | What the trial reported for combined duloxetine versus placebo | Where to verify |
|---|---|---|
| 10936 · 24-hour average pain | The reduction in pain score was greater with duloxetine. Adjusted mean change from baseline at week 12 was −2.47 (SE 0.18) versus −1.61 (SE 0.18). | Results, Efficacy. Table 2, weekly mean 24-hour average pain, mean change (SE). |
| 10941 · Somnolence | Somnolence was more frequent with duloxetine, 37/171 (21.6%) versus 14/167 (8.4%). The paper reports *P* = 0.0007. | Results, Safety. Table 3, Somnolence row, **Adverse events** columns. |

The 24-hour window describes how pain was measured. Week 12 is the follow-up assessment. Table 3 also contains a separate adverse drug reactions block, where the placebo value differs. The reader keeps these headings attached to the numbers. [Yasuda et al., original publication](https://pmc.ncbi.nlm.nih.gov/articles/PMC4015540/)

## Review a published trial

1. Choose **Run agent**, then **Import trial**. Enter the PMCID for an article available as open full text in Europe PMC.
2. OutcomeCheck checks that Europe PMC indexes it as a randomized controlled trial, rejects indexed retractions and loads its JATS full text. Enter the intervention, comparator and two distinct trial outcomes.
3. Inspect the source for both results. If the agent cannot verify one, it labels it **Needs pharmacist review** and shows retrieved text as unverified when available.
4. Choose **Review and save findings**. A pharmacist records the result for each outcome and the exact supporting text copied from the article. The reader checks that each quote occurs at the supplied source location. Record amendments and referrals remain linked to the original agent output.
5. Print a draft brief or save the pharmacist review as JSON. A local review log keeps up to 100 review summaries accessible in the workstation.

The local service binds to loopback. Review records and compressed copies of source text are stored in the operating system’s local application-data directory, and leave that workstation only if the pharmacist exports a review. The log has no sign-in, encryption at rest or centralized backup. Use the approved hospital workstation and its existing account, storage and backup controls.

The drug-trial audit uses public RxNorm name and identifier fields. The project acknowledges NLM in the reader and does not imply endorsement. RxNorm is U.S.-focused, and the terminology provider cautions that its source vocabulary terms can have additional restrictions. The frozen ingredient list supplies reproducible subgroup matching, not a prescribing or formulary reference. [NLM RxNorm terms](https://www.nlm.nih.gov/research/umls/rxnorm/docs/termsofservice.html)

The import workflow currently requires a PMCID and machine-readable open JATS full text. It does not import paywalled articles or PDF files. Literature findings describe what the selected publication reports. They do not evaluate individual patients, recommend a treatment or replace a pharmacist’s source review.

## Reproduce the experiment

Use Python 3.12, Git and an internet connection for the first downloads. Python 3.14 cannot install the pinned packages. If `py -3.12` reports that no runtime matches, run `py install 3.12` first. On Windows, these commands create an isolated environment without requiring PowerShell script activation. On macOS or Linux, use `python3.12 -m venv .venv` and replace `.venv\Scripts\python` with `.venv/bin/python`. Run the commands from the repository root.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m outcomecheck.prepare
.venv\Scripts\python -m outcomecheck.train
.venv\Scripts\python -m outcomecheck.train_direction
.venv\Scripts\python -m outcomecheck.calibrate
.venv\Scripts\python -m outcomecheck.inference
.venv\Scripts\python -m outcomecheck.evaluate
.venv\Scripts\python -m outcomecheck.highlight
.venv\Scripts\python -m unittest discover -s tests -v
.venv\Scripts\python -m outcomecheck.demo
```

Training runs on CPU. Preparation pins the dataset revisions. Training verifies the SHA-256 of the downloaded vocabulary and pretrained weights. This repository includes the fitted checkpoints, prompt and pair rosters, reference offsets, evaluation predictions, exclusion logs and reports. Preparation downloads the pinned source data and regenerates the prepared files. Original trial reports are fetched on demand and are not bundled. EBM-NLP's upstream release has no separate corpus license file; the preparation command downloads its archive locally, and the prepared abstract text is excluded from Git and the ZIP. Restart the reader after preparation or retraining to refresh its in-memory catalogue and model.

| Output | Contents |
|---|---|
| `data/prepared/runtime/` | Trial metadata and original intervention–comparator–outcome questions. Full-text articles are cached locally on demand. |
| `data/prepared/gold/` | Offline scoring references and verified evidence offsets, with the end index exclusive. Training reads only the training references. |
| `data/prepared/pairs/` and `audit/` | Matched prompt IDs, subgroup identification, exclusions and their reasons. |
| `data/prepared/ebm/` | Generated locally from the pinned EBM-NLP archive; excluded from Git because the upstream corpus release has no separate license file. |
| `artifacts/models/` | Fitted baseline, supervised biomedical encoder, arm-masked direction reader, vocabulary, training fingerprints, validation-calibrated verification thresholds and abstract highlighter. |
| `ml_pipeline/` | The direction reader's step-by-step development: notebooks, figures with explanations and the decision log in `PIPELINE.md`. Its working tables quote article text and stay local. |
| `artifacts/predictions/` | Predictions for each side of each validation and test pair, with checkpoint fingerprints and source offsets. Source sentences are fetched when needed, not copied into prediction logs. |
| `reports/` | Evaluation, scoring protocol, error analysis, data audit and abstract highlighting metrics. |

## What the agent learns

1. **Retrieve evidence.** Within the selected full report, BM25 ranks narrative sentences using the pharmacist’s two treatment arms and the requested outcome. Sentence offsets refer to the original Evidence Inference text.
2. **Establish a baseline.** The baseline cites the first BM25 candidate. A TF-IDF bigram representation and multinomial logistic regression classify its result. Supervision comes from the released human evidence selections and labels.
3. **Learn evidence selection and direction jointly.** A small convolutional biomedical encoder starts from 64-dimensional projections of BiomedBERT’s pretrained WordPiece embeddings. Training updates these embeddings and learns two heads, one for passage ranking and one for the three outcome classes. The ranker contrasts a human-selected passage against other retrieved sentences from the same real article. Effect labels are applied to human-supported examples. The architecture and checkpoint provenance are documented in the methods. [Model methods](reports/model-methods.md) · [BiomedBERT model and pretraining provenance](https://huggingface.co/microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext)
4. **Read the direction with the arms in view.** The encoder's effect head cannot tell which arm a sentence names first. A separate reader replaces each arm's distinctive words with placeholders, turns reported P values into significance tokens, and ties nearby words to the nearest arm, so "lower in the placebo group" and "lower with duloxetine" point opposite ways. A logistic regression over these features, averaged with the encoder head, reads the result of the cited sentence. [Development log](ml_pipeline/PIPELINE.md)
5. **Verify against calibrated thresholds.** The verifier checks that the cited sentence is a result naming the requested outcome rather than methods or the paired outcome. It then answers only when the predicted result's probability reaches a threshold fitted on validation labels for 90% label precision, set separately for null and directional findings. Otherwise the finding returns **needs pharmacist review**. Source prose remains available with original numeric context. The reader can also show original JATS rows with their group headings.
6. **Highlight abstract outcomes.** A separate token classifier learns outcome mentions from EBM-NLP’s human-annotated abstracts. It adds highlights to the abstract reader. Its test result is reported separately from trial-level evidence verification. [EBM-NLP publication](https://aclanthology.org/P18-1019/) · [Original dataset](https://github.com/bepnye/EBM-NLP)

## How to interpret the results

The primary endpoint is the fraction of all eligible pairs for which **both directions and both citations are correct**. It counts requests for review in the denominator. The evaluation reports native and matched-coverage results, the frequency of citations matching only the other outcome, BM25 evidence recall, and performance on identified drug trials. Questions and articles retain their original split. The scorer compares saved model predictions to human references only after the coverage decisions have been fixed. [Evidence Inference publication](https://aclanthology.org/2020.bionlp-1.13/) · [Original dataset and splits](https://github.com/jayded/evidence-inference)

Strict span overlap can miss valid alternative evidence. A sentence-level verifier can also associate a statistical result with the wrong outcome in a complex sentence. The identified drug subgroup depends on the published drug names that can be mapped. EBM-NLP auxiliary records are screened against held-out articles. Microsoft's earlier biomedical pretraining used PubMed and PMC, so prior exposure to a particular article during unsupervised pretraining cannot be ruled out. The system is a research prototype for inspecting reported findings, and its measured performance determines how much manual verification remains necessary.
