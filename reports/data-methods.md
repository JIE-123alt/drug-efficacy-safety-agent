# Corpus preparation and provenance

OutcomeCheck uses published full-text articles and the original intervention, comparator and outcome fields entered by human Evidence Inference annotators. Each retained finding has a verified class and at least one aligned human citation. EBM-NLP supplies token-level supervision for a separate abstract highlighter. The training-set duloxetine walkthrough uses existing prompts 10936 and 10941. [Evidence Inference study](https://aclanthology.org/N19-1371/) · [Evidence Inference 2.0 study](https://aclanthology.org/2020.bionlp-1.13/) · [EBM-NLP study](https://aclanthology.org/P18-1019/)

## Reproduce preparation

Run the command below at the repository root with Python and Git. Preparation uses the Python standard library, pins the Evidence Inference commit, checks for local changes in its annotations and verifies the EBM-NLP archive against its SHA-256. Use `--raw`, `--output` and `--reports` to select other directories.

```shell
python -m outcomecheck.prepare
```

The Evidence Inference release is commit `a661e8c14f973398380c8865cf2f27a535aaaf6d`. The inputs are the merged prompt and annotation CSVs, original UTF-8 article text, JATS XML front matter, the published quality caveats and the combined `{train,validation,test}_article_ids.txt` files. The authors describe three stages of human work covering prompt construction, annotation and verification. The pilot also included prompts written by a student researcher. [Pinned annotations and split files](https://github.com/jayded/evidence-inference/tree/a661e8c14f973398380c8865cf2f27a535aaaf6d/annotations) · [Annotation procedure](https://github.com/jayded/evidence-inference/blob/a661e8c14f973398380c8865cf2f27a535aaaf6d/README.annotation_process.md)

The EBM-NLP release is `ebm_nlp_2_00.tar.gz` from commit `43a4a1ea3f0a21cfb8820c040b843dfaf66192d0`, with SHA-256 `b7357503911ba9f708d04e24c1ab3fe9e0a79833910e53e2472ed21214a44e3f`. The highlighter uses aggregated binary outcome starting spans in the original training partition and the authors’ expert gold test partition. [EBM-NLP release and label definitions](https://github.com/bepnye/EBM-NLP/tree/43a4a1ea3f0a21cfb8820c040b843dfaf66192d0)

## Article splits and paired population

| Partition | Published article IDs | Articles with eligible prompts | Eligible prompts | Distinct paired prompts | Paired articles | Outcome pairs | Identified drug pairs | Articles with identified drug pairs | Unclassified pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 3,562 | 2,634 | 9,723 | 8,089 | 2,062 | 13,557 | 4,084 | 512 | 9,473 |
| Validation | 443 | 333 | 1,187 | 982 | 255 | 1,523 | 331 | 63 | 1,192 |
| Test | 449 | 330 | 1,187 | 975 | 252 | 1,607 | 295 | 58 | 1,312 |

All permitted unordered combinations of two original prompts within a paper use the same ordered intervention and comparator and distinct normalized outcome strings. Preparation folds case, Unicode presentation differences, dash variants, whitespace and trailing punctuation. Distinct wordings can still refer to related outcomes. Clinically adjudicating synonyms would require additional human review. One question can participate in several pairs, which motivates the article-level uncertainty analysis. [Evaluation protocol](protocol.md)

## Annotation and citation checks

1. Read the 12,865 prompt records and 24,686 annotation rows. Exclude 29 prompts from articles outside the published combined splits and the authors’ 82 incorrect, 15 questionable and 9 malformed prompts.
2. Require matching article IDs, an accepted label flag and agreement between the integer label code and the text. Count a maximum of one consistent vote per annotator, allowing multiple evidence selections by that annotator. Select a strict majority across annotators with accepted labels. Exclude 257 prompts without a valid independent vote and 21 without a strict majority.
3. Require the verifier’s reasoning flag and an exact textual anchor for the majority class. The release documentation describes inclusive ends, but 20,756 checked rows match the half-open slice directly. Test both conventions. Accept an additional 1,462 rows only when the complete quote can be aligned uniquely inside a bounded window after removing whitespace, with each boundary shifted by at most 32 characters. Preserve original Unicode character positions. Never infer a missing position by searching a whole article.
4. Exclude 355 prompts without an eligible span for the consensus class. In the annotation rows examined, 365 labels and 72 rationales lacked verification, 937 spans had missing or invalid boundaries, and 895 quotes failed local alignment. The row-level counts and prompt-level counts describe different units. Every retained span is stored as a half-open interval into the article read with UTF-8 and universal newline conversion.

The runtime prompt records contain only publication and prompt identifiers and the three human-written question fields. The original text is available to inference. The separate gold files contain the reference labels and character intervals used for supervision and offline evaluation. Missing evidence never supplies a negative class label. [Original offset and quality documentation](https://github.com/jayded/evidence-inference/blob/a661e8c14f973398380c8865cf2f27a535aaaf6d/annotations/README.md) · [Aggregate audit](data-audit.json) · [Exclusion ledger](../data/prepared/audit/exclusions.jsonl)

## Drug-trial subgroup

The prespecified subgroup identifies a named drug intervention within the human-written arm description. The preparation code matches bounded word sequences against FDA Orange Book active ingredients and active RxNorm ingredients with an ATC classification. It accepts international names supplied by RxClass. It requires an ingredient distinct from those identified in the comparator and removes ambiguous ingredients and contexts such as dietary supplementation, education, monitoring, withdrawal and drug-eluting devices. The exact patterns are in the preparation code. Each positive pair retains the matched ingredient and its available FDA application identifier or RxCUI and ATC code. [Preparation implementation](../outcomecheck/prepare.py) · [FDA ingredient definitions](https://www.fda.gov/drugs/drug-approvals-and-databases/orange-book-data-files) · [NLM terminology and term types](https://lhncbc.nlm.nih.gov/RxNav/APIs/api-Prescribable.getAllConceptsByTTY.html) · [RxClass ATC membership](https://lhncbc.nlm.nih.gov/RxNav/APIs/api-RxClass.getClassMembers.html)

“Identified drug” is an operational literature subgroup. Unclassified pairs include brand-only descriptions, classes, investigational products, ambiguous mentions and some dose comparisons of the same drug. The count is therefore incomplete. Pharmacist adjudication of those records and confirmation of human trial eligibility would be needed to estimate the total number of clinical drug trials. The terminology sources are used exclusively for subgroup accounting. [Frozen subgroup dictionaries](../resources) · [Paired test roster](../data/prepared/pairs/test.jsonl)

## Auxiliary overlap

Use the full set of 892 validation and test article IDs for screening before fitting the highlighter. JATS front matter supplies PubMed identifiers for 877. The NCBI PMC ID Converter resolved two of the remaining 15 to PMIDs and verified the DOI for all 15. The other 13 have no PMID in the recorded NCBI response. EBM-NLP identifies abstracts by PMID. Preparation compares available PMIDs plus normalized publication titles for all held-out articles. The overlap check removed EBM-NLP training PMIDs 20683712 and 24637941. [NCBI identifier crosswalk](../resources/pmc-held-out-idconv.json) · [Auxiliary exclusion ledger](../data/prepared/audit/auxiliary-exclusions.jsonl)

Every retained EBM-NLP token matches its original source characters in sequence, with only whitespace between tokens. The label count must equal the token count and each label must be binary. All 4,668 retained training abstracts and 190 expert test abstracts passed these checks. Training and test PMIDs are disjoint. These checks address supervised corpus overlap at publication level. Companion articles about the same trial and exposure during external unsupervised pretraining remain possible. [Machine-readable audit](data-audit.json)
