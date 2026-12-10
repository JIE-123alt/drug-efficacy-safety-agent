# Manual review of selected held-out cases

> These cases come from the first verification policy's held-out predictions (commit f1fd45e and earlier). Both December 2026 revisions, the calibrated policy and the direction reader, regenerated the predictions, so the current [error report](error-analysis.md) highlights different examples. The observations about exact-span scoring still apply.

This companion reading checks the five examples highlighted in the error report against their article-level test sources. It asks what the prediction actually says and whether the annotation-match label is a clinically sensible description of it. These are illustrative cases and do not alter the numerical evaluation.

## A passage can report both time points

In PMC3137438, the prompt asks about microleakage after three months and the paired prompt asks about the one-week result. The selected sentence describes both evaluation periods and reports no significant difference for both groups. The released human span for the cited prediction is associated with the one-week question. Therefore the evaluator records an overlap with the partner annotation, even though the sentence itself explicitly includes the three-month assessment. This is a false positive for an interpretation of “wrong outcome” as “does not mention the requested outcome.” The partner-only metric is an exact human-span overlap proxy. It must be read with source context.

## One sentence groups two measurements

In PMC3329820, the same results sentence names post-breakfast plasma glucose and insulin and reports that both were lower with daily exercise. The agent cites this outcome-matched sentence but predicts an increase for glucose. This is a true direction error despite matching evidence. It demonstrates that finding the right sentence does not guarantee the predicted class is correct.

## A summary match misses the annotated results span

In PMC4336131, the human annotation points to a sentence in the article body reporting no difference in the quantity of enteral nutrition. The agent selects a result in the abstract summarizing the portions provided and the quantity of gastric discharge. That sentence is semantically relevant, but its boundary does not reach the release's annotated character span. The automated evidence score treats it as a miss. This can be either a valid alternative summary or a less specific citation, so it needs a human decision.

## Review can catch a real support failure

In PMC1434781, the selected result is the mean size of the posterior capsulorhexis after trypan blue dye compared with no dye. The agent declines to answer because its candidate sentences do not establish the treatment arms. The body table contains measurements by group, so a pharmacist can inspect the original table and confirm whether it supports the comparison. The review path avoids converting a treatment-arm uncertainty into an answer.

## Similar wording can combine different endpoints

In PMC1713262, the agent selects an abstract sentence that summarizes clinical failure and parasitological failure together. The requested question concerns prevalence of patients positive for asexual blood-stage parasites. The body reports a time-specific prevalence result with its own comparison and test. The annotation-span metric does not credit the broader abstract summary as support for that more specific endpoint. A pharmacist should confirm the body result and its time point before signing the brief.

## What these cases show

Exact-span scoring is reproducible and catches clear mismatches. It can also count a passage as wrong-outcome evidence when the passage covers both paired outcomes, or count a relevant summary as a retrieval miss when its wording differs from the marked span. Result direction and treatment-arm specificity remain separate failure modes. The pharmacist review screen records corrections against the exact article text. These case observations do not override the aggregate held-out scores in [the evaluation report](evaluation.md).

## Original articles

- [PMC3137438](https://pmc.ncbi.nlm.nih.gov/articles/PMC3137438/)
- [PMC3329820](https://pmc.ncbi.nlm.nih.gov/articles/PMC3329820/)
- [PMC4336131](https://pmc.ncbi.nlm.nih.gov/articles/PMC4336131/)
- [PMC1434781](https://pmc.ncbi.nlm.nih.gov/articles/PMC1434781/)
- [PMC1713262](https://pmc.ncbi.nlm.nih.gov/articles/PMC1713262/)
