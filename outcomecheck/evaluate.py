"""Score saved, gold-blind two-outcome predictions on the official article splits."""

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path


MODES = ("baseline", "encoder", "verified")
SPLITS = ("train", "validation", "test")
LABELS = {"significantly increased", "significantly decreased", "no significant difference"}


def rows(path):
    with path.open(encoding="utf-8-sig") as source:
        return [json.loads(line) for line in source if line.strip()]


def label(value):
    value = str(value).strip().lower()
    if value not in LABELS:
        raise ValueError(f"Unrecognized result class: {value!r}")
    return value


def span(record):
    if not record or record.get("start") is None or record.get("end") is None:
        return None
    a, b = record["start"], record["end"]
    if type(a) is not int or type(b) is not int or not 0 <= a < b:
        raise ValueError(f"Invalid source offsets: {a!r}, {b!r}")
    return (a, b)


def matches(candidate, references, overlap_percent=50):
    if not candidate:
        return False
    a, b = candidate
    for c, d in references:
        intersection = max(0, min(b, d) - max(a, c))
        union = b - a + d - c - intersection
        if 100 * intersection >= overlap_percent * union:
            return True
    return False


@dataclass(frozen=True)
class Pair:
    pmcid: str
    left: str
    right: str
    drug_trial: bool | None

    def sides(self):
        return [(self.pmcid, self.left, self.right), (self.pmcid, self.right, self.left)]


def load_split(data, split):
    prompts = {}
    for row in rows(data / "runtime" / f"{split}.jsonl"):
        pid = str(row["prompt_id"])
        if pid in prompts:
            raise ValueError(f"Duplicate prompt in {split}: {pid}")
        prompts[pid] = row
    pairs, unique = [], set()
    for row in rows(data / "pairs" / f"{split}.jsonl"):
        left, right = map(str, row["prompt_ids"])
        pmcid = row["pmcid"]
        if left == right or any(prompts[p]["pmcid"] != pmcid for p in [left, right]):
            raise ValueError(f"Invalid pair: {row}")
        key = (pmcid, *sorted((left, right)))
        if key in unique or type(row["drug_trial"]) not in (bool, type(None)):
            raise ValueError(f"Duplicate pair or invalid drug-trial status: {row}")
        unique.add(key)
        pairs.append(Pair(pmcid, left, right, row["drug_trial"]))
    if not pairs:
        raise ValueError(f"No usable pairs in {split}")
    return prompts, pairs


def predictions(path, prompts, pairs):
    required = {side for pair in pairs for side in pair.sides()}
    results = {}
    for row in rows(path):
        pid, other = str(row["prompt_id"]), str(row["other_prompt_id"])
        pmcid = prompts[pid]["pmcid"]
        side = pmcid, pid, other
        if side in results or side not in required or row.get("pmcid", pmcid) != pmcid:
            raise ValueError(f"{path} has duplicate or unexpected prediction {side}")
        if type(row["review"]) is not bool:
            raise ValueError(f"{side} review must be boolean")
        if not row["review"]:
            label(row["label"])
            if not math.isfinite(row["confidence"]):
                raise ValueError(f"{side} needs a finite confidence")
        results[side] = row
    if missing := required - results.keys():
        raise ValueError(f"{path} misses {len(missing)} directed predictions, including {min(missing)}")
    return results


def rank(row, key):
    tie = hashlib.sha256("|".join(key).encode("utf8")).hexdigest()
    return float(row["confidence"]), tie


def ranked(results):
    return sorted((k for k, r in results.items() if not r["review"]),
                  key=lambda k: rank(results[k], k), reverse=True)


def operating_points(validation, test):
    # No reference classes, annotations or trial text are available to this function.
    vranks = {m: ranked(validation[m]) for m in MODES}
    tranks = {m: ranked(test[m]) for m in MODES}
    base = min(len(vranks[m]) for m in ("encoder", "verified"))
    target = Fraction(base, len(validation["encoder"]))
    capacity = min(len(tranks[m]) for m in ("encoder", "verified"))
    quota = min(int(target * len(test["encoder"])), capacity)
    selected = {"native": {}, "validation cutoff": {}, "matched": {}}
    cuts = {}
    for m in MODES:
        cut = None
        if base and vranks[m]:
            idx = min(base, len(vranks[m])) - 1
            key = vranks[m][idx]
            cut = rank(validation[m][key], key)
        # Keep all eligible cases when the target includes every validation answer.
        no_cut = base > 0 and len(vranks[m]) <= base and bool(vranks[m])
        cuts[m] = {"confidence": cut[0] if cut else None,
                   "tie": cut[1] if cut else None, "all_eligible": no_cut}
        selected["native"][m] = set(tranks[m])
        selected["validation cutoff"][m] = {
            k for k in tranks[m] if no_cut or (cut and rank(test[m][k], k) >= cut)}
        selected["matched"][m] = set(tranks[m][:quota])
    return selected, {"validation_target": float(target), "validation_directions": len(validation["encoder"]),
                      "test_quota": quota, "test_directions": len(test["encoder"]), "cutoffs": cuts}


@lru_cache(maxsize=12)
def article_text(data, pmcid):
    with (data / "runtime" / "articles" / f"{pmcid}.txt").open(encoding="utf-8", newline="") as stream:
        return stream.read()


def read_gold(data, prompts):
    gold = {}
    sizes = {pmcid: len(article_text(data, pmcid)) for pmcid in {p["pmcid"] for p in prompts.values()}}
    for row in rows(data / "gold" / "test.jsonl"):
        pid = str(row["prompt_id"])
        if pid in gold or row["pmcid"] != prompts[pid]["pmcid"]:
            raise ValueError(f"Invalid gold reference for {pid}")
        spans = tuple(span(s) for s in row["spans"])
        if not spans or any(s is None or s[1] > sizes[row["pmcid"]] for s in spans):
            raise ValueError(f"Gold lacks valid offsets for {pid}")
        gold[pid] = (label(row["label"]), spans)
    return gold, sizes


def validate_quotes(data, results):
    for (pmcid, pid, _), row in results.items():
        citation = row.get("citation") or {}
        offsets = span(citation)
        if offsets and "text" in citation:
            a, b = offsets
            if article_text(data, pmcid)[a:b] != citation["text"]:
                raise ValueError(f"Displayed citation text is not the anchored publication text for {pmcid}/{pid}")


@dataclass(frozen=True)
class Judgement:
    label_ok: bool
    evidence_ok: bool
    partner_only: bool
    retrieved: tuple
    depth: int


def judge(results, gold, sizes, overlap_percent=50):
    judgements = {}
    for key, pred in results.items():
        pmcid, pid, other = key
        reference, spans = gold[pid]
        target = span(pred.get("citation"))
        records = [pred.get("citation"), *pred["retrieved"]]
        if any(c and c.get("pmcid", pmcid) != pmcid for c in records):
            raise ValueError(f"Citation belongs to a different article for {key}")
        candidates = [span(c) for c in pred["retrieved"]]
        for s in [target, *candidates]:
            if s is not None and s[1] > sizes[pmcid]:
                raise ValueError(f"Out-of-bounds citation for {key}: {s}")
        supported = matches(target, spans, overlap_percent)
        judgements[key] = Judgement(
            not pred["review"] and label(pred["label"]) == reference,
            supported, not supported and matches(target, gold[other][1], overlap_percent),
            tuple(any(matches(c, spans, overlap_percent) for c in candidates[:k]) for k in (1, 5, 10)),
            len(candidates))
    return judgements


def summarize(pairs, allowed, judgements):
    counts = Counter(dict.fromkeys(("answered", "answered_label_correct", "answered_evidence_match",
                                     "partner_only", "both_answered", "both_correct", "recall_at_1",
                                     "recall_at_5", "recall_at_10", "maximum_depth"), 0))
    clusters = defaultdict(lambda: [0, 0])
    for pair in pairs:
        good, answered = [], []
        for key in pair.sides():
            j = judgements[key]
            issued = key in allowed
            answered.append(issued)
            good.append(issued and j.label_ok and j.evidence_ok)
            counts["answered"] += issued
            counts["answered_label_correct"] += issued and j.label_ok
            counts["answered_evidence_match"] += issued and j.evidence_ok
            counts["partner_only"] += issued and j.partner_only
            for i, k in enumerate((1, 5, 10)):
                counts[f"recall_at_{k}"] += j.retrieved[i]
            counts["maximum_depth"] = max(counts["maximum_depth"], j.depth)
        counts["both_correct"] += all(good)
        counts["both_answered"] += all(answered)
        clusters[pair.pmcid][0] += all(good)
        clusters[pair.pmcid][1] += 1
    counts["pairs"], counts["directions"] = len(pairs), 2 * len(pairs)
    counts["review"] = counts["directions"] - counts["answered"]
    return counts, clusters


def bootstrap_delta(first, second):
    if first.keys() != second.keys() or not first:
        raise ValueError("Bootstrap requires the same nonempty publication roster")
    by_article = []
    for article in sorted(first):
        a, n = first[article]
        b, m = second[article]
        if n != m:
            raise ValueError("The compared systems have different pair counts")
        by_article.append((a - b, n))
    rng = random.Random(20261129)
    samples = []
    for _ in range(2000):
        chosen = rng.choices(by_article, k=len(by_article))
        samples.append(sum(d for d, _ in chosen) / sum(n for _, n in chosen))
    samples.sort()
    return {"difference": sum(d for d, _ in by_article) / sum(n for _, n in by_article),
            "lower": samples[49], "upper": samples[1949], "replicates": len(samples),
            "articles": len(by_article)}


def census(prompts, pairs):
    statuses = defaultdict(set)
    for pair in pairs:
        statuses[pair.pmcid].add(pair.drug_trial)
    return {
        "eligible_prompts": len(prompts), "eligible_articles": len({p["pmcid"] for p in prompts.values()}),
        "paired_prompts": len({pid for p in pairs for pid in (p.left, p.right)}),
        "paired_articles": len(statuses), "pairs": len(pairs),
        "drug_articles": sum(True in v for v in statuses.values()),
        "drug_pairs": sum(p.drug_trial is True for p in pairs),
        "unknown_articles": sum(v == {None} for v in statuses.values()),
        "unknown_pairs": sum(p.drug_trial is None for p in pairs),
    }


def pct(n, d):
    return f"{n}/{d} ({100 * n / d:.1f}%)" if d else "0/0 (undefined)"


def excerpt(text, offsets):
    if offsets is None:
        return "no mapped source span"
    start, end = offsets
    words = text[start:end].replace("|", " ").split()
    return f"“{' '.join(words[:11])}{'…' if len(words) > 11 else ''}” (characters {start}–{end})"


def failure(j, issued):
    if not issued:
        return "Pharmacist review"
    if j.partner_only:
        return "Citation matches only the other outcome"
    if j.evidence_ok and not j.label_ok:
        return "Incorrect result despite matching evidence"
    if not j.evidence_ok and not j.retrieved[2]:
        return "No reference match among the first ten candidates"
    if not j.evidence_ok:
        return "Reference retrieved but citation misses the matched span"
    return "Correct finding and evidence"


def closest_reference(candidate, spans):
    if candidate is None:
        return spans[0]
    a, b = candidate
    def overlap(s):
        c, d = s
        n = max(0, min(b, d) - max(a, c))
        return n / (b - a + d - c - n)
    return max(spans, key=overlap)


def write_errors(out, data, prompts, gold, test, judgements, selected):
    lines = ["# Held-out error analysis", "",
             "The unit here is one requested outcome within a pair. The table uses each mode’s native decisions, before coverage matching. Counts include repeated prompts used with different partners. Classifications are based on the released human annotations.", "",
             "| Native outcome | Baseline | Encoder | Encoder + verification |", "|---|---:|---:|---:|"]
    counts, examples = {}, defaultdict(list)
    for mode in MODES:
        counts[mode] = Counter()
        for key, j in sorted(judgements[mode].items()):
            kind = failure(j, key in selected["native"][mode])
            counts[mode][kind] += 1
            examples[kind].append((mode, key))
    for kind in sorted(examples):
        lines.append("| " + " | ".join([kind, *(str(counts[m][kind]) for m in MODES)]) + " |")
    lines.extend(["", "## Verified system by reference class", "",
                  "Each cell counts a directed outcome in an eligible pair, using the native verification policy. "
                  "The review column remains separate from the three trial findings.", "",
                  "| Human finding | Increased | Decreased | No significant difference | Review |",
                  "|---|---:|---:|---:|---:|"])
    classes = ("significantly increased", "significantly decreased", "no significant difference")
    confusion = Counter()
    for (_, pid, _), pred in test["verified"].items():
        decision = "review" if pred["review"] else label(pred["label"])
        confusion[(gold[pid][0], decision)] += 1
    for finding in classes:
        lines.append("| " + " | ".join([finding, *(str(confusion[(finding, v)]) for v in (*classes, "review"))]) + " |")
    lines.extend(["", "## Examples from unseen publications", "",
                  "The examples below take one case per observed error type, preferring different publications and verified-mode predictions. Short source excerpts are accompanied by offsets into the dataset’s original plain text. The linked article provides the full context."])
    used = set()
    for kind, choices in sorted(examples.items()):
        if kind.startswith("Correct"):
            continue
        mode, key = min(choices, key=lambda v: (v[1][0] in used,
                                                ("verified", "encoder", "baseline").index(v[0]), v[1]))
        pmcid, pid, partner = key
        used.add(pmcid)
        p, pred = prompts[pid], test[mode][key]
        text = article_text(data, pmcid)
        j = judgements[mode][key]
        cited_span = span(pred.get("citation"))
        gold_span = closest_reference(cited_span, gold[pid][1])
        if pred["review"]:
            result = "needs pharmacist review"
        else:
            result = pred["label"]
        lines.extend(["", f"### {kind}", "",
                      f"**{pmcid} · prompts {pid} and {partner} · {mode}**", "",
                      f"The requested outcome was **{p['outcome']}** for {p['intervention']} compared with {p['comparator']}. The second question concerned **{prompts[partner]['outcome']}**.",
                      "", f"The human result was **{gold[pid][0]}**. The agent returned **{result}**.",
                      "", f"Reference evidence begins {excerpt(text, gold_span)}.",
                      "", f"The model citation was {excerpt(text, cited_span)}."])
        if j.partner_only:
            start, end = closest_reference(cited_span, gold[partner][1])
            lines.append(f"It matches the human span at characters {start}–{end} for **{prompts[partner]['outcome']}**.")
        if pred["review"] and pred.get("reason"):
            lines.extend(["", f"The recorded review reason was “{pred['reason']}”"])
        lines.extend(["", f"[Read the trial report](https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/)"])
    lines.extend(["", "## Interpretation", "",
                  "A retrieval miss can reflect a failed search or text boundaries that differ from the annotated span. A citation that overlaps only the partner’s annotation is a measurable wrong-outcome signal. A passage that overlaps neither annotation needs inspection to distinguish an unsupported claim from valid alternative evidence. The companion case review compares individual outputs with the publications. [Source-level case review](held-out-case-review.md)", ""])
    (out / "error-analysis.md").write_text("\n".join(lines), encoding="utf-8")


def metric_table(results):
    lines = [
        "| Mode | Both correct / all pairs | Answer coverage | Pair coverage | Both correct / fully answered pairs | Partner-only citations / answered | Reviews / all outcomes |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for mode, c in results.items():
        metrics = [("both_correct", "pairs"), ("answered", "directions"), ("both_answered", "pairs"),
                   ("both_correct", "both_answered"), ("partner_only", "answered"), ("review", "directions")]
        lines.append("| " + " | ".join([mode, *(pct(c[n], c[d]) for n, d in metrics)]) + " |")
    return lines


def write_report(out, result):
    counts = result["corpus"]
    all_runs = result["results"]["all"]
    delta = result["matched_article_bootstrap"]
    controls = result["coverage_controls"]
    difference = delta["difference"]
    if controls["test_quota"] == 0:
        headline = "Neither mode could be compared at positive matched answer coverage."
    elif difference == 0:
        headline = "The encoder modes tied on fully correct pairs at matched answer coverage."
    else:
        winner = "The encoder with verification" if difference > 0 else "The encoder without verification"
        headline = f"{winner} obtained the higher observed fully correct pair rate at matched answer coverage."
    lines = ["# OutcomeCheck held-out evaluation", "", f"**{headline}**", "",
             f"The verified-minus-unverified difference was **{difference * 100:+.2f} percentage points** "
             f"(article-cluster bootstrap 95% interval {delta['lower'] * 100:+.2f} to {delta['upper'] * 100:+.2f}). "
             f"The matched worklists each contained {controls['test_quota']} of {controls['test_directions']} outcome predictions."]
    if delta["lower"] <= 0 <= delta["upper"]:
        lines.append("The interval includes zero, so these articles do not establish a reliable advantage for either approach.")
    fitted = result["training"]
    lines.extend(["", "The learned system uses a " + fitted["architecture"] + ". "
                  + "Its initialization is " + fitted["initialization"] + ". "
                  + f"The two encoder modes share the same fitted weights (SHA-256 `{fitted['encoder_sha256']}`)."])
    lines.extend(["", "## Primary comparison on unseen articles", "",
                  "Both outcomes must have the correct direction and separately match human supporting evidence. Any review counts as a failed pair in the primary denominator. “Partner-only” denotes a citation that matches only the other selected outcome’s annotated evidence.",
                  "", *metric_table(all_runs["matched"]), "",
                  f"The target answer fraction from validation was {100 * controls['validation_target']:.2f}%. "
                  "The main comparison ranked test answers by confidence without using reference labels and preserved hard review decisions. The prospective and native results below show how this analytical coverage adjustment affects performance.", "",
                  "## Eligible data and pair counts", "",
                  "| Split | Eligible articles | Eligible prompts | Paired articles | Paired prompts | All pairs | Drug-trial articles | Drug-trial pairs | Unclassified articles | Unclassified pairs |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for split in SPLITS:
        keys = ["eligible_articles", "eligible_prompts", "paired_articles", "paired_prompts", "pairs",
                "drug_articles", "drug_pairs", "unknown_articles", "unknown_pairs"]
        lines.append("| " + " | ".join([split, *(str(counts[split][k]) for k in keys)]) + " |")
    lines.extend(["", "These are eligible counts after preparation. Drug-trial articles contain at least one pair whose intervention matched a drug ingredient in the preparation pipeline. This gives a conservative drug subgroup. An unclassified article contains only unclassified pairs. All eligible articles remain in the all-trial analysis. PMC4015540 appears only in training.", "",
                  "## Drug-trial subset at the same operating points", "",
                  *metric_table(result["results"]["drug"]["matched"]), "",
                  "## Operational outputs", "", "### Native predictions", "", *metric_table(all_runs["native"]),
                  "", "### Confidence cutoffs frozen on validation", "", *metric_table(all_runs["validation cutoff"]),
                  "", "## Evidence retrieval", "",
                  "Denominators include all requested outcomes in eligible test pairs. A hit requires at least 0.50 character intersection-over-union with any accepted human evidence span. Each column uses the first available candidates up to the stated rank. The hit rates describe the candidates logged by each mode, before selective answering.", "",
                  "| Mode | Recall@1 | Recall@5 | Recall@10 | Maximum logged depth |", "|---|---:|---:|---:|---:|"])
    for mode, c in all_runs["native"].items():
        lines.append("| " + " | ".join([mode, *(pct(c[f"recall_at_{k}"], c["directions"]) for k in (1, 5, 10)),
                                        str(c["maximum_depth"])]) + " |")
    policy = result["verification"]
    cuts = policy["thresholds"]
    fitted_groups = policy["validation"]["by_group"]

    def cut(group):
        return "never answered" if cuts[group] is None else f"{cuts[group]:.3f}"

    lines.extend(["", "## Verification policy", "",
                  "The verified mode cites the encoder's most relevant sentence only when the sentence is a result "
                  "that names the requested outcome rather than the paired outcome, and when the predicted class "
                  "probability, from the arm-masked direction reader averaged with the encoder's effect head, "
                  "reaches a threshold fitted on validation labels for at least "
                  f"{policy['target_label_precision_percent']}% label precision. The thresholds were {cut('null')} "
                  f"for no-significant-difference findings and {cut('directional')} for increased or decreased "
                  "findings. Test labels played no part in fitting them.", "",
                  "| Validation fit | Passed evidence checks | Answered | Label correct / answered |",
                  "|---|---:|---:|---:|"])
    for group, name in (("null", "No significant difference"), ("directional", "Increased or decreased")):
        g = fitted_groups[group]
        lines.append(f"| {name} | {g['passed_checks']} | {g['answered']} | {pct(g['label_correct'], g['answered'])} |")
    reasons = policy["test_review_reasons"]
    lines.extend(["", "| Test review reason | Directed outcomes |", "|---|---:|"])
    for reason, count in sorted(reasons.items(), key=lambda item: (-item[1], item[0])):
        lines.append(f"| {reason} | {count} |")
    lines.extend(["", "## Sensitivity to citation length", "",
                  "The following counts reuse the exact matched worklists and vary only the minimum character intersection-over-union against human evidence. A large change across thresholds indicates sensitivity to how sentences and spans were delimited.", "",
                  "| Minimum overlap | Baseline, both correct | Encoder, both correct | Verified, both correct |",
                  "|---|---:|---:|---:|"])
    for threshold, values in result["matched_evidence_sensitivity"].items():
        lines.append("| " + " | ".join([threshold, *(pct(values[m], counts["test"]["pairs"]) for m in MODES)]) + " |")
    lines.extend(["", "## Scope and audit", "",
                  "A reference miss can include an alternative valid source span. The evaluation measures agreement with the validated Evidence Inference annotations. It does not establish clinical readiness, causal effects beyond the cited trials, or generalization to patient-specific prescribing. The bootstrap conditions on these models and operating points. Publication-level sampling preserves dependence between questions sharing a report.",
                  "", "The machine-readable result includes artifact fingerprints, coverage cutoffs and count denominators. The linked analysis shows actual errors from the held-out reports. [Scoring protocol](protocol.md) · [Error analysis](error-analysis.md) · [Raw counts and fingerprints](evaluation.json)", ""])
    (out / "evaluation.md").write_text("\n".join(lines), encoding="utf-8")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/prepared"))
    p.add_argument("--predictions", type=Path, default=Path("artifacts/predictions"))
    p.add_argument("--training-manifest", type=Path, default=Path("artifacts/models/training.json"))
    p.add_argument("--verification", type=Path, default=Path("artifacts/models/verification.json"))
    p.add_argument("--direction-manifest", type=Path, default=Path("artifacts/models/direction.json"))
    p.add_argument("--out", type=Path, default=Path("reports"))
    args = p.parse_args()
    data, pred_dir, out = args.data, args.predictions, args.out
    roster = {s: load_split(data, s) for s in SPLITS}
    articles = {s: {r["pmcid"] for r in roster[s][0].values()} for s in SPLITS}
    if ("PMC4015540" not in articles["train"]
            or any(articles[a] & articles[b] for a, b in (("train", "validation"),
                                                          ("train", "test"), ("validation", "test")))):
        raise ValueError("Article split isolation or walkthrough assignment failed")
    files = []
    outputs = {}
    for split in ("validation", "test"):
        outputs[split] = {}
        for mode in MODES:
            path = pred_dir / f"{split}.{mode}.jsonl"
            outputs[split][mode] = predictions(path, *roster[split])
            files.append(path)
    hashes = {row.get("checkpoint_sha256") for split in outputs.values() for m in ("encoder", "verified")
              for row in split[m].values()}
    if len(hashes) != 1 or not re.fullmatch(r"[0-9a-f]{64}", str(next(iter(hashes)))):
        raise ValueError("All ablation rows must identify the same trained encoder checkpoint by SHA-256")
    fitted = json.loads(args.training_manifest.read_text(encoding="utf-8"))
    baseline_hashes = {r.get("checkpoint_sha256") for split in outputs.values() for r in split["baseline"].values()}
    if (fitted["encoder_sha256"] not in hashes or fitted.get("train_split_only") is not True
            or baseline_hashes != {fitted["baseline_sha256"]}
            or fitted["train_gold_sha256"] != sha256(data / "gold" / "train.jsonl")
            or fitted["train_questions_sha256"] != sha256(data / "runtime" / "train.jsonl")):
        raise ValueError("Prediction checkpoint and prepared training data must match the fitted model manifest")
    verification = json.loads(args.verification.read_text(encoding="utf-8"))
    if (verification.get("encoder_sha256") != fitted["encoder_sha256"]
            or verification.get("validation_gold_sha256") != sha256(data / "gold" / "validation.jsonl")):
        raise ValueError("Verification thresholds must be calibrated on this validation split for the fitted encoder")
    direction = json.loads(args.direction_manifest.read_text(encoding="utf-8"))
    reader_hashes = {r.get("direction_sha256") for split in outputs.values() for r in split["verified"].values()}
    if (reader_hashes != {direction["direction_sha256"]}
            or verification.get("direction_sha256") != direction["direction_sha256"]
            or direction.get("train_split_only") is not True
            or direction["train_gold_sha256"] != sha256(data / "gold" / "train.jsonl")
            or direction["train_questions_sha256"] != sha256(data / "runtime" / "train.jsonl")):
        raise ValueError("Verified predictions, thresholds and the training-only direction reader must match")
    files.extend([args.training_manifest, args.verification, args.direction_manifest])
    test = outputs["test"]
    selected, controls = operating_points(outputs["validation"], test)
    # Freeze all selections before opening any held-out annotations.
    prompts, pairs = roster["test"]
    for records in test.values():
        validate_quotes(data, records)
    gold, sizes = read_gold(data, prompts)
    judged = {m: judge(test[m], gold, sizes) for m in MODES}
    metrics = defaultdict(dict)
    matched = {}
    for cohort, cohort_pairs in (("all", pairs), ("drug", [p for p in pairs if p.drug_trial is True])):
        for operating, systems in selected.items():
            scores = {}
            for mode, keys in systems.items():
                score, clusters = summarize(cohort_pairs, keys, judged[mode])
                scores[mode] = dict(score)
                if cohort == "all" and operating == "matched":
                    matched[mode] = clusters
            metrics[cohort][operating] = scores
    for split in SPLITS:
        files.extend([data / "pairs" / f"{split}.jsonl", data / "runtime" / f"{split}.jsonl"])
    files.append(data / "gold" / "test.jsonl")
    code_dir = Path(__file__).parent
    code_files = ("prepare.py", "train.py", "encoder.py", "retrieval.py", "verify.py", "calibrate.py",
                  "direction.py", "train_direction.py", "inference.py", "evaluate.py")
    policy = {key: verification[key] for key in ("thresholds", "target_label_precision_percent",
                                                 "minimum_answers", "validation")}
    policy["test_review_reasons"] = dict(Counter(p["reason"] for p in test["verified"].values() if p["review"]))
    sensitivity = {}
    for threshold in (25, 50, 75):
        sensitivity[str(threshold / 100)] = {}
        for m in MODES:
            js = judged[m] if threshold == 50 else judge(test[m], gold, sizes, threshold)
            score, _ = summarize(pairs, selected["matched"][m], js)
            sensitivity[str(threshold / 100)][m] = score["both_correct"]
    result = {"corpus": {s: census(*roster[s]) for s in SPLITS}, "results": metrics,
              "coverage_controls": controls, "matched_article_bootstrap": bootstrap_delta(matched["verified"], matched["encoder"]),
              "matched_evidence_sensitivity": sensitivity, "matched_correct_and_total_by_article": matched,
              "verification": policy, "training": fitted, "direction_reader": direction,
              "code_sha256": {s: sha256(code_dir / s) for s in code_files},
              "sha256": {f.as_posix(): sha256(f) for f in files}}
    out.mkdir(parents=True, exist_ok=True)
    write_errors(out, data, prompts, gold, test, judged, selected)
    write_report(out, result)
    (out / "evaluation.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Scored {len(pairs)} held-out pairs from {len(matched['verified'])} articles. Results: {out}")


if __name__ == "__main__":
    main()
