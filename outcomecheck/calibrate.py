"""Fit the verified mode's answer thresholds on the validation split. Test labels are never opened.

For each finding group (null, directional), rank validation answers that pass the evidence checks
by the predicted class probability (from the direction reader when artifacts/models/direction.joblib exists). The threshold is the lowest probability at which the ranked
answers still reach the target label precision, counting at least --minimum answers.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .encoder import digest
from .evaluate import load_split, rows
from .inference import VERIFICATION, TrialAgent, read_publication
from .verify import GROUPS, check, finding_group


def fit(scored, target_percent, minimum):
    """scored: (group, probability, label_correct) triples. Returns a probability cut per group,
    or None when no cut reaches the target. Ties are kept together because they are answered together."""
    thresholds = {}
    for group in GROUPS:
        ranked = sorted(((p, ok) for g, p, ok in scored if g == group), key=lambda item: -item[0])
        correct, cut = 0, None
        for k, (probability, ok) in enumerate(ranked, 1):
            correct += ok
            tie_continues = k < len(ranked) and ranked[k][0] == probability
            if not tie_continues and k >= minimum and 100 * correct >= target_percent * k:
                cut = probability
        thresholds[group] = cut
    return thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--models", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--target-percent", type=int, default=90)
    parser.add_argument("--minimum", type=int, default=20)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if not 50 <= args.target_percent <= 100 or args.minimum < 1:
        parser.error("target must be 50-100 percent and minimum positive")
    prompts, pairs = load_split(args.data, "validation")
    gold = {str(r["prompt_id"]): r["label"] for r in rows(args.data / "gold" / "validation.jsonl")}
    agent = TrialAgent(args.models, args.threads)
    by_article = defaultdict(list)
    for pair in pairs:
        by_article[pair.pmcid].append(pair)
    scored, outcomes = [], {"directions": 0, "no_candidate": 0, "failed_checks": 0}
    for pmcid, article_pairs in sorted(by_article.items()):
        agent._select(read_publication(args.data / "runtime" / "articles" / f"{pmcid}.txt"))
        for pair in article_pairs:
            for _, pid, other in pair.sides():
                outcomes["directions"] += 1
                choice = agent.first_choice(prompts[pid])
                if choice is None:
                    outcomes["no_candidate"] += 1
                    continue
                chosen, label, probability = choice
                if not check(prompts[pid], prompts[other], agent.index.passages[chosen])[0]:
                    outcomes["failed_checks"] += 1
                    continue
                scored.append((finding_group(label), probability, label == gold[pid]))
    thresholds = fit(scored, args.target_percent, args.minimum)
    answered = {}
    for group in GROUPS:
        cut = thresholds[group]
        chosen = [ok for g, p, ok in scored if g == group and cut is not None and p >= cut]
        answered[group] = {"passed_checks": sum(g == group for g, _, _ in scored),
                           "answered": len(chosen), "label_correct": sum(chosen)}
    reader = "the arm-masked direction reader" if agent.direction is not None else "the encoder's effect head"
    manifest = {
        "policy": "Cite the encoder's most relevant sentence only if it passes the evidence checks and the "
                  f"predicted class probability from {reader} reaches the threshold for its finding group.",
        "score": "predicted class probability", "target_label_precision_percent": args.target_percent,
        "minimum_answers": args.minimum, "thresholds": thresholds,
        "validation": {**outcomes, "by_group": answered},
        "encoder_sha256": agent.hashes["encoder"],
        "direction_sha256": agent.hashes["direction"],
        "validation_questions_sha256": digest(args.data / "runtime" / "validation.jsonl"),
        "validation_gold_sha256": digest(args.data / "gold" / "validation.jsonl"),
    }
    path = args.models / VERIFICATION
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"thresholds": thresholds, "validation": manifest["validation"]}, indent=2))


if __name__ == "__main__":
    main()
