"""Fit the arm-masked direction reader from the authors' training split. Validation and test gold are never opened.

The defaults are the configuration chosen in ml_pipeline/03_model.py by article-grouped
cross-validation on the training split (C=3, outcome words kept, annotated spans plus their covering
sentences, no arm swap), and the validation rule fixed before training chose to average the reader's
probabilities with the encoder's effect head at inference.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from .direction import DIRECTION, arms_with_short_forms, masked, outcome_words, text_pipeline, with_swaps
from .encoder import LABELS, digest
from .retrieval import split_report

MANIFEST = "direction.json"
SENTENCE_OVERLAP = 0.25


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def overlap(a, b, c, d):
    """Character intersection-over-union of [a, b) and [c, d)."""
    shared = max(0, min(b, d) - max(a, c))
    return shared / (b - a + d - c - shared)


def training_rows(data):
    """One row per distinct annotated span, plus the narrative sentence that best covers the annotation
    when it differs from every span, because the app reads whole sentences."""
    gold = {str(g["prompt_id"]): g for g in jsonl(data / "gold" / "train.jsonl")}
    by_article = {}
    for q in jsonl(data / "runtime" / "train.jsonl"):
        by_article.setdefault(q["pmcid"], []).append(q)
    rows = []
    for pmcid in sorted(by_article):
        article = (data / "runtime" / "articles" / f"{pmcid}.txt").read_bytes().decode("utf-8")
        passages = split_report(article)
        for q in by_article[pmcid]:
            g = gold.get(str(q["prompt_id"]))
            if g is None or g["label"] not in LABELS or not g["spans"]:
                continue
            arms = arms_with_short_forms(q, article)
            base = {"pmcid": pmcid, "prompt_id": str(q["prompt_id"]), "label": g["label"],
                    "arms": arms, "outcome": outcome_words(q, arms)}
            spans = sorted({(s["start"], s["end"]) for s in g["spans"]})
            texts = {article[a:b] for a, b in spans}
            rows.extend({**base, "source": "span", "text": article[a:b]} for a, b in spans)
            score, best = max(((max(overlap(p.start, p.end, a, b) for a, b in spans), p) for p in passages),
                              key=lambda item: item[0], default=(0.0, None))
            if score >= SENTENCE_OVERLAP and best.text not in texts:
                rows.append({**base, "source": "sentence", "text": best.text})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--c", type=float, default=3.0)
    parser.add_argument("--mask-outcome", action="store_true")
    parser.add_argument("--spans-only", action="store_true")
    parser.add_argument("--swap", action="store_true")
    parser.add_argument("--no-encoder-average", action="store_true")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    config = {"c": args.c, "mask_outcome": args.mask_outcome,
              "training_text": "spans" if args.spans_only else "spans+sentences",
              "swap": args.swap, "average_with_encoder": not args.no_encoder_average}
    rows = training_rows(args.data)
    if args.spans_only:
        rows = [r for r in rows if r["source"] == "span"]
    per_prompt = Counter(r["prompt_id"] for r in rows)
    texts = [masked(r["text"], r["arms"], r["outcome"] if args.mask_outcome else None) for r in rows]
    labels = [r["label"] for r in rows]
    weights = [1.0 / per_prompt[r["prompt_id"]] for r in rows]
    if args.swap:
        texts, labels, weights = with_swaps(texts, labels, weights)
    if set(labels) != set(LABELS):
        raise ValueError("Training rows must cover all three result classes")
    model = text_pipeline(args.c, args.seed)
    with threadpool_limits(limits=args.threads):
        model.fit(texts, labels, logisticregression__sample_weight=np.asarray(weights))
    args.output.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "config": config}, args.output / DIRECTION, compress=3)
    manifest = {
        "model": "logistic regression on TF-IDF of arm-masked, arm-anchored passage features",
        "config": config, "labels": list(LABELS), "train_split_only": True,
        "counts": {"rows": len(texts), "prompts": len(per_prompt), "articles": len({r["pmcid"] for r in rows}),
                   "by_source": dict(Counter(r["source"] for r in rows)),
                   "vocabulary": len(model[0].vocabulary_)},
        "train_questions_sha256": digest(args.data / "runtime" / "train.jsonl"),
        "train_gold_sha256": digest(args.data / "gold" / "train.jsonl"),
        "direction_sha256": digest(args.output / DIRECTION),
    }
    (args.output / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("config", "counts", "direction_sha256")}, indent=2))


if __name__ == "__main__":
    main()
