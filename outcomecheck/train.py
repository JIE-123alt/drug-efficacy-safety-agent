"""Fit from the authors' training split. Neither validation nor test gold is opened."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from .encoder import (BiomedicalEncoder, LABELS, REVISION, TEXT_LENGTH, TokenBatcher,
                      UPSTREAM, digest, initialize_vectors, prepare_weights)
from .retrieval import ArticleIndex, baseline_text, features


def jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def intersection(a, b, span):
    return max(0, min(b,span["end"]) - max(a,span["start"]))


def examples(root, batcher, seed):
    runtime = root / "runtime"
    questions = defaultdict(list)
    for q in jsonl(runtime/"train.jsonl"):
        questions[q["pmcid"]].append(q)
    gold = {g["prompt_id"]:g for g in jsonl(root/"gold"/"train.jsonl")}
    info = Counter()
    fields, tokens, numeric, targets = [], [], [], []
    baseline_documents, baseline_labels = [], []
    rng = random.Random(seed)
    for pmcid, prompts in sorted(questions.items()):
        article = (runtime/"articles"/f"{pmcid}.txt").read_bytes().decode("utf-8")
        index = ArticleIndex(article)
        for q in prompts:
            info["train_prompts"] += 1
            g = gold.get(q["prompt_id"])
            if g is None or g["label"] not in LABELS or not g["spans"]:
                info["no_classifiable_annotation"] += 1
                continue
            spans = g["spans"]
            for span in {(s["start"],s["end"]) for s in spans}:
                baseline_documents.append(baseline_text(q,article[span[0]:span[1]]))
                baseline_labels.append(g["label"])
            # Supervise passage retrieval only where a sentence can be aligned to a
            # human selection. Other real sentences are contrastive candidates,
            # never annotated effect examples or fabricated questions.
            annotated = []
            unmarked = set()
            for i, p in enumerate(index.passages):
                shared = [intersection(p.start,p.end,s) for s in spans]
                if not any(shared):
                    unmarked.add(i)
                    continue
                score = max(n/(p.end-p.start+s["end"]-s["start"]-n) for n,s in zip(shared,spans))
                if score >= 0.25:
                    annotated.append((score, i))
            if not annotated:
                info["no_alignable_narrative_sentence"] += 1
                continue
            choices = [i for i in index.rank(q,n=20) if i in unmarked]
            if len(choices) < 3:
                choices.extend(sorted(unmarked-set(choices)))
            if len(choices) < 3:
                info["insufficient_distinct_candidates"] += 1
                continue
            # Each row has one human-selected span and three competing sentences.
            # Choose the strongest lexical distractor and two others from retrieval.
            selected = [max(annotated)[1], choices[0], *rng.sample(choices[1:],2)]
            fields.append(batcher.fields(q))
            tokens.append([batcher.ids(index.passages[i].text,TEXT_LENGTH) for i in selected])
            numeric.append([features(q,index.passages[i]) for i in selected])
            targets.append(LABELS.index(g["label"]))
            info["supervised_prompts"] += 1
    info["baseline_human_spans"] = len(baseline_labels)
    return ((torch.tensor(fields),torch.tensor(tokens),torch.tensor(numeric),torch.tensor(targets)),
            baseline_documents, baseline_labels, dict(info))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--pretrained", type=Path, default=Path("artifacts/pretrained/biomedbert"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("epochs, threads and batch size must be positive")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    weights = prepare_weights(args.pretrained)
    shutil.copyfile(weights/"vocab.txt",args.output/"vocab.txt")
    batcher = TokenBatcher(args.output/"vocab.txt")
    print("Collecting supervised examples from training reports.", flush=True)
    data, docs, labels, stats = examples(args.data, batcher, args.seed)
    print(stats, flush=True)
    if set(labels) != set(LABELS) or not data[-1].numel():
        raise ValueError("Insufficient valid human supervision for all three classes")
    baseline = make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),
                             LogisticRegression(C=3.0,max_iter=500,random_state=args.seed))
    with threadpool_limits(limits=args.threads):
        baseline.fit(docs,labels)
    joblib.dump(baseline,args.output/"baseline.joblib",compress=3)
    vectors = initialize_vectors(weights)
    model = BiomedicalEncoder(len(vectors))
    with torch.no_grad():
        model.embeddings.weight.copy_(vectors)
    optimizer = torch.optim.AdamW([
        {"params":model.embeddings.parameters(),"lr":0.0002},
        {"params":[p for k,p in model.named_parameters() if not k.startswith("embeddings.")],"lr":0.001},
    ])
    fields, tokens, numeric, targets = data
    losses = []
    for epoch in range(args.epochs):
        loss_sum = 0.0
        for ids in torch.randperm(len(targets)).split(args.batch_size):
            f = fields[ids].repeat_interleave(4,dim=0)
            passage = tokens[ids].flatten(0,1)
            numerical = numeric[ids].flatten(0,1)
            relevance, effect = model(f,passage,numerical)
            relevance = relevance.reshape(-1,4)
            classification = F.cross_entropy(effect[::4],targets[ids])
            ranking = F.cross_entropy(relevance,torch.zeros_like(ids))
            loss = classification + ranking
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.0)
            optimizer.step()
            loss_sum += loss.item() * len(ids)
        losses.append(loss_sum/len(targets))
        print(f"Epoch {epoch+1}/{args.epochs} loss {losses[-1]:.4f}",flush=True)
    torch.save(model.state_dict(),args.output/"encoder.pt")
    manifest = {
        "architecture":"64-dimensional supervised convolutional encoder with outcome-conditioned pooling and two heads",
        "initialization":f"WordPiece embedding PCA from {UPSTREAM}@{REVISION}",
        "labels":list(LABELS), "seed":args.seed,"batch_size":args.batch_size,"epochs":args.epochs,
        "train_split_only":True,"final_train_losses":losses,"counts":stats,
        "train_questions_sha256":digest(args.data/"runtime"/"train.jsonl"),
        "train_gold_sha256":digest(args.data/"gold"/"train.jsonl"),
        "encoder_sha256":digest(args.output/"encoder.pt"),"baseline_sha256":digest(args.output/"baseline.joblib"),
    }
    (args.output/"training.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
