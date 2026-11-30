"""Train an abstract outcome-span tagger on human EBM-NLP token annotations."""

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import SGDClassifier


TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
MODEL = Path("artifacts/models/abstract-outcomes.joblib")
FEATURES = FeatureHasher(n_features=2**18, input_type="string", alternate_sign=False)


def token_features(tokens):
    words = ["<s>", *(s.casefold() for s in tokens), "</s>"]
    for i, original in enumerate(tokens, start=1):
        word, prev, nxt = words[i], words[i-1], words[i+1]
        yield [f"w={word}", f"prev={prev}", f"next={nxt}", f"left={prev}_{word}",
               f"right={word}_{nxt}", f"pre={word[:3]}", f"end={word[-3:]}",
               f"num={original.isnumeric()}", f"upper={original.isupper()}"]


def batches(path, size=32):
    tokens, labels, count = [], [], 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if len(row["tokens"]) != len(row["labels"]):
                raise ValueError(f"Unaligned EBM-NLP tokens for {row['pmid']}")
            tokens.extend(token_features(row["tokens"]))
            labels.extend(int(x) for x in row["labels"])
            count += 1
            if count == size:
                yield FEATURES.transform(tokens), np.asarray(labels, dtype=np.int8)
                tokens, labels, count = [], [], 0
        if count:
            yield FEATURES.transform(tokens), np.asarray(labels, dtype=np.int8)


def train(data, output):
    model = SGDClassifier(loss="log_loss", alpha=0.00001, random_state=41, average=True)
    for _ in range(2):
        for x, y in batches(data / "train.jsonl"):
            model.partial_fit(x, y, classes=[0, 1])
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output, compress=3)
    counts = np.zeros(3, dtype=np.int64)
    for x, y in batches(data / "test.jsonl"):
        pred = model.predict(x)
        counts += [np.sum((pred == 1) & (y == 1)), np.sum((pred == 1) & (y == 0)),
                   np.sum((pred == 0) & (y == 1))]
    tp, fp, fn = map(int, counts)
    report = {"task": "EBM-NLP abstract outcome token detection", "tp": tp, "fp": fp, "fn": fn,
              "precision": tp / max(1, tp+fp), "recall": tp / max(1, tp+fn),
              "f1": 2*tp / max(1, 2*tp+fp+fn), "seed": 41, "epochs": 2}
    Path("reports").mkdir(exist_ok=True)
    Path("reports/abstract-highlighting.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report))


def spans(text, model):
    matches = list(TOKEN.finditer(text))
    if not matches:
        return []
    prediction = model.predict(FEATURES.transform(token_features([m.group() for m in matches])))
    result = []
    for match, positive in zip(matches, prediction):
        if positive:
            if result and not text[result[-1][1]:match.start()].strip():
                result[-1][1] = match.end()
            else:
                result.append([match.start(), match.end()])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/prepared/ebm"))
    parser.add_argument("--output", type=Path, default=MODEL)
    args = parser.parse_args()
    train(args.data, args.output)
