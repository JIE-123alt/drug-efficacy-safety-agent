"""Run the agent on publication text and question fields. Evaluation gold is inaccessible to this API."""
from __future__ import annotations

import argparse
import json
import math
import re
import time
import unicodedata
from pathlib import Path

import joblib
import torch

from .direction import DIRECTION, DirectionReader
from .encoder import BiomedicalEncoder, LABELS, TEXT_LENGTH, TokenBatcher, digest
from .retrieval import ArticleIndex, baseline_text, features, query_weights
from .verify import GROUPS, check, checks, finding_group


TOP_K = 10
MODES = ("baseline","encoder","verified")
VERIFICATION = "verification.json"


def source(p):
    return {"start":p.start,"end":p.end,"text":p.text,"section":p.section}


def arm_key(value):
    value = unicodedata.normalize("NFKC",value).casefold()
    return " ".join(re.sub("[‐‑‒–—]","-",value).split()).strip(" .")


def read_rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def public_prediction(row):
    """Persist offsets for evaluation without copying copyrighted source sentences."""
    saved = {**row, "retrieved": row["retrieved"]}
    if row.get("citation"):
        saved["citation"] = {k: value for k, value in row["citation"].items() if k != "text"}
    return saved


def read_publication(path):
    for attempt in range(5):
        try:
            return path.read_bytes().decode("utf-8")
        except PermissionError:
            if attempt == 4:
                raise
            # A OneDrive files-on-demand reparse point can be briefly locked.
            time.sleep(0.5 * 2**attempt)


class TrialAgent:
    def __init__(self, models="artifacts/models",threads=2):
        models = Path(models)
        torch.set_num_threads(threads)
        self.batcher = TokenBatcher(models/"vocab.txt")
        self.encoder = BiomedicalEncoder(self.batcher.tokenizer.get_vocab_size())
        self.encoder.load_state_dict(torch.load(models/"encoder.pt",map_location="cpu",weights_only=True))
        self.encoder.eval()
        self.baseline = joblib.load(models/"baseline.joblib")
        self.hashes = {"baseline":digest(models/"baseline.joblib"),"encoder":digest(models/"encoder.pt")}
        # The verified mode reads the cited sentence's direction with the arm-masked reader.
        self.direction = None
        self.hashes["direction"] = None
        if (models/DIRECTION).is_file():
            self.direction = DirectionReader(models/DIRECTION)
            self.hashes["direction"] = digest(models/DIRECTION)
        self.verification_path = models/VERIFICATION
        self.verification = None
        if self.verification_path.is_file():
            self.verification = json.loads(self.verification_path.read_text(encoding="utf-8"))
        self.previous_text = None
        self.index = None
        self.questions = {}

    def thresholds(self):
        """Answer thresholds fitted on validation for this exact encoder and direction reader."""
        if (self.verification is None or self.verification.get("encoder_sha256") != self.hashes["encoder"]
                or self.verification.get("direction_sha256") != self.hashes["direction"]):
            raise FileNotFoundError(f"{self.verification_path} is missing or belongs to another encoder or "
                                    "direction reader. Run python -m outcomecheck.calibrate first.")
        thresholds = self.verification["thresholds"]
        if set(thresholds) != set(GROUPS):
            raise ValueError(f"{self.verification_path} must define thresholds for {', '.join(GROUPS)}.")
        return thresholds

    def _select(self, text):
        if text is not self.previous_text and text != self.previous_text:
            self.index = ArticleIndex(text)
            self.questions.clear()
            self.previous_text = text
        return self.index

    @torch.inference_mode()
    def candidates(self,q):
        index = self.index
        key = tuple(q[k] for k in ("prompt_id","intervention","comparator","outcome"))
        if key in self.questions:
            return self.questions[key]
        initial = index.rank(q,TOP_K)
        ids = initial
        scores,baseline = {},None
        if ids:
            fields = torch.tensor([self.batcher.fields(q)]).repeat(len(ids),1,1)
            passages = [index.passages[i] for i in ids]
            tokens = torch.tensor([self.batcher.ids(p.text,TEXT_LENGTH) for p in passages])
            numeric = torch.tensor([features(q,p) for p in passages])
            evidence, effects = self.encoder(fields,tokens,numeric)
            for i,logit,probs in zip(ids,evidence.tolist(),effects.softmax(1).tolist()):
                label = max(range(len(probs)),key=probs.__getitem__)
                scores[i] = (logit,LABELS[label],probs)
            if initial:
                raw = self.baseline.predict_proba([baseline_text(q,index.passages[initial[0]].text)])[0]
                best = int(raw.argmax())
                baseline = (str(self.baseline.classes_[best]),float(raw[best]))
        self.questions[key]=(initial,scores,baseline)
        return self.questions[key]

    def first_choice(self,q):
        """The encoder's most relevant candidate, its predicted class and that class's probability.
        With a direction reader, the class is read from the candidate by the arm-masked reader."""
        initial,scores,_ = self.candidates(q)
        if not initial:
            return None
        chosen = max(initial,key=lambda i: scores[i][0])
        _,label,probs = scores[chosen]
        if self.direction is not None:
            probs = self.direction.probabilities(q,self.index.passages[chosen].text,self.previous_text,probs)
            label = LABELS[max(range(len(probs)),key=probs.__getitem__)]
        return chosen,label,float(probs[LABELS.index(label)])

    def answer(self,q,rival,mode):
        if mode not in MODES:
            raise ValueError(f"Unknown inference mode {mode}")
        thresholds = self.thresholds() if mode=="verified" else None
        initial,scores,baseline = self.candidates(q)
        index = self.index
        row = {"prompt_id":str(q["prompt_id"]),"other_prompt_id":str(rival["prompt_id"]),
               "pmcid":q["pmcid"],"label":None,"confidence":0.0,"citation":None,"review":True,
               "retrieved":[{"start":index.passages[i].start,"end":index.passages[i].end} for i in initial],
               "reason":"No matching narrative passage was retrieved.",
               "checkpoint_sha256":self.hashes["baseline" if mode=="baseline" else "encoder"]}
        if not initial:
            return row
        if mode=="baseline":
            chosen = initial[0]
            label,confidence = baseline
            row["reason"] = "BM25 retrieval."
        elif mode=="encoder":
            chosen = max(initial,key=lambda i: scores[i][0])
            strength,label,probs = scores[chosen]
            # Relative relevance among candidates multiplied by the label probability.
            top = max(scores[i][0] for i in initial)
            relevance = math.exp(strength-top)/sum(math.exp(scores[i][0]-top) for i in initial)
            confidence = relevance * probs[LABELS.index(label)]
            row["reason"] = "Supervised evidence ranking."
        else:
            chosen,label,confidence = self.first_choice(q)
            row.update(classifier_label=label,classifier_probability=confidence,
                       direction_sha256=self.hashes["direction"])
            ok,reason = check(q,rival,index.passages[chosen])
            if not ok:
                row["reason"] = reason
                return row
            cut = thresholds[finding_group(label)]
            if cut is None or confidence < cut:
                row["reason"] = ("The model's probability for this result is below the level calibrated "
                                 "on validation for this kind of finding.")
                return row
            row["reason"] = reason + " Its result probability reached the validation-calibrated threshold."
        row.update(label=label,confidence=confidence,citation=source(index.passages[chosen]),review=False)
        return row

    def _pair(self,article_text,prompt_a,prompt_b):
        if prompt_a["pmcid"] != prompt_b["pmcid"]:
            raise ValueError("Both outcomes must refer to the same trial.")
        for field in ("intervention","comparator"):
            if arm_key(prompt_a[field]) != arm_key(prompt_b[field]):
                raise ValueError("Both outcomes must compare the same ordered treatment arms.")
        if arm_key(prompt_a["outcome"]) == arm_key(prompt_b["outcome"]):
            raise ValueError("Select two distinct outcomes.")
        self._select(article_text)

    def answer_pair(self,article_text,prompt_a,prompt_b,mode="verified"):
        self._pair(article_text,prompt_a,prompt_b)
        return [self.answer(prompt_a,prompt_b,mode),self.answer(prompt_b,prompt_a,mode)]

    def explain_pair(self,article_text,prompt_a,prompt_b):
        """Verified answers for both outcomes, each with its decision trace."""
        self._pair(article_text,prompt_a,prompt_b)
        return [self.explain(prompt_a,prompt_b),self.explain(prompt_b,prompt_a)]

    def explain(self,q,rival):
        """The verified answer for q and the trace behind it: the search, the sentence the encoder chose,
        all four evidence checks, the direction reading and the threshold. The trace is read from the same
        cached candidates, checks, reader and thresholds answer() uses, and a trace whose steps imply a
        different decision from the answer is refused rather than shown."""
        row = self.answer(q,rival,"verified")
        index = self.index
        initial,scores,_ = self.candidates(q)
        trace = {"search":{"sentences":len(index.passages),"kept":len(initial),
                           "terms":[{"word":w,"weight":v} for w,v in sorted(query_weights(q).items(),
                                                                             key=lambda x:(-x[1],x[0]))],
                           "candidates":[]},
                 "checks":[],"reading":None,"decision":{"answered":not row["review"],"reason":row["reason"],
                                                        "stopped_at":"search" if not initial else None}}
        if not initial:
            return row,trace
        bm25 = dict(index.scored(q,TOP_K))
        if list(bm25) != initial:
            raise RuntimeError("The trace's search order differs from the agent's.")
        chosen,label,probability = self.first_choice(q)
        top = max(scores[i][0] for i in initial)
        total = sum(math.exp(scores[i][0]-top) for i in initial)
        trace["search"]["candidates"] = [
            {"rank":r+1,"start":index.passages[i].start,"end":index.passages[i].end,
             "section":index.passages[i].section,"text":index.passages[i].text,"bm25":bm25[i],
             "relevance":math.exp(scores[i][0]-top)/total,"encoder_label":scores[i][1],"chosen":i == chosen}
            for r,i in enumerate(initial)]
        passage = index.passages[chosen]
        trace["checks"] = checks(q,rival,passage)
        if self.direction is not None:
            trace["reading"] = self.direction.explain(q,passage.text,self.previous_text,scores[chosen][2])
        else:
            trace["reading"] = {"label":label,"probabilities":{"agent":dict(zip(LABELS,scores[chosen][2]))}}
        cut = self.thresholds()[finding_group(label)]
        failed = next((c["name"] for c in trace["checks"] if not c["passed"]),None)
        answered = failed is None and cut is not None and probability >= cut
        if answered == row["review"] or trace["reading"]["label"] != label:
            raise RuntimeError("The decision trace does not reproduce the agent's decision.")
        trace["decision"].update(label=label,probability=probability,group=finding_group(label),threshold=cut,
                                 stopped_at="checks" if failed else None if answered else "threshold",
                                 failed_check=failed)
        return row,trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime",type=Path,default=Path("data/prepared/runtime"))
    parser.add_argument("--pairs",type=Path,default=Path("data/prepared/pairs"))
    parser.add_argument("--models",type=Path,default=Path("artifacts/models"))
    parser.add_argument("--output",type=Path,default=Path("artifacts/predictions"))
    parser.add_argument("--splits",nargs="+",choices=["validation","test"],default=["validation","test"])
    parser.add_argument("--threads",type=int,default=2)
    args = parser.parse_args()
    agent = TrialAgent(args.models,args.threads)
    args.output.mkdir(parents=True,exist_ok=True)
    for split in args.splits:
        questions = {q["prompt_id"]:q for q in read_rows(args.runtime/f"{split}.jsonl")}
        pairs = sorted(read_rows(args.pairs/f"{split}.jsonl"),key=lambda row:row["pmcid"])
        streams = {m:(args.output/f"{split}.{m}.tmp").open("w",encoding="utf-8") for m in MODES}
        previous = None
        try:
            for pair in pairs:
                pmcid = pair["pmcid"]
                if previous != pmcid:
                    text = read_publication(args.runtime/"articles"/f"{pmcid}.txt")
                    agent._select(text)
                    previous = pmcid
                a,b = (questions[pid] for pid in pair["prompt_ids"])
                for mode,file in streams.items():
                    for row in agent.answer_pair(text,a,b,mode):
                        file.write(json.dumps(public_prediction(row),ensure_ascii=False,separators=(",",":"))+"\n")
        finally:
            for file in streams.values():
                file.close()
        for mode in MODES:
            (args.output/f"{split}.{mode}.tmp").replace(args.output/f"{split}.{mode}.jsonl")
        print(f"{split}: {len(pairs)} pairs scored in each of three modes",flush=True)


if __name__=="__main__":
    main()
