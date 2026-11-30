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

from .encoder import BiomedicalEncoder, LABELS, TEXT_LENGTH, TokenBatcher, digest
from .retrieval import ArticleIndex, baseline_text, features
from .verify import check, explicit_direction_candidate


TOP_K = 10
RETRY_K = 16
MODES = ("baseline","encoder","verified")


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
    if row.get("retry_retrieved"):
        saved["retry_retrieved"] = row["retry_retrieved"]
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
        self.previous_text = None
        self.index = None
        self.questions = {}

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
        retry = index.rank(q,RETRY_K,results_only=True)
        ids = list(dict.fromkeys(initial+retry))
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
        self.questions[key]=(initial,retry,scores,baseline)
        return self.questions[key]

    def answer(self,q,rival,mode):
        if mode not in MODES:
            raise ValueError(f"Unknown inference mode {mode}")
        initial,retry,scores,baseline = self.candidates(q)
        index = self.index
        row = {"prompt_id":str(q["prompt_id"]),"other_prompt_id":str(rival["prompt_id"]),
               "pmcid":q["pmcid"],"label":None,"confidence":0.0,"citation":None,"review":True,
               "retried":False,"retrieved":[{"start":index.passages[i].start,"end":index.passages[i].end} for i in initial],
               "reason":"No matching narrative passage was retrieved.",
               "checkpoint_sha256":self.hashes["baseline" if mode=="baseline" else "encoder"]}
        if not initial:
            return row
        chosen = initial[0] if mode=="baseline" else max(initial,key=lambda i: scores[i][0])
        final_label = scores[chosen][1]
        pool = initial
        if mode == "verified":
            ok,reason = check(q,rival,index,chosen,scores[chosen][1])
            if not ok:
                row["retried"] = True
                row["initial_reason"] = reason
                pool = list(dict.fromkeys([*initial,*retry]))
                row["retry_retrieved"] = [{"start":index.passages[i].start,"end":index.passages[i].end} for i in retry]
                for alternative in sorted(retry,key=lambda i:-scores[i][0]):
                    candidate_label = scores[alternative][1]
                    ok,new_reason = check(q,rival,index,alternative,candidate_label)
                    if not ok:
                        direct = explicit_direction_candidate(q,index.passages[alternative])
                        if direct and direct != candidate_label:
                            ok,new_reason = check(q,rival,index,alternative,direct)
                            if ok:
                                row["classifier_top_label"] = candidate_label
                                candidate_label = direct
                    if ok:
                        chosen,reason,final_label = alternative,new_reason,candidate_label
                        break
                if not ok:
                    row["reason"] = reason + " The results-section search did not establish support."
                    return row
            row["reason"] = reason
        else:
            row["reason"] = "BM25 retrieval." if mode=="baseline" else "Supervised evidence ranking."
        if mode=="baseline":
            label,confidence = baseline
        else:
            strength,_,probs = scores[chosen]
            label = final_label
            prob = probs[LABELS.index(label)]
            # Relative relevance among candidates multiplied by the label probability.
            top = max(scores[i][0] for i in pool)
            probability = math.exp(strength-top)/sum(math.exp(scores[i][0]-top) for i in pool)
            confidence = probability * prob
        row.update(label=label,confidence=confidence,citation=source(index.passages[chosen]),review=False)
        return row

    def answer_pair(self,article_text,prompt_a,prompt_b,mode="verified"):
        if prompt_a["pmcid"] != prompt_b["pmcid"]:
            raise ValueError("Both outcomes must refer to the same trial.")
        for field in ("intervention","comparator"):
            if arm_key(prompt_a[field]) != arm_key(prompt_b[field]):
                raise ValueError("Both outcomes must compare the same ordered treatment arms.")
        if arm_key(prompt_a["outcome"]) == arm_key(prompt_b["outcome"]):
            raise ValueError("Select two distinct outcomes.")
        self._select(article_text)
        return [self.answer(prompt_a,prompt_b,mode),self.answer(prompt_b,prompt_a,mode)]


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
