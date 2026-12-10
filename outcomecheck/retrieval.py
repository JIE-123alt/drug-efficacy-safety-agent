"""Sentence retrieval from the unmodified Evidence Inference plain-text report."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


IGNORE = ENGLISH_STOP_WORDS | set("group groups arm arms patient patients treatment treatments subjects outcome incidence rate levels level mean average change changes score scores intervention administration oral administered study trial".split())
RESULT = re.compile(r"result|finding|efficacy|safety|adverse|outcome|endpoint", re.I)
METHOD = re.compile(r"method|design|protocol|introduction|background|statistical.analysis|reference", re.I)
SIGNAL = re.compile(r"significan|\bp\s*[=<>≤≥]|confidence interval|compared with|compared to|versus|\bvs\.? |difference between", re.I)
NUMERIC_GRID = re.compile(r"(?:\s(?:[−\-+]?\d+(?:\.\d+)?%?|[–—−])\s*){6,}")
BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9“‘(])')


@lru_cache(maxsize=48000)
def terms(text):
    normalized = unicodedata.normalize("NFKC", text.casefold())
    normalized = re.sub(r"[‐‑–—−]", "-", normalized)
    normalized = re.sub(r"(?<=\d)\s*[- ]?\s*(hours?|hrs?|h)\b", " hour", normalized)
    return tuple(re.findall(r"[^\W_]+", normalized))


def meaningful(text):
    return {t for t in terms(text) if t not in IGNORE}


def coverage(needed, words):
    return len(needed & words) / max(1, len(needed))


QUERY_FIELDS = (("outcome", 3.0), ("intervention", 1.0), ("comparator", 1.0))


def query_weights(q):
    """Search words and their weights: outcome words count three times as much as arm words."""
    weights = Counter()
    for field, weight in QUERY_FIELDS:
        for token in set(terms(q[field])) - ENGLISH_STOP_WORDS:
            weights[token] += weight
    return weights


@dataclass(frozen=True)
class Passage:
    start: int
    end: int
    text: str
    section: str
    paragraph: int


def split_report(text):
    section = ""
    result = []
    for paragraph, line in enumerate(re.finditer(r"[^\r\n]+", text)):
        value = line.group()
        clean = value.strip()
        if not clean:
            continue
        if clean.upper() == clean and clean.endswith(":"):
            section = clean[:-1]
            continue
        if clean.startswith("TITLE:"):
            continue
        positions = [0, *(m.end() for m in BOUNDARY.finditer(value)), len(value)]
        for a, b in zip(positions, positions[1:]):
            a += len(value[a:b]) - len(value[a:b].lstrip())
            b -= len(value[a:b]) - len(value[a:b].rstrip())
            sentence = value[a:b]
            if not (15 <= len(sentence) <= 1500) or not re.search(r"[A-Za-z]{3}", sentence):
                continue
            # Flattened grids have lost their column structure. Only cite narrative
            # text here; the reader displays original JATS tables with headings.
            if NUMERIC_GRID.search(sentence) or sentence.count("\u2003") >= 4:
                continue
            result.append(Passage(line.start()+a, line.start()+b, sentence, section, paragraph))
    return result


class ArticleIndex:
    def __init__(self, text):
        self.passages = split_report(text)
        self.postings = defaultdict(list)
        self.word_sets = []
        lengths = []
        for index, p in enumerate(self.passages):
            tokens = terms(p.text)
            lengths.append(len(tokens))
            self.word_sets.append(set(tokens))
            for token, freq in Counter(tokens).items():
                self.postings[token].append((index, freq))
        avg = sum(lengths) / max(1, len(lengths))
        self.norm = [1.2 * (0.25 + 0.75 * n / max(avg, 1.0)) for n in lengths]

    def scored(self, q, n=8, results_only=False):
        """The n best passages for a question as (index, BM25 score), best first."""
        scores = Counter()
        for token, weight in query_weights(q).items():
            hits = self.postings.get(token, ())
            idf = math.log(1 + (len(self.passages)-len(hits)+0.5)/(len(hits)+0.5))
            for idx, tf in hits:
                scores[idx] += weight * idf * tf * 2.2/(tf+self.norm[idx])
        if results_only:
            scores = {idx:score for idx,score in scores.items() if RESULT.search(self.passages[idx].section) and not METHOD.search(self.passages[idx].section)}
        return [(idx, scores[idx]) for idx in sorted(scores, key=lambda idx: (-scores[idx], idx))[:n]]

    def rank(self, q, n=8, results_only=False):
        return [idx for idx, _ in self.scored(q, n, results_only)]

    def nearby(self, i):
        p = self.passages[i]
        neighbors = [s.text for s in self.passages[max(0,i-1):i+2] if s.paragraph == p.paragraph and abs(s.start-p.start) < 800]
        return " ".join(neighbors)


def features(q, passage):
    words = set(terms(passage.text))
    return [
        *(coverage(meaningful(q[k]), words) for k in ("outcome","intervention","comparator")),
        float(bool(RESULT.search(passage.section) and not METHOD.search(passage.section))),
        float(bool(METHOD.search(passage.section))),
        float(bool(SIGNAL.search(passage.text))),
        float("ABSTRACT" in passage.section.upper()),
        min(len(words), 120)/120,
    ]


def baseline_text(q, text):
    return f"{q['intervention']} versus {q['comparator']} outcome {q['outcome']} evidence {text}"
