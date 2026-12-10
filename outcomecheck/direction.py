"""Arm-masked text for reading the direction of a trial result.

The encoder's effect head pools a passage into one vector, so it cannot tell which treatment arm a
sentence names first. Here the words unique to each arm are replaced by placeholder tokens, and
P values by significance tokens, so a linear model can learn patterns such as
"xxinterv ... lower than xxcompar" that hold across trials. Training and the app call the same
functions, so the two cannot diverge.
"""
from __future__ import annotations

import re

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .encoder import LABELS
from .retrieval import meaningful, terms

DIRECTION = "direction.joblib"

INTERVENTION, COMPARATOR, OUTCOME = "xxinterv", "xxcompar", "xxoutcome"
P_SIGNIFICANT, P_NOT_SIGNIFICANT, P_OTHER = "xxpsig", "xxpns", "xxpother"
PLACEHOLDERS = frozenset({INTERVENTION, COMPARATOR, OUTCOME, P_SIGNIFICANT, P_NOT_SIGNIFICANT, P_OTHER})
FLIP = {
    "significantly increased": "significantly decreased",
    "significantly decreased": "significantly increased",
    "no significant difference": "no significant difference",
}
ARM_SWAP = {INTERVENTION: COMPARATOR, COMPARATOR: INTERVENTION}

_OPERATOR = r"=|<|>|≤|≥|less than|greater than"
# "P < 0.05", "p-value = .03", and the wordy "P value of 0.02" / "p was 0.4", which state equality.
PVALUE = re.compile(
    rf"\bp\s*(?:[- ]?values?)?\s*(?:({_OPERATOR})|(?:was|were|of|is)\s*({_OPERATOR})?)\s*"
    r"(0?[.·]\d+|1(?:[.·]0+)?)(?!\d|[.·]\d)", re.I)
SHORT_FORM = re.compile(r"\(\s*([A-Za-z][A-Za-z0-9+\-]{1,9})\s*\)")
ALPHA = 0.05


def pvalue_token(operator, value):
    """The significance a reported P value states at the 0.05 level."""
    value = float(value.replace("·", "."))
    operator = operator.casefold()
    if operator in {"<", "≤", "less than"}:
        return P_SIGNIFICANT if value <= ALPHA else P_OTHER
    if operator in {">", "≥", "greater than"}:
        return P_NOT_SIGNIFICANT if value >= ALPHA else P_OTHER
    return P_SIGNIFICANT if value < ALPHA else P_NOT_SIGNIFICANT


def replace_pvalues(text):
    return PVALUE.sub(lambda m: f" {pvalue_token(m[1] or m[2] or '=', m[3])} ", text)


def _content(words):
    return {w for w in words if len(w) > 1 and not w.isnumeric()}


def arm_words(q):
    """Words unique to the intervention and to the comparator. Shared words name neither arm."""
    intervention, comparator = meaningful(q["intervention"]), meaningful(q["comparator"])
    return _content(intervention - comparator), _content(comparator - intervention)


def outcome_words(q, arms):
    return _content(meaningful(q["outcome"]) - arms[0] - arms[1])


def short_forms(article, words):
    """Short forms the article defines for a phrase containing one of `words`, such as
    "dexmedetomidine (DEX)". A simplified Schwartz-Hearst rule: the short form has a capital letter,
    the words just before it contain an arm word, and one of those words starts with its first letter."""
    found = set()
    if not words:
        return found
    for match in SHORT_FORM.finditer(article):
        short = match.group(1)
        if not any(c.isupper() for c in short):
            continue
        window = terms(article[max(0, match.start() - 160):match.start()])
        window = window[-min(len(short) + 5, 2 * len(short)):]
        initial = short[0].casefold()
        if words.intersection(window) and any(w.startswith(initial) for w in window):
            found.add(short.casefold())
    return found


def arms_with_short_forms(q, article):
    """Arm words plus the short forms the article defines for them; a short form claimed by both
    arms, or equal to an outcome word, is dropped."""
    intervention, comparator = arm_words(q)
    extra_i, extra_c = short_forms(article, intervention), short_forms(article, comparator)
    ambiguous = extra_i & extra_c | meaningful(q["outcome"])
    return (frozenset(intervention | (extra_i - ambiguous - comparator)),
            frozenset(comparator | (extra_c - ambiguous - intervention)))


def masked(text, arms, outcome=None):
    """The passage as tokens, with arm words, optional outcome words and P values replaced by
    placeholders. Repeated identical placeholders collapse into one, since a multiword arm name
    is one mention."""
    intervention, comparator = arms
    tokens = []
    for token in terms(replace_pvalues(text)):
        if token in intervention:
            token = INTERVENTION
        elif token in comparator:
            token = COMPARATOR
        elif outcome and token in outcome:
            token = OUTCOME
        if tokens and token == tokens[-1] and token in PLACEHOLDERS:
            continue
        tokens.append(token)
    return " ".join(tokens)


def swapped(text):
    """The same masked passage read with the arms exchanged."""
    return " ".join(ARM_SWAP.get(t, t) for t in text.split())


def names_an_arm(text):
    tokens = set(text.split())
    return INTERVENTION in tokens or COMPARATOR in tokens


ANCHOR_WINDOW = 3


def anchored_terms(text, window=ANCHOR_WINDOW):
    """Features of a masked passage: words, adjacent word pairs, and words within `window` tokens of an
    arm placeholder tied to that arm ("xxinterv>lower", "higher<xxcompar"). A word before an arm also
    keeps the arm's neighbouring word ("higher~than<xxcompar" against "higher~the<xxcompar"), because
    "higher than placebo" and "higher in the placebo group" point in opposite directions. Scanning
    stops at the other arm, so a feature always belongs to the nearest one."""
    tokens = text.split()
    features = tokens + [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
    for i, arm in enumerate(tokens):
        if arm not in ARM_SWAP:
            continue
        for j in range(i + 1, min(len(tokens), i + 1 + window)):
            if tokens[j] in ARM_SWAP:
                break
            features.append(f"{arm}>{tokens[j]}")
        for j in range(i - 1, max(-1, i - 1 - window), -1):
            if tokens[j] in ARM_SWAP:
                break
            features.append(f"{tokens[j]}<{arm}")
            if j < i - 1:
                features.append(f"{tokens[j]}~{tokens[i - 1]}<{arm}")
    return features


def text_pipeline(c=3.0, seed=2026):
    """TF-IDF over anchored features and a multinomial logistic regression, as one object."""
    return make_pipeline(TfidfVectorizer(analyzer=anchored_terms, min_df=2, sublinear_tf=True),
                         LogisticRegression(C=c, max_iter=3000, random_state=seed))


def with_swaps(texts, labels, weights):
    """Training rows plus, for each text that names an arm, the arm-swapped copy with the flipped
    label. A text that names no arm is not swapped: its copy would be identical with the opposite label."""
    texts, labels, weights = list(texts), list(labels), list(weights)
    for text, label, weight in zip(texts[:], labels[:], weights[:]):
        if names_an_arm(text):
            texts.append(swapped(text))
            labels.append(FLIP[label])
            weights.append(weight)
    return texts, labels, weights


def flip_columns(classes):
    """Column order that reads probabilities for an arm-swapped text back in the original orientation."""
    classes = list(classes)
    return [classes.index(FLIP[c]) for c in classes]


def class_probabilities(model, texts, symmetric):
    """Probabilities in model.classes_ order. With symmetric=True, a text that names an arm is also read
    with the arms exchanged, and the two readings are averaged, so the answer cannot depend on which
    placeholder the model happens to favour."""
    texts = list(texts)
    probabilities = model.predict_proba(texts)
    if symmetric:
        rows = [i for i, text in enumerate(texts) if names_an_arm(text)]
        if rows:
            mirrored = model.predict_proba([swapped(texts[i]) for i in rows])[:, flip_columns(model.classes_)]
            probabilities[rows] = (probabilities[rows] + mirrored) / 2
    return np.asarray(probabilities)


class DirectionReader:
    """The fitted reader saved by `python -m outcomecheck.train_direction`: a question, the cited passage
    and its article in; probabilities in encoder.LABELS order out."""

    def __init__(self, path):
        bundle = joblib.load(path)
        self.model, self.config = bundle["model"], bundle["config"]
        self.order = [list(self.model.classes_).index(label) for label in LABELS]

    def text(self, q, passage, article):
        arms = arms_with_short_forms(q, article)
        return masked(passage, arms, outcome_words(q, arms) if self.config["mask_outcome"] else None)

    def _reading(self, text, encoder_probabilities):
        """The reader's own probabilities for a masked text, and the agent's reading in LABELS order."""
        own = class_probabilities(self.model, [text], self.config["swap"])[0][self.order]
        if self.config["average_with_encoder"]:
            return own, (own + np.asarray(encoder_probabilities, dtype=float)) / 2
        return own, own

    def probabilities(self, q, passage, article, encoder_probabilities):
        return self._reading(self.text(q, passage, article), encoder_probabilities)[1]

    def explain(self, q, passage, article, encoder_probabilities, top=6):
        """What the reader saw and why, for the decision trace: the masked passage, the reader's and the
        encoder's probabilities and the reading the agent uses, and the features that moved the reader
        most toward and away from the agent's label. For a linear model the contributions are exact: a
        feature's TF-IDF value times its weight for the label minus its mean weight over the labels. With
        the centred intercept they add up to the label's centred log-odds, which the softmax turns into
        the reader's probability (with arm swapping on, that is the direct reading only)."""
        arms = arms_with_short_forms(q, article)
        named = arm_words(q)
        outcome = outcome_words(q, arms) if self.config["mask_outcome"] else None
        text = masked(passage, arms, outcome)
        own, reading = self._reading(text, encoder_probabilities)
        label = LABELS[max(range(len(reading)), key=reading.__getitem__)]
        vectorizer, classifier = self.model[0], self.model[-1]
        k = list(classifier.classes_).index(label)
        weights = classifier.coef_[k] - classifier.coef_.mean(axis=0)
        row = vectorizer.transform([text])
        names = vectorizer.get_feature_names_out()
        parts = sorted(((names[j], float(value * weights[j])) for j, value in zip(row.indices, row.data)),
                       key=lambda item: -item[1])
        intercept = float(classifier.intercept_[k] - classifier.intercept_.mean())
        shown = lambda items: [{"feature": f, "text": readable(f), "kind": feature_kind(f), "weight": w}
                               for f, w in items]
        return {
            "arms": {"intervention": sorted(arms[0]), "comparator": sorted(arms[1]),
                     "outcome": sorted(outcome or ()),
                     "short_forms": sorted((arms[0] | arms[1]) - (named[0] | named[1]))},
            "tokens": text.split(),
            "label": label,
            "probabilities": {"reader": dict(zip(LABELS, map(float, own))),
                              "encoder": dict(zip(LABELS, map(float, encoder_probabilities))),
                              "agent": dict(zip(LABELS, map(float, reading)))},
            "averaged_with_encoder": bool(self.config["average_with_encoder"]),
            "symmetric": bool(self.config["swap"]),
            "features_used": len(parts),
            "toward": shown([p for p in parts if p[1] > 0][:top]),
            "against": shown([p for p in reversed(parts) if p[1] < 0][:top]),
            "log_odds": {"intercept": intercept, "total": intercept + sum(w for _, w in parts)},
        }


READABLE = {INTERVENTION: "[intervention]", COMPARATOR: "[comparator]", OUTCOME: "[outcome]",
            P_SIGNIFICANT: "[P < 0.05]", P_NOT_SIGNIFICANT: "[P ≥ 0.05]", P_OTHER: "[P value]"}


def feature_kind(feature):
    if ">" in feature or "<" in feature:
        return "near an arm"
    return "word pair" if " " in feature else "word"


def readable(feature):
    """A reader feature in words. Tokens hold only letters and digits, so '>', '<', '~' and spaces
    can only be the feature syntax of anchored_terms."""
    word = lambda token: READABLE.get(token, token)
    if ">" in feature:
        arm, after = feature.split(">", 1)
        return f"{word(arm)} … {word(after)}"
    if "<" in feature:
        before, arm = feature.rsplit("<", 1)
        if "~" in before:
            before, neighbour = before.split("~", 1)
            return f"{word(before)} … {word(neighbour)} {word(arm)}"
        return f"{word(before)} … {word(arm)}"
    return " ".join(word(t) for t in feature.split(" "))
