"""Arm-masked text for reading the direction of a trial result.

The encoder's effect head pools a passage into one vector, so it cannot tell which treatment arm a
sentence names first. Here the words unique to each arm are replaced by placeholder tokens, and
P values by significance tokens, so a linear model can learn patterns such as
"xxinterv ... lower than xxcompar" that hold across trials. Training and the app call the same
functions, so the two cannot diverge.
"""
from __future__ import annotations

import re

from .retrieval import meaningful, terms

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
