"""Evidence checks for the verified mode. Answer thresholds are fitted separately by calibrate.py.

On validation, only these four checks separated wrong encoder answers from right ones. Earlier
checks on arm names, dose, timing, comparative wording and explicit statistics rejected about
as many correct answers as wrong ones, so they were removed.
"""
from __future__ import annotations

import re

from .retrieval import METHOD, coverage, meaningful


HYPOTHETICAL = re.compile(r"power(?:ed)? to|hypothes|will (?:be|show)|was designed|primary objective|we aimed|previous (?:study|trial)|previously reported", re.I)
NULL = "no significant difference"
GROUPS = ("null", "directional")


def wordset(text):
    words = meaningful(text)
    return words | {w[:-1] for w in words if len(w)>4 and w.endswith("s")}


def finding_group(label):
    """Null findings and directional (increased/decreased) findings get separate thresholds."""
    return "null" if label == NULL else "directional"


MIN_OUTCOME_COVERAGE = 0.45
PARTNER_MARGIN = 0.20
PASSED = "The cited result sentence names the selected outcome rather than the paired outcome."


def checks(q, rival, passage):
    """All four checks in order, each with the words and shares it compared. check() reports the first
    that fails, so the reader's decision trace and the agent's decision cannot differ."""
    words = wordset(passage.text)
    wanted, other = wordset(q["outcome"]), wordset(rival["outcome"])
    # Numeric values alone cannot establish which clinical outcome was measured.
    specific = {w for w in wanted if not w.isnumeric()}
    own, partner = coverage(wanted, words), coverage(other, words)
    only_wanted, only_other = wanted - other, other - wanted
    method = METHOD.search(passage.section)
    hypothetical = HYPOTHETICAL.search(passage.text)
    return [
        {"name": "Reports a result", "passed": not (method or hypothetical),
         "reason": "The passage describes methods, an objective or earlier research.",
         "detail": (f"Section '{passage.section}' is a methods section." if method else
                    f"The sentence contains '{hypothetical.group()}'." if hypothetical else
                    f"Section '{passage.section or 'untitled'}'; no planning or background wording.")},
        {"name": "Names the selected outcome", "passed": bool(specific & words) and own >= MIN_OUTCOME_COVERAGE,
         "reason": "The cited sentence does not identify the selected outcome clearly enough.",
         "detail": f"{own:.0%} of the outcome's words appear; at least {MIN_OUTCOME_COVERAGE:.0%} are needed.",
         "found": sorted(wanted & words), "missing": sorted(wanted - words)},
        {"name": "Is not the paired outcome",
         "passed": not (only_wanted and only_other and only_other & words and not only_wanted & words),
         "reason": "The sentence appears to report the other selected outcome.",
         "detail": ("It names words only the paired outcome has and none only this one has."
                    if only_other & words and not only_wanted & words else
                    "It does not name the paired outcome's own words without this outcome's."),
         "found": sorted(only_other & words)},
        {"name": "Fits this outcome better", "passed": not partner > own + PARTNER_MARGIN,
         "reason": "The other selected outcome matches this passage more closely.",
         "detail": (f"Paired outcome {partner:.0%} against this outcome {own:.0%}; the paired outcome "
                    f"may exceed it by at most {100 * PARTNER_MARGIN:.0f} percentage points.")},
    ]


def check(q, rival, passage):
    """Is the cited sentence a result about the requested outcome rather than the paired one?"""
    for item in checks(q, rival, passage):
        if not item["passed"]:
            return False, item["reason"]
    return True, PASSED
