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


def check(q, rival, passage):
    """Is the cited sentence a result about the requested outcome rather than the paired one?"""
    if METHOD.search(passage.section) or HYPOTHETICAL.search(passage.text):
        return False, "The passage describes methods, an objective or earlier research."
    words = wordset(passage.text)
    wanted, other = wordset(q["outcome"]), wordset(rival["outcome"])
    # Numeric values alone cannot establish which clinical outcome was measured.
    specific = {w for w in wanted if not w.isnumeric()}
    if not (specific & words) or coverage(wanted, words) < 0.45:
        return False, "The cited sentence does not identify the selected outcome clearly enough."
    if wanted-other and other-wanted and (other-wanted)&words and not (wanted-other)&words:
        return False, "The sentence appears to report the other selected outcome."
    if coverage(other,words) > coverage(wanted,words) + 0.20:
        return False, "The other selected outcome matches this passage more closely."
    return True, "The cited result sentence names the selected outcome rather than the paired outcome."
