"""Conservative checks on the cited sentence and its immediate source context."""
from __future__ import annotations

import re

from .retrieval import METHOD, coverage, meaningful, terms


TIME = re.compile(r"\b(?:(\d+(?:\.\d+)?)\s*[- ]?\s*(hours?|hrs?|h|days?|weeks?|months?|years?)|(hours?|days?|weeks?|months?|years?)\s+(\d+))\b", re.I)
NULL = re.compile(r"\b(?:no|without)\s+(?:statistically\s+)?significant\s+(?:between.group\s+)?differences?\b|\bnot\s+(?:statistically\s+)?significantly\s+different|\bdid not differ significantly\b|\bdid not significantly differ\b|\bdifference.{0,35}?\b(?:was|were)\s+(?:statistically\s+)?(?:not significant|non[- ]?significant)", re.I)
PVALUE = re.compile(r"\bp\s*(?:[- ]?value\s*)?([=<>≤≥])\s*(0?\.\d+|1\.0+)\b", re.I)
SIG = re.compile(r"\bsignificantly\b|\b(?:statistically )?significant (?:intergroup |between[- ]group )?(?:difference|increase|reduction|decrease|improvement|effect)|\breached (?:statistical )?significance", re.I)
COMPARISON = re.compile(r"compar|between|than |versus|\bvs\b|relative to|relative risk|odds ratio|risk ratio|placebo.adjusted|intergroup|contrast", re.I)
HYPOTHETICAL = re.compile(r"power(?:ed)? to|hypothes|will (?:be|show)|was designed|primary objective|we aimed|previous (?:study|trial)|previously reported", re.I)
HIGH = re.compile(r"\b(?:higher|greater|increased|increases|more frequent(?:ly)?|more common)\b", re.I)
LOW = re.compile(r"\b(?:lower|less frequent(?:ly)?|fewer|decreased|decreases|reduced|reductions?)\b", re.I)
DOSE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|micrograms?|milligrams?|grams?|g|iu|units?)\b",re.I)


def times(text):
    found = set()
    for m in TIME.finditer(re.sub("[‐‑–—]","-",text)):
        amount, unit = (m[1],m[2]) if m[1] else (m[4],m[3])
        unit = unit.lower().rstrip("s")
        if unit in {"h","hr"}:
            unit = "hour"
        found.add((float(amount), unit))
    return found


def wordset(text):
    words = meaningful(text)
    return words | {w[:-1] for w in words if len(w)>4 and w.endswith("s")}


def qualified_outcome_matches(outcome, sentence):
    question = terms(outcome)
    words = terms(sentence)
    qualifiers = {"average","mean","median","worst","peak","trough","fasting","minimum","maximum"}
    for i,word in enumerate(question[:-1]):
        if word not in qualifiers:
            continue
        following = question[i+1]
        if following in {"of","in","at","the","change","difference"}:
            continue
        if not any(word==w and following in words[j+1:j+4] for j,w in enumerate(words)):
            return False
    return True


def explicit_result(text, label):
    tests = [(op,float(value)) for op,value in PVALUE.findall(text)]
    nonsig = any((op==">" and n>=0.05) or (op in {"=","≥"} and n>0.05) for op,n in tests)
    sig = any((op in {"<","≤","="} and n<0.05) or (op=="<" and n==0.05) for op,n in tests)
    null_wording = bool(NULL.search(text))
    if label == "no significant difference":
        return (null_wording or nonsig) and not sig
    # A threshold or a figure legend on its own supplies no direction. Require
    # directional language in the same outcome clause as the significance claim.
    has_direction = bool(HIGH.search(text) or LOW.search(text))
    return has_direction and (sig or bool(SIG.search(text))) and not (null_wording or nonsig)


def bound_result(clause, wanted, label):
    tests = list(PVALUE.finditer(clause))
    if len(tests)>1:
        # An endpoint followed by its own parenthesized P value is traceable. A set
        # of detached P values can correspond to different doses, outcomes or times.
        local = []
        for match in tests:
            prefix = clause[:match.start()]
            previous = re.split(r"[,;()]|\band\b|\bor\b",prefix,flags=re.I)
            anchor = " ".join(previous[-2:]) if prefix.rstrip().endswith("(") else previous[-1]
            if coverage(wanted,wordset(anchor)) >= 0.45:
                local.append(match.group())
        if len(local)!=1:
            return False
        # Keep the linguistic direction while removing other endpoints' numbers.
        clause = PVALUE.sub("",clause) + " " + local[0]
    return explicit_result(clause,label)


def oriented_direction(text, q):
    # A larger improvement or reduction describes a *magnitude*; its sign on
    # the requested measurement scale cannot be read from "larger"/"greater".
    if re.search(r"\b(?:greater|higher|more|better|larger|less|lower|fewer|smaller)\s+(?:\w+\s+){0,2}(?:improvement|increase|decrease|change|reduction|gain|relief|control|recovery|wellbeing|well-being)\b", text,re.I):
        return None
    pieces = re.split(r"\b(?:than|compared (?:with|to)|versus|relative to|vs)\b",text,maxsplit=1,flags=re.I)
    if len(pieces) != 2:
        return None
    left, right = map(wordset,pieces)
    i,c = wordset(q["intervention"]),wordset(q["comparator"])
    forward = coverage(i,left)>=0.5 and coverage(c,right)>=0.5
    reverse = coverage(c,left)>=0.5 and coverage(i,right)>=0.5
    if forward == reverse:
        return None
    up, down = bool(HIGH.search(text)), bool(LOW.search(text))
    if up == down:
        return None
    increase = up if forward else not up
    return "significantly increased" if increase else "significantly decreased"


def explicit_direction_candidate(q, passage):
    # Only an unambiguous arm-oriented direction can select another class from
    # the frozen model's distribution. Every other check must still pass.
    return oriented_direction(passage.text,q)


def check(q, rival, index, candidate, label):
    p = index.passages[candidate]
    if METHOD.search(p.section) or HYPOTHETICAL.search(p.text):
        return False, "The passage describes methods, an objective or earlier research."
    words = wordset(p.text)
    wanted, other = wordset(q["outcome"]), wordset(rival["outcome"])
    # Numeric values alone cannot establish which clinical outcome was measured.
    specific = {w for w in wanted if not w.isnumeric()}
    if not (specific & words) or coverage(wanted, words) < 0.45:
        return False, "The cited sentence does not identify the selected outcome clearly enough."
    if not qualified_outcome_matches(q["outcome"],p.text):
        return False, "The measurement qualifier is not linked to the selected outcome."
    if wanted-other and other-wanted and (other-wanted)&words and not (wanted-other)&words:
        return False, "The sentence appears to report the other selected outcome."
    if coverage(other,words) > coverage(wanted,words) + 0.20:
        return False, "The other selected outcome matches this passage more closely."
    context = index.nearby(candidate)
    context_words = wordset(context)
    for arm in ("intervention","comparator"):
        arm_terms = wordset(q[arm])
        if not arm_terms or coverage(arm_terms,context_words) < 0.50:
            return False, f"The {arm} cannot be matched in the local report context."
        wanted_doses = {(float(n),unit.casefold()) for n,unit in DOSE.findall(q[arm])}
        sentence_doses = {(float(n),unit.casefold()) for n,unit in DOSE.findall(p.text)}
        if wanted_doses and (not wanted_doses.issubset(sentence_doses) or sentence_doses-wanted_doses):
            return False, f"The {arm} dose is missing or ambiguous in the cited sentence."
    wanted_times, stated_times = times(q["outcome"]), times(p.text)
    extra_same_unit = {t for t in stated_times-wanted_times if t[1] in {u for _,u in wanted_times}}
    if not wanted_times.issubset(stated_times) or extra_same_unit:
        return False, "The specified assessment time could not be verified."
    if not COMPARISON.search(p.text):
        return False, "The cited sentence does not clearly describe a between-group comparison."
    # When the sentence separates outcomes into clauses, interpret the statistical
    # claim from the clause naming this outcome, never borrow another clause's P value.
    clauses = re.split(r";|\bwhereas\b|\bwhile\b|\bbut\b",p.text,flags=re.I)
    matching = [part for part in clauses if coverage(wanted,wordset(part)) >= 0.45]
    if not matching or not any(bound_result(part,wanted,label) and (
            label=="no significant difference" or oriented_direction(part,q)==label) for part in matching):
        return False, "The sentence does not explicitly support the predicted statistical finding."
    return True, "Outcome, treatment arms, specified timing and a comparative statistical finding were matched."
