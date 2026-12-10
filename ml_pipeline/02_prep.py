import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import sys
    from collections import Counter
    from datetime import date
    from pathlib import Path

    import marimo as mo
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    PIPE = Path(__file__).resolve().parent
    ROOT = PIPE.parent
    for _p in (str(ROOT), str(PIPE)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import guard
    from outcomecheck.direction import (anchored_terms, arms_with_short_forms, arm_words, masked,
                                        names_an_arm, outcome_words, INTERVENTION, COMPARATOR)
    from outcomecheck.encoder import LABELS
    from outcomecheck.evaluate import load_split, matches
    from outcomecheck.inference import TrialAgent, read_publication
    from outcomecheck.retrieval import split_report
    from outcomecheck.verify import check

    DATA = ROOT / "data" / "prepared"
    WORK = PIPE / "work"
    WORK.mkdir(exist_ok=True)
    return (COMPARATOR, Counter, DATA, INTERVENTION, LABELS, PIPE, ROOT, TrialAgent, WORK, anchored_terms,
            arm_words, arms_with_short_forms, check, date, guard, json, load_split, masked, matches, mo,
            names_an_arm, np, outcome_words, pd, plt, read_publication, split_report)


@app.cell
def _(mo):
    mo.md(
        """
        # Steps 4-8: tables, the frozen test set and arm-masked text

        Steps 4-5 reuse the audited preparation in `outcomecheck.prepare`. This notebook reports what
        that preparation removed, builds one table per split for the direction classifier, freezes the
        official test set, and measures how often arm masking can fire. No model is trained here.
        """
    )
    return


@app.cell
def _(Counter, DATA, PIPE, guard, json, plt):
    # Step 4: what the existing preparation removed, read from its audit log.
    _rows = [json.loads(l) for l in (DATA / "audit" / "exclusions.jsonl").open(encoding="utf-8") if l.strip()]
    _by = Counter((r["level"], r["reason"].replace("_", " ")) for r in _rows)
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 4))
    for _ax, _level, _title in ((_axes[0], "prompt", "Prompts removed"),
                                (_axes[1], "annotation", "Annotator rows removed")):
        _items = sorted(((n, r) for (lv, r), n in _by.items() if lv == _level))
        _ax.barh([r for _, r in _items], [n for n, _ in _items])
        _ax.set_title(f"{_title} ({sum(n for n, _ in _items):,})")
        _ax.set_xlabel("count")
    _fig.tight_layout()
    excluded_prompts = sum(n for (lv, _), n in _by.items() if lv == "prompt")
    _top = max(((n, r) for (lv, r), n in _by.items() if lv == "prompt"))
    guard.fig(4, "exclusions_by_rule", _fig,
              f"The audited preparation removed {excluded_prompts:,} prompts, most often for '{_top[1]}' "
              f"({_top[0]:,}), and dropped individual annotator rows whose offsets or labels failed checks. "
              "Every remaining prompt has a consensus label and verified evidence offsets, so no new "
              "cleaning rule is needed.",
              state_dir=PIPE)
    print({"excluded_prompts": excluded_prompts, **{f"{lv}:{r}": n for (lv, r), n in sorted(_by.items())}})
    return


@app.cell
def _(DATA, LABELS, arms_with_short_forms, json, outcome_words, pd, read_publication, split_report):
    # Step 5: training table. One row per distinct annotated span, plus the narrative sentence that
    # best covers the annotation (the kind of text the app will pass in).
    def _jsonl(path):
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    def _iou(a, b, c, d):
        inter = max(0, min(b, d) - max(a, c))
        return inter / (b - a + d - c - inter)

    _gold = {str(g["prompt_id"]): g for g in _jsonl(DATA / "gold" / "train.jsonl")}
    _by_article = {}
    for _q in _jsonl(DATA / "runtime" / "train.jsonl"):
        _by_article.setdefault(_q["pmcid"], []).append(_q)
    _records, _skipped = [], 0
    for _pmcid in sorted(_by_article):
        _article = read_publication(DATA / "runtime" / "articles" / f"{_pmcid}.txt")
        _passages = split_report(_article)
        for _q in _by_article[_pmcid]:
            _g = _gold.get(str(_q["prompt_id"]))
            if _g is None or _g["label"] not in LABELS or not _g["spans"]:
                _skipped += 1
                continue
            _arms = arms_with_short_forms(_q, _article)
            _base = {"pmcid": _pmcid, "prompt_id": str(_q["prompt_id"]), "label": _g["label"],
                     "arm_i": " ".join(sorted(_arms[0])), "arm_c": " ".join(sorted(_arms[1])),
                     "outcome_words": " ".join(sorted(outcome_words(_q, _arms)))}
            _spans = sorted({(s["start"], s["end"]) for s in _g["spans"]})
            _texts = set()
            for _a, _b in _spans:
                _texts.add(_article[_a:_b])
                _records.append({**_base, "source": "span", "text": _article[_a:_b]})
            _best = max(((max(_iou(p.start, p.end, a, b) for a, b in _spans), p) for p in _passages),
                        key=lambda item: item[0], default=(0.0, None))
            if _best[0] >= 0.25 and _best[1].text not in _texts:
                _records.append({**_base, "source": "sentence", "text": _best[1].text})
    train_table = pd.DataFrame(_records)
    print(f"train table: {len(train_table):,} rows from {train_table.prompt_id.nunique():,} prompts "
          f"in {train_table.pmcid.nunique():,} articles; {_skipped} prompts without a usable annotation; "
          f"rows by source {train_table.source.value_counts().to_dict()}")
    return (train_table,)


@app.cell
def _(DATA, LABELS, ROOT, TrialAgent, arms_with_short_forms, check, json, load_split, matches,
      outcome_words, pd, read_publication):
    # Step 5: validation and test tables. The passage is the one the frozen agent cites (its
    # encoder's most relevant candidate); evidence_match applies the evaluation's 50% IoU rule.
    agent = TrialAgent(ROOT / "artifacts" / "models", threads=4)

    def cited_passages(split):
        prompts, pairs = load_split(DATA, split)
        gold = {}
        with (DATA / "gold" / f"{split}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    gold[str(row["prompt_id"])] = (row["label"], tuple((s["start"], s["end"]) for s in row["spans"]))
        by_article = {}
        for pair in pairs:
            by_article.setdefault(pair.pmcid, []).append(pair)
        records, directions = [], []
        for pmcid in sorted(by_article):
            article = read_publication(DATA / "runtime" / "articles" / f"{pmcid}.txt")
            agent._select(article)
            done = set()
            for pair in by_article[pmcid]:
                for _, pid, other in pair.sides():
                    q = prompts[pid]
                    choice = agent.first_choice(q)
                    passage = agent.index.passages[choice[0]] if choice else None
                    directions.append({"pmcid": pmcid, "prompt_id": pid, "other_prompt_id": other,
                                       "passes_checks": bool(passage and check(q, prompts[other], passage)[0])})
                    if pid in done:
                        continue
                    done.add(pid)
                    arms = arms_with_short_forms(q, article)
                    label, spans = gold[pid]
                    row = {"pmcid": pmcid, "prompt_id": pid, "label": label,
                           "intervention": q["intervention"], "comparator": q["comparator"], "outcome": q["outcome"],
                           "arm_i": " ".join(sorted(arms[0])), "arm_c": " ".join(sorted(arms[1])),
                           "outcome_words": " ".join(sorted(outcome_words(q, arms))),
                           "start": passage.start if passage else -1, "end": passage.end if passage else -1,
                           "text": passage.text if passage else "",
                           "evidence_match": bool(passage and matches((passage.start, passage.end), spans, 50))}
                    if split == "validation" and choice:
                        probs = agent.candidates(q)[1][choice[0]][2]
                        row.update({f"enc_{name.split()[-1]}": float(p) for name, p in zip(LABELS, probs)})
                    records.append(row)
        return pd.DataFrame(records), pd.DataFrame(directions)

    validation_table, validation_directions = cited_passages("validation")
    print(f"validation: {len(validation_table):,} paired prompts, {len(validation_directions):,} directions; "
          f"cited passage matches the annotation for {validation_table.evidence_match.sum():,} prompts "
          f"({validation_table.evidence_match.mean():.1%})")
    return agent, cited_passages, validation_directions, validation_table


@app.cell
def _(DATA, PIPE, cited_passages, date, guard, json, train_table, validation_table):
    # Step 6: freeze the official test split. The primary metric's population (cited passage matches
    # the annotation) is fingerprinted with the guard's own function; nothing about it is printed.
    _frozen, _ = cited_passages("test")
    _frozen = _frozen[_frozen.evidence_match].drop(columns=["evidence_match"]).reset_index(drop=True)
    _ids = [frame[["pmcid"]].drop_duplicates() for frame in (train_table, validation_table, _frozen)]
    guard.check_no_overlap(*_ids)
    _state_path = PIPE / guard.STATE_FILE
    _fingerprint = guard._fingerprint(_frozen)
    if _state_path.is_file():
        _state = json.loads(_state_path.read_text())
        if _state["test_fingerprint"] != _fingerprint:
            raise guard.TestSetTampered("the official test population no longer matches the frozen fingerprint")
    else:
        _state_path.write_text(json.dumps({
            "test_fingerprint": _fingerprint, "n_test": int(len(_frozen)), "test_touches": 0,
            "duplicates_dropped": 0, "split": "official Evidence Inference 2.0 article-level split",
            "created": date.today().isoformat()}, indent=2))
    _frozen.to_pickle(PIPE / "work" / "test_frozen.pkl")
    print("official test population frozen; articles disjoint across train, validation and test")
    return


@app.cell
def _(COMPARATOR, INTERVENTION, PIPE, arm_words, guard, masked, names_an_arm, pd, plt, train_table,
      validation_table):
    # Step 7: arm-masked text. Coverage = share of texts in which a placeholder replaced an arm.
    def _mask(frame, with_short_forms=True, outcome=False):
        out = []
        for row in frame.itertuples():
            if with_short_forms:
                arms = (set(row.arm_i.split()), set(row.arm_c.split()))
            else:
                arms = arm_words({"intervention": row.intervention, "comparator": row.comparator, "outcome": ""})
            out.append(masked(row.text, arms, set(row.outcome_words.split()) if outcome else None))
        return out

    for _frame in (train_table, validation_table):
        _frame["masked"] = _mask(_frame)
        _frame["masked_outcome"] = _mask(_frame, outcome=True)

    def _both(text):
        tokens = set(text.split())
        return INTERVENTION in tokens and COMPARATOR in tokens

    _groups = {
        "train spans": train_table[train_table.source == "span"],
        "train sentences": train_table[train_table.source == "sentence"],
        "validation cited": validation_table[validation_table.evidence_match],
    }
    _plain_val = _mask(_groups["validation cited"], with_short_forms=False)
    _coverage = pd.DataFrame({name: {"names an arm": frame.masked.map(names_an_arm).mean(),
                                     "names both arms": frame.masked.map(_both).mean()}
                              for name, frame in _groups.items()}).T
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _coverage.plot.bar(ax=_ax, rot=0)
    _ax.set_ylim(0, 1)
    _ax.set_ylabel("share of texts")
    _ax.set_title("How often arm masking fires")
    _gain = _coverage.loc["validation cited", "names an arm"] - pd.Series(_plain_val).map(names_an_arm).mean()
    _directional = train_table[train_table.label != "no significant difference"]
    swap_share = float(_directional.masked.map(names_an_arm).mean())
    guard.fig(7, "masking_coverage", _fig,
              f"Arm placeholders appear in {_coverage.loc['validation cited', 'names an arm']:.0%} of validation "
              f"cited passages and both arms in {_coverage.loc['validation cited', 'names both arms']:.0%}; "
              f"short forms defined in the article add {_gain:.1%} points. Only texts that name an arm can "
              f"teach or use arm order ({swap_share:.0%} of directional training rows can be arm-swapped).",
              state_dir=PIPE)
    print(_coverage.round(3).to_dict(), {"short_form_gain_validation": round(float(_gain), 4),
                                          "swap_eligible_directional_train": round(swap_share, 3)})
    return (swap_share,)


@app.cell
def _(COMPARATOR, INTERVENTION, PIPE, anchored_terms, guard, np, plt, train_table):
    # Step 7: does tying a direction word to the nearest arm sharpen it? Training rows only.
    _directional = train_table[train_table.label != "no significant difference"]
    _features = [set(anchored_terms(t)) for t in _directional.masked]
    _increased = (_directional.label == "significantly increased").to_numpy()
    _base = float(_increased.mean())
    _words = ["higher", "increased", "more", "lower", "reduced", "decreased"]
    _kinds = {
        "word anywhere": lambda w: {w},
        "next to the intervention": lambda w: {f"{INTERVENTION}>{w}", f"{w}<{INTERVENTION}"},
        "next to the comparator": lambda w: {f"{COMPARATOR}>{w}", f"{w}<{COMPARATOR}"},
    }
    _share = {kind: [] for kind in _kinds}
    for _w in _words:
        for _kind, _make in _kinds.items():
            _keys = _make(_w)
            _hit = np.array([bool(_keys & f) for f in _features])
            _share[_kind].append(float(_increased[_hit].mean()) if _hit.sum() >= 20 else np.nan)
    _fig, _ax = plt.subplots(figsize=(9, 4))
    _x = np.arange(len(_words))
    for _k, (_kind, _values) in enumerate(_share.items()):
        _ax.bar(_x + 0.27 * (_k - 1), _values, width=0.27, label=_kind)
    _ax.axhline(_base, color="black", ls="--", lw=1)
    _ax.set_xticks(_x)
    _ax.set_xticklabels(_words)
    _ax.set_ylim(0, 1)
    _ax.set_ylabel("share 'increased' (directional training rows)")
    _ax.legend(fontsize=8)
    _ax.set_title("Direction words are sharper when tied to an arm")
    _gap = lambda kind: np.nanmean([abs(v - _base) for v in _share[kind]])
    guard.fig(7, "anchored_direction_words", _fig,
              f"A direction word anywhere in the evidence moves the share of 'increased' results {_gap('word anywhere'):.0%} "
              f"from the base rate on average; tied to the intervention (within 3 words) it moves {_gap('next to the intervention'):.0%}, "
              f"and tied to the comparator {_gap('next to the comparator'):.0%}, because 'higher than placebo' and "
              "'higher in the placebo group' point opposite ways. The features keep the arm's neighbouring word for this reason.",
              state_dir=PIPE)
    print({k: [round(v, 3) for v in vals] for k, vals in _share.items()}, "base", round(_base, 3))
    return


@app.cell
def _(Counter, PIPE, WORK, anchored_terms, guard, pd, plt, train_table, validation_directions,
      validation_table):
    # Step 8: preprocessing. TF-IDF over the anchored features, fitted on training text only;
    # validation is only transformed later, inside the same pipeline object as the model.
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(analyzer=anchored_terms, min_df=2, sublinear_tf=True)
    vectorizer.fit(train_table.masked)
    _terms = pd.Series(vectorizer.get_feature_names_out())
    _anchored = set(_terms[_terms.str.contains("[<>]", regex=True)])
    _directional = train_table[train_table.label != "no significant difference"]
    _rows_with, _increased = Counter(), Counter()
    for _text, _label in zip(_directional.masked, _directional.label):
        for _f in set(anchored_terms(_text)) & _anchored:
            _rows_with[_f] += 1
            _increased[_f] += _label == "significantly increased"
    _table = pd.DataFrame([(f, n, _increased[f] / n) for f, n in _rows_with.items() if n >= 60],
                          columns=["feature", "rows", "share_increased"])
    _base = float((_directional.label == "significantly increased").mean())
    _table["lean"] = (_table.share_increased - _base).abs()
    _top = _table.sort_values("lean").tail(18).sort_values("share_increased")
    _fig, _ax = plt.subplots(figsize=(8, 6))
    _ax.barh(_top.feature, _top.share_increased, color=plt.cm.coolwarm(_top.share_increased))
    _ax.axvline(_base, color="black", ls="--", lw=1)
    _ax.set_xlim(0, 1)
    _ax.set_xlabel("share 'increased' among directional training rows with the feature")
    _ax.set_title("Most direction-revealing arm-anchored features (at least 60 rows)")
    _common = _table.sort_values("rows").tail(20)
    guard.fig(8, "anchored_features_by_direction", _fig,
              f"The TF-IDF vocabulary fitted on training text has {len(_terms):,} features, {len(_anchored):,} of them "
              f"tied to an arm. The strongest frequent ones put 'increased' at {_top.share_increased.min():.0%} to "
              f"{_top.share_increased.max():.0%} against a base rate of {_base:.0%}, while the 20 most common move it only "
              f"{_common.lean.mean():.0%} on average: the signal is concentrated in a minority of rows, as the coverage "
              "figure predicts.",
              state_dir=PIPE)
    train_table.to_pickle(WORK / "train.pkl")
    validation_table.to_pickle(WORK / "validation.pkl")
    validation_directions.to_pickle(WORK / "validation_directions.pkl")
    print({"vocabulary": len(_terms), "anchored": len(_anchored)})
    print(_top[["feature", "rows", "share_increased"]].round(3).to_string(index=False))
    return


if __name__ == "__main__":
    app.run()
