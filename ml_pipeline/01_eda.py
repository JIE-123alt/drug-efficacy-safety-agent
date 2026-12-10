import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import re
    import sys
    from functools import lru_cache
    from pathlib import Path

    import marimo as mo
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    PIPE = Path(__file__).resolve().parent
    ROOT = PIPE.parent
    for _p in (str(ROOT), str(PIPE)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import guard
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    from outcomecheck.retrieval import terms

    DATA = ROOT / "data" / "prepared"
    return DATA, ENGLISH_STOP_WORDS, PIPE, guard, json, lru_cache, mo, pd, plt, re, terms


@app.cell
def _(mo):
    mo.md(
        """
        # Steps 1-3: what the direction classifier will learn from

        One row per human-written prompt in the **train** and **validation** splits: the intervention,
        comparator and outcome, the annotated evidence text and the consensus result. Test prompts are
        excluded here and only counted, so nothing about the held-out labels shapes the design.
        """
    )
    return


@app.cell
def _(DATA, ENGLISH_STOP_WORDS, json, lru_cache, re, terms):
    HIGH = re.compile(r"\b(?:higher|greater|increased?|increases|more|elevated|longer|larger)\b", re.I)
    LOW = re.compile(r"\b(?:lower|less|fewer|decreased?|decreases|reduced|reductions?|shorter|smaller)\b", re.I)
    PVALUE = re.compile(r"\bp\s*(?:[- ]?values?\s*)?(?:was|were|of)?\s*(=|<|>|≤|≥|less than|greater than)\s*(0?\.\d+|1(?:\.0+)?)\b", re.I)

    def jsonl(path):
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]

    @lru_cache(maxsize=4)
    def article(pmcid):
        return (DATA / "runtime" / "articles" / f"{pmcid}.txt").read_bytes().decode("utf-8")

    def content(text):
        return {t for t in terms(text) if t not in ENGLISH_STOP_WORDS and not t.isnumeric() and len(t) > 1}

    def pvalue_kind(text):
        kinds = set()
        for op, value in PVALUE.findall(text):
            value, op = float(value), op.lower()
            if op in {"<", "≤", "less than"}:
                kinds.add("significant" if value <= 0.05 else "other")
            elif op in {">", "≥", "greater than"}:
                kinds.add("not significant" if value >= 0.05 else "other")
            else:
                kinds.add("significant" if value < 0.05 else "not significant")
        kinds.discard("other")
        if not kinds:
            return "none"
        return kinds.pop() if len(kinds) == 1 else "mixed"

    def direction_kind(text):
        up, down = bool(HIGH.search(text)), bool(LOW.search(text))
        return {(False, False): "none", (True, False): "higher", (False, True): "lower"}.get((up, down), "both")

    return article, content, direction_kind, jsonl, pvalue_kind


@app.cell
def _(DATA, article, content, direction_kind, jsonl, pd, pvalue_kind, terms):
    records = []
    for split in ("train", "validation"):
        questions = {str(r["prompt_id"]): r for r in jsonl(DATA / "runtime" / f"{split}.jsonl")}
        for g in sorted(jsonl(DATA / "gold" / f"{split}.jsonl"), key=lambda r: r["pmcid"]):
            q = questions[str(g["prompt_id"])]
            text = article(q["pmcid"])
            evidence = " ".join(text[s["start"]:s["end"]] for s in g["spans"])
            words = set(terms(evidence))
            arm_i, arm_c = content(q["intervention"]), content(q["comparator"])
            only_i, only_c = arm_i - arm_c, arm_c - arm_i
            records.append({
                "split": split, "pmcid": q["pmcid"], "prompt_id": str(g["prompt_id"]), "label": g["label"],
                "n_spans": len(g["spans"]), "evidence_chars": len(evidence),
                "endpoint_words": len(content(q["outcome"])),
                "intervention_words": len(arm_i), "comparator_words": len(arm_c),
                "arms_share_words": bool(arm_i & arm_c),
                "intervention_named": bool(only_i & words), "comparator_named": bool(only_c & words),
                "pvalues": pvalue_kind(evidence), "direction_words": direction_kind(evidence),
            })
    manifest = pd.DataFrame(records)
    n_test_prompts = len(jsonl(DATA / "gold" / "test.jsonl"))
    print(f"manifest: {manifest.shape[0]} prompts x {manifest.shape[1]} columns "
          f"({(manifest.split == 'train').sum()} train, {(manifest.split == 'validation').sum()} validation); "
          f"{n_test_prompts} test prompts excluded")
    manifest.head()
    return manifest, n_test_prompts


@app.cell
def _(PIPE, guard, json, manifest):
    profile = guard.profile(manifest, target="label", group_col="pmcid", state_dir=PIPE)
    print(json.dumps({"traits": profile["traits"], "leakage_suspects": profile["leakage_suspects"],
                      "duplicates": profile["duplicates"], "target": profile["target"]}, indent=1))
    return (profile,)


@app.cell
def _(PIPE, guard, manifest):
    required = guard.eda_figures(manifest, target="label", state_dir=PIPE)
    print("required figures:", [p.name for p in required])
    return


@app.cell
def _(PIPE, guard, manifest, plt):
    _train = manifest[manifest.split == "train"]
    _labels = ["significantly increased", "significantly decreased", "no significant difference"]
    _named = _train.groupby("label")[["intervention_named", "comparator_named"]].mean().reindex(_labels)
    _both = (_train.intervention_named & _train.comparator_named).groupby(_train.label).mean().reindex(_labels)
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _x = range(len(_labels))
    for _k, (_col, _vals) in enumerate([("intervention named", _named.intervention_named),
                                         ("comparator named", _named.comparator_named), ("both named", _both)]):
        _ax.bar([i + 0.27 * (_k - 1) for i in _x], _vals.to_numpy(), width=0.27, label=_col)
    _ax.set_xticks(list(_x))
    _ax.set_xticklabels(["increased", "decreased", "no difference"])
    _ax.set_ylabel("share of training prompts")
    _ax.set_ylim(0, 1)
    _ax.legend()
    _ax.set_title("Do the evidence sentences name the treatment arms?")
    _directional = _train[_train.label != "no significant difference"]
    arms_both_directional = float((_directional.intervention_named & _directional.comparator_named).mean())
    arms_none_directional = float((~_directional.intervention_named & ~_directional.comparator_named).mean())
    guard.fig(2, "arm_names_in_evidence", _fig,
              f"In {arms_both_directional:.0%} of directional training examples the evidence names both arms with "
              f"words unique to each, and in {arms_none_directional:.0%} it names neither. Replacing arm names with "
              "placeholders can only teach direction where arms are named, so this caps what masking can add.",
              state_dir=PIPE)
    return arms_both_directional, arms_none_directional


@app.cell
def _(PIPE, guard, manifest, pd, plt):
    _train = manifest[manifest.split == "train"]
    _order = ["significant", "not significant", "mixed", "none"]
    _table = pd.crosstab(_train.label, _train.pvalues, normalize="index").reindex(columns=_order, fill_value=0)
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _left = pd.Series(0.0, index=_table.index)
    for _col in _order:
        _ax.barh(_table.index, _table[_col], left=_left, label=_col)
        _left += _table[_col]
    _ax.set_xlabel("share of training prompts")
    _ax.legend(title="P values in evidence", fontsize=8)
    _ax.set_title("Reported P values by annotated result")
    pvalue_none = float((_train.pvalues == "none").mean())
    nsd_sig = float(_table.loc["no significant difference", "significant"])
    guard.fig(2, "pvalues_by_label", _fig,
              f"{pvalue_none:.0%} of training evidence states no P value, so significance must often be read from "
              f"wording. Only {nsd_sig:.0%} of no-difference evidence reports a significant P value, so mapping "
              "P values to placeholder tokens should help separate null from significant findings.",
              state_dir=PIPE)
    return


@app.cell
def _(PIPE, guard, manifest, pd, plt):
    _train = manifest[manifest.split == "train"]
    _order = ["higher", "lower", "both", "none"]
    _table = pd.crosstab(_train.label, _train.direction_words, normalize="index").reindex(columns=_order, fill_value=0)
    _fig, _ax = plt.subplots(figsize=(8, 4))
    _left = pd.Series(0.0, index=_table.index)
    for _col in _order:
        _ax.barh(_table.index, _table[_col], left=_left, label=_col)
        _left += _table[_col]
    _ax.set_xlabel("share of training prompts")
    _ax.legend(title="Direction words", fontsize=8)
    _ax.set_title("Direction words by annotated result")
    inc_lower = float(_table.loc["significantly increased", "lower"])
    dec_higher = float(_table.loc["significantly decreased", "higher"])
    guard.fig(2, "direction_words_by_label", _fig,
              f"{inc_lower:.0%} of 'increased' evidence uses only lowering words and {dec_higher:.0%} of 'decreased' "
              "evidence uses only raising words, because direction depends on which arm the sentence puts first. "
              "A word list cannot read direction; arm order has to be part of the input.",
              state_dir=PIPE)
    return


@app.cell
def _(PIPE, guard, manifest, plt):
    _per_article = manifest[manifest.split == "train"].groupby("pmcid").size()
    _fig, _ax = plt.subplots(figsize=(7, 3.5))
    _ax.hist(_per_article, bins=range(1, int(_per_article.max()) + 2))
    _ax.set_xlabel("prompts per article")
    _ax.set_ylabel("articles")
    _ax.set_title("Prompts share articles")
    guard.fig(2, "prompts_per_article", _fig,
              f"Training articles carry a median of {_per_article.median():.0f} prompts (max {_per_article.max()}). "
              "Prompts from one article share wording and arms, so any validation resampling must keep articles "
              "together, as the official article-level splits already do.",
              state_dir=PIPE)
    return


@app.cell
def _(arms_both_directional, arms_none_directional, manifest, n_test_prompts):
    _t = manifest[manifest.split == "train"]
    summary = {
        "train_prompts": int(len(_t)), "validation_prompts": int((manifest.split == "validation").sum()),
        "test_prompts_excluded": n_test_prompts,
        "train_label_share": _t.label.value_counts(normalize=True).round(3).to_dict(),
        "arms_share_words": round(float(_t.arms_share_words.mean()), 3),
        "directional_both_arms_named": round(arms_both_directional, 3),
        "directional_no_arm_named": round(arms_none_directional, 3),
        "multi_span_prompts": round(float((_t.n_spans > 1).mean()), 3),
        "median_evidence_chars": float(_t.evidence_chars.median()),
    }
    print(summary)
    return


if __name__ == "__main__":
    app.run()
