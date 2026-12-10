import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import sys
    from pathlib import Path

    import joblib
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
    from outcomecheck.direction import (ANCHOR_WINDOW, ARM_SWAP, COMPARATOR, INTERVENTION, P_NOT_SIGNIFICANT,
                                        P_SIGNIFICANT, class_probabilities)
    from outcomecheck.encoder import LABELS

    WORK = PIPE / "work"
    train = pd.read_pickle(WORK / "train.pkl")
    validation = pd.read_pickle(WORK / "validation.pkl")
    step12 = json.loads((PIPE / "step12_results.json").read_text())
    bundle = joblib.load(WORK / "direction_candidate.joblib")
    population = validation[validation.evidence_match].reset_index(drop=True)
    NULL = "no significant difference"
    OPPOSITE = {"significantly increased": "significantly decreased", "significantly decreased": "significantly increased"}
    DIRECTION_WORDS = {"higher", "increased", "increase", "more", "greater", "longer", "improved", "better",
                       "lower", "reduced", "reduction", "decreased", "decrease", "less", "fewer", "shorter", "worse"}
    return (ANCHOR_WINDOW, ARM_SWAP, COMPARATOR, DIRECTION_WORDS, INTERVENTION, LABELS, NULL, OPPOSITE, PIPE,
            P_NOT_SIGNIFICANT, P_SIGNIFICANT, ROOT, bundle, class_probabilities, guard, json, mo, np, pd, plt,
            population, step12, train)


@app.cell
def _(mo):
    mo.md(
        """
        # Steps 13-14: where the adopted reader fails, and the single test-set score

        Step 13 uses validation only. Step 14 scores the deployed artifact once on the frozen official test
        population through `guard.final_test`, which refuses a second call.
        """
    )
    return


@app.cell
def _(ANCHOR_WINDOW, ARM_SWAP, COMPARATOR, DIRECTION_WORDS, INTERVENTION, LABELS, OPPOSITE, P_NOT_SIGNIFICANT,
      P_SIGNIFICANT, bundle, class_probabilities, np, population, step12):
    # Candidate readings for the 472 prompts, exactly as step 12 produced them.
    _order = [list(bundle["model"].classes_).index(name) for name in LABELS]
    _text = class_probabilities(bundle["model"], population[bundle["column"]], symmetric=bundle["config"]["swap"])[:, _order]
    _encoder = population[[f"enc_{name.split()[-1]}" for name in LABELS]].to_numpy()
    probs = (_text + _encoder) / 2 if step12["candidate"] == "average with encoder" else _text
    frame = population.assign(
        predicted=[LABELS[i] for i in probs.argmax(1)], confidence=probs.max(1),
        encoder=[LABELS[i] for i in _encoder.argmax(1)])

    def near_arm(text):
        tokens = text.split()
        arms = [i for i, t in enumerate(tokens) if t in ARM_SWAP]
        return any(t in DIRECTION_WORDS and any(abs(i - a) <= ANCHOR_WINDOW for a in arms) for i, t in enumerate(tokens))

    def arms_named(text):
        tokens = set(text.split())
        return {2: "both arms", 1: "one arm", 0: "no arm"}[(INTERVENTION in tokens) + (COMPARATOR in tokens)]

    def pvalues(text):
        tokens = set(text.split())
        return ("significant P" if P_SIGNIFICANT in tokens else "") + (" and " if {P_SIGNIFICANT, P_NOT_SIGNIFICANT} <= tokens else "") + \
               ("non-significant P" if P_NOT_SIGNIFICANT in tokens else "") or "no P value"

    frame["arms"] = frame.masked.map(arms_named)
    frame["pvalue"] = frame.masked.map(pvalues)
    frame["direction_near_arm"] = frame.masked.map(near_arm)
    frame["correct"] = frame.predicted == frame.label
    frame["encoder_correct"] = frame.encoder == frame.label
    frame["reversed"] = frame.apply(lambda r: OPPOSITE.get(r.label) == r.predicted, axis=1)
    frame["encoder_reversed"] = frame.apply(lambda r: OPPOSITE.get(r.label) == r.encoder, axis=1)
    return frame, near_arm


@app.cell
def _(NULL, PIPE, frame, guard, pd, plt):
    # Step 13: performance by slice.
    _directional = frame[frame.label != NULL]
    _rows = []
    for _column, _title in (("arms", "arm names in the cited passage"), ("pvalue", "P values in the cited passage")):
        for _value, _part in frame.groupby(_column):
            _d = _part[_part.label != NULL]
            _rows.append({"slice": f"{_value}", "kind": _title, "prompts": len(_part),
                          "candidate accuracy": _part.correct.mean(), "encoder accuracy": _part.encoder_correct.mean(),
                          "candidate reversals": _d.reversed.mean() if len(_d) else float("nan"),
                          "encoder reversals": _d.encoder_reversed.mean() if len(_d) else float("nan")})
    slices = pd.DataFrame(_rows)
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    _labels = [f"{r.slice} (n={r.prompts})" for r in slices.itertuples()]
    _y = range(len(slices))
    for _ax, _metric, _title in ((_axes[0], "accuracy", "accuracy (higher is better)"),
                                 (_axes[1], "reversals", "reversal rate (lower is better)")):
        _ax.barh([y - 0.2 for y in _y], slices[f"encoder {_metric}"], height=0.4, label="encoder head", color="#999999")
        _ax.barh([y + 0.2 for y in _y], slices[f"candidate {_metric}"], height=0.4, label="adopted reader", color="#55A868")
        _ax.set_title(_title)
        _ax.set_xlim(0, 1)
    _axes[0].set_yticks(list(_y), _labels)
    _axes[0].invert_yaxis()
    _axes[0].legend(fontsize=8)
    _fig.tight_layout()
    _s = slices.set_index("slice")
    _change = lambda name: f"{_s.loc[name, 'encoder reversals']:.0%} to {_s.loc[name, 'candidate reversals']:.0%}"
    guard.fig(13, "slices", _fig,
              f"Accuracy rises in every slice, but reversals fall only where the cited passage names one arm "
              f"({_change('one arm')}) or none ({_change('no arm')}); where it names both arms they stay at "
              f"{_s.loc['both arms', 'candidate reversals']:.0%} (n={_s.loc['both arms', 'prompts']}). The arm-anchored "
              f"features do not yet tell which of two named arms is higher. Passages without a P value gain most "
              f"({_change('no P value')}).",
              state_dir=PIPE)
    print(slices.round(3).to_string(index=False))
    return (slices,)


@app.cell
def _(PIPE, frame, guard, np, plt):
    # Step 13: calibration of the adopted reader's predicted-class probability.
    _edges = np.linspace(frame.confidence.min(), 1.0, 9)
    _bins = np.clip(np.digitize(frame.confidence, _edges[1:-1]), 0, len(_edges) - 2)
    _stats = [(frame.confidence[_bins == b].mean(), frame.correct[_bins == b].mean(), int((_bins == b).sum()))
              for b in range(len(_edges) - 1) if (_bins == b).sum()]
    ece = float(sum(n * abs(c - a) for c, a, n in _stats) / len(frame))
    _fig, _ax = plt.subplots(figsize=(5.5, 5))
    _ax.plot([0, 1], [0, 1], ls="--", color="black", lw=1)
    _ax.plot([s[0] for s in _stats], [s[1] for s in _stats], marker="o")
    for c, a, n in _stats:
        _ax.annotate(str(n), (c, a), textcoords="offset points", xytext=(4, -10), fontsize=8)
    _ax.set_xlabel("mean predicted probability (bin)")
    _ax.set_ylabel("share correct")
    _ax.set_title("Calibration of the adopted reader (validation)")
    _top = frame.nlargest(100, "confidence")
    guard.fig(13, "calibration", _fig,
              f"Expected calibration error {ece:.3f}. The 100 most confident readings are {_top.correct.mean():.0%} correct, "
              "so probability ranks answers usefully; the verified mode's thresholds are fitted on validation per "
              "finding group, which absorbs the remaining miscalibration.",
              state_dir=PIPE)
    print({"ece": round(ece, 4), "top100_correct": round(float(_top.correct.mean()), 3)})
    return


@app.cell
def _(NULL, frame, near_arm, train):
    # Step 13: why arm swapping hurt in cross-validation (hypothesis check on training rows), and the
    # most confident mistakes on validation.
    _d = train[(train.label != NULL)]
    _named = _d[_d.masked.str.contains("xxinterv|xxcompar")]
    _far = 1 - _named.masked.map(near_arm).mean()
    print(f"directional training rows naming an arm: {len(_named):,}; with no direction word within the window of an arm: {_far:.1%}")
    _wrong = frame[~frame.correct].nlargest(10, "confidence")
    for _r in _wrong.itertuples():
        print(f"{_r.prompt_id:>6} gold={_r.label:<26} predicted={_r.predicted:<26} p={_r.confidence:.2f} "
              f"[{_r.arms}; {_r.pvalue}] {_r.masked[:160]}")
    return


@app.cell
def _(LABELS, OPPOSITE, PIPE, ROOT, guard, json, np, pd):
    # Step 14: the deployed verified-mode reader, scored once on the frozen official test population.
    # The encoder head's readings of the same cited passages are recorded in the same pass, so the
    # comparison costs no second look. guard.final_test refuses to run twice.
    from sklearn.metrics import f1_score
    from outcomecheck.inference import TrialAgent, read_publication

    _state = json.loads((PIPE / guard.STATE_FILE).read_text())
    _result_path = PIPE / "step14_results.json"
    if _state["test_touches"] >= 1:
        print("The frozen test population was already scored once:", _result_path.read_text())
    else:
        _frozen = pd.read_pickle(PIPE / "work" / "test_frozen.pkl")
        _agent = TrialAgent(ROOT / "artifacts" / "models", threads=4)
        _encoder_labels = []

        def read_direction(features):
            labels = []
            for row in features.itertuples():
                _agent._select(read_publication(ROOT / "data" / "prepared" / "runtime" / "articles" / f"{row.pmcid}.txt"))
                q = {"prompt_id": row.prompt_id, "pmcid": row.pmcid, "intervention": row.intervention,
                     "comparator": row.comparator, "outcome": row.outcome}
                chosen, label, _ = _agent.first_choice(q)
                if _agent.index.passages[chosen].start != row.start:
                    raise RuntimeError(f"the cited passage for {row.prompt_id} differs from the frozen one")
                labels.append(label)
                _encoder_labels.append(_agent.candidates(q)[1][chosen][1])
            return labels

        def macro_f1(gold, predicted):
            return f1_score(gold, predicted, labels=list(LABELS), average="macro", zero_division=0)

        _predictions = []
        _score = guard.final_test(lambda f: _predictions.extend(read_direction(f)) or _predictions, _frozen,
                                  target="label", metric_fn=macro_f1, state_dir=PIPE, pipeline_md=PIPE / "PIPELINE.md")
        _gold = _frozen.label.to_numpy()

        def summary(predicted):
            predicted = np.asarray(predicted)
            directional = np.array([g in OPPOSITE for g in _gold])
            reversed_ = np.array([OPPOSITE.get(g) == p for g, p in zip(_gold, predicted)])
            return {"macro_f1": float(macro_f1(_gold, predicted)), "accuracy": float((predicted == _gold).mean()),
                    "reversal_rate": float(reversed_[directional].mean()),
                    "increased_decreased_swaps": int(reversed_.sum())}

        _new, _old = summary(_predictions), summary(_encoder_labels)
        _rng = np.random.default_rng(2026)
        _articles = _frozen.pmcid.unique()
        _rows_of = {a: np.flatnonzero(_frozen.pmcid.to_numpy() == a) for a in _articles}
        _deltas = []
        for _ in range(2000):
            _rows = np.concatenate([_rows_of[a] for a in _rng.choice(_articles, size=len(_articles))])
            _g, _p, _e = _gold[_rows], np.asarray(_predictions)[_rows], np.asarray(_encoder_labels)[_rows]
            _d = np.array([g in OPPOSITE for g in _g])
            _deltas.append((macro_f1(_g, _p) - macro_f1(_g, _e),
                            np.mean([OPPOSITE.get(g) == p for g, p in zip(_g[_d], _p[_d])])
                            - np.mean([OPPOSITE.get(g) == e for g, e in zip(_g[_d], _e[_d])])))
        _deltas = np.array(_deltas)
        _result = {"population": int(len(_frozen)), "articles": int(len(_articles)), "guard_macro_f1": _score,
                   "adopted_reader": _new, "encoder_head": _old,
                   "difference_95ci": {"macro_f1": [float(np.percentile(_deltas[:, 0], q)) for q in (2.5, 97.5)],
                                       "reversal_rate": [float(np.percentile(_deltas[:, 1], q)) for q in (2.5, 97.5)]}}
        _result_path.write_text(json.dumps(_result, indent=2) + "\n")
        print(json.dumps(_result, indent=2))
    return


if __name__ == "__main__":
    app.run()
