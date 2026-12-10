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
    from joblib import Parallel, delayed
    from sklearn.metrics import confusion_matrix, f1_score
    from sklearn.model_selection import GroupKFold

    PIPE = Path(__file__).resolve().parent
    ROOT = PIPE.parent
    for _p in (str(ROOT), str(PIPE)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    import guard
    from outcomecheck.calibrate import fit as fit_thresholds
    from outcomecheck.direction import class_probabilities, text_pipeline, with_swaps
    from outcomecheck.encoder import LABELS
    from outcomecheck.retrieval import baseline_text
    from outcomecheck.verify import finding_group

    WORK = PIPE / "work"
    train = pd.read_pickle(WORK / "train.pkl")
    validation = pd.read_pickle(WORK / "validation.pkl")
    directions = pd.read_pickle(WORK / "validation_directions.pkl")
    population = validation[validation.evidence_match].reset_index(drop=True)
    NULL = "no significant difference"
    OPPOSITE = {"significantly increased": "significantly decreased", "significantly decreased": "significantly increased"}
    print(f"train rows {len(train):,}; validation prompts {len(validation):,}; primary population {len(population):,}")
    return (LABELS, NULL, OPPOSITE, PIPE, Parallel, ROOT, WORK, baseline_text, class_probabilities,
            confusion_matrix, delayed, directions, f1_score, finding_group, fit_thresholds, guard,
            joblib, json, mo, np, pd, plt, population, text_pipeline, train, validation, with_swaps,
            GroupKFold)


@app.cell
def _(mo):
    mo.md(
        """
        # Steps 9-12: baselines, cross-validated training, validation comparison

        The procedure was written into PIPELINE.md before this notebook ran. Cross-validation holds out
        whole articles; validation is used once, at the end, for the comparison and the adoption rule.
        """
    )
    return


@app.cell
def _(LABELS, NULL, OPPOSITE, f1_score, np):
    def scores(gold, predicted):
        gold, predicted = list(gold), list(predicted)
        directional = [(g, p) for g, p in zip(gold, predicted) if g != NULL]
        return {
            "macro_f1": float(f1_score(gold, predicted, labels=list(LABELS), average="macro", zero_division=0)),
            "accuracy": float(np.mean([g == p for g, p in zip(gold, predicted)])),
            "reversal_rate": float(np.mean([p == OPPOSITE[g] for g, p in directional])) if directional else 0.0,
        }

    def prompt_weights(frame):
        return (1.0 / frame.groupby("prompt_id").prompt_id.transform("size")).to_numpy()

    def held_out_text(frame):
        """One text per prompt: the covering sentence when there is one, otherwise the first span."""
        ordered = frame.assign(_rank=(frame.source != "sentence").astype(int)).sort_values(["prompt_id", "_rank"], kind="stable")
        return ordered.drop_duplicates("prompt_id").drop(columns="_rank")

    return held_out_text, prompt_weights, scores


@app.cell
def _(LABELS, NULL, PIPE, ROOT, baseline_text, guard, joblib, np, pd, plt, population, scores, train):
    # Step 9: baselines on the primary population.
    _majority = train.drop_duplicates("prompt_id").label.mode()[0]
    _encoder = population[[f"enc_{name.split()[-1]}" for name in LABELS]].to_numpy()
    encoder_labels = [LABELS[i] for i in _encoder.argmax(1)]
    _tfidf = joblib.load(ROOT / "artifacts" / "models" / "baseline.joblib")
    _docs = [baseline_text(row._asdict(), row.text) for row in population.itertuples()]
    baseline_rows = {
        "majority class": scores(population.label, [_majority] * len(population)),
        "encoder effect head": scores(population.label, encoder_labels),
        "unmasked TF-IDF baseline": scores(population.label, _tfidf.predict(_docs)),
    }
    _table = pd.DataFrame(baseline_rows).T
    _fig, _ax = plt.subplots(figsize=(8, 3.6))
    _table[["macro_f1", "reversal_rate"]].plot.barh(ax=_ax)
    _ax.set_xlim(0, 1)
    _ax.set_title(f"Baselines on {len(population)} validation prompts with matching cited evidence")
    _ax.invert_yaxis()
    _enc = baseline_rows["encoder effect head"]
    guard.fig(9, "baselines", _fig,
              f"The majority class ('{_majority}') scores macro-F1 {baseline_rows['majority class']['macro_f1']:.2f}. "
              f"The encoder head scores {_enc['macro_f1']:.2f} and reverses {_enc['reversal_rate']:.1%} of directional "
              f"results; the unmasked TF-IDF baseline scores {baseline_rows['unmasked TF-IDF baseline']['macro_f1']:.2f} "
              f"and reverses {baseline_rows['unmasked TF-IDF baseline']['reversal_rate']:.1%}. These are the lines to beat.",
              state_dir=PIPE)
    print(_table.round(4).to_string())
    return baseline_rows, encoder_labels


@app.cell
def _(GroupKFold, Parallel, class_probabilities, delayed, held_out_text, np, prompt_weights, scores,
      text_pipeline, train, with_swaps):
    # Steps 10-11: article-grouped cross-validation on train only.
    _folds = list(GroupKFold(n_splits=5).split(train, groups=train.pmcid))

    def _run(config, fold):
        fit_rows, held_rows = train.iloc[_folds[fold][0]], train.iloc[_folds[fold][1]]
        if config["text"] == "spans":
            fit_rows = fit_rows[fit_rows.source == "span"]
        column = "masked_outcome" if config["outcome"] else "masked"
        texts, labels, weights = fit_rows[column].tolist(), fit_rows.label.tolist(), prompt_weights(fit_rows)
        if config["swap"]:
            texts, labels, weights = with_swaps(texts, labels, weights)
        model = text_pipeline(config["c"]).fit(texts, labels, logisticregression__sample_weight=np.asarray(weights))
        held = held_out_text(held_rows)
        probabilities = class_probabilities(model, held[column], symmetric=config["swap"])
        return scores(held.label, model.classes_[probabilities.argmax(1)])

    def cross_validate(configs):
        jobs = [(c, f) for c in configs for f in range(len(_folds))]
        results = Parallel(n_jobs=4)(delayed(_run)(c, f) for c, f in jobs)
        rows = []
        for config in configs:
            per_fold = [r for (c, _), r in zip(jobs, results) if c is config]
            rows.append({**config, **{k: float(np.mean([r[k] for r in per_fold])) for k in per_fold[0]},
                         "macro_f1_sd": float(np.std([r["macro_f1"] for r in per_fold]))})
        return rows

    _stage1 = [{"c": 3.0, "outcome": o, "text": t, "swap": s}
               for o in (False, True) for t in ("spans", "spans+sentences") for s in (False, True)]
    cv_rows = cross_validate(_stage1)
    _best = max(cv_rows, key=lambda r: r["macro_f1"])
    cv_rows += cross_validate([{**{k: _best[k] for k in ("outcome", "text", "swap")}, "c": c} for c in (0.3, 1.0, 10.0)])
    winner = {k: v for k, v in max(cv_rows, key=lambda r: r["macro_f1"]).items() if k in ("c", "outcome", "text", "swap")}
    print("winner", winner)
    return cv_rows, winner


@app.cell
def _(PIPE, cv_rows, guard, pd, plt, winner):
    _table = pd.DataFrame(cv_rows)
    _table["config"] = _table.apply(lambda r: f"C={r.c:g} | outcome {'masked' if r.outcome else 'kept'} | "
                                              f"{r.text} | swap {'on' if r.swap else 'off'}", axis=1)
    _table = _table.sort_values("macro_f1")
    _fig, _ax = plt.subplots(figsize=(9, 5))
    _ax.barh(_table.config, _table.macro_f1, xerr=_table.macro_f1_sd, color="#4C72B0")
    _ax.set_xlim(max(0.0, _table.macro_f1.min() - 0.08), min(1.0, _table.macro_f1.max() + 0.05))
    _ax.set_xlabel("cross-validated macro-F1 (5 article folds; bars = fold SD)")
    _ax.set_title("Training configurations, judged on held-out training articles")
    _swap = _table[_table.c == 3.0].groupby("swap")[["macro_f1", "reversal_rate"]].mean()
    _top = _table.iloc[-1]
    guard.fig(11, "cv_configurations", _fig,
              f"Best cross-validated configuration: {_top.config} (macro-F1 {_top.macro_f1:.3f}, reversal rate "
              f"{_top.reversal_rate:.1%}). Averaged over the C=3 grid, arm swap changes macro-F1 from "
              f"{_swap.macro_f1[False]:.3f} to {_swap.macro_f1[True]:.3f} and the reversal rate from "
              f"{_swap.reversal_rate[False]:.1%} to {_swap.reversal_rate[True]:.1%}. Differences under one fold SD "
              "are not meaningful.",
              state_dir=PIPE)
    print(_table.drop(columns="config").round(4).to_string(index=False))
    return


@app.cell
def _(LABELS, WORK, class_probabilities, joblib, np, prompt_weights, text_pipeline, train, validation,
      winner, with_swaps):
    # Step 12: refit the winner on all of train and read every validation prompt that has a passage.
    _fit_rows = train[train.source == "span"] if winner["text"] == "spans" else train
    column = "masked_outcome" if winner["outcome"] else "masked"
    _texts, _labels, _weights = _fit_rows[column].tolist(), _fit_rows.label.tolist(), prompt_weights(_fit_rows)
    if winner["swap"]:
        _texts, _labels, _weights = with_swaps(_texts, _labels, _weights)
    final_model = text_pipeline(winner["c"]).fit(_texts, _labels, logisticregression__sample_weight=np.asarray(_weights))
    _has_text = validation.text.str.len() > 0
    _order = [list(final_model.classes_).index(name) for name in LABELS]
    text_probs = np.full((len(validation), len(LABELS)), np.nan)
    text_probs[_has_text.to_numpy()] = class_probabilities(final_model, validation.loc[_has_text, column],
                                                           symmetric=winner["swap"])[:, _order]
    encoder_probs = validation[[f"enc_{name.split()[-1]}" for name in LABELS]].to_numpy()
    joblib.dump({"model": final_model, "config": winner, "column": column}, WORK / "direction_candidate.joblib")
    print("refitted on", len(_texts), "rows")
    return column, encoder_probs, final_model, text_probs


@app.cell
def _(GroupKFold, LABELS, NULL, directions, encoder_probs, finding_group, fit_thresholds, np, pd,
      text_probs, validation):
    # Secondary: the verified mode under article-grouped cross-validated thresholds on validation.
    _gold = dict(zip(validation.prompt_id, validation.label))
    _evidence = dict(zip(validation.prompt_id, validation.evidence_match))
    _folds = list(GroupKFold(n_splits=5).split(directions, groups=directions.pmcid))

    def verified(probs):
        reading = {}
        for pid, p in zip(validation.prompt_id, probs):
            if not np.isnan(p).any():
                reading[pid] = (LABELS[int(p.argmax())], float(p.max()))
        rows = directions.assign(
            label=directions.prompt_id.map(lambda pid: reading.get(pid, (None, 0.0))[0]),
            prob=directions.prompt_id.map(lambda pid: reading.get(pid, (None, 0.0))[1]))
        rows["eligible"] = rows.passes_checks & rows.label.notna()
        rows["answered"] = False
        for fit_idx, held_idx in _folds:
            part = rows.iloc[fit_idx]
            part = part[part.eligible]
            cuts = fit_thresholds([(finding_group(l), p, l == _gold[pid]) for l, p, pid in
                                   zip(part.label, part.prob, part.prompt_id)], 90, 20)
            held = rows.iloc[held_idx]
            ok = held.eligible & held.apply(lambda r: r.label is not None and cuts[finding_group(r.label)] is not None
                                            and r.prob >= cuts[finding_group(r.label)], axis=1)
            rows.loc[held.index[ok.to_numpy()], "answered"] = True
        rows["label_ok"] = rows.label == rows.prompt_id.map(_gold)
        rows["good"] = rows.answered & rows.label_ok & rows.prompt_id.map(_evidence)
        rows["pair"] = rows.apply(lambda r: (r.pmcid, *sorted((r.prompt_id, r.other_prompt_id))), axis=1)
        pairs = rows.groupby("pair").agg(good=("good", "all"), pmcid=("pmcid", "first"))
        answered = rows[rows.answered]
        directional = answered[answered.label != NULL]
        return {
            "answered": int(len(answered)), "answered_share": float(len(answered) / len(rows)),
            "answered_label_correct": float(answered.label_ok.mean()) if len(answered) else float("nan"),
            "directional_answered": int(len(directional)),
            "directional_precision": float(directional.label_ok.mean()) if len(directional) else float("nan"),
            "pairs_both_correct": int(pairs.good.sum()), "pairs": int(len(pairs)),
            "per_article": pairs.groupby("pmcid").good.sum(),
        }

    blend_probs = (text_probs + encoder_probs) / 2
    downstream = {name: verified(p) for name, p in
                  (("encoder effect head", encoder_probs), ("masked text model", text_probs), ("average with encoder", blend_probs))}
    print(pd.DataFrame({k: {m: v for m, v in d.items() if m != "per_article"} for k, d in downstream.items()}).round(4).to_string())
    return blend_probs, downstream


@app.cell
def _(LABELS, OPPOSITE, NULL, PIPE, baseline_rows, blend_probs, confusion_matrix, downstream,
      encoder_labels, guard, json, np, pd, plt, population, scores, text_probs, validation):
    # Step 12: primary comparison on the 472 prompts, article-cluster bootstrap, adoption rule.
    _mask = validation.evidence_match.to_numpy()
    _text_labels = [LABELS[i] for i in text_probs[_mask].argmax(1)]
    _blend_labels = [LABELS[i] for i in blend_probs[_mask].argmax(1)]
    rows = {**baseline_rows,
            "masked text model": scores(population.label, _text_labels),
            "average with encoder": scores(population.label, _blend_labels)}
    candidate = max(("masked text model", "average with encoder"), key=lambda k: rows[k]["macro_f1"])
    _cand_labels = _text_labels if candidate == "masked text model" else _blend_labels

    _rng = np.random.default_rng(2026)
    _articles = population.pmcid.unique()
    _index = {a: np.flatnonzero(population.pmcid.to_numpy() == a) for a in _articles}
    _gold = population.label.to_numpy()
    _enc = np.asarray(encoder_labels)
    _cand = np.asarray(_cand_labels)
    _pairs_new = downstream[candidate]["per_article"]
    _pairs_old = downstream["encoder effect head"]["per_article"].reindex(_pairs_new.index)
    _deltas = []
    for _ in range(2000):
        _pick = _rng.choice(_articles, size=len(_articles), replace=True)
        _rows = np.concatenate([_index[a] for a in _pick])
        _a, _b = scores(_gold[_rows], _cand[_rows]), scores(_gold[_rows], _enc[_rows])
        _pick_pairs = _rng.choice(_pairs_new.index.to_numpy(), size=len(_pairs_new), replace=True)
        _deltas.append((_a["macro_f1"] - _b["macro_f1"], _a["reversal_rate"] - _b["reversal_rate"],
                        float(_pairs_new[_pick_pairs].sum() - _pairs_old[_pick_pairs].sum())))
    _deltas = np.array(_deltas)
    interval = {name: [float(np.percentile(_deltas[:, i], 2.5)), float(np.percentile(_deltas[:, i], 97.5))]
                for i, name in enumerate(("macro_f1", "reversal_rate", "pairs_both_correct"))}

    _old, _new = rows["encoder effect head"], rows[candidate]
    rule = {
        "a_macro_f1_above_encoder": bool(_new["macro_f1"] > _old["macro_f1"]),
        "b_reversals_below_encoder": bool(_new["reversal_rate"] < _old["reversal_rate"]),
        "c_pairs_not_below_encoder": bool(downstream[candidate]["pairs_both_correct"]
                                          >= downstream["encoder effect head"]["pairs_both_correct"]),
    }
    adopted = all(rule.values())

    _table = pd.DataFrame(rows).T
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    _table.macro_f1.plot.barh(ax=_axes[0], color=["#999999"] * 3 + ["#4C72B0", "#55A868"])
    _table.reversal_rate.plot.barh(ax=_axes[1], color=["#999999"] * 3 + ["#4C72B0", "#55A868"])
    _axes[0].set_title("macro-F1 (higher is better)")
    _axes[1].set_title("reversal rate (lower is better)")
    _axes[0].invert_yaxis()
    _fig.tight_layout()
    guard.fig(12, "validation_comparison", _fig,
              f"On {len(population)} validation prompts, the candidate ({candidate}) scores macro-F1 {_new['macro_f1']:.3f} "
              f"against the encoder's {_old['macro_f1']:.3f} (difference 95% CI {interval['macro_f1'][0]:+.3f} to "
              f"{interval['macro_f1'][1]:+.3f}) and reverses {_new['reversal_rate']:.1%} of directional results against "
              f"{_old['reversal_rate']:.1%} (CI {interval['reversal_rate'][0]:+.1%} to {interval['reversal_rate'][1]:+.1%}). "
              f"Adoption rule {'met' if adopted else 'not met'}.",
              state_dir=PIPE)

    _fig2, _axes2 = plt.subplots(1, 2, figsize=(10, 4))
    _short = ["decreased", "no difference", "increased"]
    for _ax, _name, _pred in ((_axes2[0], "encoder effect head", encoder_labels), (_axes2[1], candidate, _cand_labels)):
        _cm = confusion_matrix(population.label, _pred, labels=list(LABELS))
        _ax.imshow(_cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(_cm):
            _ax.text(j, i, str(v), ha="center", va="center", color="white" if v > _cm.max() / 2 else "black")
        _ax.set_xticks(range(3), _short)
        _ax.set_yticks(range(3), _short)
        _ax.set_xlabel("predicted")
        _ax.set_ylabel("annotated")
        _ax.set_title(_name)
    _fig2.tight_layout()
    _cm_old = confusion_matrix(population.label, encoder_labels, labels=list(LABELS))
    _cm_new = confusion_matrix(population.label, _cand_labels, labels=list(LABELS))
    guard.fig(12, "confusion_matrices", _fig2,
              f"Increased and decreased swapped places {_cm_old[0, 2] + _cm_old[2, 0]} times for the encoder and "
              f"{_cm_new[0, 2] + _cm_new[2, 0]} times for the candidate; directional results read as no difference: "
              f"{_cm_old[0, 1] + _cm_old[2, 1]} against {_cm_new[0, 1] + _cm_new[2, 1]}.",
              state_dir=PIPE)

    _down = {k: {m: v for m, v in d.items() if m != "per_article"} for k, d in downstream.items()}
    _down_delta = int(downstream[candidate]["pairs_both_correct"] - downstream["encoder effect head"]["pairs_both_correct"])
    step12 = {"population": len(population), "rows": rows, "candidate": candidate, "interval_vs_encoder": interval,
              "downstream_cv": _down, "pairs_delta": _down_delta, "adoption_rule": rule, "adopted": adopted}
    (PIPE / "step12_results.json").write_text(json.dumps(step12, indent=2, default=float) + "\n")
    print(json.dumps({k: v for k, v in step12.items() if k != "downstream_cv"}, indent=1, default=float))
    return adopted, candidate, step12


if __name__ == "__main__":
    app.run()
