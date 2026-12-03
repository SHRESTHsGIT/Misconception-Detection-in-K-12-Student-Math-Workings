"""Candidate-level stacking: every source proposes codes; a LightGBM ranker scores (row, candidate) pairs from all
sources' probabilities/ranks plus answer-check and taxonomy features. Out-of-fold on the shared folds.

    python stack_ranker.py --llm q38 --ft ft9b          # sources that are complete on train AND test
"""
import process_naming  # noqa: F401  (process name; must run before vLLM starts)
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from hierarchical_prior import fit, predict
from tfidf_baseline import features as text_features, lr_probs, read_ocr
from blend_predictions import llm_probs
from common import ROOT, classes, folds, load, map3, top3, trace_order
from training_common import ConfigParser, atomic_output, save_json

TOPK = 8


def sources(train, test, cls, args):
    """name -> (P_train_oof, P_test). Every train matrix is out-of-fold."""
    yi = train["root_code"].map({c: i for i, c in enumerate(cls)}).values
    splits = folds(train)
    src = {}
    P = np.zeros((len(train), len(cls)))
    for tr_idx, va_idx in splits:
        P[va_idx] = predict(train.iloc[va_idx], fit(train.iloc[tr_idx], cls, 8, 30))
    src["prior"] = (P, predict(test, fit(train, cls, 8, 30)))
    ocr_tr = read_ocr("train", args.ocr_tag)
    ocr_te = read_ocr("test", args.ocr_tag)
    if args.seeds is not None:
        for split, frame, ocr in (("train", train, ocr_tr), ("test", test, ocr_te)):
            missing = set(frame["trace_id"]) - ocr.keys()
            if missing:
                raise ValueError(f"{args.ocr_tag} {split} OCR missing for {len(missing)} traces.")
    t_tr, m_tr = text_features(train, ocr_tr)
    t_te, m_te = text_features(test, ocr_te)
    cache = ROOT / "out" / f"tfidf_{args.ocr_tag}.npz"
    if cache.exists():
        with np.load(cache) as z:
            src["tfidf"] = (z["oof"], z["test"])
    else:
        P = np.zeros((len(train), len(cls)))
        for tr_idx, va_idx in splits:
            P[va_idx] = lr_probs([t_tr[i] for i in tr_idx], m_tr[tr_idx], yi[tr_idx], [t_tr[i] for i in va_idx],
                                 m_tr[va_idx], len(cls))
        src["tfidf"] = (P, lr_probs(t_tr, m_tr, yi, t_te, m_te, len(cls)))
        with atomic_output(cache, "wb") as file:
            np.savez(file, oof=src["tfidf"][0], test=src["tfidf"][1])
    signals_tr, signals_te = {"rule": m_tr}, {"rule": m_te}
    for tag in args.llm:
        P_tr, pc_tr, _ = llm_probs(train, tag, "train", cls, require_all=args.seeds is not None)
        P_te, pc_te, _ = llm_probs(test, tag, "test", cls, require_all=args.seeds is not None)
        src[f"llm_{tag}"] = (P_tr, P_te)
        signals_tr[f"ac_{tag}"], signals_te[f"ac_{tag}"] = pc_tr, pc_te
    for tag in args.ft:
        validate_classifier_order(tag, train, test, cls)
        src[f"ft_{tag}"] = (np.load(ROOT / "out" / f"ft_{tag}_oof.npy"), np.load(ROOT / "out" / f"ft_{tag}_test.npy"))
    for rt in getattr(args, 'retr', []) or []:
        sfx = f'_{rt}' if rt else ''
        name = f'retr{sfx}' if rt else 'retr'
        src[name] = (np.load(ROOT / 'out' / f'retr{sfx}_oof.npy'), np.load(ROOT / 'out' / f'retr{sfx}_test.npy'))
    return src, signals_tr, signals_te


def validate_classifier_order(tag, train, test, cls):
    """Verify exports that carry ordering metadata, while accepting older .npy sources."""
    path = ROOT / "out" / f"ft_{tag}.json"
    if not path.exists():
        return
    metadata = json.loads(path.read_text())
    if (metadata.get("class_order") != cls or metadata.get("train_trace_order") != trace_order(train)
            or metadata.get("test_trace_order") != trace_order(test)):
        raise ValueError(f"{path.name} does not match the current class or trace order.")


def covered_training_rows(src, train, test, cls, args):
    covered = np.ones(len(train), dtype=bool)
    for name, (oof, predictions) in src.items():
        for split, matrix, frame in (("train", oof, train), ("test", predictions, test)):
            if matrix.shape != (len(frame), len(cls)) or not np.isfinite(matrix).all() or (matrix < 0).any():
                raise ValueError(f"{name} has invalid {split} scores; check dataset and class ordering.")
        if name.startswith("ft_") and args.seeds is not None:
            if (predictions.sum(axis=1) <= 0).any():
                raise ValueError(f"{name} is missing test scores.")
            available = oof.sum(axis=1) > 0
            if not available.all() and not args.allow_partial_ft:
                raise ValueError(f"{name} has OOF scores for {available.sum()}/{len(train)} traces. "
                                 "Complete the folds or use --allow-partial-ft.")
            covered &= available
    return covered


def candidate_frame(src, signals, which, cls, nature):
    names = list(src)
    mats = [src[n][which] for n in names]
    n_rows = mats[0].shape[0]
    ranks = [np.argsort(np.argsort(-m, axis=1), axis=1) for m in mats]
    none = cls.index("NONE")
    rows = []
    for i in range(n_rows):
        cand = {none}
        for m in mats:
            cand.update(np.argsort(-m[i])[:TOPK].tolist())
        for c in cand:
            f = {"row": i, "cand": c, "is_none": int(c == none), "nature": nature.get(cls[c], -1)}
            for n, m, r in zip(names, mats, ranks):
                f[f"p_{n}"] = m[i, c]
                f[f"r_{n}"] = r[i, c]
            for k, v in signals.items():
                f[k] = v[i]
            f["p_mean"] = np.mean([m[i, c] for m in mats])
            f["r_min"] = min(r[i, c] for r in ranks)
            rows.append(f)
    return pd.DataFrame(rows)


def ranker(seed=None):
    random_options = {} if seed is None else {
        "random_state": seed, "bagging_seed": seed, "feature_fraction_seed": seed,
    }
    return lgb.LGBMRanker(objective="lambdarank", n_estimators=300, learning_rate=0.03, num_leaves=15,
                          min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                          lambdarank_truncation_level=3, verbose=-1, **random_options)


def top3_from(frame, scores, n_rows, cls):
    frame = frame.assign(s=scores).sort_values(["row", "s"], ascending=[True, False])
    out = [[] for _ in range(n_rows)]
    for r, c in zip(frame["row"], frame["cand"]):
        if len(out[r]) < 3:
            out[r].append(cls[c])
    return out


def fit_bag(train_candidates, test_candidates, features, candidate_folds, seeds):
    active_folds = np.unique(candidate_folds)
    if len(active_folds) < 2:
        raise ValueError("Ranking validation requires labelled candidates from at least two folds.")
    train_scores = np.zeros(len(train_candidates))
    test_scores = np.zeros(len(test_candidates))
    importances = np.zeros(len(features))
    full_fit = train_candidates.sort_values("row")
    for seed in seeds:
        for fold in active_folds:
            held_out = candidate_folds == fold
            fitting = train_candidates.loc[~held_out].sort_values("row")
            model = ranker(seed).fit(fitting[features], fitting["label"], group=fitting.groupby("row").size().values)
            train_scores[held_out] += model.predict(train_candidates.loc[held_out, features])
        model = ranker(seed).fit(full_fit[features], full_fit["label"], group=full_fit.groupby("row").size().values)
        test_scores += model.predict(test_candidates[features])
        importances += model.feature_importances_
    return train_scores / len(seeds), test_scores / len(seeds), importances / len(seeds)


def main():
    ap = ConfigParser()
    ap.add_argument("--llm", nargs="*", default=["q38"])
    ap.add_argument("--retr", nargs="*", default=[], help="retrieval source tags; e.g. --retr '' base (loads out/retr[_<tag>]_{oof,test}.npy)")
    ap.add_argument("--ft", nargs="*", default=[])
    ap.add_argument("--ocr-tag", default="q38", help="transcription cache for TF-IDF and answer matching")
    ap.add_argument("--seeds", nargs="+", type=int, help="fit once per seed and mean-pool ranking scores")
    ap.add_argument("--allow-partial-ft", action="store_true",
                    help="with --seeds, fit and report OOF on rows covered by all classifier sources")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    if args.seeds is not None and (len(set(args.seeds)) != len(args.seeds)
                                   or any(not 0 <= seed <= 2**31 - 1 for seed in args.seeds)):
        ap.error("--seeds must be distinct non-negative 32-bit signed integers")
    if args.allow_partial_ft and (args.seeds is None or not args.ft):
        ap.error("--allow-partial-ft requires --seeds and a classifier tag in --ft")
    train, test, taxonomy = load()
    cls = classes(train, taxonomy)
    nature = {k: ["conceptual", "procedural", "careless", "meta"].index(v) if v in
              ["conceptual", "procedural", "careless", "meta"] else -1
              for k, v in zip(taxonomy["id"], taxonomy["nature"])}
    y = train["root_code"].values
    src, sig_tr, sig_te = sources(train, test, cls, args)
    covered = covered_training_rows(src, train, test, cls, args)
    for n, (P, _) in src.items():
        if covered.any():
            print(f"source {n:14s} OOF MAP@3 {map3(y[covered], top3(P[covered], cls)):.4f}")

    F = candidate_frame(src, sig_tr, 0, cls, nature)
    F = F.loc[covered[F["row"]]].copy()
    if F.empty:
        raise ValueError("There are no OOF rows covered by every classifier source.")
    F["label"] = [int(cls[c] == y[r]) for r, c in zip(F["row"], F["cand"])]
    print(f"candidates per row {len(F) / covered.sum():.1f} | gold covered {F.groupby('row')['label'].max().mean():.3f}")
    feats = [c for c in F.columns if c not in ("row", "cand", "label")]
    fold_of = np.zeros(len(train), int)
    for k, (_, va) in enumerate(folds(train)):
        fold_of[va] = k
    T = candidate_frame(src, sig_te, 1, cls, nature)
    oof_scores, test_scores, importances = fit_bag(F, T, feats, fold_of[F["row"]], args.seeds or [None])
    oof_predictions = top3_from(F, oof_scores, len(train), cls)
    stack_oof = map3(y[covered], [oof_predictions[i] for i in np.flatnonzero(covered)])
    print(f"STACK OOF MAP@3 {stack_oof:.4f} ({covered.sum()}/{len(train)} rows)")
    preds = top3_from(T, test_scores, len(test), cls)
    name = args.name or "sub_stack_" + "+".join(list(src)[2:]) + ".csv"
    if Path(name).name != name:
        ap.error("--name must be a filename")
    with atomic_output(ROOT / "subs" / name, "w") as file:
        pd.DataFrame({"trace_id": test["trace_id"], "root_code": [" ".join(p) for p in preds]}).to_csv(file, index=False)
    save_json(ROOT / "subs" / (name + ".json"), {
        "sources": list(src), "ocr_tag": args.ocr_tag, "seeds": args.seeds, "oof": stack_oof,
        "oof_rows": int(covered.sum()), "total_train_rows": len(train),
        "oof_folds": np.unique(fold_of[covered]).tolist(),
    })
    imp = pd.Series(importances, feats).sort_values(ascending=False).head(10)
    print("top features:", imp.to_dict())
    print("wrote", name)


if __name__ == "__main__":
    main()
