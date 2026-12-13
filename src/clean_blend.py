"""Regularised meta-model blending with an inner cross-fitted singleton guard."""
from __future__ import annotations

import numpy as np

from src.artifacts import score_chats
from src.data import NONE
from src.ensemble import WeightSearch, blend
from src.postprocess import choose, thresholds

META_MODELS = ("l2_tabm", "l2_catboost", "l2_lgbm")


def choose_weights(chats, pools, strength):
    search = WeightSearch(chats, pools)
    # Prefer stability around TabM among near-tied blends on the inner fits.
    anchor = np.array([1., 0., 0.])
    candidates = [
        np.array([i, j, 8 - i - j], dtype=float) / 8
        for i in range(9) for j in range(9 - i)
    ]
    return max(candidates, key=lambda w: search.score(w) - strength * np.square(w - anchor).sum()).tolist()


def tune_clean_blend(chats, sources, folds, strength):
    if set(sources) != set(META_MODELS) or len(chats) != len(folds) or strength < 0:
        raise ValueError("expected exactly three meta-model sources and one inner fold per chat")
    if len(set(folds)) < 2:
        raise ValueError("the blend guard requires at least two inner folds")
    models = [sources[name] for name in META_MODELS]
    singles = [[float(i == j) for i in range(3)] for j in range(3)]
    predictions = {name: [NONE] * len(chats) for name in ("blend", *META_MODELS)}
    splits = np.asarray(folds)
    for fold in sorted(set(folds)):
        train = np.flatnonzero(splits != fold)
        held = np.flatnonzero(splits == fold)
        fit_chats = [chats[i] for i in train]
        training = [[model[i] for i in train] for model in models]
        evaluation = [[model[i] for i in held] for model in models]
        weights = choose_weights(fit_chats, training, strength)
        for name, weight in zip(predictions, (weights, *singles), strict=True):
            cutoffs = thresholds(fit_chats, blend(training, weight))
            for index, pool in zip(held, blend(evaluation, weight), strict=True):
                predictions[name][index] = choose(chats[index], pool, cutoffs)
    scores = {name: score_chats(chats, predicted)["Macro-F1"] for name, predicted in predictions.items()}
    best_single = max(META_MODELS, key=scores.__getitem__)
    use_blend = scores["blend"] > scores[best_single]
    weights = choose_weights(chats, models, strength) if use_blend else singles[META_MODELS.index(best_single)]
    return {
        "weights": dict(zip(META_MODELS, weights, strict=True)),
        "thresholds": thresholds(chats, blend(models, weights)),
        "selected": "blend" if use_blend else best_single,
        "inner_macro_f1": scores,
    }


def apply_clean_blend(sources, policy):
    return blend([sources[name] for name in META_MODELS], [policy["weights"][name] for name in META_MODELS])


def deployment_model(scores):
    """Compare fully evaluated policies without retuning their outer-fold predictions."""
    best_single = max(META_MODELS, key=scores.__getitem__)
    return "clean_blend" if scores["clean_blend"] > scores[best_single] else best_single
