"""Candidate row matrices and strict outer-fold training for the nested stacking stack."""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

import numpy as np

from src.contracts import atomic_json, entropy, log_probability, save_fold_predictions
from src.candidate_features import dialogue_features, span_features
from src.data import NONE
from src.postprocess import choose, thresholds


@dataclass
class Matrix:
    chats: list
    spans: list[list[str]]
    x: np.ndarray
    gold: np.ndarray
    ends: np.ndarray

    def __len__(self):
        return len(self.chats)

    def take(self, indices):
        indices = list(indices)
        starts = np.r_[0, self.ends[:-1]]
        rows = np.concatenate([np.arange(starts[i], self.ends[i]) for i in indices])
        return Matrix([self.chats[i] for i in indices], [self.spans[i] for i in indices],
                      self.x[rows], self.gold[rows], (self.ends[indices] - starts[indices]).cumsum())


def candidate_matrix(chats, features, model_pools, families, *, extra_features=None):
    rows, spans, labels, groups = [], [], [], []
    for index, chat in enumerate(chats):
        feature = features[chat.key] if features is not None else dialogue_features(chat)
        pools = [model[index] for model in model_pools]
        proposed = dict.fromkeys([NONE, *feature.candidates[:18]])
        individual = []
        for pool in pools:
            order = sorted(pool, key=lambda span: (-pool[span], span))
            proposed.update(dict.fromkeys(order[:12]))
            individual.append((pool, {span: rank + 1 for rank, span in enumerate(order)}, pool[order[0]], entropy(pool)))
        candidates = list(proposed)
        spans.append(candidates)
        groups.append(len(candidates))
        in_family = ([[i for i, name in enumerate(families) if name == family]
                      for family in ("encoder", "cross_reranker", "llm")] if families is not None else [])
        for span in candidates:
            probabilities = [pool.get(span, 0.) for pool in pools]
            row = [float(span == NONE), *span_features(chat, feature, span)]
            for probability, (pool, ranks, peak, uncertainty) in zip(probabilities, individual, strict=True):
                row.extend((probability, log_probability(probability), ranks.get(span, 0),
                            probability - peak, uncertainty, pool[NONE], float(span in pool)))
            family_means = []
            for indices in in_family:
                values = [probabilities[i] for i in indices]
                average, peak = (np.mean(values), np.max(values)) if values else (0., 0.)
                row.extend((average, peak))
                family_means.append(average)
            if family_means:
                row.extend(abs(family_means[i] - family_means[j]) for i, j in ((0, 1), (0, 2), (1, 2)))
            row.extend((float(np.std(probabilities)), max(probabilities, default=0.)) if probabilities else (0., 0.))
            if extra_features is not None:
                row.extend(extra_features(chat, span))
            rows.append(row)
            labels.append(span == chat.target)
    return Matrix(list(chats), spans, np.asarray(rows, dtype=np.float32), np.asarray(labels, dtype=np.int8),
                  np.cumsum(groups))


def distributions(matrix, logits):
    pools = []
    for spans, scores in zip(matrix.spans, np.split(np.asarray(logits, dtype=float), matrix.ends[:-1]), strict=True):
        weights = np.exp(scores - scores.max())
        pools.append(dict(zip(spans, (weights / weights.sum()).tolist(), strict=True)))
    return pools


def group_labels(matrix):
    starts = np.r_[0, matrix.ends[:-1]]
    return np.diff(np.r_[0, matrix.ends]), np.add.reduceat(matrix.gold, starts)


def tree_predict(algorithm, fit, views, params, settings, timings):
    fit_started = monotonic()
    # Leave cases with unreachable labels out of both objectives.
    sizes, hits = group_labels(fit)
    valid = np.flatnonzero(hits == 1)
    fit = fit.take(valid)
    sizes, _ = group_labels(fit)
    iterations = params["iterations"]
    threads = settings["threads"]
    seed = settings["seed"]
    weight = np.repeat([{"Services": 1.8, "Realty": 1.3}.get(c.vertical, 1.) for c in fit.chats], sizes)
    if algorithm == "l2_catboost":
        from catboost import CatBoostClassifier, CatBoostRanker, Pool
        common = dict(iterations=iterations, depth=params["depth"], learning_rate=params["rate"],
                      random_seed=seed, thread_count=threads, verbose=False, allow_writing_files=False)
        group = np.repeat(np.arange(len(sizes)), sizes)
        ranker = CatBoostRanker(loss_function="QuerySoftMax", **common)
        ranker.fit(Pool(fit.x, label=fit.gold, group_id=group, group_weight=weight))
        classifier = CatBoostClassifier(loss_function="Logloss", **common)
        classifier.fit(fit.x, fit.gold, sample_weight=weight)

        def make_logits(x):
            return classifier.predict(x, prediction_type="RawFormulaVal"), ranker.predict(x)
    else:
        import lightgbm as lgb
        common = dict(n_estimators=iterations, max_depth=params["depth"], num_leaves=min(45, 2**params["depth"]),
                      learning_rate=params["rate"], random_state=seed, n_jobs=threads, verbosity=-1,
                      min_child_samples=3 if iterations < 10 else 30, force_col_wise=True)
        ranker = lgb.LGBMRanker(objective="lambdarank", **common)
        ranker.fit(fit.x, fit.gold, group=sizes.tolist(), sample_weight=weight)
        classifier = lgb.LGBMClassifier(objective="binary", **common)
        classifier.fit(fit.x, fit.gold, sample_weight=weight)

        def make_logits(x):
            return classifier.booster_.predict(x, raw_score=True), ranker.booster_.predict(x, raw_score=True)
    timings[0] += monotonic() - fit_started
    predict_started = monotonic()
    results = []
    for matrix in views:
        binary, rank = make_logits(matrix.x)
        mix = params["rank_weight"]
        # Centering per query leaves pairwise rankings unchanged.
        results.append(distributions(matrix, (1 - mix) * binary + mix * rank))
    timings[1] += monotonic() - predict_started
    return results


def inner_predictions(fit, slices, predict, params):
    all_indices = np.arange(len(fit))
    output = [None] * len(fit)
    for held in slices:
        train = np.setdiff1d(all_indices, held, assume_unique=True)
        if len(train) == 0 or len(held) == 0:
            raise ValueError("empty inner split")
        probabilities, = predict(fit.take(train), [fit.take(held)], params)
        for index, pool in zip(held, probabilities, strict=True):
            if output[index] is not None:
                raise ValueError("overlapping inner split")
            output[index] = pool
    if any(pool is None for pool in output):
        raise ValueError("incomplete inner predictions")
    return output


def run_tree(algorithm, job, settings, directory):
    import optuna
    from src.artifacts import score_chats

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with Path(job["matrices"]).open("rb") as source:
        fit, held, test, slices, fit_folds = pickle.load(source)

    timings = [0., 0.]

    def predict(train, views, params):
        return tree_predict(algorithm, train, views, params, settings, timings)

    cache = {}

    def objective(trial):
        params = {
            "iterations": min(2, settings["iterations"]) if job["steps"] else
                          trial.suggest_int("iterations", settings["iterations"] // 2, settings["iterations"]),
            "depth": trial.suggest_int("depth", 4, 7),
            "rate": trial.suggest_float("rate", .035, .13, log=True),
            "rank_weight": trial.suggest_float("rank_weight", .2, .8),
        }
        pool = inner_predictions(fit, slices, predict, params)
        tau = thresholds(fit.chats, pool)
        output = [choose(c, p, tau) for c, p in zip(fit.chats, pool, strict=True)]
        score = score_chats(fit.chats, output)["Macro-F1"]
        cache[trial.number] = (params, pool)
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=settings["seed"]))
    study.optimize(objective, n_trials=1 if job["steps"] else settings["trials"], show_progress_bar=False)
    params, inner = cache[study.best_trial.number]
    held_pool, test_pool = predict(fit, [held, test], params)
    return write_level2(directory, job, fit, held, test, fit_folds, inner, held_pool, test_pool, params, *timings)


def write_level2(directory, job, fit, held, test, fit_folds, inner, held_pool, test_pool, tuning, train_seconds,
                 inference_seconds=0., optimizer_steps=0):
    from src.contracts import digest

    checkpoint = save_fold_predictions(directory, [
        ("inner.jsonl", fit.chats, inner, fit_folds),
        ("held.jsonl", held.chats, held_pool, [job["fold"]] * len(held)),
        ("test.jsonl", test.chats, test_pool, [-1] * len(test)),
    ])
    atomic_json(directory / "tuning.json", tuning)
    return {"train_seconds": train_seconds, "inference_seconds": inference_seconds,
            "optimizer_steps": optimizer_steps, "signature": job["signature"],
            **checkpoint, "files": {**checkpoint["files"], "tuning.json": digest(directory / "tuning.json")}}


def tabular_worker(job, settings, directory):
    from src.models.tab_mlp import fit_predict
    with Path(job["matrices"]).open("rb") as source:
        fit, held, test, slices, fit_folds = pickle.load(source)
    timing = np.zeros(2)

    def predict(train, views, params):
        pools, _, fit_time, predict_time = fit_predict(train, views, settings, job["steps"])
        timing[:] += [fit_time, predict_time]
        return pools

    inner = inner_predictions(fit, slices, predict, {})
    pools, steps, fit_time, predict_time = fit_predict(fit, [held, test], settings, job["steps"])
    timing += [fit_time, predict_time]
    return write_level2(directory, job, fit, held, test, fit_folds, inner, *pools, {},
                        float(timing[0]), float(timing[1]), steps)
