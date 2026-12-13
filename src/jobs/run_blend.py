from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np

from src.contracts import log_probability
from src.ensemble import WeightSearch, blend
from src.postprocess import thresholds


def temperature(pools, chats):
    from scipy.optimize import minimize_scalar
    from scipy.special import logsumexp

    pairs = [(pool, chat.target) for pool, chat in zip(pools, chats, strict=True) if chat.target in pool]
    if not pairs:
        return 1.
    width = max(len(pool) for pool, _ in pairs)
    scores = np.full((len(pairs), width), -np.inf)
    gold = np.empty(len(pairs))
    for index, (pool, target) in enumerate(pairs):
        scores[index, :len(pool)] = [log_probability(value) for value in pool.values()]
        gold[index] = log_probability(pool[target])

    def objective(value):
        return np.mean(logsumexp(scores / value, axis=1) - gold / value)

    return float(minimize_scalar(objective, method="bounded", bounds=(.5, 2.5)).x)


def temper(pool, value):
    powered = {span: prob**(1 / value) for span, prob in pool.items()}
    total = sum(powered.values())
    return {span: prob / total for span, prob in powered.items()}


def tune_blend(chats, sources, seed, trials):
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    names = list(sources)
    temps = {name: temperature(pools, chats) for name, pools in sources.items()}
    softened = [[temper(pool, temps[name]) for pool in sources[name]] for name in names]
    search = WeightSearch(chats, softened)
    singles = np.eye(len(names))
    weights = max(singles, key=search.score)
    chosen = set(np.flatnonzero(weights))
    remaining = set(range(len(names))) - chosen
    best = search.score(weights)
    while remaining:
        from itertools import product

        value, candidate = max(
            ((search.score((1 - mix) * weights + mix * singles[i]), (i, mix))
              for i, mix in product(sorted(remaining), (.15, .3, .5, .7))),
            key=lambda item: item[0],
        )
        if value <= best + 1e-8:
            break
        index, mix = candidate
        weights = (1 - mix) * weights + mix * singles[index]
        chosen.add(index)
        remaining.remove(index)
        best = value
    if len(chosen) > 1:
        valid = sorted(chosen)

        def objective(trial):
            raw = np.zeros(len(names))
            raw[valid] = [trial.suggest_float(names[i], .01, 1.) for i in valid]
            return search.score(raw / raw.sum())

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
        study.enqueue_trial({names[i]: max(.01, float(weights[i])) for i in valid})
        study.optimize(objective, n_trials=trials, show_progress_bar=False)
        if study.best_value > best:
            weights = np.array([study.best_params.get(name, 0.) for name in names])
            weights = weights / weights.sum()
            best = study.best_value
    selected = {name: float(weight) for name, weight in zip(names, weights, strict=True) if weight > 0.}
    tau = thresholds(chats, blend(softened, weights))
    return {"weights": selected, "temperatures": {name: temps[name] for name in selected},
            "thresholds": tau, "inner_macro_f1": float(best)}


def apply_blend(sources, policy):
    names = list(policy["weights"])
    return blend([[temper(pool, policy["temperatures"][name]) for pool in sources[name]] for name in names],
                 [policy["weights"][name] for name in names])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    options = parser.parse_args()
    from src.contracts import atomic_json, read_json
    job = read_json(options.job)
    with Path(job["input"]).open("rb") as source:
        chats, sources = pickle.load(source)
    policy = tune_blend(chats, sources, job["seed"], job["trials"])
    atomic_json(Path(job["output"]), policy)


if __name__ == "__main__":
    main()
