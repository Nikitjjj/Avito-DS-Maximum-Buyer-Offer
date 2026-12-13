from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.optimize import differential_evolution

from src.artifacts import Pool, score_chats
from src.data import Chat, NONE, VERTICALS, text_folds
from src.postprocess import best_price, choose, optimal_threshold, thresholds


def blend(models: list[list[Pool]], weights: list[float]) -> list[Pool]:
    if not models or len(models) != len(weights) or any(weight < 0 for weight in weights):
        raise ValueError("invalid ensemble weights")
    if not np.isclose(sum(weights), 1):
        raise ValueError("weights must sum to one")
    result = []
    for pools in zip(*models, strict=True):
        merged = {NONE: 0.0}
        for weight, pool in zip(weights, pools, strict=True):
            if weight == 0:
                continue
            for span, probability in pool.items():
                merged[span] = merged.get(span, 0.0) + weight * probability
        result.append(merged)
    return result


class WeightSearch:
    """Batch the model/span intersections so repeated threshold sweeps are cheap."""

    def __init__(self, chats: list[Chat], models: list[list[Pool]]):
        groups: dict[str, list] = {vertical: [] for vertical in VERTICALS}
        for chat, pools in zip(chats, zip(*models, strict=True), strict=True):
            spans = sorted({span for pool in pools for span, p in pool.items() if span != NONE and p > 0},
                           reverse=True)
            groups[chat.vertical].append((chat, spans, pools))
        self.groups = []
        for vertical, rows in groups.items():
            width = max(1, max((len(spans) for _, spans, _ in rows), default=0))
            matrix = np.zeros((len(rows), width, len(models)))
            correct = np.zeros((len(rows), width), dtype=bool)
            for index, (chat, spans, pools) in enumerate(rows):
                for j, span in enumerate(spans):
                    matrix[index, j] = [pool.get(span, 0.0) for pool in pools]
                    correct[index, j] = span == chat.target
            self.groups.append((matrix, correct, sum(chat.target != NONE for chat, _, _ in rows)))
        self.count = len(models)

    def score(self, weights: np.ndarray) -> float:
        total = 0.0
        for matrix, correct, positives in self.groups:
            probabilities = np.einsum("nkm,m->nk", matrix, weights)
            best = probabilities.argmax(axis=1)
            indices = np.arange(len(best))
            _, f1 = optimal_threshold(probabilities[indices, best], correct[indices, best], positives)
            total += f1
        return total / len(VERTICALS)

    def fit(self, seed: int) -> list[float]:
        if self.count == 1:
            return [1.0]
        candidates = [np.full(self.count, 1 / self.count), *np.eye(self.count)]
        for a, b in combinations(range(self.count), 2):
            for portion in np.linspace(0.1, 0.9, 9):
                weights = np.zeros(self.count)
                weights[a], weights[b] = portion, 1 - portion
                candidates.append(weights)
        initial = max(candidates, key=self.score)
        if self.count == 2:
            candidates += [np.array([p, 1 - p]) for p in np.linspace(0, 1, 101)]
        else:
            def objective(raw: np.ndarray) -> float:
                return -self.score(raw / raw.sum()) if raw.sum() else 0.0

            result = differential_evolution(
                objective, [(0, 1)] * self.count, seed=seed, maxiter=16,
                popsize=8, polish=False, x0=initial,
            )
            candidates.append(result.x / result.x.sum())
        return max(candidates, key=self.score).tolist()


def tune(chats: list[Chat], models: list[list[Pool]], seed: int) -> tuple[list[float], dict[str, float]]:
    weights = WeightSearch(chats, models).fit(seed)
    cutoffs = thresholds(chats, blend(models, weights))
    return weights, cutoffs


def crossfit(chats: list[Chat], models: list[list[Pool]], seed: int) -> tuple[list[str], list[float]]:
    output = [NONE] * len(chats)
    confidence = [0.0] * len(chats)
    for fit, held in text_folds(chats, seed):
        weights, cutoffs = tune([chats[i] for i in fit], [[model[i] for i in fit] for model in models], seed)
        pools = blend([[model[i] for i in held] for model in models], weights)
        for index, pool in zip(held, pools, strict=True):
            output[index] = choose(chats[index], pool, cutoffs)
            confidence[index] = best_price(pool)[1]
    return output, confidence


def evaluate(
    chats: list[Chat], models: list[list[Pool]], seed: int,
) -> tuple[dict[str, float], list[str], list[float], list[float], dict[str, float]]:
    predictions, confidence = crossfit(chats, models, seed)
    weights, cutoffs = tune(chats, models, seed)
    return score_chats(chats, predictions), predictions, confidence, weights, cutoffs
