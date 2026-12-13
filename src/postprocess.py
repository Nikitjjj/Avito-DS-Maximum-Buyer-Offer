from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from src.amounts import offers
from src.data import Chat, NONE, VERTICALS

PREFIX = re.compile(r"^(?:(?:за|до|максимум)\s+)+", re.IGNORECASE)


@dataclass(frozen=True)
class Guard:
    substring: bool = True
    repair: bool = False
    trim_space: bool = True
    trim_question: bool = True
    trim_prefix: bool = True
    candidate_shape: bool = False


def clean_span(text: str, guard: Guard) -> str:
    value = text.strip() if guard.trim_space else text
    if guard.trim_question:
        value = re.sub(r"[?\s]+$", "", value) if guard.trim_space else value.rstrip("?")
    if guard.trim_prefix:
        value = PREFIX.sub("", value)
    return value


def normalize(text: str) -> str:
    return "".join(text.casefold().split()).replace("ё", "е").replace(",", ".")


def apply_guard(chat: Chat, pool: dict[str, float], guard: Guard) -> dict[str, float]:
    result: dict[str, float] = defaultdict(float, {NONE: 0.0})
    candidates = (
        sorted({span.text for turn in chat.buyers for span in offers(turn, expanded=True)})
        if guard.candidate_shape or guard.repair else []
    )
    allowed = set(candidates)
    for text, probability in pool.items():
        value = clean_span(text, guard)
        if value == NONE:
            result[NONE] += probability
            continue
        if not value.strip():
            continue
        is_buyer_span = not guard.substring or any(value in turn for turn in chat.buyers)
        if is_buyer_span and (not guard.candidate_shape or value in allowed):
            result[value] += probability
            continue
        if guard.repair:
            normalized = normalize(value)
            exact = [span for span in candidates if normalize(span) == normalized]
            if len(exact) == 1:
                result[exact[0]] += probability
            elif len(normalized) >= 5 and candidates:
                similarity = sorted(
                    ((SequenceMatcher(None, normalized, normalize(span)).ratio(), span) for span in candidates
                     if re.sub(r"\D", "", span) == re.sub(r"\D", "", value)), reverse=True
                )
                if similarity and similarity[0][0] >= 0.88 and (
                    len(similarity) == 1 or similarity[0][0] - similarity[1][0] >= 0.04
                ):
                    result[similarity[0][1]] += probability
    return dict(result)


def best_price(pool: dict[str, float]) -> tuple[str, float]:
    return max(((text, p) for text, p in pool.items() if text != NONE and p > 0),
               key=lambda item: (item[1], item[0]), default=(NONE, 0.0))


def optimal_threshold(probability: np.ndarray, correct: np.ndarray, positives: int) -> tuple[float, float]:
    order = np.argsort(-probability, kind="stable")
    values = probability[order]
    hits = np.cumsum(correct[order])
    ends = np.flatnonzero((values > 0) & np.r_[values[1:] != values[:-1], True]) if len(values) else []
    if not len(ends) or not positives:
        return 1.0, 0.0
    f1 = 2 * hits[ends] / (positives + ends + 1)
    optimum = float(f1.max())
    if optimum == 0:
        return 1.0, 0.0
    next_values = np.r_[values[1:], 0]
    cutoffs = (values[ends] + next_values[ends]) / 2
    tied = cutoffs[f1 == optimum]
    # For calibrated probabilities, the population optimum satisfies p > F1/2.
    return float(tied[np.argmin(abs(tied - optimum / 2))]), optimum


def thresholds(chats: list[Chat], pools: list[dict[str, float]]) -> dict[str, float]:
    pairs = [(chat, *best_price(pool)) for chat, pool in zip(chats, pools, strict=True)]
    result = {}
    for vertical in VERTICALS:
        group = [(chat, span, prob) for chat, span, prob in pairs if chat.vertical == vertical]
        p = np.asarray([prob for _, _, prob in group])
        correct = np.asarray([span == chat.target and span != NONE for chat, span, _ in group])
        result[vertical], _ = optimal_threshold(p, correct, sum(chat.target != NONE for chat, _, _ in group))
    return result


def choose(chat: Chat, pool: dict[str, float], cutoffs: dict[str, float]) -> str:
    span, probability = best_price(pool)
    return span if probability > cutoffs[chat.vertical] else NONE
