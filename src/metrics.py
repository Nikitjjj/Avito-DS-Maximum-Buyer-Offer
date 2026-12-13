from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.data import NONE, VERTICALS


@dataclass(frozen=True)
class Counts:
    predicted: int
    true: int
    correct: int

    @property
    def f1(self) -> float:
        denominator = self.predicted + self.true
        return 2 * self.correct / denominator if denominator else 0.0


def counts(targets: Sequence[str], predictions: Sequence[str]) -> Counts:
    predicted = true = correct = 0
    for target, prediction in zip(targets, predictions, strict=True):
        predicted += prediction != NONE
        true += target != NONE
        correct += target != NONE and prediction == target
    return Counts(predicted, true, correct)


def scores(targets: Sequence[str], predictions: Sequence[str], verticals: Sequence[str]) -> dict[str, float]:
    groups: dict[str, tuple[list[str], list[str]]] = {vertical: ([], []) for vertical in VERTICALS}
    for target, prediction, vertical in zip(targets, predictions, verticals, strict=True):
        gold, pred = groups[vertical]
        gold.append(target)
        pred.append(prediction)
    result = {vertical: counts(*groups[vertical]).f1 for vertical in VERTICALS}
    result["Macro-F1"] = sum(result.values()) / len(VERTICALS)
    return result


def error_type(target: str, prediction: str, buyers: tuple[str, ...]) -> str:
    from src.amounts import amount_value

    if target == prediction:
        return "correct"
    if target == NONE:
        return "false_positive"
    if prediction == NONE:
        return "false_negative"
    gold, pred = amount_value(target), amount_value(prediction)
    if gold is not None and pred is not None:
        if gold == pred:
            return "boundary"
        if pred < gold and any(target in message and prediction in message for message in buyers):
            return "lower_price" if target not in prediction and prediction not in target else "boundary"
    if target in prediction or prediction in target:
        return "boundary"
    if gold is not None and pred is not None and pred < gold:
        return "lower_price"
    return "wrong_span"
