from __future__ import annotations

import csv
import os
import tempfile
from pathlib import Path
from statistics import median

import pandas as pd

from src.data import Chat, NONE, VERTICALS

HEADER = ["chat_id", "target_price"]


def valid_price(value: str) -> bool:
    return bool(value.strip()) and value.casefold() != "nan" and value == value.strip()


def validate_submission(path: Path, test: list[Chat], *, exact_buyer: bool = False) -> dict[str, str]:
    expected = {chat.chat_id for chat in test}
    if len(expected) != len(test):
        raise ValueError("duplicate input chat_id")
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, strict=True)
        if next(reader, None) != HEADER:
            raise ValueError("expected chat_id,target_price")
        rows = list(reader)
    if len(rows) != len(test) or any(len(row) != 2 for row in rows):
        raise ValueError("incorrect row count or CSV width")
    predictions = dict(rows)
    if len(predictions) != len(rows) or set(predictions) != expected:
        raise ValueError("chat_id missing, duplicated or unexpected")
    if any(not valid_price(value) for value in predictions.values()):
        raise ValueError("empty, padded or NaN target_price")
    if exact_buyer:
        from src.postprocess import Guard, clean_span

        guard = Guard()
        for chat in test:
            price = predictions[chat.chat_id]
            if price != NONE and (clean_span(price, guard) != price or not any(price in turn for turn in chat.buyers)):
                raise ValueError(f"{chat.chat_id}: target_price must be a buyer span with clean boundaries")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if frame.values.tolist() != rows:
        raise ValueError("pandas and csv.reader disagree")
    return predictions


def write_submission(
    path: Path, test: list[Chat], predictions: list[str], *, exact_buyer: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as staging:
        temporary = Path(staging.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output, lineterminator="\r\n")
            writer.writerow(HEADER)
            writer.writerows(zip((chat.chat_id for chat in test), predictions, strict=True))
        validate_submission(temporary, test, exact_buyer=exact_buyer)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def diagnostic_rows(chats: list[Chat], predictions: list[str | None]) -> dict[str, dict[str, float]]:
    result = {}
    pairs = list(zip(chats, predictions, strict=True))
    if any(value is None for _, value in pairs):
        raise ValueError("diagnostics require complete predictions or labels")
    for vertical in (*VERTICALS, "All"):
        group = [(chat, value) for chat, value in pairs if vertical == "All" or chat.vertical == vertical]
        priced = [(chat, value) for chat, value in group if value != NONE]
        lengths = sorted(map(lambda pair: len(pair[1]), priced))
        result[vertical] = {
            "rows": len(group),
            "none_pct": 100 * (1 - len(priced) / len(group)) if group else 0,
            "buyer_substring_pct": 100 * sum(
                any(value in turn for turn in chat.buyers) for chat, value in priced
            ) / len(priced) if priced else 0,
            "span_p50": median(lengths) if lengths else 0,
            "span_p95": lengths[int(0.95 * (len(lengths) - 1))] if lengths else 0,
            "span_max": max(lengths, default=0),
        }
    return result


def diagnostics_markdown(blocks: dict[str, dict[str, dict[str, float]]]) -> str:
    lines = [
        "| Выборка | Вертикаль | Строки | NONE, % | Подстрока покупателя, % | Символы p50 | p95 | max |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split, block in blocks.items():
        for vertical, stat in block.items():
            lines.append(
                f"| {split} | {vertical} | {stat['rows']} | {stat['none_pct']:.2f} | "
                f"{stat['buyer_substring_pct']:.2f} | {stat['span_p50']:g} | "
                f"{stat['span_p95']:g} | {stat['span_max']:g} |"
            )
    return "\n".join(lines) + "\n"
