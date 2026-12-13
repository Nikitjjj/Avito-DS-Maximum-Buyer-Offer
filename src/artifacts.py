from __future__ import annotations

import csv
import json
import math
import os
import random
import tempfile
from pathlib import Path
from typing import Iterator

import numpy as np
import yaml

from src.data import Chat, NONE, VERTICALS
from src.metrics import scores

Pool = dict[str, float]
EXPERIMENT_COLUMNS = [
    "model", "config", "stage", *(f"F1_{vertical}" for vertical in VERTICALS),
    "Macro-F1", "train_s", "inference_s", "thresholds", "weights",
]


def config(path: Path) -> dict:
    with path.open(encoding="utf-8") as source:
        return yaml.safe_load(source)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def top_pool(pool: Pool, top_k: int) -> Pool:
    ranked = sorted(((s, p) for s, p in pool.items() if s != NONE), key=lambda x: (-x[1], x[0]))
    return {NONE: pool.get(NONE, 0.0), **dict(ranked[:top_k])}


def write_pools(path: Path, chats: list[Chat], pools: list[Pool]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as output:
        staging = Path(output.name)
        try:
            for chat, pool in zip(chats, pools, strict=True):
                validate_pool(pool)
                record = {"key": chat.key, "chat_id": chat.chat_id, "vertical": chat.vertical, "candidates": pool}
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)


def validate_pool(pool: Pool) -> None:
    if not isinstance(pool, dict) or NONE not in pool or any(
        not isinstance(span, str) or not isinstance(prob, (int, float))
        or not math.isfinite(prob) or not 0 <= prob <= 1
        for span, prob in pool.items()
    ) or sum(pool.values()) > 1.00001:
        raise ValueError("invalid candidate probabilities")


def records(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def read_pools(path: Path, chats: list[Chat]) -> list[Pool]:
    items = {}
    for record in records(path):
        key = record["key"]
        if key in items:
            raise ValueError(f"{path}: duplicate {key}")
        validate_pool(record["candidates"])
        items[key] = record
    if set(items) != {chat.key for chat in chats}:
        raise ValueError(f"{path}: candidate rows differ from data")
    result = []
    for chat in chats:
        record = items[chat.key]
        if (chat.chat_id, chat.vertical) != (record["chat_id"], record["vertical"]):
            raise ValueError(f"{path}: metadata mismatch for {chat.key}")
        result.append(record["candidates"])
    return result


def score_chats(chats: list[Chat], predictions: list[str]) -> dict[str, float]:
    if any(chat.target is None for chat in chats):
        raise ValueError("metric requires labels")
    return scores([chat.target for chat in chats], predictions, [chat.vertical for chat in chats])


def log_experiment(
    path: Path, name: str, settings: str, stage: str, result: dict[str, float],
    train_s: float = 0, inference_s: float = 0, cutoffs: dict | None = None, weights: list | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8", newline="") as output:
        import fcntl

        fcntl.flock(output.fileno(), fcntl.LOCK_EX)
        output.seek(0, os.SEEK_END)
        writer = csv.DictWriter(output, EXPERIMENT_COLUMNS)
        if output.tell() == 0:
            writer.writeheader()
        writer.writerow({
            "model": name, "config": settings, "stage": stage, "train_s": round(train_s, 2),
            "inference_s": round(inference_s, 2),
            **{f"F1_{v}": f"{result[v]:.8f}" for v in VERTICALS},
            "Macro-F1": f"{result['Macro-F1']:.8f}",
            "thresholds": json.dumps(cutoffs or {}), "weights": json.dumps(weights or []),
        })
