"""Fixed folds and the validation partitions used for strict outer isolation."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import NONE, load_split, text_folds


@dataclass(frozen=True)
class Scenario:
    name: str
    fit: tuple[int, ...]
    held: tuple[int, ...]
    final: bool


@dataclass
class Dataset:
    chats: list
    test: list
    folds: list[int]
    inner: dict[int, list[tuple[str, list[int]]]]
    scenarios: list[Scenario]
    signature: str

    @property
    def count(self):
        return len(set(self.folds))

    def outer(self, fold):
        return [index for index, value in enumerate(self.folds) if value == fold]


def create_dataset(root: Path, data: Path, *, smoke: bool, seed: int) -> Dataset:
    chats = load_split(data, "train") + load_split(data, "val")
    test = load_split(data, "test")
    if smoke:
        chats = stratified_sample(chats, 128, seed)
        test = stratified_sample(test, 32, seed)
    count = 2 if smoke else 5
    base = pd.DataFrame({
        "key": [chat.key for chat in chats],
        "chat_id": [chat.chat_id for chat in chats],
        "vertical": [chat.vertical for chat in chats],
        "target_is_none": [chat.target == NONE for chat in chats],
        "fingerprint": [chat.fingerprint for chat in chats],
    })
    destination = root / "folds.parquet"
    root.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        assignments = [-1] * len(chats)
        for fold, (_, held) in enumerate(text_folds(chats, seed, count)):
            for index in held:
                assignments[index] = fold
        with tempfile.NamedTemporaryFile(dir=root, suffix=".parquet", delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            base.assign(fold=assignments).to_parquet(staging, index=False)
            os.replace(staging, destination)
        finally:
            staging.unlink(missing_ok=True)
    frame = pd.read_parquet(destination)
    if not frame.drop(columns="fold").equals(base):
        raise ValueError("stored fold identities do not match current data")
    if set(frame.fold) != set(range(count)) or frame.groupby("fingerprint").fold.nunique().max() != 1:
        raise ValueError("invalid group-stratified folds")
    folds = frame.fold.tolist()
    dataset_hash = hashlib.sha256()
    for chat in [*chats, *test]:
        dataset_hash.update(json.dumps((chat.key, chat.chat_id, chat.vertical, chat.target, chat.fingerprint)).encode())
    dataset_hash.update(bytes(folds))
    index_by_fold = {fold: np.flatnonzero(frame.fold == fold).tolist() for fold in range(count)}
    scenarios = []
    for fold in range(count):
        held = index_by_fold[fold]
        fit = np.flatnonzero(frame.fold != fold).tolist()
        scenarios.append(Scenario(f"fold_{fold}", tuple(fit), tuple(held), True))
    inner = {}
    if smoke:
        for outer in range(count):
            fit = scenarios[outer].fit
            inner[outer] = []
            for number, (inner_fit, inner_held) in enumerate(text_folds([chats[i] for i in fit], seed, 2)):
                name = f"smoke_{outer}_{number}"
                held = [fit[i] for i in inner_held]
                scenarios.append(Scenario(name, tuple(fit[i] for i in inner_fit), tuple(held), False))
                inner[outer].append((name, held))
    else:
        for fold in range(count):
            inner[fold] = []
            for other in range(count):
                if other == fold:
                    continue
                a, b = sorted((fold, other))
                name = f"inner_{a}_{b}"
                if fold < other:
                    excluded = frame.fold.isin([a, b])
                    scenarios.append(Scenario(name, tuple(np.flatnonzero(~excluded)), tuple(np.flatnonzero(excluded)), False))
                inner[fold].append((name, index_by_fold[other]))
    return Dataset(chats, test, folds, inner, scenarios, dataset_hash.hexdigest())


def stratified_sample(chats, size, seed):
    from sklearn.model_selection import train_test_split

    strata = [(chat.key.split(":")[0], chat.vertical, chat.target == NONE) for chat in chats]
    labels = [str(x) for x in strata]
    _, sample = train_test_split(np.arange(len(chats)), test_size=size, stratify=labels, random_state=seed)
    return [chats[i] for i in sorted(sample)]
