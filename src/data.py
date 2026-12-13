from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

NONE = "NONE"
VERTICALS = ("Goods", "Transport", "Realty", "Services")
SPLIT_SIZES = {"train": 19_876, "val": 3_621, "test": 3_349}


@dataclass(frozen=True, slots=True)
class Message:
    text: str
    seller: bool


@dataclass(frozen=True, slots=True)
class Chat:
    key: str
    chat_id: str
    vertical: str
    messages: tuple[Message, ...]
    target: str | None

    @property
    def buyers(self) -> tuple[str, ...]:
        return tuple(message.text for message in self.messages if not message.seller)

    @property
    def fingerprint(self) -> str:
        payload = [(message.seller, message.text) for message in self.messages]
        return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def load_split(directory: Path, split: str, *, check_size: bool = True) -> list[Chat]:
    chats = []
    with (directory / f"{split}.csv").open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, strict=True)
        required = {"chat_id", "vertical", "payload"}
        if split != "test":
            required.add("target")
        if set(rows.fieldnames or ()) != required or len(rows.fieldnames or ()) != len(required):
            raise ValueError(f"{split}: unexpected CSV columns")
        for index, row in enumerate(rows):
            key = f"{split}:{index}"
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{key}: invalid CSV width")
            chat_id, vertical, target = row["chat_id"], row["vertical"], row.get("target")
            if not chat_id.strip() or vertical not in VERTICALS or target == "":
                raise ValueError(f"{key}: invalid id, vertical or target")
            payload = json.loads(row["payload"])
            if not isinstance(payload, list) or any(
                not isinstance(item, dict)
                or type(item.get("side")) is not bool
                or not isinstance(item.get("text"), str)
                for item in payload
            ):
                raise ValueError(f"{key}: invalid payload")
            messages = tuple(Message(item["text"], item["side"]) for item in payload)
            chats.append(Chat(key, chat_id, vertical, messages, target))
    if check_size and len(chats) != SPLIT_SIZES[split]:
        raise ValueError(f"{split}: expected {SPLIT_SIZES[split]} rows, got {len(chats)}")
    if split == "test" and len({chat.chat_id for chat in chats}) != len(chats):
        raise ValueError("duplicate test chat_id")
    return chats


def render(chat: Chat, *, encoder: bool = True) -> tuple[str, list[tuple[int, int]]]:
    """Return the model input and character intervals for individual buyer turns."""
    parts = [f"Категория: {chat.vertical}\n"]
    intervals = []
    length = len(parts[0])
    roles = ("[BUYER] ", "[SELLER] ") if encoder else ("Покупатель: ", "Продавец: ")
    for message in chat.messages:
        marker = roles[message.seller]
        start = length + len(marker)
        end = start + len(message.text)
        parts.extend((marker, message.text, "\n"))
        length = end + 1
        if not message.seller and start != end:
            intervals.append((start, end))
    return "".join(parts), intervals


def text_folds(chats: list[Chat], seed: int, count: int = 5) -> list[tuple[list[int], list[int]]]:
    from sklearn.model_selection import StratifiedGroupKFold

    strata = [f"{chat.vertical}:{chat.target == NONE}" for chat in chats]
    groups = [chat.fingerprint for chat in chats]
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
    return [(train.tolist(), val.tolist()) for train, val in splitter.split(chats, strata, groups)]
