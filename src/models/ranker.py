from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

from src.amounts import CURRENCY, NUMBER, SCALE, RANGE, WIDE_NUMBER, WIDE_SCALE, Amount, amount_value, offers
from src.artifacts import Pool, top_pool
from src.data import Chat, NONE

WORD = re.compile(r"[а-яёa-z]+|\d+|[^\w\s]", re.IGNORECASE)
DIGIT = re.compile(r"\d+")
CUES = {
    "offer": r"забер|куплю|купил бы|возьм|беру|готов.{0,20}(?:дать|куп|забра|заплат)|предлага|предлож|соглас|устро",
    "seller_offer": r"отдад|отдам|продад|продам|уступ|соглас|рассмотр|отдаё|отдае",
    "budget": r"бюджет|максимум|предел|потолок|на руках|есть только|располага|могу дать|рассчиты|лимит",
    "price": r"цен[аеуы]|стоим|стоит|торг|цена|дорог|дешев",
    "discount": r"скид|сброс|скине|скину|подвин|подешев|(?:на|минус)\s+\d",
    "delivery": r"достав|почт|посыл|пересыл|транспортн|авито достав",
    "exchange": r"обмен|доплат|взамен|сверху|плюсом",
    "quantity": r"штук|шт\b|час|минут|дней|дня|недел|кг|литр|метр|комнат|человек|мест|соток|квадрат",
    "contact": r"номер|телефон|позвони|адрес|домофон|подъезд|этаж|ватсап|whatsapp",
    "time": r"время|вечер|утро|минут|сегодня|завтра|в\s+\d|\d:\d",
    "question": r"\?|можно|сможете|возможн|вариант|получится",
    "yes": r"соглас|давайте|подход|нормальн|устро|хорошо|договор|ладно|ок\b",
    "no": r"(?:^|\W)нет(?:$|\W)|дорого|не интерес|не согла|не устра|не готов",
}
PATTERNS = {name: re.compile(pattern, re.I) for name, pattern in CUES.items()}
CATEGORICAL = ["vertical", "shape", "prev_word", "next_word", "prev_pair", "next_pair", "last_sender", "scale", "currency"]


def shape(text: str) -> str:
    return DIGIT.sub("D", text.casefold()).replace("\u00a0", "␣")[:45]


def tokens(text: str) -> list[str]:
    return [DIGIT.sub("D", match.casefold()) for match in WORD.findall(text)]


def contextual_features(chat: Chat, expanded: bool = False) -> tuple[list[dict], list[str]]:
    turns = [message.text for message in chat.messages]
    lower = [turn.casefold() for turn in turns]
    buyer_indices = [i for i, message in enumerate(chat.messages) if not message.seller]
    seller_indices = [i for i, message in enumerate(chat.messages) if message.seller]
    by_turn = {i: offers(turns[i], expanded) for i in buyer_indices}
    candidates = [(i, span) for i, spans in by_turn.items() for span in spans]
    candidate_counts = Counter(i for i, _ in candidates)
    counts = Counter(span.text for _, span in candidates)
    values = {text: amount_value(text, expanded) or 0.0 for text in counts}
    maximum = max(values.values(), default=0.0)
    seller_prices = {span.text for i in seller_indices for span in offers(turns[i], expanded)}
    seller_values = {amount_value(text, expanded) for text in seller_prices}
    buyer_join = "\n".join(lower[i] for i in buyer_indices)
    seller_join = "\n".join(lower[i] for i in seller_indices)
    summary: dict = {
        "vertical": chat.vertical, "turns": len(turns), "buyer_turns": len(buyer_indices),
        "buyer_chars": len(buyer_join), "turns_with_candidates": len(candidate_counts),
        "candidates": len(counts), "seller_candidates": len(seller_prices),
        "largest_value": math.log1p(maximum), "last_sender": str(chat.messages[-1].seller) if turns else "",
    }
    for label, pat in PATTERNS.items():
        summary[f"buyer_{label}"] = len(pat.findall(buyer_join))
        summary[f"seller_{label}"] = len(pat.findall(seller_join))

    def describe(index: int, span: Amount) -> dict:
        turn = turns[index]
        left, right = lower[index][:span.start], lower[index][span.end:]
        before, after = tokens(left[-100:]), tokens(right[:100])
        last_number = list(NUMBER.finditer(left[-50:]))
        next_number = NUMBER.search(right[:50])
        prev_range = bool(last_number and RANGE.fullmatch(left[-50:][last_number[-1].end():]))
        next_range = bool(next_number and RANGE.fullmatch(right[:next_number.start()]))
        amount = values[span.text]
        number = (WIDE_NUMBER if expanded else NUMBER).match(span.text)
        scale = (WIDE_SCALE if expanded else SCALE).match(span.text, number.end()) if number else None
        currency = CURRENCY.match(span.text, scale.end() if scale else number.end()) if number else None
        variants = by_turn[index]
        at_start = [other.end for other in variants if other.start == span.start]
        tail = right.lstrip()
        previous = lower[index - 1] if index > 0 else ""
        following = lower[index + 1] if index + 1 < len(turns) else ""
        feature = {
            **summary, "is_none": 0, "shape": shape(span.text),
            "prev_word": before[-1] if before else "", "next_word": after[0] if after else "",
            "prev_pair": " ".join(before[-2:]), "next_pair": " ".join(after[:2]),
            "scale": scale["unit"].casefold() if scale else "",
            "currency": currency["unit"].casefold() if currency else "",
            "turn_index": index, "turn_from_end": len(turns) - index - 1,
            "buyer_index": buyer_indices.index(index), "last_buyer": int(index == buyer_indices[-1]),
            "turn_chars": len(turn), "left_chars": len(left), "right_chars": len(right),
            "candidate_chars": len(span.text), "position": span.start / max(1, len(turn)),
            "candidate_in_turn": candidate_counts[index], "num_digits": sum(c.isdecimal() for c in span.text),
            "value": math.log1p(amount), "value_ratio": amount / max(1, maximum),
            "seller_has_text": int(span.text in seller_prices), "seller_has_value": int(amount in seller_values),
            "occurrences": counts[span.text], "prev_range": int(prev_range), "next_range": int(next_range),
            "extended_length": max(at_start, default=span.end) - span.end,
            "shorter_length": span.end - min(at_start, default=span.end),
            "starts_in_word": int(bool(left) and left[-1].isalnum()),
            "ends_in_word": int(bool(right) and right[0].isalnum()),
            "ends_period": int(span.text.endswith(".")), "ends_question": int(tail.startswith("?")),
            "previous_same": int(span.text.casefold() in previous), "next_same": int(span.text.casefold() in following),
        }
        for label, pat in PATTERNS.items():
            feature[f"left_{label}"] = int(bool(pat.search(left[-48:])))
            feature[f"right_{label}"] = int(bool(pat.search(right[:48])))
            feature[f"turn_{label}"] = int(bool(pat.search(lower[index])))
            feature[f"prev_{label}"] = int(bool(pat.search(previous)))
            feature[f"next_{label}"] = int(bool(pat.search(following)))
        return feature

    output = [{**summary, "is_none": 1}]
    spans = [NONE]
    for index, candidate in candidates:
        output.append(describe(index, candidate))
        spans.append(candidate.text)
    return output, spans


class Ranker:
    def __init__(self, settings: dict, checkpoint: Path | None = None):
        self.settings = settings
        self.model = None
        self._features: dict[str, tuple[list[dict], list[str]]] = {}
        if checkpoint:
            from catboost import CatBoostClassifier, CatBoostRanker

            self.model = CatBoostRanker() if settings.get("loss") == "QuerySoftMax" else CatBoostClassifier()
            self.model.load_model(checkpoint / "model.cbm")
            self.columns = self.model.feature_names_

    def _frame(self, chats: list[Chat]) -> tuple[pd.DataFrame, list[list[str]]]:
        data = []
        identities = []
        for chat in chats:
            if chat.key not in self._features:
                self._features[chat.key] = contextual_features(chat, self.settings.get("expanded_candidates", False))
            rows, spans = self._features[chat.key]
            data.extend(rows)
            identities.append(spans)
        frame = pd.DataFrame(data)
        for column in CATEGORICAL:
            if column not in frame:
                frame[column] = ""
            frame[column] = frame[column].fillna("")
        return frame, identities

    def fit(self, chats: list[Chat], seed: int, benchmark: int | None = None) -> None:
        frame, span_groups = self._frame(chats)
        labels = []
        weights = []
        group_ids = []
        query_softmax = self.settings.get("loss") == "QuerySoftMax"
        for index, (chat, spans) in enumerate(zip(chats, span_groups, strict=True)):
            counts = Counter(spans)
            group_size = len(counts)
            for span in spans:
                correct = span == chat.target
                labels.append(float(correct) / counts[span] if query_softmax else correct)
                weight = 1.0 if correct else max(0.25, 1 / math.sqrt(group_size))
                weights.append(weight / counts[span])
                group_ids.append(index)
        from catboost import CatBoostClassifier, CatBoostRanker, Pool as CatBoostPool

        common = dict(
            iterations=self.settings["iterations"], depth=self.settings["depth"],
            learning_rate=self.settings["learning_rate"], random_seed=seed,
            thread_count=self.settings["threads"], allow_writing_files=False, verbose=200,
        )
        self.columns = frame.columns.to_list()
        if query_softmax:
            self.model = CatBoostRanker(loss_function="QuerySoftMax", **common)
            training = CatBoostPool(
                frame, label=labels, group_id=group_ids, cat_features=CATEGORICAL,
            )
            self.model.fit(training)
        else:
            self.model = CatBoostClassifier(**common)
            self.model.fit(frame, np.asarray(labels, dtype=np.int8), sample_weight=weights,
                           cat_features=CATEGORICAL)
        self._features.clear()

    def predict(self, chats: list[Chat]) -> list[Pool]:
        frame, span_groups = self._frame(chats)
        frame = frame.reindex(columns=self.columns)
        parameters = {"thread_count": self.settings["threads"]}
        if self.settings.get("loss") != "QuerySoftMax":
            parameters["prediction_type"] = "RawFormulaVal"
        scores = self.model.predict(frame, **parameters)
        pools = []
        start = 0
        for spans in span_groups:
            raw = {}
            for span, value in zip(spans, scores[start:start + len(spans)], strict=True):
                raw[span] = max(raw.get(span, -math.inf), value)
            start += len(spans)
            probabilities = softmax(np.asarray(list(raw.values())))
            pools.append(top_pool(dict(zip(raw, map(float, probabilities), strict=True)), self.settings["top_k"]))
        self._features.clear()
        return pools

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_model(directory / "model.cbm")
