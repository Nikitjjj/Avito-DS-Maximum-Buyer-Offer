"""Features derived from literal buyer spans and surrounding dialogue."""
from __future__ import annotations

import math
import multiprocessing
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from src.data import NONE, VERTICALS
from src.postprocess import Guard, clean_span
from src.price_parser import explicit_unit, parse_price, price_candidates

_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    r"\b(?:продам|отдам|на выкуп|забер[её]те|скуп\w*|выкуп\w*)\b",
    r"\b(?:скидк\w*|доставк\w*|доплат\w*|обмен\w*|залог\w*)\b",
    r"\b(?:нет|не\s*интересно|без торга|не готов\w*|отказ\w*|уже прод\w*)\b",
    r"\b(?:да|соглас\w*|забирайте|договорились|подходит|можете забрать)\b",
    r"\b(?:хотя нет|передум\w*|не буду|не надо|отмен\w*)\b",
    r"\b(?:за|предлага\w*|предлож\w*|договор\w*|готов\w*|возьм\w*)\b",
    r"\b(?:тыс|руб\w*|млн|за квадрат|в сутки|с ку)\b|₽",
))
def signals(text):
    return tuple(float(bool(pattern.search(text))) for pattern in _PATTERNS)


@dataclass
class DialogueFeatures:
    candidates: list[str]
    features: dict[str, tuple[float, ...]]
    positions: dict[str, tuple[int, int]]


def dialogue_features(chat) -> DialogueFeatures:
    spans = defaultdict(list)
    positions = {}
    sellers = []
    for i, message in enumerate(chat.messages):
        for item in price_candidates(message.text):
            if clean_span(item.text, Guard()) != item.text or not item.text or item.text == NONE:
                continue
            if message.seller:
                value = parse_price(item.text)
                if value is not None:
                    sellers.append((i, item.end, explicit_unit(item.text), len(item.text), value))
            else:
                spans[item.text].append((i, item.start, item.end))
                positions[item.text] = (i, item.start)
    parsed = {span: parse_price(span) for span in spans}
    values = sorted({x for x in parsed.values() if x is not None}, reverse=True)
    ranks = {value: rank + 1 for rank, value in enumerate(values)}
    last_index = max((seller[0] for seller in sellers), default=-1)
    last_price = max((seller for seller in sellers if seller[0] == last_index),
                     key=lambda s: (s[2], s[1], s[3]), default=(0, 0, False, 0, 0.))[-1]
    all_text = " ".join(message.text for message in chat.messages)
    common = (float(len(chat.messages)), math.log1p(len(all_text)), float(len(values)),
              *(float(chat.vertical == x) for x in VERTICALS), *signals(all_text))
    features = {NONE: (*common, *(0.,) * (10 + 3 * len(_PATTERNS)))}
    for span, occurrences in spans.items():
        pos, start, end = occurrences[-1]
        source = chat.messages[pos].text
        seller_after = " ".join(m.text for m in chat.messages[pos + 1:] if m.seller)
        buyer_after = " ".join(m.text for m in chat.messages[pos + 1:] if not m.seller)
        amount = parsed[span]
        features[span] = (
            *common, math.log1p(max(0, amount or 0)), float(amount is not None),
            float(bool(values) and amount == values[0]), float(ranks.get(amount, 0)),
            math.log1p(amount / last_price) if amount is not None and last_price > 0 else 0.,
            pos / max(len(chat.messages) - 1, 1), float(len(occurrences)),
            float(bool(seller_after)), float(len(span)), float(explicit_unit(span)),
            *signals(source[max(0, start - 80):end + 65]), *signals(seller_after), *signals(buyer_after),
        )
    order = sorted(spans, key=lambda span: (
        bool(parsed[span] is not None),
        bool(re.search(r"\d", span)) or len(span) > 4,
        explicit_unit(span), features[span][len(common) + 5],
        positions[span][1], len(span), span,
    ), reverse=True)
    return DialogueFeatures(order, features, positions)


def feature_map(chats, workers=2):
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return dict(zip((chat.key for chat in chats), pool.map(dialogue_features, chats, chunksize=48), strict=True))


def proposal_spans(chat, hints, cap, *, train=False, feature=None, hint_limit=None):
    feature = feature if feature is not None else dialogue_features(chat)
    selected = {}
    limit = (cap + 1) // 2 if hint_limit is None else hint_limit
    for span, _ in sorted(hints.items(), key=lambda pair: (-pair[1], pair[0])):
        if span != NONE and span not in selected and any(span in turn for turn in chat.buyers):
            selected[span] = None
            if len(selected) >= limit:
                break
    for span in feature.candidates:
        if len(selected) >= cap:
            break
        selected[span] = None
    if train and chat.target not in (None, NONE) and chat.target not in selected and any(
        chat.target in turn for turn in chat.buyers
    ):
        if len(selected) == cap:
            selected.pop(next(reversed(selected)))
        selected[chat.target] = None
    return list(selected)


def span_features(chat, feature, span):
    if span in feature.features:
        return feature.features[span]
    return (*feature.features[NONE],)
