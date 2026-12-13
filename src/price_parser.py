"""Literal Russian price candidates and numeric features used by nested stacking."""
from __future__ import annotations

import math
import re

from src.amounts import Amount, MASK, WORD, amount_value, offers

_SPACE = r"[ \u00a0\u202f\t]"
_GROUPED = re.compile(rf"\d+(?:(?:{_SPACE}*[.,:/’']{_SPACE}*|{_SPACE}+)\d{{1,7}})+")
_NUMBER = re.compile(r"\d+")
_PRICE_WORD = re.compile(
    r"(?<!\w)(?:тыс\w*|т[иы]сяч\w*|м[иь]л[иь]?л?ион\w*|мил\b|млн\b|"
    r"лимон\w*|пол\s*цены|рубл\w*|лям(?:\s+чик)?)(?!\w)", re.I,
)
_TAIL = re.compile(
    r"[ \t.,]*?(?:"
    r"(?:миллион\w*|милион\w*|миль|мил|м\.?\s*л\.?\s*н|м\.?\s*л|"
    r"лям\w*|лимон\w*|тысяч\w*|тисяч\w*|тис\w*|ты[мч]?|тыщ\w*|тсч|"
    r"тыс\w*|ть|тр|тч|тыр|ток|кк|[ткмkmoл]|[оО]{1,3})|"
    r"(?:рубл\w*|руб|лур|рт|рэ|р|p|₽|€|\$|@|дирхам\w*|ҳазор)|"
    r"(?:сот\w*|десятк\w*|штук\w*|нал|ежемесячн\w*|потолок|креди\w*))"
    r"(?![а-яёa-z])", re.I,
)
_QUALIFIER = re.compile(
    r"[ \t.]*(?:за\s+(?:\d+\s+)?(?:кв\.?\s*м\.?|квадрат\w*|куб\w*|человека)|"
    r"в\s+(?:сутки|месяц|час|день)|[/\.]\s*(?:м[²2]|мес(?:яц)?|час|сутки|кг)|"
    r"с\s+(?:ку|ндс|коммунал\w*)|\+\s*(?:ку|коммунал\w*|счетчик\w*|\d+(?:\s+\d+)*|-)|"
    r"рубль\s+в\s+рубль|камень)(?![\w])", re.I,
)
_REVERSED = re.compile(rf"\s+(?:за\s+)?{_NUMBER.pattern}")
_COMPOUND = re.compile(r"\d+[ \t.]*[мл](?:[ \t.]+)\d+(?:[ \t]*т)?", re.I)
_SHORT_CURRENCY = re.compile(r"\s*(?:₽|€|\$|руб(?=л))", re.I)
_BOUNDARY = re.compile(r"(?<!\w)(?:руб(?:л\w*)?|тыс|млн|мил|лям\s+чик)(?!\w)", re.I)
_CONVENTIONAL = re.compile(r"(?i)(?:₽|руб|тыс|млн|миллион|лям|\d\s*[кт]\.?(?:\W|$))")


def parse_price(text: str) -> float | None:
    """Return an explicit numeric denomination without guessing a bare number's scale."""
    value = text.strip().casefold().replace("ё", "е")
    value = re.sub(r"(?<=\d)[ \u00a0\u202f]*[.:,/’'][ \u00a0\u202f]*(?=\d{3}(?!\d))", " ", value)
    value = re.sub(r"(?<=\d)\s+([,.])\s*(?=\d)", r"\1", value)
    value = re.sub(r"(?<=\d)(?:[.,]\s*|\s+)(?=(?:тыс|тр|руб|млн|миль))", " ", value)
    value = re.sub(r"(?<=\d)\s*(?:кк|лимон\w*|милион\w*|миль)(?![а-яё])", " млн ", value)
    value = re.sub(r"(?<=\d)\s*(?:тыр|тыщ|тисяч\w*|тсч|тр)(?![а-яё])", " тыс ", value)
    parts = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*млн\s*(\d+)\s*(?:т(?:ыс)?)?\.?", value)
    if parts:
        return float(parts[1].replace(",", ".")) * 1e6 + float(parts[2]) * 1e3
    reversed_price = re.match(r"^(млн|мил|тыс\w*|рубл\w*)\s+(?:за\s+)?(\d+)", value)
    if reversed_price:
        unit, amount = reversed_price.groups()
        return float(amount) * (1e6 if unit.startswith(("мил", "млн")) else 1e3 if unit.startswith("тыс") else 1)
    parsed = amount_value(value, expanded=True)
    return parsed if parsed is not None and math.isfinite(parsed) else None


def price_candidates(text: str) -> list[Amount]:
    """Generate literal spans, including alternate punctuation and unit boundaries."""
    masks = [match.span() for match in MASK.finditer(text)]
    spans = {(item.start, item.end) for item in offers(text, expanded=True)}

    def add(start: int, end: int) -> bool:
        if end - start > 70 or any(start < right and left < end for left, right in masks):
            return False
        spans.add((start, end))
        if text[end:end + 1] == ".":
            spans.add((start, end + 1))
        return True

    def extend(start: int, end: int) -> None:
        if not add(start, end):
            return
        currency = _SHORT_CURRENCY.match(text, end)
        if currency:
            add(start, currency.end())
        for _ in range(4):
            extra = _QUALIFIER.match(text, end) or _TAIL.match(text, end)
            if not extra or not add(start, extra.end()):
                break
            end = extra.end()
            adjacent = _NUMBER.match(text, end)
            if adjacent and add(start, adjacent.end()):
                end = adjacent.end()

    for matcher in (_NUMBER, _GROUPED, _COMPOUND, _PRICE_WORD, _BOUNDARY, WORD):
        for match in matcher.finditer(text):
            start, end = match.span()
            extend(start, end)
            if matcher == _PRICE_WORD:
                approximate_word = re.match(r"\s+пятьс?ят(?!\w)", text[end:], re.I)
                if approximate_word:
                    add(start, end + approximate_word.end())
            if matcher in (_PRICE_WORD, _BOUNDARY, WORD):
                reversed_amount = _REVERSED.match(text, end)
                if reversed_amount:
                    extend(start, reversed_amount.end())
            if matcher == _GROUPED:
                for tail in list(_NUMBER.finditer(match[0]))[1:]:
                    extend(start + tail.start(), end)
    for start, end in tuple(spans):
        if end - start <= 42:
            suffix = _QUALIFIER.match(text, end)
            if suffix:
                add(start, suffix.end())
    return [
        Amount(start, end, text[start:end])
        for start, end in sorted(spans)
        if not any(start < right and left < end for left, right in masks)
    ]


def explicit_unit(span: str) -> bool:
    return bool(_CONVENTIONAL.search(span))
