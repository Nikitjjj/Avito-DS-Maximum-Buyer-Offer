from __future__ import annotations

import re
from dataclasses import dataclass

SPACE = r"[ \u00a0\u202f\t]"
DIGITS = rf"(?:\d{{1,3}}(?:{SPACE}+\d{{3}})+|\d{{1,3}}(?:\.\d{{3}}){{1,}}|\d+)(?:[.,]\d+)?"
NUMBER = re.compile(rf"(?<!\d){DIGITS}", re.IGNORECASE)
MASK = re.compile(r"<[^<>\r\n]{1,80}>")
SCALE_PATTERN = r"(?:миллиард\w*|миллион\w*|мильон\w*|тысяч\w*|тыщ\w*|лям\w*|млрд|млн|мл|мил|тысч|тыс|[ткmkм])"
CURRENCY_PATTERN = r"(?:рубл\w*|руб|рэ|[рp₽€$]|доллар\w*|евро|usd|rub)"
SCALE = re.compile(rf"{SPACE}*(?P<unit>{SCALE_PATTERN})(?![а-яёa-z])", re.IGNORECASE)
CURRENCY = re.compile(
    rf"{SPACE}*\.?(?:{SPACE}*)(?P<unit>{CURRENCY_PATTERN})(?![а-яёa-z])", re.IGNORECASE
)
WORD_NUMBERS = {
    "ноль": 0, "один": 1, "одну": 1, "одна": 1, "единичку": 1, "два": 2, "две": 2,
    "пару": 2, "три": 3, "четыре": 4, "пять": 5, "пятёрку": 5, "шесть": 6,
    "семь": 7, "восемь": 8, "девять": 9, "десять": 10, "одиннадцать": 11,
    "двенадцать": 12, "тринадцать": 13, "четырнадцать": 14, "пятнадцать": 15,
    "шестнадцать": 16, "семнадцать": 17, "восемнадцать": 18, "девятнадцать": 19,
    "двадцать": 20, "тридцать": 30, "сорок": 40, "пятьдесят": 50,
    "шестьдесят": 60, "семьдесят": 70, "восемьдесят": 80, "девяносто": 90,
    "сто": 100, "двести": 200, "двестиписят": 250, "триста": 300, "четыреста": 400,
    "пятьсот": 500, "шестьсот": 600, "семьсот": 700, "восемьсот": 800,
    "девятьсот": 900, "полтора": 1.5, "полторы": 1.5, "сотку": 100, "сотка": 100,
    "сотен": 100, "сотни": 100, "полтинник": 50, "десятку": 10, "трёхсот": 300,
    "полмиллиона": 500_000, "тыщу": 1000, "милион": 1_000_000, "лимон": 1_000_000,
}
WORD = re.compile(
    r"(?<!\w)(?:" + "|".join(sorted(WORD_NUMBERS, key=len, reverse=True))
    + r"|тысяч\w*|миллион\w*|мильон\w*|лям\w*)(?!\w)", re.IGNORECASE
)
WIDE_NUMBER = re.compile(
    rf"(?<!\d)(?:\d+(?:{SPACE}+\d{{3}})+(?!\d)|\d+['’]\d{{1,3}}|{DIGITS})",
    re.IGNORECASE,
)
WIDE_SCALE = re.compile(
    rf"{SPACE}*(?P<unit>(?:тр|мр|тисич\w*|тиш|ть|{SCALE_PATTERN}))"
    r"(?![а-яёa-z])", re.IGNORECASE,
)
RENT = re.compile(r"(?:\s*/\s*мес\b|\s+в\s+месяц\b|\s*\+\s*ку\b)", re.IGNORECASE)
RANGE = re.compile(r"\s*(?:[–\u2014−-]|до|или)\s*", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Amount:
    start: int
    end: int
    text: str


def multiplier(unit: str) -> float:
    unit = unit.lower()
    if unit.startswith(("млрд", "миллиард")):
        return 1e9
    if unit.startswith(("м", "m", "лям")):
        return 1e6
    return 1e3


def amount_value(text: str, expanded: bool = False) -> float | None:
    normalized = text.casefold().strip()
    number = (WIDE_NUMBER if expanded else NUMBER).match(normalized)
    if number:
        digits = re.sub(r"[\s’']", "", number[0]) if expanded else re.sub(r"\s", "", number[0])
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", digits):
            digits = digits.replace(".", "")
        digits = digits.replace(",", ".")
        try:
            value = float(digits)
        except ValueError:
            return None
        unit = (WIDE_SCALE if expanded else SCALE).match(normalized, number.end())
        if unit and unit["unit"] != "ть":
            value *= multiplier(unit["unit"])
        return value
    words = re.findall(r"[а-яё]+", normalized)
    subtotal = total = 0.0
    found = False
    for word in words:
        if word in WORD_NUMBERS:
            value = WORD_NUMBERS[word]
            subtotal = subtotal * 100 if word in {"сотен", "сотни"} and subtotal else subtotal + value
            found = True
        elif re.fullmatch(SCALE_PATTERN, word) and len(word) > 1:
            total += (subtotal or 1) * multiplier(word)
            subtotal = 0
            found = True
        elif found:
            break
    return total + subtotal if found else None


def offers(text: str, expanded: bool = False) -> list[Amount]:
    """Generate numeric and word spans with alternative currency boundaries."""
    spans: set[tuple[int, int]] = set()
    masked = list(MASK.finditer(text))
    numbers = WIDE_NUMBER if expanded else NUMBER
    scales = WIDE_SCALE if expanded else SCALE

    def add(start: int, end: int) -> None:
        spans.add((start, end))
        if text[end:end + 1] == ".":
            spans.add((start, end + 1))

    def extend(start: int, end: int) -> None:
        add(start, end)
        scale = scales.match(text, end)
        if scale:
            add(start, scale.end())
            tail = text[scale.end():]
            number = numbers.match(text, scale.end() + len(tail) - len(tail.lstrip()))
            if number and number.start() > scale.end() and number.end() - start < 45:
                add(start, number.end())
                second = scales.match(text, number.end())
                if second:
                    add(start, second.end())
                more_currency = CURRENCY.match(text, second.end() if second else number.end())
                if more_currency:
                    add(start, more_currency.end())
            end = scale.end()
        currency = CURRENCY.match(text, end)
        if currency:
            add(start, currency.end())
        if expanded:
            rent = RENT.match(text, currency.end() if currency else end)
            if rent:
                add(start, rent.end())

    numeric = [match for match in numbers.finditer(text) if not any(
        mask.start() <= match.start() < mask.end() for mask in masked
    )]
    for match in numeric:
        extend(*match.span())
        for suffix in re.finditer(r"\d+", match[0]):
            if suffix.start() > 0:
                if re.fullmatch(r"\d+[.,]\d+", match[0]):
                    add(match.start(), match.start() + suffix.start() - 1)
                extend(match.start() + suffix.start(), match.end())
        if match.end() < len(text) and text[match.end():match.end() + 1] in " -":
            special = re.match(r"(?:-ку| за (?:квадрат|человека)| максимум| нал)", text[match.end():], re.I)
            if special:
                add(match.start(), match.end() + special.end())
    for left, right in zip(numeric, numeric[1:]):
        if RANGE.fullmatch(text[left.end():right.start()]):
            scale = scales.match(text, right.end())
            if scale:
                add(left.start(), scale.end())
            elif expanded and text[left.end():right.start()].strip() in {"-", "–", "\u2014"}:
                add(left.start(), right.end())
    words = list(WORD.finditer(text))
    if expanded:
        for word in re.finditer(r"(?<!\w)тр[её]хсот(?!\w)", text, re.IGNORECASE):
            extend(*word.span())
    for index, word in enumerate(words):
        extend(*word.span())
        if expanded and scales.fullmatch(word[0]):
            tail = text[word.end():]
            offset = word.end() + len(tail) - len(tail.lstrip())
            match = numbers.match(text, offset)
            if match and offset > word.end():
                extend(word.start(), match.end())
        end = word.end()
        for next_word in words[index + 1:index + 5]:
            if not text[end:next_word.start()].isspace():
                break
            end = next_word.end()
            extend(word.start(), end)
    return [Amount(start, end, text[start:end]) for start, end in sorted(spans)]
