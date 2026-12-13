"""Pragmatic flags scoped to the role and placement of the quoted price."""
from __future__ import annotations

import re

from src.data import NONE

BUDGET = re.compile(r"\bбюджет\s+на\s+услугу\s+до\s*:", re.I)
SELL = re.compile(r"\b(?:продам|продаю|отдам\s+за|могу\s+отдать\s+за|"
                  r"на\s+выкуп|выкупаете|забер[её]те)\b", re.I)
REFUSAL = re.compile(
    r"(?:^|[.!?\n,])\s*нет\b(?!\s+(?:проблем|вопросов|претензий|возражений)\b)"
    r"|\b(?:не\s+(?:интересует|интересно|соглас(?:ен|на|ны)|устраивает|устроит|продам|"
    r"готов(?:а|ы)?|подходит|подойд[её]т)|неинтересно|отказываюсь|без\s+торга|цена\s+окончательна(?:я)?)\b",
    re.I,
)


def pragmatic_flags(chat, span):
    has_budget_do = any(BUDGET.search(text) for text in chat.buyers)
    has_sell_words = any(SELL.search(text) for text in chat.buyers)
    seller_refusal_after_price = False
    if span != NONE:
        literal = re.compile(rf"(?<!\d){re.escape(span)}(?!\d)")
        last_quote = next((i for i in range(len(chat.messages) - 1, -1, -1)
                           if not chat.messages[i].seller and literal.search(chat.messages[i].text)), None)
        if last_quote is not None:
            seller_refusal_after_price = any(
                message.seller and REFUSAL.search(message.text) for message in chat.messages[last_quote + 1:]
            )
    return tuple(map(float, (has_budget_do, has_sell_words, seller_refusal_after_price)))
