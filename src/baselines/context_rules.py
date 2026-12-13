import re

from src.baselines.candidates import candidates, value

# Local filters are deliberately conservative and fixed before evaluation.
BEFORE = re.compile(r"(?:доставка|пересылка|скидка|доплата|пробег|мощность)\s*[:=]?\s*$", re.I)
AFTER = re.compile(r"\s*(?:км\b|ватт\b|л\.с\.|см\b|размер\b)", re.I)


def predict(chats):
    result = []
    for chat in chats:
        valid = []
        for index, span in candidates(chat):
            text = chat.messages[index].text
            if not BEFORE.search(text[max(0, span.start - 35):span.start]) and not AFTER.match(text[span.end:]):
                valid.append(span)
        result.append(max(valid, key=value).text if valid else "NONE")
    return result
