"""Conservative buyer-only extensions of bare numeric spans."""
import re

A = r'(?:т\.р\.|т\.р|тыс\.|тыс|тыщ|млн\.|млн|лямов|ляма|лям|тр|т\.|к|k)'
B = r'(?:руб\.|руб|р\.|р|₽)'

def extend_unit(span, messages, groups='A'):
    if not re.fullmatch(r'\d(?:[\d .,]*\d)?', span):
        return span
    matches = []
    for message in messages:
        text = message.text if hasattr(message, 'text') else message['text']
        seller = message.seller if hasattr(message, 'seller') else message['side']
        if seller:
            continue
        for m in re.finditer(r'(?<![\d.,])' + re.escape(span) + r'(?![\d.,])', text):
            matches.append((text, m.end()))
    if len(matches) != 1:
        return span
    text, end = matches[0]
    choices = [x for flag, x in [('A', A), ('B', B)] if flag in groups]
    if not choices:
        return span
    suffix = re.match(r' ?(?:' + '|'.join(choices) + r')(?![\w])', text[end:], re.IGNORECASE)
    return span + suffix.group() if suffix else span
