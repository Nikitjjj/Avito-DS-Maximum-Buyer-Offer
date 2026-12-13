"""Verbatim buyer offsets in overlapping windows over long dialogues."""
from __future__ import annotations

import math
import re
from itertools import groupby

from src.artifacts import top_pool
from src.contracts import distribution
from src.data import NONE, Chat, Message, render
from src.postprocess import Guard, apply_guard

MEDIA = {"<IMAGE>", "<VIDEO>"}
DIGITS = re.compile(r"\d+(?:[ .,:\u00a0\u202f]\d+)*")
GAP = " … "


def collapse_media(messages):
    output = []
    for key, group in groupby(messages, key=lambda m: (m.seller, m.text.strip()) if m.text.strip() in MEDIA else None):
        if key is None:
            output.extend(group)
            continue
        items = list(group)
        seller, marker = key
        output.append(Message(f"{marker[:-1]}×{len(items)}>", seller) if len(items) > 1 else items[0])
    return tuple(output)


def compress_seller(text, limit=350):
    if len(text) <= limit:
        return text
    edge = (limit - len(GAP)) * 3 // 10
    fragments = [(0, edge), (len(text) - edge, len(text))]
    remaining = limit - 2 * edge - len(GAP)
    for match in DIGITS.finditer(text, edge, len(text) - edge):
        if any(start <= match.start() < end for start, end in fragments):
            continue
        floor = max(end for _, end in fragments if end <= match.start())
        available = remaining - len(GAP)
        if available < len(match[0]):
            continue
        context = min(12, (available - len(match[0])) // 2)
        start, end = max(floor, match.start() - context), min(len(text) - edge, match.end() + context)
        fragments.append((start, end))
        remaining -= end - start + len(GAP)
    middle = sorted(fragments[2:])
    tail_start = len(text) - edge
    head_room = (middle[0][0] if middle else tail_start) - edge
    tail_room = tail_start - (middle[-1][1] if middle else edge)
    head_extra = min(head_room, (remaining + 1) // 2)
    tail_extra = min(tail_room, remaining - head_extra)
    head_extra = min(head_room, remaining - tail_extra)
    return GAP.join(text[start:end] for start, end in [(0, edge + head_extra), *middle,
                                                       (tail_start - tail_extra, len(text))])


def window_ranges(tokens, capacity, stride):
    if not 0 < stride <= capacity:
        raise ValueError("window stride must be in [1, window capacity]")
    start = 0
    yield start, min(capacity, tokens)
    while start + capacity < tokens:
        start += stride
        yield start, min(start + capacity, tokens)


def prepare_windows(chats, tokenizer, limit, stride, max_span, *, training=False):
    from src.models.encoder_qa import Feature, content_offset

    if not tokenizer.is_fast or tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("long encoding requires a fast tokenizer with CLS and SEP")
    prefixes = {
        v: tokenizer(f"Категория: {v}\n", add_special_tokens=False).input_ids for v in {c.vertical for c in chats}
    }
    for offset in range(0, len(chats), 128):
        group = chats[offset:offset + 128]
        compact = [Chat(c.key, c.chat_id, c.vertical, collapse_media(c.messages), c.target) for c in group]
        rendered = [render(c) for c in compact]
        prefixes_end = [text.index("\n") + 1 for text, _ in rendered]
        encoded = tokenizer([text[start:] for (text, _), start in zip(rendered, prefixes_end, strict=True)],
                            add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        for chat, (text, turns), start, ids, offsets in zip(
            compact, rendered, prefixes_end, encoded.input_ids, encoded.offset_mapping, strict=True,
        ):
            prefix = [tokenizer.cls_token_id, *prefixes[chat.vertical]]
            capacity = limit - len(prefix) - 1
            if len(ids) > capacity and any(m.seller and len(m.text) > 350 for m in chat.messages):
                compressed = Chat(chat.key, chat.chat_id, chat.vertical, tuple(
                    Message(compress_seller(m.text), True) if m.seller else m for m in chat.messages
                ), chat.target)
                text, turns = render(compressed)
                encoded_chat = tokenizer(text[start:], add_special_tokens=False, return_offsets_mapping=True, verbose=False)
                ids, offsets = encoded_chat.input_ids, encoded_chat.offset_mapping

            offsets = [content_offset(text, a + start, b + start) for a, b in offsets]
            owners, starts, ends = [], {}, {}
            turn = 0
            for i, (a, b) in enumerate(offsets):
                while turn < len(turns) and a >= turns[turn][1]:
                    turn += 1
                if turn < len(turns) and turns[turn][0] <= a < b <= turns[turn][1]:
                    owners.append(turn)
                    starts.setdefault(a, i)
                    ends[b] = i
                else:
                    owners.append(-1)

            gold = []
            if training and chat.target not in (None, NONE):
                for lower, upper in turns:
                    at = text.find(chat.target, lower, upper)
                    while at >= 0:
                        a, b = starts.get(at), ends.get(at + len(chat.target))
                        if a is not None and b is not None and 0 <= b - a < max_span and owners[a] == owners[b]:
                            gold.append((a, b))
                        at = text.find(chat.target, at + 1, upper)

            padding = len(prefix)
            windows = []
            for a, b in window_ranges(len(ids), capacity, stride):
                local_gold = [(left - a + padding, right - a + padding) for left, right in gold if a <= left <= right < b]
                windows.append(Feature(
                    [*prefix, *ids[a:b], tokenizer.sep_token_id],
                    [-1] * padding + owners[a:b] + [-1],
                    [(0, 0)] * padding + offsets[a:b] + [(0, 0)],
                    text, local_gold, chat.vertical,
                ))
            if training:
                if chat.target != NONE and not any(w.gold for w in windows):
                    windows = []
                for win in windows:
                    if not win.gold:
                        win.gold = [(0, 0)]
            yield windows


def pool_windows(chat, windows, top_k):
    """Max-pool repeat spans and use geometric mean for the correlated NONE estimates."""
    scores = {}
    none_probabilities = []
    for raw in windows:
        pool = apply_guard(chat, raw, Guard())
        found = False
        for span, prob in pool.items():
            if span != NONE and prob > 0:
                found = True
                scores[span] = max(scores.get(span, 0.), prob)
        none_probabilities.append(pool[NONE] if found else 1.)
    if not scores:
        return {NONE: 1.}
    none = (math.exp(math.fsum(math.log(p) for p in none_probabilities) / len(none_probabilities))
            if all(none_probabilities) else 0.)
    selected = top_pool({NONE: 0., **scores}, top_k)
    total = math.fsum(selected.values())
    return distribution({**{span: (1 - none) * p / total for span, p in selected.items()}, NONE: none})
