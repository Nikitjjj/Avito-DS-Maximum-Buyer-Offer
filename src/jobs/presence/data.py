"""Mine plausible wrong prices without using held-out labels."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import re

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression

from src.launch import ROOT
from src.jobs.presence.stack import prepare
from src.baselines.candidates import candidates, context
from src.contracts import atomic_json
from src.data import Chat, NONE, VERTICALS, text_folds
from src.holdout_experiment import load_holdout
from src.long_dialogue import collapse_media, compress_seller


@dataclass(frozen=True)
class Example:
    chat: Chat
    span: str
    label: int | None = None


def shortlist(chats):
    """Select one difficult alternative per training dialogue out of fold."""
    if any(not c.key.startswith('train:') for c in chats):
        raise ValueError('Mining must be restricted to train')
    texts, spans, owner, labels = [], [], [], []
    for i, chat in enumerate(chats):
        for k, amount in candidates(chat):
            texts.append(context(chat, k, amount))
            spans.append(amount.text)
            labels.append(amount.text == chat.target)
            owner.append(i)
    vec = HashingVectorizer(analyzer='char_wb', ngram_range=(3, 4), alternate_sign=False,
                            n_features=2**18, dtype=np.float32)
    x = vec.transform(texts)
    y, owners = np.asarray(labels), np.asarray(owner)
    by_chat = defaultdict(dict)
    for fit, held in text_folds(chats, 143, 3):
        a, b = np.flatnonzero(np.isin(owners, fit)), np.flatnonzero(np.isin(owners, held))
        model = LogisticRegression(C=3, max_iter=150, solver='liblinear', random_state=42)
        model.fit(x[a], y[a])
        for idx, p in zip(b, model.predict_proba(x[b])[:, 1], strict=True):
            if not y[idx]:
                pool = by_chat[int(owners[idx])]
                key = spans[idx]
                pool[key] = max(pool.get(key, 0.), float(p))
    return by_chat


def mine(chats):
    pools = shortlist(chats)
    rows = []
    for i, chat in enumerate(chats):
        gold = chat.target
        if gold != NONE:
            if not any(gold in m for m in chat.buyers):
                continue
            rows.append([chat.key, gold, 1, 1.])
        if pools[i]:
            alt = max(pools[i], key=pools[i].get)
            rows.append([chat.key, alt, 0 if gold == NONE else 2, pools[i][alt]])
    return rows


def training(dest):
    chats, _ = load_holdout(ROOT / 'data')
    mapping = {c.key: c for c in chats}
    cache = dest / 'mined.json'
    if not cache.exists():
        atomic_json(cache, mine(chats))
    source = json.loads(cache.read_text())
    rows = []
    for key, span, label, confidence in source:
        chat = mapping[key]
        expected = 0 if chat.target == NONE else 1 if chat.target == span else 2
        if label != expected or not any(span in m for m in chat.buyers):
            raise ValueError('Mismatched training example')
        # The smaller adapter budget favours plausible alternatives and the two
        # categories with the greatest marginal effect of a single error.
        u = int(chat.fingerprint[:8], 16) / 2**32
        if label == 1:
            if chat.vertical not in ('Realty', 'Services') and u >= .32:
                continue
        elif confidence < .07 and u >= (.28 if chat.vertical in ('Realty', 'Services') else .08):
            continue
        rows.append(Example(chat, span, label))
    if len(rows) > 7800:
        rows.sort(key=lambda r: (r.chat.vertical not in ('Realty', 'Services'),
                                 hashlib.sha256((r.chat.key + r.span).encode()).digest()))
        rows = rows[:7800]
    print("Qwen3", 'training examples', len(rows), 'by class (0 absent, 1 exact, 2 other)',
          {v: dict(Counter(r.label for r in rows if r.chat.vertical == v)) for v in VERTICALS}, flush=True)
    return rows


def evaluation(split, data_dir, root):
    data = prepare(split, data_dir, root)
    rows = [Example(data.chats[i], span) for i, span in zip(data.owners, data.spans, strict=True)]
    return data, rows


def identity(rows):
    items = [(r.chat.key, r.chat.fingerprint, r.span) for r in rows]
    return hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()


def render(row):
    """Mark buyer occurrences, keeping both speaker roles and the surrounding turns."""
    lines = []
    span = row.span
    pattern = re.compile((r'(?<!\d)' if span[0].isdigit() else '') + re.escape(span)
                         + (r'(?!\d)' if span[-1].isdigit() else ''))
    for msg in collapse_media(row.chat.messages):
        text = msg.text.replace('<|', '< |')
        if msg.seller:
            lines.append('Продавец: ' + compress_seller(text, 220))
        else:
            lines.append('Покупатель: ' + pattern.sub(lambda m: '«' + m[0] + '»', text))
    return '\n'.join(lines)


def focused_ids(row, tok, limit):
    """Clip around a marked occurrence and retain the start of long chats."""
    body = render(row)
    enc = tok(body, add_special_tokens=False, return_offsets_mapping=True, verbose=False)
    ids = enc.input_ids
    if len(ids) <= limit:
        return ids
    mark = body.rfind('«' + row.span + '»')
    if mark < 0:
        mark = body.rfind(row.span)
    pos = next((i for i, (_, b) in enumerate(enc.offset_mapping) if b > mark), len(ids) - 1)
    head = limit // 6
    tail = limit - head
    start = min(len(ids) - tail, max(head, pos - tail // 2))
    return ids[:head] + ids[start:start + tail]
