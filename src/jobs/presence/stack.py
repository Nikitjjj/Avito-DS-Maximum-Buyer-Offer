"""Grouped cross-validation for candidate ranking and offer detection."""
from dataclasses import dataclass
import json

import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments import calibrated as vote
from src.data import NONE, VERTICALS, load_split, text_folds
from src.metrics import scores


@dataclass
class Data:
    chats: list
    presence: np.ndarray
    answers: list
    owners: np.ndarray
    spans: list
    X: np.ndarray


def prepare(split, data_dir, root):
    chats = load_split(data_dir, split)
    repeat = root / 'repeat_generation' / 'tlite'
    if json.loads((repeat / 'trained.json').read_text()).get('train_on_val') is not False:
        raise ValueError('Expected train-only T-lite adapter')
    # Preserve the order of the two runs for each language model.
    X, answers = vote.prepare(root, chats, split, repeat=True)
    new = vote.rows(repeat / f'{split}_generated.jsonl', chats)
    raw = np.array([r['generated']['p_none_first'] for r in new])
    if not np.isfinite(raw).all() or raw.min() < 0 or raw.max() > 1:
        raise ValueError('Invalid T-lite probabilities')
    X = np.column_stack([X, -logit(raw.clip(1e-6, 1 - 1e-6)).clip(-10, 10)])
    rr = vote.rows(root / 'auxiliary_models/reranker' / f'{split}_pools.jsonl', chats)
    sources = [root / 'llm_stack']
    scored = [vote.rows(source / 'qwen' / f'{split}_scores.jsonl', chats) for source in sources]
    owners, spans, features = [], [], []
    for i, chat in enumerate(chats):
        if new[i].get('chat_id', chat.chat_id) != chat.chat_id:
            raise ValueError('Wrong T-lite chat ID')
        g = new[i]['generated']
        proposed = g['span']
        answers[i].append(vote.valid_span(proposed, chat))
        candidates = sorted(set(answers[i]) - {NONE})
        for s in candidates:
            same = np.array([s == a for a in answers[i]], dtype=float)
            row = [*X[i], *same, *(X[i, :6] * same), len(candidates), len(s),
                   float(any(c.isalpha() for c in s)), float(s in [m.text for m in chat.messages if m.seller]),
                   float(s == g['span']), rr[i]['has_price'], rr[i]['spans'].get(s, 0.),
                   *(float(chat.vertical == v) for v in VERTICALS)]
            for source in scored:
                ss = source[i]['scores']
                gap = ss.get(s, {'sum': -100})['sum'] - ss[NONE]['sum']
                row.extend([float(s in ss), np.clip(gap, -20, 20)])
            features.append(row)
            owners.append(i)
            spans.append(s)
    return Data(chats, X, answers, np.asarray(owners), spans, np.asarray(features, dtype=float))


def best_spans(train, fit, data, held):
    # Each row represents one distinct buyer substring. All rows of a dialogue
    # stay on the same side of the split. A chat without candidates stays NONE.
    a = np.flatnonzero(np.isin(train.owners, fit))
    b = np.flatnonzero(np.isin(data.owners, held))
    y = np.array([train.spans[j] == train.chats[train.owners[j]].target for j in a])
    lr = make_pipeline(StandardScaler(), LogisticRegression(C=.15, max_iter=500))
    gb = HistGradientBoostingClassifier(max_iter=140, max_leaf_nodes=9, min_samples_leaf=30,
                                        learning_rate=.05, l2_regularization=2, random_state=42)
    p = np.mean([m.fit(train.X[a], y).predict_proba(data.X[b])[:, 1] for m in (lr, gb)], axis=0)
    result = {i: (0., NONE) for i in held}
    for j, confidence in zip(b, p, strict=True):
        i = data.owners[j]
        result[i] = max(result[i], (float(confidence), data.spans[j]))
    return result


GRID = np.arange(8, 29) / 40
BASELINE = .475


def values(train, fit, data, held):
    """Combine the calibrated offer probability with the top candidate score."""
    y = np.array([train.chats[i].target != NONE for i in fit])
    probs = vote.calibrate(train.presence[fit], y, data.presence[held])
    top = best_spans(train, fit, data, held)
    gate = probs[:, :6] @ [.10, .20, .10, .15, .10, .35]
    gate = .70 * gate + .30 * probs[:, 6]
    rank = np.array([top[i][0] for i in held])
    return (gate + rank) / 2, [top[i][1] for i in held]


def curve(chats, ids, prob, spans):
    per_group = []
    for v in VERTICALS:
        ix = np.array([i for i in ids if chats[i].vertical == v], dtype=int)
        gold = np.array([chats[i].target for i in ix], dtype=str)
        text = np.array([spans[i] for i in ix], dtype=str)
        picked = (prob[ix, None] > GRID) & (text[:, None] != NONE)
        correct = picked & (text[:, None] == gold[:, None])
        denom = picked.sum(axis=0) + (gold != NONE).sum()
        per_group.append(2 * correct.sum(axis=0) / np.maximum(denom, 1))
    return np.asarray(per_group)


def select(curve_values):
    candidates = GRID[curve_values == np.max(curve_values)]
    return float(candidates[np.argmin(abs(candidates - BASELINE))])


def smoothed_thresholds(curves):
    """Shrink each empirical cutoff halfway towards half of its estimated F1."""
    return {v: .5 * select(row) + .25 * float(row.max()) if row.max() else BASELINE
            for v, row in zip(VERTICALS, curves, strict=True)}


def evaluate(data, seed):
    chats = data.chats
    prob = np.zeros(len(chats))
    spans = [NONE] * len(chats)
    calibrated = [NONE] * len(chats)
    for fit, held in text_folds(chats, seed, 5):
        train = np.asarray(fit)
        inner = np.zeros(len(chats))
        options = [NONE] * len(chats)
        for a, b in text_folds([chats[i] for i in fit], 17, 3):
            inner[train[b]], texts = values(data, train[a], data, train[b])
            for i, text in zip(train[b], texts, strict=True):
                options[i] = text
        curves = curve(chats, fit, inner, options)
        cutoff = smoothed_thresholds(curves)
        prob[held], texts = values(data, fit, data, held)
        for i, text in zip(held, texts, strict=True):
            spans[i] = text
            limit = cutoff[chats[i].vertical]
            calibrated[i] = text if prob[i] > limit else NONE
    metrics = scores([c.target for c in chats], calibrated, [c.vertical for c in chats])
    return metrics, curve(chats, range(len(chats)), prob, spans)
