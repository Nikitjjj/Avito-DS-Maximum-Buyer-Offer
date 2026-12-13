"""Cross-fitted Platt calibration for presence, followed by a separate span vote.

Uses saved predictions from bge-m3, Qwen2.5-7B, and T-lite.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

from src.data import NONE, load_split, text_folds
from src.metrics import scores
from src.postprocess import Guard, clean_span
from src.validation import write_submission

SEEDS = (42, 73, 101, 7, 2026, 3407)
WEIGHTS = {'ru': [.30, 0., .30, .40], 'bge': [0., .30, .30, .40],
           'both': [.15, .15, .30, .40]}


def rows(path, chats):
    with path.open() as stream:
        raw = [json.loads(line) for line in stream]
    by_key = {r['key']: r for r in raw}
    if len(raw) != len(chats) or set(by_key) != {c.key for c in chats}:
        raise ValueError(f'Mismatched or duplicate rows in {path}')
    return [by_key[c.key] for c in chats]


def prepare(root, chats, split, repeat=False, repeat_tlite=False):
    source = root / 'llm_stack'
    ru = rows(root / 'ruroberta' / ('val.jsonl' if split == 'val' else 'test_holdout.jsonl'), chats)
    bge = rows(source / 'bge' / f'{split}_raw.jsonl', chats)
    qwen, tlite = [rows(source / name / f'{split}_generated.jsonl', chats)
                   for name in ('qwen', 'tlite')]
    backup = rows(source / 'qwen' / f'{split}_scores.jsonl', chats)
    extras = []
    for name, enabled in [('qwen', repeat), ('tlite', repeat_tlite)]:
        if not enabled:
            continue
        model = root / 'repeat_generation' / name
        if json.loads((model / 'trained.json').read_text())['train_on_val'] is not False:
            raise ValueError(f'Expected a train-only {name} model')
        extras.append(rows(model / f'{split}_generated.jsonl', chats))
    values, answers = [], []
    for i, chat in enumerate(chats):
        pool = ru[i]['candidates']
        best = max((s for s in pool if s != NONE), key=pool.get, default=NONE)
        gens = [qwen[i]['generated'], tlite[i]['generated']]
        gens.extend(source_rows[i]['generated'] for source_rows in extras)
        qa_margin = np.log(max(pool.get(best, 0.), 1e-14) / max(pool[NONE], 1e-14))
        x = [qa_margin if best != NONE else -30., bge[i]['margin']]
        x = list(np.clip(x, -30, 25))
        x.extend(-logit(np.clip(g['p_none_first'], 1e-6, 1 - 1e-6)).clip(-10, 10) for g in gens)
        values.append(x)
        spans = [best, bge[i]['span'], *(g['span'] for g in gens)]
        if spans[2] == NONE and gens[0]['p_none_first'] < .92:
            options = backup[i]['scores']
            spans[2] = max((s for s in options if s != NONE),
                           key=lambda s: options[s]['sum'], default=NONE)
        answers.append([valid_span(s, chat) for s in spans])
    return np.array(values), answers


def valid_span(span, chat):
    cleaned = clean_span(span.strip().rstrip('?,!);:'), Guard())
    if cleaned and any(cleaned in msg for msg in chat.buyers):
        return cleaned
    return NONE


def calibrate(X, y, Z):
    probs = []
    for j in range(X.shape[1]):
        model = LogisticRegression().fit(X[:, [j]], y)
        probs.append(model.predict_proba(Z[:, [j]])[:, 1])
    return np.column_stack(probs)


def vote(spans, p, weight):
    if np.dot(p, weight) <= .50:
        return NONE
    available = [j for j, s in enumerate(spans) if weight[j] and s != NONE]
    eligible = [j for j in available if p[j] > .35] or available
    # Repeated runs share one vote per model family.
    for first, second in ((2, 4), (3, 5)):
        if first in eligible and second in eligible:
            eligible.remove(second if p[first] >= p[second] else first)
    if not eligible:
        return NONE
    for j in eligible:
        if j < 2 and re.search('[а-яё]{3}', spans[j], re.I):
            if any(re.fullmatch(r'[\d ,.]+', spans[k]) and spans[k] in spans[j] for k in eligible):
                return spans[j]
    support = Counter(spans[j] for j in eligible)
    best = max(eligible, key=lambda j: (support[spans[j]], p[j]))
    span = spans[best]
    return span[:-1] if span.endswith('.') and span[:-1] in support else span


def predict(answers, probs, weights):
    return [vote(spans, p, weights) for spans, p in zip(answers, probs, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--source', type=Path, default=Path('artifacts'))
    parser.add_argument('--qa', choices=list(WEIGHTS), default='both')
    parser.add_argument('--repeat', action='store_true')
    parser.add_argument('--repeat-tlite', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('artifacts/calibrated'))
    args = parser.parse_args()
    val = load_split(args.data, 'val')
    test = load_split(args.data, 'test')
    variants = WEIGHTS
    if args.repeat:
        variants = {k: [a, b, q/2, t, q/2] for k, (a, b, q, t) in WEIGHTS.items()}
    if args.repeat_tlite:
        if not args.repeat:
            parser.error('--repeat-tlite requires --repeat')
        variants = {k: [a, b, q/2, t/2, q/2, t/2] for k, (a, b, q, t) in WEIGHTS.items()}
    X, answers = prepare(args.source, val, 'val', args.repeat, args.repeat_tlite)
    Z, candidates = prepare(args.source, test, 'test', args.repeat, args.repeat_tlite)
    y = np.array([c.target != NONE for c in val])
    result, oof, forecasts = {}, [], []
    for seed in SEEDS:
        p = np.zeros_like(X)
        for train, held in text_folds(val, seed, 5):
            p[held] = calibrate(X[train], y[train], X[held])
        oof.append(p)
        result[seed] = {}
        forecasts.append({})
        for name, weights in variants.items():
            output = predict(answers, p, weights)
            forecasts[-1][name] = output
            result[seed][name] = scores([c.target for c in val], output, [c.vertical for c in val])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.output / 'predictions.json').write_text(json.dumps(forecasts, ensure_ascii=False))
    settings = dict(seeds=SEEDS, repeat=args.repeat, repeat_tlite=args.repeat_tlite, qa=args.qa, weights=variants[args.qa])
    (args.output / 'settings.json').write_text(json.dumps(settings, indent=2))
    probs = calibrate(X, y, Z)
    np.savez_compressed(args.output / 'probabilities.npz', val=oof, test=probs)
    for name in variants:
        print(name, np.mean([r[name]['Macro-F1'] for r in result.values()]), result[42][name])
    output = predict(candidates, probs, variants[args.qa])
    write_submission(args.output / 'answer.csv', test, output, exact_buyer=True)


if __name__ == '__main__':
    main()
