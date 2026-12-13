"""Compare direct span scoring with a separate price-presence model."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy import special

from src.data import NONE, load_split, text_folds
from src.holdout_experiment import load_holdout
from src.jobs.extended.roles import role_scores
from src.jobs.llm_ensemble import stack
from src.metrics import scores
from src.postprocess import choose
from src.validation import write_submission

SEEDS = (42, 73, 101, 7, 2026, 3407)


def read(path, chats):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    data = {r['key']: r for r in rows}
    if len(rows) != len(data) or set(data) != {c.key for c in chats}:
        raise ValueError(f'Mismatched rows in {path}')
    return [data[c.key] for c in chats]


def features(root, path, source, split, lexical, roles, *, diverse=False, repeat_tlite=False):
    if split == 'val' and source != 'llm_stack':
        raise ValueError('Only train-only predictions are allowed for validation')
    chats = load_split(path, split)
    inputs = root / source
    if not (inputs / 'bge/fit.json').is_file():
        raise FileNotFoundError(inputs / 'bge/fit.json')
    chats, X, y, owners, spans = stack.load_features(
        split, ['qwen', 'tlite'], True, lexical.predict(chats), source=inputs, data_dir=path)
    alt = read(root / 'repeat_generation/qwen' / f'{split}_generated.jsonl', chats)
    if repeat_tlite:
        second = read(root / 'repeat_generation/tlite' / f'{split}_generated.jsonl', chats)
    rr = read(root / 'auxiliary_models/reranker' / f'{split}_pools.jsonl', chats)
    filename = 'val.jsonl' if split == 'val' else 'test_holdout.jsonl'
    names = ['ruroberta', 'mdeberta_aligned']
    if diverse:
        names += ['ranker_rich', 'qwen06', 'ruroberta_fast', 'rubert_tiny2']
    encoders = [read(root / name / filename, chats) for name in names]
    for rows in encoders:
        if any(row['chat_id'] != chat.chat_id for row, chat in zip(rows, chats, strict=True)):
            raise ValueError('Mismatched encoder chat IDs')
    added = []
    for i, span in zip(owners, spans, strict=True):
        g = alt[i]['generated']
        r = rr[i]
        added.append([roles[chats[i].key], r['spans'].get(span, 0.), r['has_price'],
                      r['spans'].get(NONE, 0.), g['span'] == span,
                      g['prob'] * (span == g['span']), g['p_none_first']])
        if repeat_tlite:
            g2 = second[i]['generated']
            added[-1].extend([float(g2['span'] == span), g2['prob'] * (span == g2['span']),
                              g2['p_none_first']])
        for encoder in encoders:
            votes = encoder[i]['candidates']
            added[-1].extend([votes.get(span, 0.), votes.get(NONE, 0.)])
    return chats, np.column_stack([X, added]), y, owners, spans


def decisions(chats, pools, cutoffs):
    return [choose(c, p, cutoffs) for c, p in zip(chats, pools, strict=True)]


def presence_data(data):
    """Aggregate span scores, keeping the NONE probabilities of each source."""
    chats, X, _, owners, _ = data
    # stack.load_features: first-token NONE for Qwen and T-lite. Extra
    # columns start at 39. Each additional encoder contributes (span, NONE).
    columns = {50: 46, 58: 46, 53: 49, 61: 49}
    if X.shape[1] not in columns:
        raise ValueError('Unexpected number of score columns')
    first = columns[X.shape[1]]
    none = [8, 14, *range(45, first, 3), 42, *range(first + 1, X.shape[1], 2)]
    presence = 1 - X[:, none]
    presence = np.column_stack([presence, X[:, 41], 1 - np.exp(X[:, 21]), X[:, 0]])
    prob = np.zeros((len(chats), presence.shape[1]))
    np.maximum.at(prob, owners, presence)
    peak_columns = [16, 36, 40, *range(first, X.shape[1], 2)]
    peak = np.zeros((len(chats), len(peak_columns)))
    np.maximum.at(peak, owners, X[:, peak_columns])
    shared = np.zeros((len(chats), 6))
    shared[owners] = X[:, [25, 32, 33, 34, 35, 39]]
    values = np.column_stack([special.logit(prob.clip(.0001, .9999)), shared, peak])
    return values, np.array([c.target != NONE for c in chats], dtype=int)


def gated(binary, owners, presence):
    total = np.bincount(owners, weights=binary)
    return presence[owners] * binary / np.maximum(total[owners], 1e-12)


def fit_fold(X, y, owners, train, held, output, gate):
    a, b = np.isin(owners, train), np.isin(owners, held)
    Z, target = gate
    presence = np.zeros(len(target))
    presence[held] = stack.predict_models(stack.fit_models(Z[train], target[train]), Z[held])
    output[0, b] = stack.predict_models(stack.fit_models(X[a], y[a]), X[b])
    output[1, b] = gated(output[0, b], owners[b], presence)


def variants(prob):
    return {'binary': prob[0], 'gate': prob[1], 'blend': prob.mean(axis=0)}


def evaluate(data, seed):
    chats, X, y, owners, spans = data
    gate = presence_data(data)
    prob = np.zeros((2, len(y)))
    outputs = {name: [NONE] * len(chats) for name in variants(prob)}
    for train, held in text_folds(chats, seed, 5):
        subset = [chats[i] for i in train]
        inner = np.zeros_like(prob)
        for fit, tune in text_folds(subset, 17, 3):
            fit_fold(X, y, owners, np.asarray(train)[fit], np.asarray(train)[tune], inner, gate)
        fit_fold(X, y, owners, train, held, prob, gate)
        outer = variants(prob)
        for name, values in variants(inner).items():
            pools = stack.to_pools(train, owners, spans, values)
            cutoffs = stack.decision_thresholds(subset, pools, 'shrink')
            for i, p in zip(held, stack.to_pools(held, owners, spans, outer[name]), strict=True):
                outputs[name][i] = choose(chats[i], p, cutoffs)
    results = {name: scores([c.target for c in chats], pred, [c.vertical for c in chats])
               for name, pred in outputs.items()}
    return results, prob, outputs


def predict(data, gate, binary):
    chats, X, _, owners, spans = data
    score = stack.predict_models(binary, X)
    presence = stack.predict_models(gate, presence_data(data)[0])
    values = (score, gated(score, owners, presence))
    return [stack.to_pools(range(len(chats)), owners, spans, p) for p in values]


def average(sources):
    return [{s: sum(p.get(s, 0.) for p in row) / len(row) for s in set().union(*row)}
            for row in zip(*sources, strict=True)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--source', type=Path, default=Path('artifacts'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/choice'))
    parser.add_argument('--refit', action='store_true', help='Average with train+val LLMs on test only')
    parser.add_argument('--repeat-tlite', action='store_true', help='Include a second train-only generation, without rescoring')
    parser.add_argument('--diverse', action='store_true')
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    root, dest = args.source, args.output
    dest.mkdir(parents=True, exist_ok=True)
    train, val = load_holdout(args.data)
    test = load_split(args.data, 'test')
    options = dict(diverse=args.diverse, repeat_tlite=args.repeat_tlite)
    for model in (['qwen', 'tlite'] if args.repeat_tlite else ['qwen']):
        trained = root / 'repeat_generation' / model / 'trained.json'
        if json.loads(trained.read_text())['train_on_val'] is not False:
            raise ValueError(f'Validation requires a train-only {model} model')
    (dest / 'settings.json').write_text(json.dumps(dict(options, refit=args.refit, seeds=SEEDS), indent=2))
    lexical = joblib.load(root / 'llm_stack/lexical.joblib')
    roles = dict(zip((c.key for c in val + test), role_scores(train, val + test), strict=True))
    data = features(root, args.data, 'llm_stack', 'val', lexical, roles, **options)
    with joblib.parallel_config(backend='loky', inner_max_num_threads=1):
        runs = joblib.Parallel(n_jobs=args.jobs)(joblib.delayed(evaluate)(data, s) for s in SEEDS)
    metrics = {s: r[0] for s, r in zip(SEEDS, runs, strict=True)}
    (dest / 'metrics.json').write_text(json.dumps(metrics, indent=2)+'\n')
    for name in runs[0][0]:
        print(name, np.mean([r[0][name]['Macro-F1'] for r in runs]), runs[0][0][name], flush=True)
    _, X, y, owners, spans = data
    np.savez_compressed(dest / 'oof.npz', owners=owners, spans=spans, prob=np.stack([r[1] for r in runs]))
    (dest / 'predictions.json').write_text(json.dumps([r[2] for r in runs], ensure_ascii=False))
    cutoffs = {}
    for name, p in variants(np.mean([r[1] for r in runs], axis=0)).items():
        pools = stack.to_pools(range(len(val)), owners, spans, p)
        cutoffs[name] = stack.decision_thresholds(val, pools, 'shrink')
    (dest / 'cutoffs.json').write_text(json.dumps(cutoffs, indent=2))
    gate = stack.fit_models(*presence_data(data))
    binary = stack.fit_models(X, y)
    channels = ['llm_stack', 'refit_ensemble'] if args.refit else ['llm_stack']
    # Refitted LLM scores may enter only the optional test-time ensemble.
    components = [predict(features(root, args.data, src, 'test', lexical, roles, **options),
                          gate, binary) for src in channels]
    pools = average([pool for pair in components for pool in pair])
    write_submission(dest / 'answer.csv', test, decisions(test, pools, cutoffs['blend']), exact_buyer=True)


if __name__ == '__main__':
    main()
