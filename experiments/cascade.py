"""Offline replay of a BGE-first cascade. No GPU inference or test labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

import joblib
from transformers import AutoTokenizer

from src.contracts import read_stage_rows
from src.data import NONE, VERTICALS, load_split, render
from src.jobs.llm_ensemble import stack
from src.metrics import scores
from src.postprocess import best_price, choose
from src.validation import write_submission

LIMIT = 768


def fast_answer(pool, length, threshold):
    """None requests a full prediction. The string NONE is a real prediction."""
    if length > LIMIT:
        return None
    if pool[NONE] >= threshold:
        return NONE
    candidate, confidence = best_price(pool)
    return candidate if confidence >= threshold else None


def measure(chats, predictions):
    errors = Counter()
    for chat, answer in zip(chats, predictions, strict=True):
        if answer != chat.target:
            if answer == NONE:
                errors['missed'] += 1
            elif chat.target == NONE:
                errors['extra'] += 1
            else:
                errors['wrong_span'] += 1
    return dict(scores=scores([c.target for c in chats], predictions, [c.vertical for c in chats]),
                errors=dict(errors))


def replay(chats, pools, lengths, full, threshold):
    early = [fast_answer(p, n, threshold) for p, n in zip(pools, lengths, strict=True)]
    answers = [a if a is not None else b for a, b in zip(early, full, strict=True)]
    stats = measure(chats, answers)
    stats['early_errors'] = sum(a is not None and a != c.target
                                for a, c in zip(early, chats, strict=True))
    stats['full_count'] = early.count(None)
    stats['full_share'] = early.count(None) / len(chats)
    stats['full_by_category'] = {}
    for v in VERTICALS:
        subset = [a for c, a in zip(chats, early, strict=True) if c.vertical == v]
        if subset:
            stats['full_by_category'][v] = subset.count(None) / len(subset)
    return stats


def token_lengths(tok, chats):
    return [len(tok(render(c, encoder=False)[0], truncation=False)["input_ids"]) for c in chats]


def export_replay(args, tok, lexical, val_data, cutoffs):
    """Apply one fixed policy to test using precomputed model outputs."""
    test = load_split(args.data, 'test')
    pools = read_stage_rows(args.source / 'bge/test.jsonl', test, [-1] * len(test))
    early = [fast_answer(pool, n, .999)
             for pool, n in zip(pools, token_lengths(tok, test), strict=True)]
    _, X, _, owners, spans = stack.load_features('test', ['qwen', 'tlite'], True, lexical.predict(test),
                                                 source=args.source, data_dir=args.data)
    models = stack.fit_models(val_data[1], val_data[2])
    full_pools = stack.to_pools(range(len(test)), owners, spans, stack.predict_models(models, X))
    answers = [choice if choice is not None else choose(chat, pool, cutoffs)
               for choice, chat, pool in zip(early, test, full_pools, strict=True)]
    write_submission(args.export, test, answers, exact_buyer=True)
    return {'threshold': .999, 'size': len(test), 'full_count': early.count(None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--source', type=Path, default=Path('artifacts/llm_stack'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/cascade.json'))
    parser.add_argument('--repeat', action='store_true', help='Check five more grouped splits')
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--export', type=Path, help='Optional test CSV for the fixed 0.999 policy')
    args = parser.parse_args()
    if args.export and args.export.resolve() == args.output.resolve():
        parser.error('Choose distinct CSV and metrics files')
    src = args.source
    val = load_split(args.data, 'val')
    pools = read_stage_rows(src / 'bge/held.jsonl', val, [0] * len(val))
    tok = AutoTokenizer.from_pretrained(src / 'bge/tokenizer', local_files_only=True)
    lengths = token_lengths(tok, val)
    lexical = joblib.load(src / 'lexical.joblib')
    data = stack.load_features('val', ['qwen', 'tlite'], True, lexical.predict(val),
                               source=src, data_dir=args.data)
    seeds = [42, 73, 101, 7, 2026, 3407] if args.repeat else [42]
    with joblib.parallel_config(backend='loky', inner_max_num_threads=1):
        runs = joblib.Parallel(n_jobs=args.jobs if args.repeat else 1)(
            joblib.delayed(stack.evaluate_variant)(data, 'shrink', seed=seed, details=True)
            for seed in seeds)
    _, cutoffs, full, _ = runs[0]
    bge = [choose(c, p, dict.fromkeys(VERTICALS, .5)) for c, p in zip(val, pools, strict=True)]
    result = {'size': len(val), 'over_limit': sum(n > LIMIT for n in lengths),
              'bge': measure(val, bge), 'full': measure(val, full),
              'cascade': {str(t): replay(val, pools, lengths, full, t)
                          for t in (.9, .99, .999, .9999)}}
    result['splits'] = {seed: {'full': run[0]['Macro-F1'],
                               'cascade': replay(val, pools, lengths, run[2], .999)['scores']['Macro-F1']}
                        for seed, run in zip(seeds, runs, strict=True)}
    if args.export:
        result['test'] = export_replay(args, tok, lexical, data, cutoffs)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
