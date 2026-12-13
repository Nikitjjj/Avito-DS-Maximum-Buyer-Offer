"""Review uncertain predictions using the existing Qwen candidate scores."""
import argparse
import json
import math
from pathlib import Path

import joblib

from submission.extended_stack import features
from src.data import NONE
from src.jobs.llm_ensemble import stack
from src.jobs.llm_ensemble.common import read_rows
from src.metrics import scores
from src.postprocess import choose
from src.validation import write_submission

SEEDS = (42, 73, 101, 7, 2026, 3407)


def uncertain(vertical, votes, pool):
    ranked = sorted((s for s in pool if s != NONE), key=lambda s: (pool[s], s), reverse=True)
    if not ranked:
        return []
    top = pool[ranked[0]]
    rival = pool[ranked[1]] if len(ranked) > 1 else 0.
    if (len(set(votes)) > 1 or .15 <= top <= .8 or rival >= .1
            or (vertical == "Services" and .02 <= top <= .98)):
        return [NONE] + ranked[:2]
    return []


def review(chats, pools, predictions, qwen):
    answers = []
    for chat, pool, votes in zip(chats, pools, zip(*predictions, strict=True), strict=True):
        answer = votes[0]
        options = uncertain(chat.vertical, votes, pool)
        if options:
            values = qwen[chat.key]["scores"]
            best = max(options, key=lambda s: values[s]["sum"])
            others = sum(math.exp(values[s]["sum"] - values[best]["sum"]) for s in options if s != best)
            if others <= 1 / 9:
                answer = best
        answers.append(answer)
    return answers


def test_pools(train, test):
    fitted = stack.fit_models(train[1], train[2])
    chats, X, _, owners, spans = test
    return stack.to_pools(range(len(chats)), owners, spans, stack.predict_models(fitted, X))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('artifacts'))
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    source = args.source / 'llm_stack'
    lexical = joblib.load(source / 'lexical.joblib')

    def load(split, baseline):
        return features(split, args.data, args.source, source, lexical, baseline)

    val, base = load('val', False), load('val', True)
    with joblib.parallel_config(backend='loky', inner_max_num_threads=1):
        runs = joblib.Parallel(n_jobs=args.jobs)(
            joblib.delayed(stack.evaluate_variant)(data, 'shrink', seed=seed, details=True)
            for data, seed in [(val, seed) for seed in SEEDS] + [(base, 42)])
    chats, _, _, owners, spans = val
    pools = stack.to_pools(range(len(chats)), owners, spans, runs[0][3])
    predicted = review(chats, pools, [r[2] for r in runs], read_rows(source / 'qwen/val_scores.jsonl'))
    metric = scores([c.target for c in chats], predicted, [c.vertical for c in chats])
    test = load('test', False)
    main_pools = test_pools(val, test)
    base_pools = test_pools(base, load('test', True))
    votes = [[choose(c, p, r[1]) for c, p in zip(test[0], group, strict=True)]
             for r, group in zip(runs, [main_pools] * len(SEEDS) + [base_pools], strict=True)]
    answers = review(test[0], main_pools, votes, read_rows(source / 'qwen/test_scores.jsonl'))
    write_submission(args.output / 'answer.csv', test[0], answers, exact_buyer=True)
    report = {'original': runs[0][0], 'review': metric,
              'changed_test': sum(a != b for a, b in zip(answers, votes[0], strict=True))}
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(report)


if __name__ == '__main__':
    main()
