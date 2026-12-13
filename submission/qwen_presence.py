"""Train the price extraction ensemble or rebuild its answer from model outputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from src.contracts import atomic_json, digest
from src.data import NONE
from src.jobs.presence import stack
from src.jobs.presence.data import evaluation, identity
from src.launch import ROOT, runtime_environment
from src.validation import write_submission


def train():
    env = runtime_environment()
    env.pop('AVITO_STACK_DIR', None)

    def run(module, *args):
        subprocess.run([sys.executable, '-B', '-u', '-m', 'src.jobs.' + module, *args],
                       cwd=ROOT, env=env, check=True)

    run('train_encoder', '--config', 'src/configs/ruroberta.yaml')
    run('llm_ensemble.bge')
    for model in ('qwen', 'tlite'):
        run('llm_ensemble.llm', '--model', model)
    run('llm_ensemble.llm', '--model', 'qwen', '--mode', 'score')
    run('extended.reranker')
    env['AVITO_STACK_DIR'] = str(ROOT / 'artifacts/repeat_generation')
    for model in ('qwen', 'tlite'):
        run('llm_ensemble.llm', '--model', model)
    run('presence.train')


def load(split, data_dir, source):
    data, rows = evaluation(split, data_dir, source)
    saved = json.loads((source / 'offer_detection/qwen' / f'{split}.json').read_text())
    logits = np.asarray(saved['logits'], dtype=float)
    if saved['identity'] != identity(rows) or logits.shape != (len(rows), 3) or not np.isfinite(logits).all():
        raise ValueError(f'Invalid Qwen3 scores or candidate order for {split}')
    absent, exact, other = logits.T
    offer = np.clip(np.logaddexp(exact, other) - absent, -12, 12)
    pooled = np.full(len(data.chats), -12.)
    np.maximum.at(pooled, data.owners, offer)
    data.presence = np.column_stack([data.presence, pooled])
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['train', 'cached'], default='train')
    parser.add_argument('--source', type=Path, default=ROOT / 'artifacts')
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path, default=Path.cwd())
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    if args.mode == 'train':
        if args.source.resolve() != ROOT / 'artifacts' or args.data.resolve() != ROOT / 'data':
            parser.error('Custom input directories are supported only in cached mode')
        train()
    val = load('val', args.data, args.source)
    test = load('test', args.data, args.source)
    with threadpool_limits(limits=1), joblib.parallel_config(backend='loky', inner_max_num_threads=1):
        runs = joblib.Parallel(n_jobs=args.jobs)(
            joblib.delayed(stack.evaluate)(val, seed) for seed in stack.vote.SEEDS)
        metrics = {key: float(np.mean([r[0][key] for r in runs])) for key in runs[0][0]}
        cuts = stack.smoothed_thresholds(np.mean([r[1] for r in runs], axis=0))
        prob, spans = stack.values(val, np.arange(len(val.chats)), test, np.arange(len(test.chats)))
    answers = [s if p > cuts[c.vertical] else NONE
               for s, p, c in zip(spans, prob, test.chats, strict=True)]
    path = args.output / 'answer.csv'
    write_submission(path, test.chats, answers, exact_buyer=True)
    summary = dict(validation=metrics, thresholds=cuts, sha256=digest(path))
    atomic_json(args.output / 'qwen_presence.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
