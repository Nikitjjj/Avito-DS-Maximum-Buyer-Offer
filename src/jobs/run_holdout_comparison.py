"""Train -> val experiments; no neural cross-validation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.contracts import atomic_json, digest, read_stage_rows
from src.data import load_split
from src.holdout_experiment import evaluate, mix_pools

OUT = ROOT / 'artifacts/holdout_comparison'
REPORT = ROOT / 'artifacts/holdout_comparison/reports'
MODELS = {
    'rubert': 'rubert_buyer_qa',
    'qwen': 'qwen25_3b_lora',
    'deberta': 'deberta_buyer_qa',
    'xlmr': 'xlmr_buyer_qa',
}


def command(name, epochs):
    common = ['--worker', '--holdout', '--skip-test', '--fold', '0']
    if name == 'qwen':
        return [sys.executable, '-u', 'src/jobs/train_qwen3b_lora.py', *common]
    return [sys.executable, '-u', 'src/jobs/train_buyer_qa.py', '--preset', MODELS[name],
            '--epochs', str(epochs), '--micro-batch', '4', '--grad-accum', '4', *common]


def run_worker(cmd, log):
    """Wait without a deadline; clean up the worker group on interruption."""
    with log.open('a', encoding='utf8') as stream:
        stream.write('\n$ ' + ' '.join(cmd) + '\n')
        stream.flush()
        process = subprocess.Popen(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            return 'ok' if process.wait() == 0 else 'failed'
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def signature(cmd):
    paths = [ROOT / cmd[2], ROOT/'src/holdout_experiment.py',
             ROOT/'src/long_dialogue.py', ROOT/'src/models/encoder_qa.py',
             ROOT/'src/neural_utils.py', ROOT/'data/train.csv', ROOT/'data/val.csv']
    return {'command': cmd[2:], 'files': {str(p.relative_to(ROOT)): digest(p) for p in paths}}


def report(completed):
    val = load_split(ROOT/'data', 'val')
    variants = {name: read_stage_rows(OUT/MODELS[name]/'held.jsonl', val, [0]*len(val))
                for name in completed}
    if 'rubert' in variants and 'qwen' in variants:
        for weight in (.25, .5, .75):
            variants[f'rubert_qwen_{weight}'] = mix_pools(variants['rubert'], variants['qwen'], weight)
    result = evaluate(val, variants)
    atomic_json(REPORT/'metrics.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models', default='rubert,qwen', help='Ordered subset: rubert,qwen,deberta,xlmr')
    parser.add_argument('--epochs', type=int, default=2, help='Encoder epochs; Qwen uses one epoch')
    parser.add_argument('--resume', action='store_true', help='Reuse completed models with matching inputs/configuration')
    args = parser.parse_args()
    names = args.models.split(',')
    if not names or len(set(names)) != len(names) or any(n not in MODELS for n in names):
        parser.error('models must be a unique ordered subset of rubert,qwen,deberta,xlmr')
    if args.epochs < 1:
        parser.error('epochs must be positive')
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    completed, statuses = [], {}
    for name in names:
        cmd = command(name, args.epochs)
        expected = signature(cmd)
        dest = OUT/MODELS[name]
        marker = dest/'complete.json'
        if args.resume and marker.exists() and json.loads(marker.read_text()) == expected:
            report(completed + [name])  # Also validates saved predictions.
            completed.append(name)
            statuses[name] = 'reused'
            atomic_json(OUT/'status.json', statuses)
            continue
        if marker.exists():
            raise SystemExit(f'{name}: completed result exists; use --resume or archive {dest}')
        print(f'{name}: starting; log: {REPORT/name}.log', flush=True)
        statuses[name] = run_worker(cmd, REPORT/f'{name}.log')
        atomic_json(OUT/'status.json', statuses)
        if statuses[name] != 'ok':
            raise SystemExit(f'{name}: {statuses[name]}. Completed results preserved; see {REPORT/name}.log')
        report(completed + [name])
        atomic_json(marker, expected)
        completed.append(name)
    print(f'Finished. Validation report: {REPORT / "metrics.json"}', flush=True)


if __name__ == '__main__':
    main()
