"""Shared provenance, durable checkpoints and prediction files."""
import json
import os
from pathlib import Path

import torch
from src.contracts import atomic_json, digest

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(os.environ.get('AVITO_STACK_DIR', ROOT / 'artifacts/llm_stack')).resolve()
LOGS = OUT / 'logs'


def signature(settings):
    files = list((ROOT/'src/jobs/llm_ensemble').glob('*.py')) + [
        ROOT/'src/jobs/train_qwen3b_lora.py', ROOT/'src/amounts.py',
        ROOT/'src/holdout_experiment.py', ROOT/'src/baselines/tfidf.py',
        ROOT/'src/baselines/candidates.py', ROOT/'src/data.py',
        ROOT/'src/neural_utils.py', ROOT/'src/postprocess.py',
        *[ROOT/'data'/f'{s}.csv' for s in ('train','val','test')]]
    return {'settings':settings,'inputs':{str(p.relative_to(ROOT)):digest(p) for p in files}}


def bind(directory, config):
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'config.json'
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError(f'Configuration changed: archive {directory} before using new settings')
    atomic_json(path,config)


def save_checkpoint(path, value):
    temp=path.with_suffix('.tmp')
    torch.save(value,temp)
    os.replace(temp,path)


def read_rows(path):
    """Repair only an interrupted final JSONL line, never silently skip data."""
    if not path.exists():return {}
    rows={}
    with path.open('rb+') as stream:
        while True:
            start=stream.tell(); line=stream.readline()
            if not line:break
            if not line.endswith(b'\n'):
                stream.truncate(start);break
            row=json.loads(line)
            if row['key'] in rows:raise ValueError(f'Duplicate key in {path}')
            rows[row['key']]=row
    return rows


def write_rows(path, rows):
    from src.contracts import atomic_file
    with atomic_file(path) as stream:
        for row in rows.values():stream.write(json.dumps(row,ensure_ascii=False)+'\n')


def rng_state():
    return {'cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}


def restore_rng(state):
    torch.set_rng_state(state['cpu']);torch.cuda.set_rng_state_all(state['cuda'])
