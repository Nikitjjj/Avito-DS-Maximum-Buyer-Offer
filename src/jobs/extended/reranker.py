"""Rerank candidate prices in the marked dialogue."""
import argparse
import json
import math
import time

from src.launch import ROOT
import numpy as np
import torch
import torch.nn.functional as F
from src.contracts import read_stage_rows
from src.data import NONE, load_split
from src.holdout_experiment import load_holdout
from src.models.cross_reranker import CrossReranker
from src.models.encoder_qa import Batches
from src.jobs.llm_ensemble.common import bind, read_rows, write_rows, restore_rng, save_checkpoint
from src.jobs.llm_ensemble.common import OUT as ENSEMBLE
from src.jobs.extended.common import OUT, checkpoint_bundle, setup_env

SETTINGS = {
    'model': 'cointegrated/rubert-tiny2',
    'revision': 'e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae',
    'candidates': 10,
    'max_seq_len': 512,
    'micro_batch': 16,
    'gradient_accumulation': 2,
    'predict_batch': 32,
    'epochs': 3,
    'learning_rate': 5e-5,
    'weight_decay': 0.01,
    'amp': True,
}


def loss_for_batch(reranker, model, batch):
    logits, price = model(*reranker.collate(batch))
    gold = torch.tensor([row.target for row in batch], device='cuda')
    return F.cross_entropy(logits, gold) + .2 * F.binary_cross_entropy_with_logits(
        price, (gold != 0).float())


def train(reranker, chats, dest, smoke=False):
    import bitsandbytes as bnb
    from transformers import get_cosine_schedule_with_warmup

    rows = reranker.prepare(chats, {}, True)
    if not rows:
        raise ValueError('No reranker training rows')
    if reranker.model is None:
        from src.models.cross_reranker import CrossNetwork
        reranker.model = CrossNetwork(reranker.settings, len(reranker.tokenizer),
                                      len(rows[0].numeric[0])).cuda()
    model = reranker.model
    rows.sort(key=lambda r: len(r.ids))
    blocks = [rows[i:i + SETTINGS['micro_batch']] for i in range(0, len(rows), SETTINGS['micro_batch'])]
    opt = bnb.optim.PagedAdamW8bit(model.parameters(), lr=SETTINGS['learning_rate'],
                                   weight_decay=SETTINGS['weight_decay'])
    accumulation = SETTINGS['gradient_accumulation']
    total = len(blocks) * SETTINGS['epochs']
    updates = math.ceil(total / accumulation)
    scheduler = get_cosine_schedule_with_warmup(opt, max(1, int(.06 * updates)), updates)
    start = 0
    checkpoint = dest/'progress.pt'
    if checkpoint.exists() and not smoke:
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        restore_rng(state['rng'])
        start = state['next_row']
        del state
        print(f'Resuming reranker training at {start}/{total}', flush=True)
    model.train(); opt.zero_grad(set_to_none=True); started = time.monotonic(); step = start
    while step < total:
        epoch, block = divmod(step, len(blocks))
        order = np.random.default_rng(42 + epoch).permutation(len(blocks))
        batch = blocks[int(order[block])]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = loss_for_batch(reranker, model, batch)
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite reranker loss')
        (loss / accumulation).backward()
        if (step + 1) % accumulation == 0 or step + 1 == total:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); scheduler.step(); opt.zero_grad(set_to_none=True)
            if not smoke and ((step + 1) % 128 == 0 or step + 1 == total):
                save_checkpoint(checkpoint, checkpoint_bundle(model, opt, scheduler, 0, step + 1))
        if (step + 1) % 64 == 0 or step + 1 == total:
            done = max(1, step + 1 - start)
            print(json.dumps({'steps': step + 1, 'total': total, 'loss': float(loss.detach()),
                              'seconds': time.monotonic() - started,
                              'remaining_min': (time.monotonic() - started) / done
                              * (total - step - 1) / 60}), flush=True)
        step += 1
    return time.monotonic() - started


@torch.inference_mode()
def predict(reranker, chats, proposals, dest, split):
    reranker.model.eval()
    rows = reranker.prepare(chats, proposals, False)
    if len(rows) != len(chats):
        raise ValueError('Reranker prediction rows do not match chats')
    pools = {}
    for indices, batch in Batches(rows, SETTINGS['predict_batch'], 0, False):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits, price = reranker.model(*reranker.collate(batch))
        probs = logits.softmax(-1).float().cpu().tolist()
        has_price = price.sigmoid().float().cpu().tolist()
        for index, row, prob, hp in zip(indices, batch, probs, has_price, strict=True):
            key = chats[index].key
            pools[key] = {'key': key, 'spans': dict(zip(row.spans, prob[:len(row.spans)], strict=True)),
                          'has_price': float(hp)}
    if len(pools) != len(chats):
        raise ValueError(f'Reranker predicted {len(pools)} rows for {len(chats)} chats')
    write_rows(dest/f'{split}_pools.jsonl', pools)


def build_proposals(chats, split):
    """Probability hints from the saved candidate pools (bge + both LLMs)."""
    filename = 'held.jsonl' if split == 'val' else 'test.jsonl'
    pools = read_stage_rows(ENSEMBLE/'bge'/filename, chats, [0 if split == 'val' else -1] * len(chats))
    generations = [read_rows(ENSEMBLE/name/f'{split}_generated.jsonl') for name in ('qwen', 'tlite')]
    proposals = {}
    for chat, pool in zip(chats, pools, strict=True):
        hints = {span: prob for span, prob in sorted(pool.items(), key=lambda x: (-x[1], x[0]))
                 if span != NONE}
        for source in generations:
            span = source[chat.key]['generated']['span']
            if span != NONE:
                hints[span] = max(hints.get(span, 0.), source[chat.key]['generated']['prob'])
        proposals[chat.key] = hints
    return proposals


def load_predictor(dest):
    """Build a CrossReranker and load trained weights for inference only."""
    from src.models.cross_reranker import CrossNetwork
    reranker = CrossReranker(SETTINGS)
    probe = load_split(ROOT/'data', 'val')[:1]
    rows = reranker.prepare(probe, {}, False)
    reranker.model = CrossNetwork(SETTINGS, len(reranker.tokenizer), len(rows[0].numeric[0])).cuda()
    reranker.model.load_state_dict(torch.load(dest/'model.pt', map_location='cpu', weights_only=True))
    reranker.model.eval()
    return reranker


def run(dest, mode):
    from src.gpu import device_check

    device_check()
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    reranker = CrossReranker(SETTINGS)
    train_chats, val = load_holdout(ROOT/'data')
    test = load_split(ROOT/'data', 'test')
    if mode == 'smoke':
        smoke_train = train_chats[:8]
        smoke_val = val[:2]
        seconds = train(reranker, smoke_train, dest, smoke=True)
        return {'config': SETTINGS, 'seconds': seconds, 'trained_rows': len(smoke_train)}
    seconds = train(reranker, train_chats, dest)
    save_checkpoint(dest/'model.pt', reranker.model.state_dict())
    for split, chats in (('val', val), ('test', test)):
        proposals = build_proposals(chats, split)
        predict(reranker, chats, proposals, dest, split)
    return {'config': SETTINGS, 'seconds': seconds,
            'peak_vram_mib': torch.cuda.max_memory_reserved() // 2**20}


def main():
    setup_env()
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    dest = OUT/'reranker'
    dest.mkdir(parents=True, exist_ok=True)
    bind(dest, SETTINGS)
    result = run(dest, 'smoke' if a.smoke else 'train')
    from src.contracts import atomic_json
    atomic_json(dest/('smoke.json' if a.smoke else 'fit.json'), result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
