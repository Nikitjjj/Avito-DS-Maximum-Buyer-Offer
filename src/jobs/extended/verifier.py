"""Predict the presence of a buyer price with overlapping windows."""
import argparse
import json
import math
import time

from src.launch import ROOT
import numpy as np
import torch
from src.data import NONE, load_split
from src.holdout_experiment import load_holdout
from src.long_dialogue import prepare_windows
from src.jobs.train_neural_verifier import MODEL, REV, Verifier, collate
from src.jobs.llm_ensemble.common import bind, read_rows, write_rows, restore_rng, save_checkpoint
from src.jobs.extended.common import OUT, checkpoint_bundle, setup_env

WINDOW, STRIDE, MAX_SPAN = 512, 256, 24
EPOCHS = 3


def train(model, tok, chats, dest, smoke=False):
    import bitsandbytes as bnb
    from transformers import get_cosine_schedule_with_warmup

    rows = list(prepare_windows(chats, tok, WINDOW, STRIDE, MAX_SPAN))
    micro = 2
    ordered = sorted(range(len(rows)), key=lambda i: len(rows[i][0].ids))
    blocks = [ordered[i:i + micro] for i in range(0, len(ordered), micro)]
    np.random.default_rng(42).shuffle(blocks)
    opt = bnb.optim.PagedAdamW8bit(model.parameters(), lr=3e-5, weight_decay=.01)
    accumulation = 8
    total = len(blocks) * EPOCHS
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
        print(f'Resuming verifier training at global step {start}/{total}', flush=True)
    model.train(); opt.zero_grad(set_to_none=True); started = time.monotonic(); step = start
    while step < total:
        epoch, block = divmod(step, len(blocks))
        ix = blocks[block]
        ids, mask, owners = collate([rows[i] for i in ix], tok.pad_token_id, 'cuda')
        target = torch.tensor([.985 if chats[i].target != NONE else .015 for i in ix], device='cuda')
        weights = torch.tensor([1.8 if chats[i].vertical == 'Services' else 1. for i in ix], device='cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(ids, mask, owners, len(ix))
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none') * weights).mean()
        if not torch.isfinite(loss):
            raise RuntimeError('Non-finite verifier loss')
        (loss / accumulation).backward()
        if (step + 1) % accumulation == 0 or step + 1 == total:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step(); scheduler.step(); opt.zero_grad(set_to_none=True)
            if not smoke and ((step + 1) % 512 == 0 or step + 1 == total):
                save_checkpoint(checkpoint, checkpoint_bundle(model, opt, scheduler, 0, step + 1))
        if (step + 1) % 64 == 0 or step + 1 == total:
            done = max(1, step + 1 - start)
            print(json.dumps({'blocks': step + 1, 'total': total, 'loss': float(loss.detach()),
                              'seconds': time.monotonic() - started,
                              'remaining_min': (time.monotonic() - started) / done
                              * (total - step - 1) / 60}), flush=True)
        step += 1
    return time.monotonic() - started


@torch.inference_mode()
def predict(model, tok, chats):
    rows = list(prepare_windows(chats, tok, WINDOW, STRIDE, MAX_SPAN))
    probs = []
    for offset in range(0, len(rows), 8):
        group = rows[offset:offset + 8]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ids, mask, owners = collate(group, tok.pad_token_id, 'cuda')
            probs.extend(model(ids, mask, owners, len(group)).sigmoid().float().cpu().tolist())
    return [float(p) for p in probs]


def load_predictor(dest):
    """Build the ruRoBERTa verifier and load trained weights for inference only."""
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, cache_dir='.hf/hub',
                                        use_fast=True)
    base = AutoModel.from_pretrained(MODEL, revision=REV, cache_dir='.hf/hub',
                                     attn_implementation='sdpa')
    model = Verifier(base, base.config.hidden_size).cuda()
    model.load_state_dict(torch.load(dest/'model.pt', map_location='cpu', weights_only=True))
    model.eval()
    return model, tok


def run(dest, mode):
    from transformers import AutoModel, AutoTokenizer
    from src.gpu import device_check

    device_check()
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, cache_dir='.hf/hub',
                                        use_fast=True)
    base = AutoModel.from_pretrained(MODEL, revision=REV, cache_dir='.hf/hub',
                                     attn_implementation='sdpa')
    base.gradient_checkpointing_enable()
    model = Verifier(base, base.config.hidden_size).cuda()
    train_chats, val = load_holdout(ROOT/'data')
    test = load_split(ROOT/'data', 'test')
    if mode == 'smoke':
        smoke_train = train_chats[:8]
        smoke_val = val[:2]
        train(model, tok, smoke_train, dest, smoke=True)
        model.eval()
        probs = predict(model, tok, smoke_val)
        atomic = {'config': {'model': MODEL, 'windows': [WINDOW, STRIDE], 'epochs': EPOCHS},
                  'seconds': 0., 'val_probs': probs}
        return atomic
    seconds = train(model, tok, train_chats, dest)
    model.eval()
    save_checkpoint(dest/'model.pt', model.state_dict())
    for split, chats in (('val', val), ('test', test)):
        probs = predict(model, tok, chats)
        write_rows(dest/f'{split}_present.jsonl',
                   {c.key: {'key': c.key, 'p_has_price': p} for c, p in zip(chats, probs, strict=True)})
    return {'config': {'model': MODEL, 'windows': [WINDOW, STRIDE], 'epochs': EPOCHS},
            'seconds': seconds, 'peak_vram_mib': torch.cuda.max_memory_reserved() // 2**20}


def main():
    setup_env()
    p = argparse.ArgumentParser()
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    dest = OUT/'verifier'
    dest.mkdir(parents=True, exist_ok=True)
    bind(dest, {'model': MODEL, 'revision': REV, 'windows': [WINDOW, STRIDE], 'epochs': EPOCHS})
    result = run(dest, 'smoke' if a.smoke else 'train')
    from src.contracts import atomic_json
    atomic_json(dest/('smoke.json' if a.smoke else 'fit.json'), result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
