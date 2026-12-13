"""Small, CPU-testable safety primitives for the proposed alternative models pipeline.

These do not constitute a trainer or guarantee GPU memory use.
"""
from pathlib import Path
import json
import torch
import torch.nn.functional as F

ALTERNATIVE_MODELS = ('rubert_buyer_qa', 'deberta_buyer_qa', 'xlmr_buyer_qa', 'qwen25_3b_lora')

def mask_buyer_logits(start, end, owners, attention_mask):
    """Keep CLS and actual buyer tokens; caller must also constrain spans to one turn."""
    if start.shape != end.shape or start.shape != owners.shape or start.shape != attention_mask.shape:
        raise ValueError('incompatible mask shapes')
    legal = (owners >= 0) & attention_mask.bool()
    legal = legal.clone()
    legal[:, 0] = attention_mask[:, 0].bool()
    return start.masked_fill(~legal, -torch.inf), end.masked_fill(~legal, -torch.inf)

def freeze_word_embeddings(model):
    embeddings = model.get_input_embeddings()
    if embeddings is None: raise ValueError('model has no input embeddings')
    embeddings.requires_grad_(False)
    return embeddings

def answer_labels(prompt_ids, answer_ids, eos_id):
    if not answer_ids: raise ValueError('answer must have at least one token')
    ids = list(prompt_ids) + list(answer_ids) + [eos_id]
    return ids, [-100] * len(prompt_ids) + list(answer_ids) + [eos_id]

def answer_only_loss(hidden, labels, lm_head):
    """Project only hidden states that predict non-ignored next-token labels."""
    active = labels[:, 1:] != -100
    if not active.any(): raise ValueError('no active answer tokens')
    logits = lm_head(hidden[:, :-1, :][active]).float()
    return F.cross_entropy(logits, labels[:, 1:][active])

def first_token_none_probability(first_step_logits, token_ids):
    ids = sorted(set(token_ids))
    if not ids: raise ValueError('NONE needs at least one first token')
    return first_step_logits.float().softmax(dim=-1)[..., ids].sum(dim=-1)

def discover_completed_models(root, expected_keys, test_keys):
    """Discover only complete, uniquely keyed OOF/test pairs with five folds."""
    root = Path(root); found = {}
    for name in ALTERNATIVE_MODELS:
        folder = root / name
        try:
            with (folder/'oof.jsonl').open(encoding='utf8') as f: oof = [json.loads(x) for x in f]
            with (folder/'test.jsonl').open(encoding='utf8') as f: test = [json.loads(x) for x in f]
            if len(oof) != len(expected_keys) or len(test) != len(test_keys): continue
            if {x['key'] for x in oof} != set(expected_keys) or {x['key'] for x in test} != set(test_keys): continue
            if {x['fold'] for x in oof} != set(range(5)): continue
            if any(not isinstance(x['chat_id'], str) or not isinstance(x['candidates'], list) or 'none_prob' not in x for x in oof+test): continue
            found[name] = folder
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return found
