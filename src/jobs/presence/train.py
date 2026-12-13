"""Fine-tune Qwen3 to distinguish absent, exact and alternative prices."""
import json
import numpy as np
import torch
from huggingface_hub import snapshot_download

from src.jobs.llm_ensemble.common import bind
from src.jobs.presence.data import evaluation, focused_ids, identity, training
from src.launch import ROOT
from src.contracts import atomic_json, digest
from src.neural_utils import answer_labels

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REV = 'cdbee75f17c01a7cc42f958dc650907174af0554'
INSTRUCTION = (
    'Проверь выделенную сумму с учётом всего диалога. '
    '0 \u2014 покупатель не назвал цену, которую готов заплатить. '
    '1 \u2014 выделена точная запись максимальной предложенной им суммы с единицами. '
    '2 \u2014 предложение есть, но нужна другая сумма или другие границы. '
    'Учитывай бюджет и торг даже при отказе. Ответь одной цифрой.'
)


def encode(row, tok):
    ids = focused_ids(row, tok, 560)
    body = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    msgs = [{'role': 'system', 'content': INSTRUCTION},
            {'role': 'user', 'content': f'{row.chat.vertical}\n{body}\nПроверь сумму «{row.span}».'}]
    result = tok.apply_chat_template(msgs, enable_thinking=False, tokenize=True,
                                     return_dict=False, add_generation_prompt=True)
    if len(result) > 1020:
        raise ValueError('Prompt exceeds available context')
    return result


def qwen_example(row, tok, max_length):
    label = tok.encode(str(row.label), add_special_tokens=False)
    if len(label) != 1 or row.label not in (0, 1, 2):
        raise ValueError('Invalid class token')
    return answer_labels(encode(row, tok), label, tok.eos_token_id)


def pack(batch, pad):
    width = max(map(len, batch))
    ids = torch.tensor([v + [pad] * (width - len(v)) for v in batch], device='cuda')
    lens = torch.tensor([len(v) for v in batch], device='cuda')
    mask = (torch.arange(width, device='cuda')[None, :] < lens[:, None]).long()
    return ids, mask


def fit_qwen(rows, folder, snapshot):
    from src.jobs.llm_ensemble import llm
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    llm.base.MODEL = snapshot
    llm.base.MAX_LEN = 1024
    net, tok = llm.base.load_model(lora_dropout=.05)
    marker = folder/'trained.json'
    weights = folder/'adapter/adapter_model.safetensors'
    if marker.exists():
        if digest(weights) != json.loads(marker.read_text())['sha256']:
            raise ValueError('Unexpected adapter weights')
        set_peft_model_state_dict(net, load_file(str(weights)))
    else:
        llm.train(net, tok, rows, folder, encode_row=qwen_example)
        atomic_json(marker, {'sha256': digest(weights)})
    net.gradient_checkpointing_disable()
    return net, tok


@torch.inference_mode()
def score(net, tok, rows):
    net.eval()
    inputs = [encode(row, tok) for row in rows]
    order = sorted(range(len(rows)), key=lambda j: len(inputs[j]))
    result = np.full((len(rows), 3), np.nan)
    labels = [tok.encode(str(i), add_special_tokens=False)[0] for i in range(3)]
    base = net.get_base_model()
    while order:
        batch = [order.pop()]
        width = len(inputs[batch[0]])
        while order and len(batch) < 12 and width * (len(batch) + 1) <= 1024:
            batch.append(order.pop())
        ids, mask = pack([inputs[j] for j in batch], tok.pad_token_id)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
            last = hidden[torch.arange(len(batch), device='cuda'), mask.sum(1) - 1]
            logits = base.lm_head(last).float()[:, labels]
        result[batch] = logits.cpu().numpy()
        if len(order) % 500 < len(batch):
            print(MODEL, 'remaining candidates', len(order), flush=True)
    if not np.isfinite(result).all():
        raise ValueError('Missing or invalid scores')
    if len(rows) > 100 and np.std(result[:, 1] - result[:, 0]) < .05:
        raise ValueError('Classifier output is nearly constant')
    return result


def main():
    torch.manual_seed(42)
    root = ROOT / 'artifacts'
    dest = root / 'offer_detection'
    folder = dest / 'qwen'
    rows = training(dest)
    snapshot = snapshot_download(MODEL, revision=REV,
                                 allow_patterns=['*.json', '*.safetensors', '*.txt', '*.jinja'])
    bind(folder, {'model': MODEL, 'revision': REV, 'training': identity(rows), 'train_on_val': False})
    net, tok = fit_qwen(rows, folder, snapshot)
    for split in ('val', 'test'):
        _, candidates = evaluation(split, ROOT / 'data', root)
        logits = score(net, tok, candidates)
        atomic_json(folder / f'{split}.json', {'identity': identity(candidates), 'logits': logits.tolist()})


if __name__ == '__main__':
    main()
