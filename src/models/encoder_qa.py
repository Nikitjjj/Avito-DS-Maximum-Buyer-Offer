from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from src.artifacts import Pool, top_pool
from src.data import Chat, NONE, render
from src.gpu import cleanup, fit_batches

MARKERS = ["[BUYER]", "[SELLER]"]
TRUNCATION_OWNER = -2


@dataclass
class Feature:
    ids: list[int]
    owners: list[int]
    offsets: list[tuple[int, int]]
    text: str
    gold: list[tuple[int, int]]
    vertical: str = "Goods"


def content_offset(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while start < end and text[end - 1].isspace():
        end -= 1
    return start, end


def encode(
    chats: list[Chat], tokenizer, limit: int, max_span: int, train: bool = False,
    *, trim_token_offsets: bool = False, head_tail: bool = False,
) -> list[Feature]:
    result = []
    overhead = 2
    if tokenizer.cls_token_id is None or tokenizer.sep_token_id is None:
        raise ValueError("encoder requires CLS and SEP tokens")
    prefixes = {
        vertical: tokenizer(f"Категория: {vertical}\n", add_special_tokens=False).input_ids
        for vertical in {chat.vertical for chat in chats}
    }
    for begin in range(0, len(chats), 128):
        group = chats[begin:begin + 128]
        rendered = [render(chat) for chat in group]
        split_at = [text.index("\n") + 1 for text, _ in rendered]
        encoded = tokenizer([text[split:] for (text, _), split in zip(rendered, split_at)],
                            add_special_tokens=False, return_offsets_mapping=True, verbose=False)
        for chat, (text, turns), split, ids, offsets in zip(
            group, rendered, split_at, encoded.input_ids, encoded.offset_mapping, strict=True
        ):
            prefix = prefixes[chat.vertical]
            available = limit - overhead - len(prefix)
            cut = -1
            if len(ids) > available and head_tail:
                head = available // 3
                tail = available - head - 1
                cut = len(prefix) + 1 + head
                ids = [*ids[:head], tokenizer.sep_token_id, *ids[-tail:]]
                offsets = [*offsets[:head], (-split, -split), *offsets[-tail:]]
            else:
                ids, offsets = ids[-available:], offsets[-available:]
            es = [tokenizer.cls_token_id, *prefix, *ids, tokenizer.sep_token_id]
            offsets = ([(0, 0)] * (len(prefix) + 1)
                       + [(s + split, e + split) for s, e in offsets[-available:]]
                       + [(0, 0)] * (overhead - 1))
            if trim_token_offsets:
                offsets = [content_offset(text, start, end) for start, end in offsets]
            turn_index = 0
            owners = []
            starts = {}
            ends = {}
            for index, (start, end) in enumerate(offsets):
                if index == cut:
                    owners.append(TRUNCATION_OWNER)
                    continue
                while turn_index < len(turns) and start >= turns[turn_index][1]:
                    turn_index += 1
                if turn_index < len(turns) and turns[turn_index][0] <= start < end <= turns[turn_index][1]:
                    owners.append(turn_index)
                    starts[start] = index
                    ends[end] = index
                else:
                    owners.append(-1)
            gold = []
            if chat.target == NONE:
                gold.append((0, 0))
            elif chat.target is not None:
                for lower, upper in turns:
                    offset = text.find(chat.target, lower, upper)
                    while offset != -1:
                        start, end = starts.get(offset), ends.get(offset + len(chat.target))
                        if (start is not None and end is not None and 0 <= end - start < max_span
                                and not start < cut < end):
                            gold.append((start, end))
                        offset = text.find(chat.target, offset + 1, upper)
            if gold or not train:
                result.append(Feature(es, owners, offsets, text, gold, chat.vertical))
    return result


class Batches:
    def __init__(self, rows: list[Feature], size: int, seed: int, shuffle: bool, benchmark: bool = False):
        order = sorted(range(len(rows)), key=lambda i: len(rows[i].ids), reverse=benchmark)
        self.groups = [order[i:i + size] for i in range(0, len(rows), size)]
        self.rows = rows
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.groups)

    def __iter__(self) -> Iterator[tuple[list[int], list[Feature]]]:
        order = self.rng.permutation(len(self)) if self.shuffle else range(len(self))
        for index in order:
            group = self.groups[index]
            yield group, [self.rows[i] for i in group]


def collate(rows: list[Feature], pad: int, *, align: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    longest = (max(len(row.ids) for row in rows) + align - 1) // align * align
    ids = torch.tensor([row.ids + [pad] * (longest - len(row.ids)) for row in rows], device="cuda")
    masks = torch.tensor([[1] * len(row.ids) + [0] * (longest - len(row.ids)) for row in rows], device="cuda")
    owners = torch.tensor([row.owners + [-1] * (longest - len(row.ids)) for row in rows], device="cuda")
    return ids, masks, owners


def joint_logits(start: torch.Tensor, end: torch.Tensor, owners: torch.Tensor, width: int) -> torch.Tensor:
    length = start.shape[1]
    starts = torch.arange(length, device=start.device)
    ends = starts[:, None] + torch.arange(width, device=start.device)
    indices = ends.clamp_max(length - 1)
    legal = ((owners[..., None] >= 0) & (owners[..., None] == owners[:, indices]) & (ends < length))
    legal[:, 0, 0] = True
    return (start.float().unsqueeze(-1) + end.float()[:, indices]).masked_fill(~legal, -torch.inf)


def marginal_loss(logits: torch.Tensor, gold: list[list[tuple[int, int]]]) -> torch.Tensor:
    counts = [len(pairs) for pairs in gold]
    if min(counts) < 1:
        raise ValueError("marginal loss needs at least one reachable span per row")
    device = logits.device
    width = logits.shape[2]
    flattened = [[start * width + end - start for start, end in pairs] for pairs in gold]
    size = max(counts)
    indices = torch.tensor([row + [0] * (size - len(row)) for row in flattened], device=device)
    mask = torch.arange(size, device=device) < torch.tensor(counts, device=device)[:, None]
    values = logits.flatten(1)
    targets = values.gather(1, indices).masked_fill(~mask, -torch.inf)
    return (torch.logsumexp(values, dim=1) - torch.logsumexp(targets, dim=1)).mean()


class Encoder:
    def __init__(self, settings: dict, checkpoint: Path | None = None):
        self.settings = settings
        source = checkpoint or settings["model"]
        revision = None if checkpoint else settings["revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(source, revision=revision, use_fast=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            source, revision=revision, dtype=torch.float32,
        )
        if checkpoint is None:
            self.tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
            self.model.resize_token_embeddings(len(self.tokenizer), mean_resizing=False)
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(self.model.config, "use_cache"):
            self.model.config.use_cache = False
        self.model.cuda()

    def _featurize(self, chats: list[Chat], train: bool = False) -> list[Feature]:
        return encode(
            chats, self.tokenizer, self.settings["max_seq_len"], self.settings["max_span_tokens"], train,
            trim_token_offsets=self.settings.get("trim_token_offsets", False),
        )

    def _logits(self, model, rows: list[Feature]) -> torch.Tensor:
        ids, mask, owners = collate(rows, self.tokenizer.pad_token_id)
        output = model(input_ids=ids, attention_mask=mask)
        return joint_logits(output.start_logits, output.end_logits, owners, self.settings["max_span_tokens"])

    def fit(self, chats: list[Chat], seed: int, benchmark: int | None = None) -> None:
        rows = self._featurize(chats, train=True)
        print(f"Encoder train rows {len(rows)}/{len(chats)}", flush=True)
        batches = Batches(rows, self.settings["micro_batch"], seed, benchmark is None, benchmark is not None)

        def loss(model, batch):
            _, items = batch
            return marginal_loss(self._logits(model, items), [row.gold for row in items])

        losses = fit_batches(self.model, batches, loss, self.settings, benchmark)
        print(f"Optimizer steps {len(losses)}, last loss {losses[-1]:.4f}", flush=True)
        cleanup()

    @torch.inference_mode()
    def predict(self, chats: list[Chat]) -> list[Pool]:
        self.model.eval()
        rows = self._featurize(chats)
        result = [{} for _ in rows]
        width = self.settings["max_span_tokens"]
        for indices, items in Batches(rows, self.settings["predict_batch"], 0, False):
            logits = self._logits(self.model, items).flatten(1)
            probability = torch.softmax(logits, dim=1)
            values, positions = probability.topk(min(192, probability.shape[1]))
            for index, row, probs, spans, none_probability in zip(
                indices, items, values.cpu().tolist(), positions.cpu().tolist(), probability[:, 0].cpu().tolist()
            ):
                pool: Pool = defaultdict(float, {NONE: none_probability})
                for prob, coordinate in zip(probs, spans):
                    if prob <= 0 or coordinate == 0:
                        continue
                    start, distance = divmod(coordinate, width)
                    left, right = row.offsets[start][0], row.offsets[start + distance][1]
                    text = row.text[left:right].strip()
                    if text and text != NONE:
                        pool[text] += prob
                result[index] = top_pool(pool, self.settings["top_k"])
        return result

    def save(self, directory: Path) -> None:
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)


class BiaffineHead(torch.nn.Module):
    def __init__(self, hidden: int, projection: int = 96, dropout: float = 0.10):
        super().__init__()
        self.start = torch.nn.Linear(hidden, projection)
        self.end = torch.nn.Linear(hidden, projection)
        self.bilinear = torch.nn.Linear(projection, projection, bias=False)
        self.linear = torch.nn.Linear(hidden, 3)
        self.none = torch.nn.Linear(hidden, 1)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, states, owners, width, samples=1):
        pos = torch.arange(states.shape[1], device=states.device)
        end = pos[:, None] + torch.arange(width, device=states.device)
        indices = end.clamp_max(states.shape[1] - 1)
        legal = (owners[..., None] >= 0) & (owners[..., None] == owners[:, indices]) & (end < states.shape[1])
        # Head/tail truncation can cut a long buyer turn in half.
        # Empty offsets can represent whitespace inside a price such as 200 000.
        segments = (owners == TRUNCATION_OWNER).cumsum(dim=1)
        legal &= segments[..., None] == segments[:, indices]
        legal[:, 0, 0] = True
        outputs = []
        for _ in range(samples):
            h = self.dropout(states)
            start_h, end_h = self.bilinear(torch.nn.functional.gelu(self.start(h))), self.end(h)
            scores = (start_h @ end_h.transpose(1, 2)).gather(2, indices.expand(len(h), -1, -1))
            linear = self.linear(h)
            scores = (scores + linear[:, :, 0, None] + linear[:, indices, 1] + linear[:, 0, 2, None, None]).float()
            scores[:, 0, 0] = self.none(h[:, 0]).squeeze(-1)
            outputs.append(scores.masked_fill(~legal, -torch.inf))
        return torch.stack(outputs).mean(dim=0)


class SpanNetwork(torch.nn.Module):
    def __init__(self, settings: dict):
        from transformers import AutoModel

        super().__init__()
        self.base = AutoModel.from_pretrained(
            settings["model"], revision=settings["revision"],
            dtype=torch.bfloat16, attn_implementation="sdpa",
        )
        self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.base.get_input_embeddings().requires_grad_(False)
        if not settings.get("prefix"):
            for parameter in self.base.parameters():
                if parameter.requires_grad:
                    parameter.data = parameter.data.float()
        self.head = BiaffineHead(self.base.config.hidden_size)
        count = settings.get("prefix", 0)
        self.prefix = None
        if count:
            self.base.requires_grad_(False)
            self.prefix = torch.nn.Parameter(torch.randn(count, self.base.config.hidden_size) * 0.02)
        self.width = settings["max_span_tokens"]

    def forward(self, ids, attention, owners):
        if self.prefix is None:
            h = self.base(input_ids=ids, attention_mask=attention).last_hidden_state
        else:
            embeddings = self.base.get_input_embeddings()(ids)
            count = len(self.prefix)
            prompts = self.prefix.to(embeddings.dtype).expand(len(ids), -1, -1)
            embeddings = torch.cat((embeddings[:, :1], prompts, embeddings[:, 1:]), dim=1)
            attention = torch.cat((attention[:, :1], attention.new_ones(len(ids), count), attention[:, 1:]), dim=1)
            h = self.base(inputs_embeds=embeddings, attention_mask=attention).last_hidden_state
            h = torch.cat((h[:, :1], h[:, 1 + count:]), dim=1)
        return self.head(h, owners, self.width, samples=5 if self.training else 1)


def layerwise_groups(model, learning_rate: float, decay: float):
    import re

    rates = defaultdict(list)
    layers = model.base.config.num_hidden_layers
    for name, param in model.named_parameters():
        if param.requires_grad:
            match = re.search(r"\.layer\.(\d+)\.", name)
            distance = layers - 1 - int(match[1]) if match else 0
            rates[learning_rate * decay**distance].append(param)
    return [{"params": params, "lr": lr} for lr, params in rates.items()]


def span_loss(logits, rows, smoothing, *, vertical_weights=None):
    import torch.nn.functional as F

    flat = logits.flatten(1)
    width = logits.shape[-1]
    gold = [list({start * width + end - start for start, end in row.gold}) for row in rows]
    n = max(map(len, gold))
    idx = torch.tensor([g + [g[0]] * (n - len(g)) for g in gold], device=flat.device)
    mask = torch.arange(n, device=flat.device) < torch.tensor(list(map(len, gold)), device=flat.device)[:, None]
    logp = F.log_softmax(flat, dim=1)
    positives = logp.gather(1, idx).masked_fill(~mask, -torch.inf)
    valid = flat.isfinite()
    average = logp.masked_fill(~valid, 0).sum(1) / valid.sum(1)
    if vertical_weights is None:
        vertical_weights = {"Services": 2., "Realty": 1.4}
    weights = flat.new_tensor([vertical_weights.get(row.vertical, 1.) for row in rows])
    return ((-(1 - smoothing) * positives.logsumexp(1) - smoothing * average) * weights).sum() / weights.sum()


class BiaffineEncoder:
    def __init__(self, settings):
        self.settings = settings
        self.tokenizer = AutoTokenizer.from_pretrained(
            settings["model"], revision=settings["revision"], use_fast=True,
        )
        self.model = SpanNetwork(settings).cuda()

    def prepare(self, chats, train=False):
        return encode(chats, self.tokenizer, self.settings["max_seq_len"] - self.settings.get("prefix", 0),
                      self.settings["max_span_tokens"], train, trim_token_offsets=True, head_tail=True)

    def fit(self, chats, seed, steps=None):
        import torch.nn.functional as F

        rows = self.prepare(chats, train=True)
        if not rows:
            raise ValueError("no trainable span in this split")
        cfg = self.settings
        batch = Batches(rows, cfg["micro_batch"], seed, shuffle=True, benchmark=steps is not None)
        trainable = [param for param in self.model.parameters() if param.requires_grad]
        shadow = [param.detach().clone() for param in trainable]
        rdrop = 0.

        def start_epoch(epoch):
            nonlocal rdrop
            rdrop = cfg.get("rdrop", .10) if steps is not None or epoch >= cfg["epochs"] - 2 else 0.

        def loss(model, item):
            _, items = item
            tensors = collate(items, self.tokenizer.pad_token_id, align=1)
            primary = model(*tensors)
            loss_value = span_loss(primary, items, cfg.get("label_smoothing", .03))
            if rdrop:
                secondary = model(*tensors)
                other = span_loss(secondary, items, cfg.get("label_smoothing", .03))
                valid = primary.isfinite()
                a = F.log_softmax(primary.flatten(1), 1).masked_fill(~valid.flatten(1), -1e4)
                b = F.log_softmax(secondary.flatten(1), 1).masked_fill(~valid.flatten(1), -1e4)
                symmetric = ((a.exp() - b.exp()) * (a - b)).sum(1).mean()
                loss_value = (loss_value + other) / 2 + rdrop * symmetric / 2
            return loss_value

        @torch.no_grad()
        def ema():
            torch._foreach_lerp_(shadow, trainable, .05)

        @torch.no_grad()
        def evaluate(step):
            self.model.eval()
            selected = rows[::max(1, len(rows) // 16)][:16]
            values = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for _, chunk in Batches(selected, cfg["predict_batch"], seed, shuffle=False):
                    result = self.model(*collate(chunk, self.tokenizer.pad_token_id, align=1))
                    values.append(float(span_loss(result, chunk, 0.)))
            print(f"Step {step}: span training diagnostic loss {np.mean(values):.4f}", flush=True)

        losses = fit_batches(
            self.model, batch, loss, cfg, steps, groups=layerwise_groups(self.model, cfg["learning_rate"], .92),
            after_step=ema, evaluate=None if steps is not None else evaluate, start_epoch=start_epoch,
        )
        with torch.no_grad():
            torch._foreach_copy_(trainable, shadow)
        return len(losses)

    @torch.inference_mode()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def predict(self, chats, proposals=None):
        from src.postprocess import Guard, apply_guard
        from src.price_parser import parse_price

        self.model.eval()
        rows = self.prepare(chats)
        pools = [{} for _ in chats]
        for indices, chunk in Batches(rows, self.settings["predict_batch"], 0, shuffle=False):
            scores = self.model(*collate(chunk, self.tokenizer.pad_token_id, align=1))
            prob = scores.flatten(1).softmax(dim=1)
            best_p, best_i = prob.topk(min(prob.shape[1], 60), dim=1)
            for index, row, positions, values, none in zip(
                indices, chunk, best_i.tolist(), best_p.tolist(), prob[:, 0].tolist(), strict=True
            ):
                pool = defaultdict(float, {NONE: none})
                for position, value in zip(positions, values, strict=True):
                    if position == 0 or value <= 0:
                        continue
                    start, width = divmod(position, scores.shape[-1])
                    span = row.text[row.offsets[start][0]:row.offsets[start + width][1]]
                    if parse_price(span) is not None or any(char.isdigit() for char in span):
                        pool[span] += value
                pools[index] = top_pool(apply_guard(chats[index], dict(pool), Guard()), self.settings["top_k"])
        return pools
