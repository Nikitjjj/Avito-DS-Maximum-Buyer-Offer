"""Rerank a list of buyer spans within one marked transformer input."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoModel, AutoTokenizer

from src.candidate_features import dialogue_features, proposal_spans, span_features
from src.data import NONE
from src.gpu import fit_batches
from src.models.encoder_qa import Batches


class CrossAttention(nn.Module):
    def __init__(self, hidden, features, width=192):
        super().__init__()
        self.context = nn.Linear(hidden * 2, width)
        self.numeric = nn.Sequential(nn.Linear(features, width), nn.LayerNorm(width))
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(width, 4, dim_feedforward=width * 2,
                                       batch_first=True, norm_first=True), 2, enable_nested_tensor=False,
        )
        self.score = nn.Linear(width, 1)
        self.has_price = nn.Linear(width, 1)

    def forward(self, hidden, markers, numeric, valid):
        rows = torch.arange(len(hidden), device=hidden.device)[:, None, None]
        states = hidden[rows, markers].flatten(2)
        encoded = self.transformer(self.context(states) + self.numeric(numeric), src_key_padding_mask=~valid)
        return (self.score(encoded).squeeze(-1).float().masked_fill(~valid, -torch.inf),
                self.has_price(encoded[:, 0]).squeeze(-1).float())


class CrossNetwork(nn.Module):
    def __init__(self, settings, vocab, features):
        super().__init__()
        self.base = AutoModel.from_pretrained(settings["model"], revision=settings["revision"],
                                              dtype=torch.bfloat16,
                                              attn_implementation="sdpa")
        self.base.resize_token_embeddings(vocab, mean_resizing=False)
        self.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.head = CrossAttention(self.base.config.hidden_size, features)

    def forward(self, ids, mask, markers, numeric, valid):
        return self.head(self.base(input_ids=ids, attention_mask=mask).last_hidden_state, markers, numeric, valid)


@dataclass
class MarkedRow:
    ids: list[int]
    markers: list[tuple[int, int]]
    numeric: list[tuple[float, ...]]
    spans: list[str]
    target: int


class CrossReranker:
    def __init__(self, settings):
        self.settings = settings
        self.tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=settings["revision"])
        self.markers = [(f"[C{i}]", f"[/C{i}]") for i in range(1, settings["candidates"] + 1)]
        self.tokenizer.add_special_tokens({"additional_special_tokens": [
            "[BUYER]", "[SELLER]", *(x for pair in self.markers for x in pair)
        ]})
        self.marker_ids = [tuple(self.tokenizer.convert_tokens_to_ids(list(pair))) for pair in self.markers]
        self.model = None

    def prepare(self, chats, proposals, train):
        rows = []
        tk = self.tokenizer
        for chat in chats:
            hints = proposals.get(chat.key, {})
            feature = dialogue_features(chat)
            spans = proposal_spans(chat, hints, self.settings["candidates"], train=train, feature=feature)
            if train and chat.target not in [NONE, *spans]:
                continue
            turns = [m.text for m in chat.messages]
            insert = [{} for _ in turns]
            ledger = []
            for i, span in enumerate(spans):
                loc = feature.positions.get(span)
                if loc is None:
                    loc = next(( (j, t.find(span)) for j, t in enumerate(turns)
                                 if span in t and not chat.messages[j].seller), None)
                if loc is not None:
                    j, offset = loc
                    left, right = self.markers[i]
                    insert[j].setdefault(offset, []).append((1, left))
                    insert[j].setdefault(offset + len(span), []).append((0, right))
                a, b = self.marker_ids[i]
                ledger.extend([a, *tk.encode(span, add_special_tokens=False, verbose=False)[:12], b])
            for j, events in enumerate(insert):
                if not events:
                    continue
                text = turns[j]
                for k in sorted(events, reverse=True):
                    text = text[:k] + " " + " ".join(mark for _, mark in sorted(events[k])) + " " + text[k:]
                turns[j] = text
            prefix = tk.encode(f"Категория: {chat.vertical}\n", add_special_tokens=False)
            body = tk.encode("\n".join(f"{'[SELLER]' if m.seller else '[BUYER]'} {turn}" for m, turn in
                                       zip(chat.messages, turns, strict=True)), add_special_tokens=False, verbose=False)
            limit = self.settings["max_seq_len"] - len(ledger) - len(prefix) - 3
            if len(body) > limit:
                head = limit // 3
                body = body[:head] + [tk.sep_token_id] + body[-(limit - head - 1):]
            ids = [tk.cls_token_id, *prefix, *body, tk.sep_token_id, *ledger, tk.sep_token_id]
            ledger_start = len(prefix) + len(body) + 2
            markers = [(0, 0)]
            for left, right in self.marker_ids[:len(spans)]:
                if left in ids[:ledger_start] and right in ids[:ledger_start]:
                    markers.append((ids.index(left), ids.index(right)))
                else:
                    markers.append((ids.index(left, ledger_start), ids.index(right, ledger_start)))
            spans.insert(0, NONE)
            numeric = [(*span_features(chat, feature, span), hints.get(span, 0.)) for span in spans]
            target = spans.index(chat.target) if train else 0
            rows.append(MarkedRow(ids, markers, numeric, spans, target))
        return rows

    def collate(self, rows):
        length = max(len(row.ids) for row in rows)
        count = max(len(row.spans) for row in rows)
        size = len(rows[0].numeric[0])
        return (
            torch.tensor([r.ids + [self.tokenizer.pad_token_id] * (length - len(r.ids)) for r in rows], device="cuda"),
            torch.tensor([[1] * len(r.ids) + [0] * (length - len(r.ids)) for r in rows], device="cuda"),
            torch.tensor([r.markers + [(0, 0)] * (count - len(r.markers)) for r in rows], device="cuda"),
            torch.tensor([r.numeric + [(0.,) * size] * (count - len(r.numeric)) for r in rows], device="cuda"),
            torch.tensor([[True] * len(r.spans) + [False] * (count - len(r.spans)) for r in rows], device="cuda"),
        )

    def fit(self, chats, seed, steps=None, proposals=None):
        rows = self.prepare(chats, proposals or {}, True)
        if not rows:
            raise ValueError("no cross reranker training rows")
        self.model = CrossNetwork(self.settings, len(self.tokenizer), len(rows[0].numeric[0])).cuda()

        def loss(model, item):
            _, batch = item
            logits, price = model(*self.collate(batch))
            gold = torch.tensor([row.target for row in batch], device="cuda")
            return F.cross_entropy(logits, gold) + .2 * F.binary_cross_entropy_with_logits(price, (gold != 0).float())

        return len(fit_batches(self.model, Batches(rows, self.settings["micro_batch"], seed, True, steps is not None),
                               loss, self.settings, steps))

    @torch.inference_mode()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def predict(self, chats, proposals=None):
        self.model.eval()
        rows = self.prepare(chats, proposals or {}, False)
        result = [{} for _ in rows]
        for indices, batch in Batches(rows, self.settings["predict_batch"], 0, False):
            logits, _ = self.model(*self.collate(batch))
            for index, row, prob in zip(indices, batch, logits.softmax(-1).tolist(), strict=True):
                result[index] = dict(zip(row.spans, prob[:len(row.spans)], strict=True))
        return result
