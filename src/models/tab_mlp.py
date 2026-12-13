"""Listwise price ranking with TabM and piecewise numerical embeddings."""
from __future__ import annotations

from time import monotonic

import numpy as np
import torch
import torch.nn.functional as F
from rtdl_num_embeddings import PiecewiseLinearEmbeddings
from tabm import TabM

from src.candidate_stacking import candidate_matrix, group_labels
from src.contracts import distribution
from src.data import NONE, load_split
from src.gpu import fit_batches


class BatchGroups:
    def __init__(self, matrix, size, seed, *, training):
        self.matrix = matrix
        self.rng = np.random.default_rng(seed)
        self.training = training
        self.start = np.r_[0, matrix.ends[:-1]]
        order = np.argsort(matrix.ends - self.start, kind="stable")
        self.groups = [order[i:i + size] for i in range(0, len(order), size)]

    def __len__(self):
        return len(self.groups)

    def __iter__(self):
        order = self.rng.permutation(len(self.groups)) if self.training else range(len(self.groups))
        for n in order:
            group = self.groups[n]
            lengths = self.matrix.ends[group] - self.start[group]
            width = int(lengths.max())
            mask = np.arange(width) < lengths[:, None]
            rows = (self.start[group, None] + np.arange(width)).clip(0, len(self.matrix.x) - 1)
            x = torch.as_tensor(self.matrix.x[rows[mask]], device="cuda")
            y = torch.as_tensor(self.matrix.gold[rows] * mask, device="cuda").argmax(dim=1)
            yield group, lengths, x, y, torch.as_tensor(mask, device="cuda")


def fit_predict(fit, views, settings, steps):
    started = monotonic()
    _, hits = group_labels(fit)
    fit = fit.take(np.flatnonzero(hits == 1))
    train = fit.x
    sample = train[::max(1, len(train) // 10000)]
    quantiles = np.quantile(sample, np.linspace(0., 1., 13), axis=0).T
    bins = []
    for column in quantiles:
        values = np.unique(column.astype(np.float32))
        if len(values) == 1:
            values = np.array([values[0] - 1., values[0] + 1.], dtype=np.float32)
        bins.append(torch.from_numpy(values))
    embeddings = PiecewiseLinearEmbeddings(bins, d_embedding=8, activation=False, version="B")
    model = TabM.make(n_num_features=train.shape[1], d_out=1, num_embeddings=embeddings,
                      k=8, n_blocks=2, d_block=128, dropout=.10).cuda()

    def logits(net, values, valid):
        output = net(values).squeeze(-1).float()
        dense = output.new_full((*valid.shape, output.shape[-1]), -torch.inf)
        dense[valid] = output
        return dense

    def loss(net, batch):
        _, _, values, gold, valid = batch
        output = logits(net, values, valid)
        return F.cross_entropy(output.transpose(1, 2).flatten(0, 1), gold.repeat_interleave(output.shape[2]))

    size = settings["micro_batch"]
    if steps:
        size = min(size, max(1, len(fit) // (steps * settings["gradient_accumulation"])))
    batches = BatchGroups(fit, size, settings["seed"], training=True)
    losses = fit_batches(model, batches, loss, settings, steps)
    if steps and len(losses) != steps:
        raise ValueError(f"TabM completed {len(losses)} optimizer steps; expected {steps}")
    fit_time = monotonic() - started
    started = monotonic()
    predictions = []
    model.eval()
    with torch.inference_mode():
        for view in views:
            output = [None] * len(view)
            for group, lengths, x, _, valid in BatchGroups(
                view, settings["predict_batch"], settings["seed"], training=False,
            ):
                probabilities = logits(model, x, valid).softmax(dim=1).mean(dim=2).tolist()
                for index, length, values in zip(group, lengths, probabilities, strict=True):
                    output[index] = dict(zip(view.spans[index], values[:length], strict=True))
            predictions.append(output)
    return predictions, len(losses), fit_time, monotonic() - started


def vram_tabm(settings, data):
    from transformers import AutoTokenizer
    from src.fold_worker import longest_chats

    tokenizer = AutoTokenizer.from_pretrained(
        "ai-forever/ruRoberta-large", revision="5192d064ca6ac67c14c40e017ce41612e010f05f",
    )
    number = max(settings["micro_batch"] * settings["gradient_accumulation"] * 6, 384)
    chats, lengths = longest_chats(tokenizer, load_split(data, "train"), number)
    from src.candidate_features import dialogue_features

    features = {chat.key: dialogue_features(chat) for chat in chats}
    upstream = []
    for model in range(settings.get("upstream_models", 8)):
        pools = []
        for chat in chats:
            spans = [NONE, *features[chat.key].candidates[model * 5:model * 5 + 12]]
            pools.append(dict.fromkeys(spans, 1 / len(spans)))
        upstream.append(pools)
    matrix = candidate_matrix(chats, features, upstream, ["encoder"] * len(upstream))
    batches, steps, fit, infer = fit_predict(matrix, [matrix.take(range(32))], settings, 3)
    if steps != 3:
        raise ValueError("TabM did not complete three updates")
    for pool in batches[0]:
        distribution(pool)
    return {"optimizer_steps": steps, "train_seconds": fit, "inference_seconds": infer,
            "inference_rows": 32, "max_raw_tokens": lengths[0], "longest_chat_ids": [c.chat_id for c in chats[:8]]}
