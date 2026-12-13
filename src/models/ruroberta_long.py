"""ruRoBERTa span training with document windows and held-in checkpoint selection."""
from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from time import monotonic

import torch
from transformers import AutoTokenizer

from src.artifacts import score_chats
from src.data import NONE, text_folds
from src.gpu import fit_batches
from src.long_dialogue import pool_windows, prepare_windows
from src.models.encoder_qa import Batches, SpanNetwork, collate, layerwise_groups, span_loss
from src.postprocess import choose, thresholds
from src.price_parser import parse_price


class LongEncoder:
    def __init__(self, config):
        self.cfg = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config["model"], revision=config["revision"], use_fast=True,
        )
        self.model = SpanNetwork(config).cuda()

    def prepare(self, chats, *, training=False):
        return prepare_windows(chats, self.tokenizer, self.cfg["max_seq_len"], self.cfg["stride"],
                               self.cfg["max_span_tokens"], training=training)

    def train_rows(self, rows, *, steps=None, evaluate=None):
        cfg = self.cfg
        batches = Batches(rows, cfg["micro_batch"], cfg["seed"], shuffle=steps is None, benchmark=steps is not None)

        def loss(model, item):
            _, features = item
            logits = model(*collate(features, self.tokenizer.pad_token_id, align=1))
            return span_loss(logits, features, cfg["label_smoothing"], vertical_weights=cfg["vertical_weights"])

        def quick_eval():
            # Short test runs have two updates and exercise checkpoint selection on each update.
            nonlocal update
            update += 1
            evaluate(update)
            self.model.train()

        update = 0
        return fit_batches(
            self.model, batches, loss, cfg, steps,
            groups=layerwise_groups(self.model, cfg["learning_rate"], .92),
            evaluate=evaluate if steps is None else None,
            after_step=quick_eval if steps is not None and evaluate is not None else None,
        )

    def fit(self, chats, checkpoint, *, steps=None):
        # The scenario's outer and inner held folds never enter the checkpoint split.
        groups = 4 if steps is not None else 10
        fit, selection = text_folds(chats, self.cfg["seed"], groups)[0]
        validation = [chats[i] for i in selection]
        rows = [window for windows in self.prepare([chats[i] for i in fit], training=True) for window in windows]
        if not rows or not validation:
            raise ValueError("empty training or checkpoint-validation split")
        if steps is not None:
            minimum = steps * self.cfg["micro_batch"] * self.cfg["gradient_accumulation"]
            rows *= max(1, (minimum + len(rows) - 1) // len(rows))
        val_windows = list(self.prepare(validation))
        evaluations = []
        best = None

        def evaluate(update):
            nonlocal best
            pools = self.predict_windows(validation, val_windows)
            tau = thresholds(validation, pools)
            score = score_chats(validation, [choose(c, p, tau) for c, p in zip(validation, pools, strict=True)])["Macro-F1"]
            evaluations.append({"step": update, "macro_f1": score})
            print(f"Checkpoint validation at step {update}: {score:.6f}", flush=True)
            if best is None or score > best["macro_f1"]:
                best = evaluations[-1]
                self.save(checkpoint)

        losses = self.train_rows(rows, steps=steps, evaluate=evaluate)
        if best is None or (steps is not None and len(losses) != steps):
            raise RuntimeError("training did not finish checkpoint validation")
        if steps is None and len(evaluations) != 2 * self.cfg["epochs"]:
            raise RuntimeError(f"expected two checkpoint evaluations per epoch, got {len(evaluations)}")
        self.load(checkpoint)
        return {
            "optimizer_steps": len(losses), "train_windows": len(rows), "train_chats": len(fit),
            "checkpoint_validation_chats": len(selection), "best": best, "evaluations": evaluations,
        }

    def save(self, checkpoint):
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=checkpoint.parent, delete=False) as output:
            temporary = output.name
            try:
                weights = {name: value.detach().cpu() for name, value in self.model.state_dict().items()}
                torch.save(weights, output)
                output.flush()
                os.fsync(output.fileno())
                os.replace(temporary, checkpoint)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)

    def load(self, checkpoint):
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))

    def predict(self, chats):
        return self.predict_windows(chats, self.prepare(chats))

    @torch.inference_mode()
    @torch.autocast("cuda", dtype=torch.bfloat16)
    def predict_windows(self, chats, windows):
        self.model.eval()
        owners, rows = [], []
        for index, group in enumerate(windows):
            owners.extend([index] * len(group))
            rows.extend(group)
        pools = [[] for _ in chats]
        width = self.cfg["max_span_tokens"]
        for indices, features in Batches(rows, self.cfg["predict_batch"], 0, shuffle=False):
            logits = self.model(*collate(features, self.tokenizer.pad_token_id, align=1))
            probability = logits.flatten(1).softmax(dim=1)
            values, positions = probability.topk(min(probability.shape[1], self.cfg["top_k"] * 4), dim=1)
            for index, row, ids, probabilities, none in zip(
                indices, features, positions.tolist(), values.tolist(), probability[:, 0].tolist(), strict=True,
            ):
                spans = defaultdict(float, {NONE: none})
                for pos, prob in zip(ids, probabilities, strict=True):
                    if pos == 0 or prob <= 0:
                        continue
                    begin, delta = divmod(pos, width)
                    span = row.text[row.offsets[begin][0]:row.offsets[begin + delta][1]]
                    if any(c.isdigit() for c in span) or parse_price(span) is not None:
                        spans[span] += prob
                pools[owners[index]].append(dict(spans))
        return [pool_windows(chat, samples, self.cfg["top_k"]) for chat, samples in zip(chats, pools, strict=True)]

    def vram_check(self, chats, *, steps=3):
        count = 2 * steps * self.cfg["micro_batch"] * self.cfg["gradient_accumulation"]
        longest = sorted(chats, key=lambda c: sum(len(m.text) for m in c.messages), reverse=True)[:max(64, count)]
        rows = [window for group in self.prepare(longest, training=True) for window in group]
        if len(rows) < count // 2:
            raise ValueError("not enough long trainable windows for VRAM check")
        started = monotonic()
        updates = len(self.train_rows(rows, steps=steps))
        train_seconds = monotonic() - started
        selected = longest[:max(4, self.cfg["predict_batch"])]
        windows = list(self.prepare(selected))
        if updates != steps or max(map(len, windows)) < 2:
            raise ValueError("VRAM check must exercise full training steps and overlapping windows")
        started = monotonic()
        self.predict_windows(selected, windows)
        return {
            "optimizer_steps": updates, "train_seconds": train_seconds, "inference_seconds": monotonic() - started,
            "max_windows": max(map(len, windows)), "max_window_tokens": max(len(w.ids) for group in windows for w in group),
        }
