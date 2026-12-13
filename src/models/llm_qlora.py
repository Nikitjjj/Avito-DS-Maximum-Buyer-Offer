from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

from src.artifacts import Pool, top_pool
from src.data import Chat, NONE, render
from src.gpu import cleanup, fit_batches

INSTRUCTION = (
    "Извлеки максимальную цену, которую покупатель предложил или явно готов заплатить. "
    "Для диапазона возьми верхнюю границу. Пропусти скидку, доставку и доплату при обмене. "
    "Выведи цену дословно, включая валюту, без «за», «до», «максимум» и вопросительного знака. "
    "Если цены нет, выведи NONE. Ответь только ценой или NONE."
)


class TextBatches:
    def __init__(self, rows: list[tuple[list[int], list[int]]], settings: dict, seed: int, benchmark: bool):
        self.rows = rows
        self.rng = np.random.default_rng(seed)
        self.benchmark = benchmark
        self.size = settings["micro_batch"]

    def __len__(self) -> int:
        return math.ceil(len(self.rows) / self.size)

    def __iter__(self) -> Iterator[list[tuple[list[int], list[int]]]]:
        order = np.argsort([-len(ids) for ids, _ in self.rows], kind="stable")
        groups = [order[i:i + self.size] for i in range(0, len(order), self.size)]
        for index in range(len(groups)) if self.benchmark else self.rng.permutation(len(groups)):
            yield [self.rows[i] for i in groups[index]]


def beam_answers(generated, prompt_width: int, eos_ids: list[int]) -> list[tuple[tuple[int, ...], float] | None]:
    """Return completed token sequences and their pre-search probabilities."""
    sequences = generated.sequences[:, prompt_width:]
    parents = generated.beam_indices[:, :sequences.shape[1]].long()
    token_scores = []
    eos_scores = []
    for step, log_probabilities in enumerate(generated.scores[:sequences.shape[1]]):
        source = parents[:, step].clamp_min(0)
        token_scores.append(log_probabilities[source, sequences[:, step]])
        eos_scores.append(log_probabilities[source[:, None], eos_ids].logsumexp(dim=1))
    log_tokens = torch.stack(token_scores, dim=1).cpu().tolist()
    log_eos = torch.stack(eos_scores, dim=1).cpu().tolist()
    result = []
    for index, (tokens, ancestry) in enumerate(zip(sequences.cpu().tolist(), parents.cpu().tolist(), strict=True)):
        endpoint = next((step for step, (token, parent) in enumerate(zip(tokens, ancestry, strict=True))
                         if token in eos_ids and parent >= 0), None)
        if endpoint is None:
            result.append(None)
        else:
            log_probability = sum(log_tokens[index][:endpoint]) + log_eos[index][endpoint]
            result.append((tuple(tokens[:endpoint]), math.exp(log_probability)))
    return result


class LLM:
    def __init__(self, settings: dict, checkpoint: Path | None = None):
        self.settings = settings
        model_name = settings["model"]
        revision = settings["revision"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, revision=revision, local_files_only=settings.get("local_files_only", False),
        )
        self.tokenizer.padding_side = "left"
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, quantization_config=quantization,
            device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa",
            local_files_only=settings.get("local_files_only", False),
        )
        eos_ids = base.generation_config.eos_token_id
        self.eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids)
        self.eos = self.tokenizer.eos_token_id
        if self.eos not in self.eos_ids:
            self.eos_ids.append(self.eos)
        self.pad = self.tokenizer.pad_token_id
        base.config.use_cache = False
        base.requires_grad_(False)
        # Keep frozen embeddings and the language-model head in BF16 to avoid
        # allocating multi-gigabyte FP32 copies before PEFT attaches adapters.
        for parameter in base.parameters():
            if parameter.ndim == 1 and parameter.is_floating_point():
                parameter.data = parameter.data.float()
        if checkpoint is None:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        cleanup()
        if checkpoint:
            self.model = PeftModel.from_pretrained(base, checkpoint)
        else:
            self.model = get_peft_model(base, LoraConfig(
                r=settings["lora_rank"], lora_alpha=settings["lora_rank"] * 2, lora_dropout=0.0,
                bias="none", target_modules="all-linear", task_type="CAUSAL_LM",
                use_rslora=settings.get("rslora", False),
            ))
        self._boundaries: dict[str, tuple[list[int], list[int]]] = {}

    def prompt(self, chat: Chat, answer_reserve: int) -> list[int]:
        if chat.vertical not in self._boundaries:
            placeholder = "===DIALOGUE_CONTENT==="
            template = self.tokenizer.apply_chat_template(
                [{"role": "system", "content": INSTRUCTION},
                 {"role": "user", "content": f"Категория: {chat.vertical}\n{placeholder}"}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            prefix, suffix = template.split(placeholder)
            self._boundaries[chat.vertical] = (
                self.tokenizer.encode(prefix, add_special_tokens=False),
                self.tokenizer.encode(suffix, add_special_tokens=False),
            )
        prefix, suffix = self._boundaries[chat.vertical]
        turns = render(chat, encoder=False)[0].split("\n", 1)[1]
        body = self.tokenizer.encode(turns, add_special_tokens=False)
        length = self.settings["max_seq_len"] - answer_reserve - len(prefix) - len(suffix)
        if length < 1:
            raise ValueError("max_seq_len cannot fit the prompt and answer reserve")
        if self.settings.get("head_tail") and len(body) > length and length > 3:
            head = length // 3
            return prefix + body[:head] + body[-(length - head):] + suffix
        return prefix + body[-length:] + suffix

    def _pad_sequences(self, sequences: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        longest = max(map(len, sequences))
        padding = [longest - len(seq) for seq in sequences]
        ids = torch.tensor([[self.pad] * pad + seq for seq, pad in zip(sequences, padding)], device="cuda")
        mask = torch.tensor([[0] * pad + [1] * len(seq) for seq, pad in zip(sequences, padding)], device="cuda")
        return ids, mask, (mask.cumsum(dim=1) - 1).clamp_min(0)

    def fit(self, chats: list[Chat], seed: int, benchmark: int | None = None) -> int:
        rng = np.random.default_rng(seed)
        rows = []
        recall = 0
        for chat in chats:
            target = chat.target
            answer = self.tokenizer.encode(target, add_special_tokens=False) + [self.eos]
            reserve = self.settings["max_new_tokens"]
            if len(answer) > reserve:
                continue
            prompt = self.prompt(chat, reserve)
            recall += 1
            row = (prompt + answer, answer)
            rows.append(row)
            if chat.vertical in self.settings.get("oversample_verticals", {"Realty", "Services"}) and rng.random() < self.settings["oversample"]:
                rows.append(row)
        print(f"LLM train rows {recall}/{len(chats)}, weighted rows {len(rows)}", flush=True)

        def loss(model, batch):
            sequences, answers = zip(*batch)
            ids, mask, positions = self._pad_sequences(list(sequences))
            width = max(map(len, answers))
            logits = model(input_ids=ids, attention_mask=mask, position_ids=positions,
                           use_cache=False, logits_to_keep=width + 1).logits
            labels = torch.tensor(
                [[-100] * (width - len(answer)) + answer for answer in answers], device="cuda"
            )
            return F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), labels.flatten())

        batches = TextBatches(rows, self.settings, seed, benchmark is not None)
        losses = fit_batches(self.model, batches, loss, self.settings, benchmark)
        print(f"Optimizer steps {len(losses)}, last loss {losses[-1]:.4f}", flush=True)
        cleanup()
        return len(losses)

    def _score_sequences(self, pairs: list[tuple[list[int], tuple[int, ...]]], *, logarithmic=False) -> list[float]:
        ids, mask, positions = self._pad_sequences([prompt + list(answer) for prompt, answer in pairs])
        width = max(len(answer) for _, answer in pairs)
        logits = self.model(
            input_ids=ids, attention_mask=mask, position_ids=positions,
            logits_to_keep=width + 1, use_cache=False,
        ).logits.float()
        log_probs = F.log_softmax(logits, dim=-1)
        result = []
        for row, (_, answer) in zip(log_probs, pairs, strict=True):
            if answer:
                sequence_logp = row[-len(answer) - 1:-1].gather(
                    1, torch.tensor(answer, device=row.device)[:, None]
                ).sum()
            else:
                sequence_logp = row.new_zeros(())
            termination_logp = row[-1, self.eos_ids].logsumexp(dim=0)
            value = sequence_logp + termination_logp
            result.append(value.item() if logarithmic else value.exp().item())
        return result

    @torch.inference_mode()
    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def predict(self, chats: list[Chat]) -> list[Pool]:
        self.model.eval()
        prompts = [self.prompt(chat, self.settings["max_new_tokens"]) for chat in chats]
        none_ids = tuple(self.tokenizer.encode(NONE, add_special_tokens=False))
        results: list[Pool] = [{} for _ in prompts]
        order = sorted(range(len(prompts)), key=lambda index: len(prompts[index]))
        size = self.settings["predict_batch"]
        beams = self.settings["num_beams"]
        generation = GenerationConfig(
            max_new_tokens=self.settings["max_new_tokens"], do_sample=False,
            num_beams=beams, num_return_sequences=beams, eos_token_id=self.eos_ids,
            pad_token_id=self.pad, use_cache=True, length_penalty=0.0, early_stopping=True,
            return_dict_in_generate=True, output_scores=True,
        )
        for offset in range(0, len(prompts), size):
            indices = order[offset:offset + size]
            group = [prompts[index] for index in indices]
            ids, attention, _ = self._pad_sequences(group)
            generated = self.model.generate(input_ids=ids, attention_mask=attention, generation_config=generation)
            completed = beam_answers(generated, ids.shape[1], self.eos_ids)
            del generated
            pools: list[Pool] = [defaultdict(float, {NONE: 0.0}) for _ in group]
            missing_none = []
            for index, prompt in enumerate(group):
                unique: set[tuple[int, ...]] = set()
                for candidate in completed[index * beams:(index + 1) * beams]:
                    if candidate is None:
                        continue
                    answer, probability = candidate
                    if answer in unique:
                        continue
                    unique.add(answer)
                    raw = self.tokenizer.decode(answer, skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    pools[index][raw] += probability
                if none_ids not in unique:
                    missing_none.append((index, prompt, none_ids))
            score_size = self.settings.get("score_batch", 4)
            for begin in range(0, len(missing_none), score_size):
                batch = missing_none[begin:begin + score_size]
                probabilities = self._score_sequences([(prompt, answer) for _, prompt, answer in batch])
                for (index, _, _), probability in zip(batch, probabilities, strict=True):
                    pools[index][NONE] += probability
            for index, pool in zip(indices, pools, strict=True):
                results[index] = top_pool(pool, self.settings["top_k"])
        return results

    def save(self, directory: Path) -> None:
        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)


def token_batches(order, lengths, *, batch, width, max_batch):
    """Fit length-sorted items into a padded-token budget."""
    group = []
    budget = batch * width
    for index in order:
        if group and (len(group) >= max_batch or (len(group) + 1) * lengths[index] > budget):
            yield group
            group = []
        group.append(index)
    if group:
        yield group


class CandidateLLM(LLM):
    """QLoRA assistant loss and a normalized distribution over literal buyer spans."""

    def __init__(self, settings):
        super().__init__({**settings, "rslora": True, "head_tail": True,
                          "oversample_verticals": {"Services"}})

    def score_candidate_groups(self, prompts, answers):
        """Share prompt states while keeping answer branches causally independent."""
        max_prompt = max(map(len, prompts))
        max_suffix = max(sum(map(len, group)) for group in answers)
        width = max_prompt + max_suffix
        sequences, positions, groups, gather, targets = [], [], [], [], []
        counts = []
        for row, (prompt, group) in enumerate(zip(prompts, answers, strict=True)):
            padding = max_prompt - len(prompt)
            tokens = [self.pad] * padding + prompt
            pos = [0] * padding + list(range(len(prompt)))
            branches = [-2] * padding + [-1] * len(prompt)
            counts.append([])
            for branch, answer in enumerate(group):
                start = len(tokens)
                tokens.extend(answer)
                pos.extend(range(len(prompt), len(prompt) + len(answer)))
                branches.extend([branch] * len(answer))
                gather.extend((row, col) for col in [max_prompt - 1, *range(start, len(tokens))])
                targets.extend([*answer, -1])
                counts[-1].append(len(answer) + 1)
            pad = width - len(tokens)
            sequences.append(tokens + [self.pad] * pad)
            positions.append(pos + [0] * pad)
            groups.append(branches + [-2] * pad)
        ids = torch.tensor(sequences, device="cuda")
        pos_ids = torch.tensor(positions, device="cuda")
        group_ids = torch.tensor(groups, device="cuda")
        columns = torch.arange(width, device="cuda")
        causal = columns[:, None] >= columns[None, :]
        i, j = group_ids[:, :, None], group_ids[:, None, :]
        attention = (causal & ((j == -1) | ((i >= 0) & (i == j))))[:, None].contiguous()
        base = self.model.get_base_model()
        hidden = base.model(input_ids=ids, attention_mask=attention, position_ids=pos_ids,
                            use_cache=False).last_hidden_state
        coords = torch.tensor(gather, device="cuda")
        unique, mapping = torch.unique(coords, dim=0, return_inverse=True)
        selected = hidden[unique[:, 0], unique[:, 1]]
        actual = torch.tensor(targets, device="cuda")
        # Restrict the LM head to next-token positions and bound its vocabulary workspace.
        token_scores = torch.empty(len(targets), dtype=torch.float32, device="cuda")
        for offset in range(0, len(selected), 64):
            logits = base.lm_head(selected[offset:offset + 64]).float()
            relevant = (mapping >= offset) & (mapping < offset + len(logits))
            indices = mapping[relevant] - offset
            expected = actual[relevant]
            normalizer = logits.logsumexp(-1)[indices]
            nonterminal = logits[indices, expected.clamp_min(0)]
            terminal = logits[:, self.eos_ids].logsumexp(-1)[indices]
            token_scores[relevant] = torch.where(expected >= 0, nonterminal, terminal) - normalizer
        values = iter(token_scores.tolist())
        return [[sum(next(values) for _ in range(count)) for count in group] for group in counts]

    @torch.inference_mode()
    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def predict(self, chats, proposals=None, encoder_confidence=None):
        from time import monotonic

        from src.candidate_features import proposal_spans
        from src.postprocess import Guard, clean_span

        self.model.eval()
        confidences = encoder_confidence or {}
        hints = proposals or {}
        reserve = self.settings["max_new_tokens"]
        prompts = [self.prompt(chat, reserve) for chat in chats]
        candidates = [proposal_spans(chat, hints.get(chat.key, {}), 5, hint_limit=5) for chat in chats]
        order = sorted(range(len(chats)), key=lambda index: len(prompts[index]))
        uncertain = [
            index for index in order if candidates[index] and
            confidences.get(chats[index].key, 0.) < .85
        ]
        greedy_start = monotonic()
        size = self.settings["predict_batch"]
        lengths = list(map(len, prompts))
        max_length = self.settings["max_seq_len"]
        for group in token_batches(uncertain, lengths, batch=size, width=max_length, max_batch=max(8, size * 2)):
            ids, attention, _ = self._pad_sequences([prompts[index] for index in group])
            generated = self.model.generate(
                input_ids=ids, attention_mask=attention, do_sample=False, max_new_tokens=16,
                eos_token_id=self.eos_ids, pad_token_id=self.pad, use_cache=True,
            )[:, ids.shape[1]:]
            for index, output in zip(group, self.tokenizer.batch_decode(generated, skip_special_tokens=True), strict=True):
                span = clean_span(output, Guard())
                if span and span != NONE and span not in candidates[index] and any(
                    span in text for text in chats[index].buyers
                ):
                    candidates[index].append(span)
        score_start = monotonic()
        score_size = self.settings["score_batch"]
        pools = [{NONE: 1.} for _ in chats]
        pending = [index for index in order if candidates[index]]
        for batch in token_batches(pending, lengths, batch=score_size, width=max_length,
                                   max_batch=max(8, score_size * 2)):
            selected, answers = [], []
            for index in batch:
                pairs = [(span, tuple(self.tokenizer.encode(span, add_special_tokens=False)))
                         for span in [NONE, *candidates[index]]]
                pairs = [(span, ids) for span, ids in pairs if 0 < len(ids) < reserve]
                selected.append([span for span, _ in pairs])
                answers.append([ids for _, ids in pairs])
            scores = self.score_candidate_groups([prompts[index] for index in batch], answers)
            for index, spans, values in zip(batch, selected, scores, strict=True):
                pools[index] = dict(zip(spans, values, strict=True))
        for index, pool in enumerate(pools):
            maximum = max(pool.values())
            weights = {span: math.exp(value - maximum) for span, value in pool.items()}
            total = sum(weights.values())
            pools[index] = {span: value / total for span, value in weights.items()}
        self.inference_parts = {
            "greedy_seconds": score_start - greedy_start,
            "score_seconds": monotonic() - score_start,
            "candidate_rows": len(pending),
        }
        return pools
