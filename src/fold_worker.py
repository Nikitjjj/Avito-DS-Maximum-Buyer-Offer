"""GPU fold worker shared by the independent nested stacking command-line runners."""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
from pathlib import Path
from time import monotonic

from src.contracts import atomic_json, read_json, read_stage_rows, save_fold_predictions
from src.data import NONE, load_split, render


def fit_model(settings):
    runner = settings["runner"]
    if runner == "encoder":
        from src.models.encoder_qa import BiaffineEncoder
        return BiaffineEncoder(settings)
    if runner == "cross_reranker":
        from src.models.cross_reranker import CrossReranker
        return CrossReranker(settings)
    if runner == "llm":
        from src.models.llm_qlora import CandidateLLM
        return CandidateLLM(settings)
    raise ValueError(f"unknown level-1 runner {runner}")


def reduced(settings):
    copy = dict(settings)
    size = settings["micro_batch"]
    copy["micro_batch"] = max(1, size // 2)
    copy["gradient_accumulation"] *= 2 if size > 1 else 1
    for name in ("predict_batch", "score_batch"):
        if name in copy:
            copy[name] = max(1, copy[name] // 2)
    return copy


def longest_chats(tokenizer, chats, number):
    lengths = []
    for start in range(0, len(chats), 128):
        group = chats[start:start + 128]
        encoded = tokenizer([render(chat)[0] for chat in group], add_special_tokens=False, verbose=False)
        lengths.extend(map(len, encoded.input_ids))
    order = sorted(range(len(chats)), key=lengths.__getitem__, reverse=True)
    return [chats[i] for i in order[:number]], [lengths[i] for i in order[:number]]


def merged_hints(directory, dependencies, partition, chats, folds, encoders):
    if not chats:
        return {}, {}
    confidence = {}
    hints = {chat.key: {} for chat in chats}
    for dep in dependencies:
        source = directory.parent.parent / dep / directory.name / f"{partition}.jsonl"
        pools = read_stage_rows(source, chats, folds)
        for chat, pool in zip(chats, pools, strict=True):
            target = hints[chat.key]
            if dep in encoders:
                confidence[chat.key] = max(confidence.get(chat.key, 0.), max(pool.values()))
            for span, value in pool.items():
                target[span] = max(target.get(span, 0.), value)
    return hints, confidence


def level1(settings, dataset, scenario_name, directory, dependencies, encoders, steps):
    scenario = next(case for case in dataset.scenarios if case.name == scenario_name)
    fit = [dataset.chats[i] for i in scenario.fit]
    held = [dataset.chats[i] for i in scenario.held]
    held_folds = [dataset.folds[i] for i in scenario.held]
    test = dataset.test if scenario.final else []
    deadline = settings.get("job_until", math.inf)
    started = monotonic()
    model = fit_model(settings)
    # Start with a generous training share. Always leave time to write predictions.
    settings["train_until"] = started + max(10., (deadline - started) * settings.get("training_share", .75))
    model.settings["train_until"] = settings["train_until"]
    if steps is not None:
        required = steps * settings["micro_batch"] * settings["gradient_accumulation"] * 2
        fit = fit * max(1, math.ceil(required / len(fit)))
    fit_start = monotonic()
    if settings["runner"] == "cross_reranker":
        trained = model.fit(fit, settings["seed"], steps, proposals={})
    else:
        trained = model.fit(fit, settings["seed"], steps)
    training_seconds = monotonic() - fit_start
    if steps is not None and trained != steps:
        raise ValueError(f"expected {steps} optimizer updates, got {trained}")
    predict_start = monotonic()
    # A single batched prediction pass preserves length sorting across splits.
    hints, confidence = merged_hints(directory, dependencies, "held", held, held_folds, encoders)
    test_hints, test_confidence = merged_hints(directory, dependencies, "test", test, [-1] * len(test), encoders)
    hints.update(test_hints)
    confidence.update(test_confidence)
    if settings["runner"] == "llm":
        result = model.predict(held + test, hints, confidence)
    else:
        result = model.predict(held + test, hints)
    partitions = [("held.jsonl", held, result[:len(held)], held_folds)]
    if scenario.final:
        partitions.append(("test.jsonl", test, result[len(held):], [-1] * len(test)))
    checkpoint = save_fold_predictions(directory, partitions)
    return {
        "optimizer_steps": trained, "train_seconds": training_seconds,
        "inference_seconds": monotonic() - predict_start, "wall_seconds": monotonic() - started,
        "prediction_rows": len(held) + len(test), **getattr(model, "inference_parts", {}), **checkpoint,
    }


def vram_level1(settings, data):
    model = fit_model(settings)
    count = max(64, 3 * settings["gradient_accumulation"] * settings["micro_batch"] * 2)
    training_data = load_split(data, "train")
    checked_spans = 0
    if settings["runner"] == "encoder":
        from src.models.encoder_qa import TRUNCATION_OWNER

        labeled = training_data + load_split(data, "val")
        for start in range(0, len(labeled), 256):
            for row in model.prepare(labeled[start:start + 256], train=True):
                for left, right in row.gold:
                    if (left, right) == (0, 0):
                        continue
                    checked_spans += 1
                    if (row.owners[left] < 0 or row.owners[left] != row.owners[right]
                            or TRUNCATION_OWNER in row.owners[left:right + 1]):
                        raise ValueError(f"Gold span is masked at tokens {left}..{right}")
    chats, lengths = longest_chats(model.tokenizer, training_data, count)
    started = monotonic()
    trained = model.fit(chats, settings["seed"], 3)
    trained_seconds = monotonic() - started
    if trained != 3:
        raise ValueError(f"expected 3 optimizer updates, got {trained}")
    infer_count = max(8, settings["predict_batch"] * 2, settings.get("score_batch", 0) * 2)
    started = monotonic()
    predictions = model.predict(chats[:infer_count])
    for pool in predictions:
        from src.contracts import distribution
        distribution(pool)
    if settings["runner"] == "llm":
        import torch
        from src.nested_folds import stratified_sample

        representative = stratified_sample(training_data, 32, settings["seed"])
        for pool in model.predict(representative):
            distribution(pool)
        prompt = model.prompt(chats[0], settings["max_new_tokens"])
        answers = [tuple(model.tokenizer.encode(span, add_special_tokens=False)) for span in (NONE, "3000 руб")]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            packed, = model.score_candidate_groups([prompt], [answers])
            reference = model._score_sequences([(prompt, answer) for answer in answers], logarithmic=True)
        if any(abs(p - r) > .12 * (len(ans) + 1) for p, r, ans in zip(packed, reference, answers, strict=True)):
            raise ValueError(f"packed Qwen scores differ from single answer scores: {packed} vs {reference}")
    return {
        "optimizer_steps": trained, "train_seconds": trained_seconds, "inference_seconds": monotonic() - started,
        "inference_rows": infer_count, "max_raw_tokens": lengths[0], "longest_chat_ids": [c.chat_id for c in chats[:8]],
        "checked_gold_spans": checked_spans,
    }


def main(expected_runner):
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True, help="Path to a nested stacking fold job JSON")
    parser.add_argument("--auto-reduce-batch", action="store_true")
    options = parser.parse_args()
    from src.gpu import device_check, memory
    import torch
    from huggingface_hub.utils import disable_progress_bars

    disable_progress_bars()
    job = read_json(options.job)
    settings = job["settings"]
    if settings["runner"] != expected_runner:
        raise ValueError("runner differs from job configuration")
    if options.auto_reduce_batch:
        settings = reduced(settings)
    device_check(settings["seed"])
    torch.cuda.reset_peak_memory_stats()
    directory = Path(job["output"])
    directory.mkdir(parents=True, exist_ok=True)
    if job.get("vram"):
        if expected_runner == "l2_tabdl":
            from src.models.tab_mlp import vram_tabm
            result = vram_tabm(settings, Path(job["data"]))
        else:
            result = vram_level1(settings, Path(job["data"]))
    elif expected_runner == "l2_tabdl":
        from src.candidate_stacking import tabular_worker
        result = tabular_worker(job, settings, directory)
    else:
        with Path(job["dataset"]).open("rb") as source:
            dataset = pickle.load(source)
        result = level1(settings, dataset, job["scenario"], directory, job["dependencies"],
                        job.get("encoders", []), job["steps"])
    allocation = memory()
    atomic_json(directory / "fit.json", {
        **result, **allocation, "status": "OK", "signature": job["signature"],
        "peak_vram_mib": allocation["peak_reserved_mib"], "peak_source": "torch_reserved",
    })
    print(json.dumps({key: value for key, value in result.items() if key not in {"files", "rows"}}), flush=True)
