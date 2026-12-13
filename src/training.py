from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter
from typing import Callable, Protocol

from src.artifacts import Pool, config, log_experiment, read_pools, score_chats, seed_all, write_pools
from src.data import Chat, load_split, text_folds


class Model(Protocol):
    def fit(self, chats: list[Chat], seed: int, benchmark: int | None = None) -> None: ...
    def predict(self, chats: list[Chat]) -> list[Pool]: ...
    def save(self, directory: Path) -> None: ...


def mean_pools(models: list[list[Pool]]) -> list[Pool]:
    from src.ensemble import blend

    return blend(models, [1 / len(models)] * len(models))


def train_cli(factory: Callable[[dict, Path | None], Model], default: str, *, gpu: bool = False) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path(default))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--mode", choices=("holdout", "cv", "benchmark"), default="holdout")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--benchmark-steps", type=int, default=5)
    args = parser.parse_args()
    settings = config(args.config)
    seed = settings["seed"]
    seed_all(seed)
    if gpu:
        import torch
        from src.gpu import cleanup, device_check, memory

        print(json.dumps(device_check(seed), ensure_ascii=False), flush=True)
    train = load_split(args.data, "train")
    val = load_split(args.data, "val")
    test = load_split(args.data, "test")
    name = settings["name"]
    root = args.artifacts / name
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".run.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError(f"{name}: another process is writing these artifacts") from error
    manifest = root / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError(f"configuration changed for {name}; use a unique config name")
    manifest.write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def run(training: list[Chat], evaluation: list[Chat], path: Path, run_seed: int):
        path.mkdir(parents=True, exist_ok=True)
        meta_path = path / "run.json"
        if not args.overwrite and meta_path.is_file():
            return read_pools(path / "validation.jsonl", evaluation), read_pools(path / "test.jsonl", test), config(meta_path)
        seed_all(run_seed)
        if gpu:
            torch.manual_seed(run_seed)
            torch.cuda.manual_seed_all(run_seed)
            cleanup()
            torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        checkpoint = path / "checkpoint"
        fit_path = path / "fit.json"
        val_path, test_path = path / "validation.jsonl", path / "test.jsonl"
        if fit_path.is_file() and not args.overwrite:
            timings = config(fit_path)
            model = factory(settings, checkpoint)
        else:
            for artifact in (meta_path, fit_path, val_path, test_path):
                artifact.unlink(missing_ok=True)
            model = factory(settings, None)
            fit_start = perf_counter()
            model.fit(training, run_seed)
            timings = {"train_s": perf_counter() - fit_start}
            model.save(checkpoint)
            if gpu:
                timings.update(memory())
            fit_path.write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")
        inference_start = perf_counter()
        if val_path.is_file():
            preds = read_pools(val_path, evaluation)
        else:
            preds = model.predict(evaluation)
            write_pools(val_path, evaluation, preds)
        if test_path.is_file():
            test_preds = read_pools(test_path, test)
        else:
            test_preds = model.predict(test)
            write_pools(test_path, test, test_preds)
        inference_s = perf_counter() - inference_start
        metadata = {**timings, "inference_s": inference_s, "elapsed_s": perf_counter() - start}
        if gpu:
            for key, value in memory().items():
                metadata[key] = max(metadata.get(key, 0), value)
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        print(f"{name} {path.name} {metadata}", flush=True)
        del model
        if gpu:
            cleanup()
        return preds, test_preds, metadata

    if args.mode == "benchmark":
        if not gpu:
            parser.error("benchmark mode requires a GPU model")
        torch.cuda.reset_peak_memory_stats()
        model = factory(settings, None)
        start = perf_counter()
        model.fit(train, seed, args.benchmark_steps)
        elapsed = perf_counter() - start
        print(f"Benchmark training {elapsed:.2f} s; {memory()}", flush=True)
        inference_start = perf_counter()
        longest = sorted(val, key=lambda chat: sum(len(msg.text) for msg in chat.messages), reverse=True)[:12]
        pools = model.predict(longest)
        result = {"optimizer_steps": args.benchmark_steps, "training_seconds": elapsed,
                  "inference_seconds": perf_counter() - inference_start, **memory()}
        write_pools(root / "benchmark.jsonl", longest, pools)
        (root / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        del model
        cleanup()
        return

    if args.mode == "holdout":
        evaluation = val
        preds, test_preds, timing = run(train, val, root / "holdout", seed)
        write_pools(root / "val.jsonl", val, preds)
        write_pools(root / "test_holdout.jsonl", test, test_preds)
    else:
        evaluation = train + val
        by_key: dict[str, Pool] = {}
        test_folds: list[list[Pool]] = []
        timing = {"train_s": 0.0, "inference_s": 0.0}
        for index, (fit, held) in enumerate(text_folds(evaluation, seed)):
            fold_val = [evaluation[i] for i in held]
            fold_predictions, fold_test, meta = run(
                [evaluation[i] for i in fit], fold_val, root / f"fold_{index}", seed + index,
            )
            by_key.update((chat.key, pool) for chat, pool in zip(fold_val, fold_predictions, strict=True))
            test_folds.append(fold_test)
            for key in timing:
                timing[key] += meta[key]
        preds = [by_key[chat.key] for chat in evaluation]
        test_preds = mean_pools(test_folds)
        write_pools(root / "oof.jsonl", evaluation, preds)
        write_pools(root / "test_cv.jsonl", test, test_preds)

    # This untuned row records the outcome of model training even before ensemble selection.
    top_one = [max(pool, key=pool.get) for pool in preds]
    score = score_chats(evaluation, top_one)
    log_experiment(args.reports / "experiments.csv", name, str(args.config), f"{args.mode}_argmax",
                   score, timing["train_s"], timing["inference_s"])
    print(json.dumps(score), flush=True)
