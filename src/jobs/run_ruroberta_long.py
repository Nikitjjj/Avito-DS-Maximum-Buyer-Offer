"""Worker for a single ruRoBERTa training scenario."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from time import monotonic

from src.contracts import atomic_json, digest, read_json, save_fold_predictions
from src.fold_worker import reduced
from src.data import load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--auto-reduce-batch", action="store_true")
    args = parser.parse_args()
    job = read_json(args.job)
    cfg = reduced(job["settings"]) if args.auto_reduce_batch else job["settings"]

    from src.gpu import device_check, memory
    from src.models.ruroberta_long import LongEncoder
    import torch

    device_check(cfg["seed"])
    torch.cuda.reset_peak_memory_stats()
    model = LongEncoder(cfg)
    directory = Path(job["output"])
    if job.get("vram"):
        result = model.vram_check(load_split(Path("data"), "train"))
    else:
        with Path(job["dataset"]).open("rb") as handle:
            dataset = pickle.load(handle)
        case = next(s for s in dataset.scenarios if s.name == job["scenario"])
        fit = [dataset.chats[i] for i in case.fit]
        held = [dataset.chats[i] for i in case.held]
        test = dataset.test if case.final else []
        checkpoint, receipt = directory / "best.pt", directory / "training.json"
        result = None
        if job["resume"] and receipt.exists() and checkpoint.exists():
            saved = read_json(receipt)
            if saved["signature"] == job["signature"] and saved["checkpoint_sha256"] == digest(checkpoint):
                model.load(checkpoint)
                result = saved
        if result is None:
            started = monotonic()
            result = model.fit(fit, checkpoint, steps=job["steps"])
            result.update(train_seconds=monotonic() - started, signature=job["signature"],
                          checkpoint_sha256=digest(checkpoint), training_peak_reserved_mib=memory()["peak_reserved_mib"])
            atomic_json(receipt, result)
        started = monotonic()
        pools = model.predict(held + test)
        partitions = [("held.jsonl", held, pools[:len(held)], [dataset.folds[i] for i in case.held])]
        if test:
            partitions.append(("test.jsonl", test, pools[len(held):], [-1] * len(test)))
        result.update(save_fold_predictions(directory, partitions), inference_seconds=monotonic() - started)
    peaks = memory()
    peaks["peak_reserved_mib"] = max(peaks["peak_reserved_mib"], result.get("training_peak_reserved_mib", 0))
    atomic_json(directory / "fit.json", {**result, **peaks, "peak_vram_mib": peaks["peak_reserved_mib"],
                                         "peak_source": "torch_reserved", "signature": job["signature"], "status": "OK"})


if __name__ == "__main__":
    main()
