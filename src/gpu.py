from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
from contextlib import nullcontext
from time import monotonic

import torch
from transformers import get_linear_schedule_with_warmup

from src.artifacts import seed_all


def device_check(seed: int = 42) -> dict:
    seed_all(seed)
    torch.manual_seed(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check nvidia-smi and visibility of /dev/nvidia*.")
    if not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("CUDA device needs native BF16.")
    properties = torch.cuda.get_device_properties(0)
    sample = torch.tensor([[1.0, 2.0]], device="cuda", dtype=torch.bfloat16)
    check = (sample @ sample.T).item()
    if check != 5:
        raise RuntimeError("BF16 CUDA tensor test failed")
    return {
        "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": properties.name, "vram_mib": properties.total_memory // 2**20,
        "capability": list(torch.cuda.get_device_capability()), "torch_arch": torch.cuda.get_arch_list(),
        "bf16_matrix_test": check, "hf_token_available": bool(os.getenv("HF_TOKEN")),
    }


def cleanup() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def memory() -> dict[str, int]:
    return {
        "peak_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() // 2**20,
    }


def fit_batches(
    model, batches, loss_for_batch, settings: dict, steps_limit: int | None = None,
    *, groups=None, after_step=None, evaluate=None, start_epoch=None,
) -> list[float]:
    import bitsandbytes as bnb
    from math import ceil

    model.train()
    optimizer = bnb.optim.PagedAdamW8bit(
        groups if groups is not None else (param for param in model.parameters() if param.requires_grad),
        lr=float(settings["learning_rate"]), weight_decay=float(settings.get("weight_decay", 0.01)),
    )
    accumulation = settings["gradient_accumulation"]
    epochs = settings["epochs"] if steps_limit is None else 1
    total = steps_limit or ceil(len(batches) / accumulation) * epochs
    schedule = get_linear_schedule_with_warmup(optimizer, int(total * 0.06), total)
    steps = 0
    losses = []
    optimizer.zero_grad(set_to_none=True)
    deadline = settings.get("train_until", float("inf"))
    for epoch in range(epochs):
        if start_epoch is not None:
            start_epoch(epoch)
        running_loss = 0.0
        for index, batch in enumerate(batches):
            divisor = min(accumulation, len(batches) - index // accumulation * accumulation)
            with torch.autocast("cuda", dtype=torch.bfloat16) if settings.get("amp", True) else nullcontext():
                loss = loss_for_batch(model, batch)
            if not torch.isfinite(loss.detach()):
                raise FloatingPointError("non-finite training loss")
            (loss / divisor).backward()
            running_loss += loss.detach().item() / divisor
            if (index + 1) % accumulation == 0 or index + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
                losses.append(running_loss)
                if after_step is not None:
                    after_step()
                if evaluate is not None and index + 1 in {
                    len(batches), min(len(batches), ((len(batches) // 2 + accumulation - 1) // accumulation) * accumulation),
                }:
                    evaluate(steps)
                    model.train()
                if steps == 1 or steps % 100 == 0:
                    print(f"Step {steps}/{total}, loss {running_loss:.4f}", flush=True)
                running_loss = 0.0
                if monotonic() >= deadline or (steps_limit is not None and steps >= steps_limit):
                    return losses
    return losses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    subprocess.run(["nvidia-smi"], check=True)
    print(json.dumps(device_check(), indent=2))


if __name__ == "__main__":
    main()
