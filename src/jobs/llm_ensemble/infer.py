"""Generate the submission features from saved model weights, one GPU model at a time."""

import argparse
from pathlib import Path

from src.contracts import atomic_json, write_stage_rows
from src.data import load_split
from src.jobs.llm_ensemble.common import OUT, ROOT, write_rows


def infer_bge(source):
    import torch
    from src.jobs.llm_ensemble import bge

    tokenizer = bge.AutoTokenizer.from_pretrained(source / "bge/tokenizer")
    model = bge.AutoModelForQuestionAnswering.from_pretrained(
        "BAAI/bge-m3", dtype=torch.float32, use_safetensors=False,
    )
    model.load_state_dict(torch.load(source / "bge/model.pt", map_location="cpu", weights_only=True))
    model.cuda().eval()
    for split in ("val", "test"):
        chats = load_split(ROOT / "data", split)
        pools, raw = bge.predict(model, tokenizer, chats, bge.prepare(chats, tokenizer, False), 2)
        path = OUT / "bge" / ("held.jsonl" if split == "val" else "test.jsonl")
        write_stage_rows(path, chats, pools, [0 if split == "val" else -1] * len(chats))
        write_rows(OUT / "bge" / f"{split}_raw.jsonl", raw)
    atomic_json(OUT / "bge/fit.json", {"mode": "weights"})


def infer_llm(task, source):
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from src.jobs.llm_ensemble import llm

    name, action = task.split(":", maxsplit=1)
    llm.base.MODEL, llm.base.MAX_LEN = llm.MODELS[name], 1024
    model, tokenizer = llm.base.load_model(lora_dropout=.05)
    weights = source / name / "adapter/adapter_model.safetensors"
    set_peft_model_state_dict(model, load_file(str(weights)))
    model.eval()
    model.gradient_checkpointing_disable()
    destination = OUT / name
    destination.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        chats = load_split(ROOT / "data", split)
        if action == "score":
            llm.score_split(model, tokenizer, chats, split, destination)
        else:
            llm.generate_split(model, tokenizer, chats, destination / f"{split}_generated.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("bge", "qwen:generate", "tlite:generate", "qwen:score"))
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    if args.task == "bge":
        (OUT / "bge").mkdir(parents=True, exist_ok=True)
        infer_bge(args.source)
    else:
        infer_llm(args.task, args.source)


if __name__ == "__main__":
    main()
