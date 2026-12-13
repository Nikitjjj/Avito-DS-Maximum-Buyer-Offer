"""Run inference from the five windowed ruRoBERTa checkpoints."""

import os

from submission.common import (
    ROOT, evaluate_fold, export_folds, load_artifact, load_evaluation_data, parser_for, read_json,
)


def main():
    args = parser_for(__doc__, ROOT / "artifacts/ruroberta_long").parse_args()
    os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))

    import torch
    from src.gpu import device_check
    from src.models.ruroberta_long import LongEncoder

    val, test = load_evaluation_data()
    dataset = load_artifact(args.source / "dataset.pkl")
    if dataset.test != test:
        raise ValueError("test.csv differs from the saved experiment")
    cutoffs = read_json(args.source / "metrics.json")["nested_thresholds"]
    predictions, test_pools = {}, []
    val_by_key = {c.key: c for c in val}
    device_check(42)
    for fold in range(5):
        directory = args.source / f"fold_{fold}"
        job = read_json(directory / "job.json")
        scenario = next(item for item in dataset.scenarios if item.name == f"fold_{fold}")
        held = [dataset.chats[i] for i in scenario.held if dataset.chats[i].key in val_by_key]
        if any(chat != val_by_key[chat.key] for chat in held):
            raise ValueError("val.csv differs from the saved experiment")

        model = LongEncoder(job["settings"])
        model.load(directory / "best.pt")
        pools = model.predict(held + test)
        evaluate_fold(held, pools[:len(held)], cutoffs[str(fold)], predictions)
        test_pools.append(pools[len(held):])
        del model
        torch.cuda.empty_cache()
        print(f"Fold {fold} completed", flush=True)

    export_folds(args.output, val, test, predictions, test_pools, list(cutoffs.values()))


if __name__ == "__main__":
    main()
