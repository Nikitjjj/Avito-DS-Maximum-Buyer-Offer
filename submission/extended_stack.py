"""Fit and validate the extended stack from cached predictions on CPU."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from src.data import NONE, load_split
from src.jobs.llm_ensemble import stack
from src.jobs.llm_ensemble.common import read_rows
from src.postprocess import choose
from src.validation import write_submission


def extra_row(chat, span, present, reranker, rur):
    ver = present.get(chat.key, .5)
    rr = reranker.get(chat.key, {})
    rr_spans = rr.get('spans', {})
    rr_hp = rr.get('has_price', .5)
    ru = rur.get(chat.key, {})
    rr_top1 = float(span != NONE and span in rr_spans and rr_spans[span] ==
                    max((p for s, p in rr_spans.items() if s != NONE), default=-1.))
    ru_top1 = float(span != NONE and span in ru and ru[span] ==
                    max((p for s, p in ru.items() if s != NONE), default=-1.))
    rr_rank = sum(1 for s, p in rr_spans.items() if s != NONE and p > rr_spans.get(span, -1.))
    ru_rank = sum(1 for s, p in ru.items() if s != NONE and p > ru.get(span, -1.))
    return [ver, 1 - ver, float(rr_spans.get(span, 0.)), float(rr_spans.get(NONE, 0.)), rr_hp,
            rr_top1, float(rr_rank), float(ru.get(span, 0.)), float(ru.get(NONE, 0.)),
            ru_top1, float(ru_rank)]


def build_extra(chats, owners, spans, present, reranker, rur):
    return np.asarray([extra_row(chats[owner], span, present, reranker, rur)
                       for owner, span in zip(owners, spans, strict=True)], dtype=float)


def features(split, data_dir, artifacts, source, lexical, baseline, *, role_logits=None, skip_verifier=False):
    chats = load_split(data_dir, split)
    stage = "held" if split == "val" else "test"
    for name in ("fit.json", f"{stage}.jsonl", f"{split}_raw.jsonl"):
        if not (source / "bge" / name).is_file():
            raise FileNotFoundError(source / "bge" / name)
    data = stack.load_features(split, ["qwen", "tlite"], True, lexical.predict(chats),
                               source=source, data_dir=data_dir)
    if baseline:
        return data
    chats, X, y, owners, spans = data
    signals = artifacts / "auxiliary_models"
    if skip_verifier:
        present = {c.key: {"p_has_price": .5} for c in chats}
    else:
        present = read_rows(signals / "verifier" / f"{split}_present.jsonl")
    reranker = read_rows(signals / "reranker" / f"{split}_pools.jsonl")
    windows = "oof" if split == "val" else "test_cv"
    pools = read_rows(artifacts / "ruroberta_cv" / f"{windows}.jsonl")
    rur = {k: r["candidates"] for k, r in pools.items() if k.startswith(split + ":")}
    keys = {c.key for c in chats}
    if any(set(rows) != keys for rows in (present, reranker, rur)):
        raise ValueError(f"Incomplete additional predictions for {split}")
    extra = build_extra(chats, owners, spans, {k: r["p_has_price"] for k, r in present.items()},
                        reranker, rur)
    if skip_verifier:
        extra = extra[:, 2:]
    if role_logits is not None:
        logits = np.array([role_logits[c.key] for c in chats])
        extra = np.column_stack([extra, logits[owners]])
    return chats, np.hstack([X, extra]), y, owners, spans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--source", type=Path, default=Path("artifacts"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=["baseline", "extended", "repeat", "roles", "extended-roles"], default="extended")
    args = parser.parse_args()
    source = args.source / ("repeat_generation" if args.variant == "repeat" else "llm_stack")
    lexical = joblib.load(source / "lexical.joblib")

    role_logits = None
    if args.variant in ("roles", "extended-roles"):
        from src.holdout_experiment import load_holdout
        from src.jobs.extended.roles import role_scores

        train, val_chats = load_holdout(args.data)
        chats = val_chats + load_split(args.data, "test")
        role_logits = dict(zip((c.key for c in chats), role_scores(train, chats), strict=True))

    def load(split):
        return features(split, args.data, args.source, source, lexical, args.variant == "baseline",
                        role_logits=role_logits, skip_verifier=args.variant == "roles")

    val = load("val")
    metrics, cutoffs = stack.evaluate_variant(val, "shrink")
    print(json.dumps(metrics), flush=True)
    models = stack.fit_models(val[1], val[2])
    chats, X, _, owners, spans = load("test")
    pools = stack.to_pools(range(len(chats)), owners, spans, stack.predict_models(models, X))
    answers = [choose(c, p, cutoffs) for c, p in zip(chats, pools, strict=True)]
    write_submission(args.output / "answer.csv", chats, answers, exact_buyer=True)
    report = {"variant": args.variant, "val": metrics, "thresholds": cutoffs}
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
