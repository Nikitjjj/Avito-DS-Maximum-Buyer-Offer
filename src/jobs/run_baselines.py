"""Run the CPU baseline ladder without modifying other experiment artifacts."""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.baselines import last_price, max_price, context_rules
from src.baselines.tfidf import TfidfRanker
from src.baselines.hybrid import predict_variants
from src.data import load_split, text_folds, VERTICALS
from src.metrics import scores

RULES = {"last_price": last_price, "max_price": max_price, "context_rules": context_rules}
HYBRIDS = ("catboost", "blend", "blend_presence", "blend_margin")


def calibrate(chats, pools):
    """Cross-fit thresholds on val; each scored group is excluded from tuning."""
    best = [max(pool.items(), key=lambda item: item[1]) if pool else ("NONE", 0)
            for pool in pools]
    predictions = ["NONE"] * len(chats)
    thresholds = []
    for calibration, held in text_folds(chats, seed=42):
        fold = {}
        for vertical in VERTICALS:
            indices = [i for i in calibration if chats[i].vertical == vertical]
            def quality(threshold):
                predicted = [best[i][0] if best[i][1] >= threshold else "NONE" for i in indices]
                from src.metrics import counts
                return counts([chats[i].target for i in indices], predicted).f1
            threshold = max(np.linspace(0, 1, 201), key=lambda t: (quality(t), -abs(t - 0.45)))
            fold[vertical] = float(threshold)
            for i in held:
                if chats[i].vertical == vertical and best[i][1] >= threshold:
                    predictions[i] = best[i][0]
        thresholds.append(fold)
    return predictions, thresholds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/baselines"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--method", choices=(*RULES, "tfidf", *HYBRIDS), action="append",
                        help="Run a selected method. Repeat to select several; default: all.")
    args = parser.parse_args()
    selected = set(args.method or (*RULES, "tfidf", *HYBRIDS))
    args.output.mkdir(parents=True, exist_ok=False)
    val = load_split(args.data, "val")
    results = []

    def record(name, predictions, elapsed, thresholds=None):
        result = {"method": name, **scores([c.target for c in val], predictions,
                                          [c.vertical for c in val]), "seconds": elapsed}
        results.append(result)
        with (args.output / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["key", "chat_id", "vertical", "target", "prediction"])
            writer.writerows((c.key, c.chat_id, c.vertical, c.target, p) for c, p in zip(val, predictions))
        if thresholds is not None:
            (args.output / f"{name}_thresholds.json").write_text(json.dumps(thresholds, indent=2))
        with (args.output / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result))
            writer.writeheader()
            writer.writerows(results)
        print(result, flush=True)

    with threadpool_limits(limits=args.threads):
        for name, method in RULES.items():
            if name in selected:
                start = time.monotonic()
                predictions = method.predict(val)
                record(name, predictions, time.monotonic() - start)
        if selected <= RULES.keys():
            return
        fingerprints = {chat.fingerprint for chat in val}
        train = [chat for chat in load_split(args.data, "train") if chat.fingerprint not in fingerprints]
        start = time.monotonic()
        lexical = TfidfRanker().fit(train).predict(val)
        if "tfidf" in selected:
            predictions, thresholds = calibrate(val, lexical)
            record("tfidf", predictions, time.monotonic() - start, thresholds)
        if selected.intersection(HYBRIDS):
            start = time.monotonic()
            variants = predict_variants(train, val, lexical, args.threads)
            shared_seconds = time.monotonic() - start
            for name, pools in variants.items():
                if name in selected:
                    predictions, thresholds = calibrate(val, pools)
                    record(name, predictions, shared_seconds, thresholds)


if __name__ == "__main__":
    main()
