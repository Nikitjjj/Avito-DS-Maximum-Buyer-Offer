from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

from src.data import NONE, VERTICALS, load_split
from src.postprocess import Guard, clean_span


@contextmanager
def atomic_file(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent,
                                     delete=False) as handle:
        staging = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)


def atomic_json(path, value):
    with atomic_file(path) as output:
        json.dump(value, output, ensure_ascii=False, allow_nan=False, indent=2)
        output.write("\n")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def distribution(pool):
    if NONE not in pool:
        raise ValueError("NONE absent from distribution")
    for value in pool.values():
        _finite(value, probability=True)
    total = math.fsum(pool.values())
    if total <= 0:
        raise ValueError("probability mass must be positive")
    return {span: float(prob / total) for span, prob in pool.items()}


def log_probability(probability):
    return math.log(max(probability, 1e-38))


def entropy(pool):
    return -math.fsum(prob * log_probability(prob) for prob in pool.values())


def write_stage_rows(path, chats, pools, folds):
    with atomic_file(path) as output:
        for chat, pool, fold in zip(chats, pools, folds, strict=True):
            pool = distribution(pool)
            none = pool[NONE]
            row = {
                "key": chat.key, "chat_id": chat.chat_id, "fold": fold,
                "candidates": [
                    {"span": span, "prob": prob, "logit": log_probability(prob)}
                    for span, prob in sorted(pool.items(), key=lambda x: (-x[1], x[0])) if span != NONE
                ],
                "none_prob": none, "none_logit": log_probability(none), "entropy": entropy(pool),
            }
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def read_stage_rows(path, chats, folds):
    expected = {chat.key: (chat, fold) for chat, fold in zip(chats, folds, strict=True)}
    rows = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            key = row.get("key")
            if key not in expected or key in rows:
                raise ValueError(f"{path}: invalid or duplicate row key {key!r}")
            chat, fold = expected[key]
            if not isinstance(row.get("chat_id"), str) or row["chat_id"] != chat.chat_id:
                raise ValueError(f"{path}: chat_id differs for {key}")
            if type(row.get("fold")) is not int or row["fold"] != fold:
                raise ValueError(f"{path}: fold differs for {key}")
            candidates = row.get("candidates")
            if not isinstance(candidates, list):
                raise ValueError(f"{path}: invalid candidates")
            _finite(row.get("none_prob"), probability=True)
            _finite(row.get("none_logit"))
            _finite(row.get("entropy"))
            pool = {NONE: row["none_prob"]}
            if not math.isclose(row["none_logit"], log_probability(pool[NONE]), abs_tol=1e-6):
                raise ValueError(f"{path}: inconsistent NONE logit")
            for candidate in candidates:
                span = candidate.get("span")
                if (not isinstance(span, str) or not span or span in pool or clean_span(span, Guard()) != span
                        or not any(span in text for text in chat.buyers)):
                    raise ValueError(f"{path}: invalid buyer span for {key}: {span!r}")
                _finite(candidate.get("prob"), probability=True)
                _finite(candidate.get("logit"))
                pool[span] = candidate["prob"]
                if not math.isclose(candidate["logit"], log_probability(pool[span]), abs_tol=1e-6):
                    raise ValueError(f"{path}: inconsistent span logit")
            if not math.isclose(math.fsum(pool.values()), 1., abs_tol=1e-6):
                raise ValueError(f"{path}: probabilities must sum to 1")
            if not math.isclose(row["entropy"], entropy(pool), abs_tol=1e-6):
                raise ValueError(f"{path}: inconsistent entropy")
            rows[key] = pool
    if rows.keys() != expected.keys():
        raise ValueError(f"{path}: expected {len(expected)} rows, found {len(rows)}")
    return [rows[chat.key] for chat in chats]


def save_fold_predictions(directory, partitions):
    """Publish each partition atomically and verify it before committing the fold."""
    files, rows = {}, {}
    for name, chats, pools, folds in partitions:
        path = directory / name
        write_stage_rows(path, chats, pools, folds)
        read_stage_rows(path, chats, folds)
        files[name] = digest(path)
        rows[name] = len(chats)
    return {"files": files, "rows": rows}


METRIC_FIELDS = (*[f"F1_{v}" for v in VERTICALS], "Macro-F1")


def verify_stage_artifacts(run_name: str, root: Path = Path("artifacts"), data: Path = Path("data"),
                           *, chats=None, test=None, folds=None, signature=None):
    directory = root / run_name
    if chats is None:
        import pandas as pd
        chats = load_split(data, "train") + load_split(data, "val")
        test = load_split(data, "test")
        folds = pd.read_parquet(root / "folds.parquet").set_index("key").loc[[c.key for c in chats], "fold"].tolist()
    status = read_json(directory / "status.json")
    if status.get("status") != "OK" or (signature is not None and status.get("signature") != signature):
        raise ValueError(f"{directory}: status or signature mismatch")
    for filename, expected, row_folds in (("oof.jsonl", chats, folds), ("test.jsonl", test, [-1] * len(test))):
        info = status["files"][filename]
        if info["rows"] != len(expected) or info["sha256"] != digest(directory / filename):
            raise ValueError(f"{directory}: checksum or count mismatch for {filename}")
        read_stage_rows(directory / filename, expected, row_folds)
    metrics = read_json(directory / "metrics.json")
    for view in ("oof", "val"):
        for name in METRIC_FIELDS:
            _finite(metrics[view].get(name), probability=True)
    for name in ("train_seconds", "inference_seconds", "peak_vram_mib"):
        value = metrics.get(name)
        _finite(value)
        if value < 0:
            raise ValueError(f"{directory}: {name} must be nonnegative")
    per_fold = metrics.get("nested_thresholds")
    if not isinstance(per_fold, dict) or set(per_fold) != {str(fold) for fold in folds}:
        raise ValueError(f"{directory}: missing nested thresholds")
    for thresholds in per_fold.values():
        if set(thresholds) != set(VERTICALS):
            raise ValueError(f"{directory}: invalid vertical thresholds")
        for value in thresholds.values():
            _finite(value, probability=True)
    return metrics


def read_json(path):
    def invalid(constant):
        raise ValueError(f"{path}: invalid constant {constant}")

    with path.open(encoding="utf-8") as file:
        value = json.load(file, parse_constant=invalid)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def _finite(value, *, probability=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("non-finite or missing numeric field")
    if probability and not 0 <= value <= 1:
        raise ValueError("probability outside [0, 1]")
