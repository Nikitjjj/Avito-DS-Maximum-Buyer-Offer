from __future__ import annotations

from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.special import softmax
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from src.artifacts import Pool, top_pool
from src.data import Chat
from src.models.ranker import CATEGORICAL, contextual_features


class SparseRanker:
    def __init__(self, settings: dict, checkpoint: Path | None = None):
        self.settings = settings
        self.vectorizer = FeatureHasher(n_features=2**18, alternate_sign=False, dtype=np.float32)
        self.model = (joblib.load(checkpoint / "model.joblib") if checkpoint else
                      LogisticRegression(C=settings["regularization"], max_iter=180, tol=0.0003))

    def _rows(self, chats: list[Chat]):
        for chat in chats:
            features, spans = contextual_features(chat)
            for row, span in zip(features, spans, strict=True):
                vertical = row.pop("vertical")
                label = row["is_none"]
                vector = {f"vertical={vertical}": 1.0, f"bias#{label}": 1.0}
                for key, value in row.items():
                    if key in CATEGORICAL:
                        keys = [f"{key}={value}"]
                        if key == "shape":
                            keys.extend(f"shape_has={char}" for char in set(value))
                    else:
                        bucket = min(12, int(np.log2(1 + abs(value)) * 2)) if abs(value) > 2 else round(value, 1)
                        keys = [f"{key}[{bucket}]"]
                        if abs(value) > 2:
                            vector[f"{key}.log#{label}"] = np.log1p(abs(value))
                    for item in keys:
                        vector[f"{item}#{label}"] = 1.0
                        vector[f"{vertical}:{item}#{label}"] = 1.0
                for a, b in (("shape", "prev_word"), ("shape", "next_word"), ("prev_word", "next_word"),
                             ("turn_budget", "prev_word"), ("next_range", "prev_word")):
                    if a in row and b in row:
                        vector[f"{a}+{b}={row[a]}:{row[b]}"] = 1.0
                yield vector, span

    def _prepare(self, chats: list[Chat]):
        spans: list[str] = []

        def trace():
            for vector, span in self._rows(chats):
                spans.append(span)
                yield vector

        matrix = self.vectorizer.transform(trace())
        starts = [i for i, span in enumerate(spans) if span == "NONE"]
        return matrix, spans, list(zip(starts, starts[1:] + [len(spans)]))

    def fit(self, chats: list[Chat], seed: int, benchmark: int | None = None) -> None:
        features, spans, groups = self._prepare(chats)
        labels = np.zeros(len(spans), dtype=np.int8)
        weights = np.empty(len(spans), dtype=np.float32)
        for chat, (start, end) in zip(chats, groups, strict=True):
            counts = Counter(spans[start:end])
            for i in range(start, end):
                labels[i] = spans[i] == chat.target
                weights[i] = 1 / counts[spans[i]]
        with threadpool_limits(limits=4):
            self.model.fit(features, labels, sample_weight=weights)

    def predict(self, chats: list[Chat]) -> list[Pool]:
        features, spans, groups = self._prepare(chats)
        logits = self.model.decision_function(features)
        output = []
        for start, end in groups:
            best = {}
            for spin, logit in zip(spans[start:end], logits[start:end], strict=True):
                best[spin] = max(best.get(spin, -np.inf), logit)
            probability = softmax(np.asarray(list(best.values())))
            output.append(top_pool(dict(zip(best, map(float, probability), strict=True)), self.settings["top_k"]))
        return output

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, directory / "model.joblib")
