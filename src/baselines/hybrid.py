import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

from src.baselines.tfidf import classifier
from src.models.ranker import contextual_features, CATEGORICAL


def dialogue(chat):
    return chat.vertical + " " + " ".join(
        ("SELLER " if m.seller else "BUYER ") + m.text for m in chat.messages
    )


def frame(chats):
    rows, groups = [], []
    for chat in chats:
        features, spans = contextual_features(chat, expanded=True)
        selected = [(f, s) for f, s in zip(features, spans) if s != "NONE"]
        rows.extend(f for f, _ in selected)
        groups.append([s for _, s in selected])
    return pd.DataFrame(rows), groups


def predict_variants(train, val, lexical, threads):
    x, groups = frame(train)
    labels = [span == chat.target for chat, spans in zip(train, groups) for span in spans]
    model = CatBoostClassifier(iterations=600, depth=6, learning_rate=0.06,
                               random_seed=42, thread_count=threads,
                               allow_writing_files=False, verbose=False)
    model.fit(x, labels, cat_features=CATEGORICAL)
    x_val, groups = frame(val)
    probabilities = model.predict_proba(x_val.reindex(columns=x.columns))[:, 1]
    presence = classifier().fit([dialogue(c) for c in train], [c.target != "NONE" for c in train])
    answerable = presence.predict_proba([dialogue(c) for c in val])[:, 1]
    variants = {name: [] for name in ("catboost", "blend", "blend_presence", "blend_margin")}
    offset = 0
    for index, spans in enumerate(groups):
        tree = {}
        for span, probability in zip(spans, probabilities[offset:offset + len(spans)]):
            tree[span] = max(tree.get(span, 0), float(probability))
        offset += len(spans)
        blend = {s: (tree.get(s, 0) + lexical[index].get(s, 0)) / 2
                 for s in tree.keys() | lexical[index].keys()}
        verified = {s: p * answerable[index] for s, p in blend.items()}
        ordered = sorted(verified.values(), reverse=True)
        ambiguity = ordered[1] / max(ordered[0], 1e-9) if len(ordered) > 1 else 0
        margin = {s: p * (1 - 0.2 * ambiguity) for s, p in verified.items()}
        for name, pool in zip(variants, (tree, blend, verified, margin)):
            variants[name].append(pool)
    return variants
