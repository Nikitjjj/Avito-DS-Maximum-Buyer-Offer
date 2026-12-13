"""Shared input validation and CSV export."""

from argparse import ArgumentParser
import json
from pathlib import Path
import pickle
import re

from src.data import VERTICALS, load_split
from src.ensemble import blend
from src.launch import ROOT
from src.metrics import scores
from src.postprocess import choose
from src.validation import write_submission


def parser_for(description, source):
    parser = ArgumentParser(description=description)
    parser.add_argument("--source", type=Path, default=source, help="Directory with saved model artifacts")
    parser.add_argument("--output", type=Path, default=Path.cwd(), help="Directory for answer.csv")
    return parser


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class ArtifactReader(pickle.Unpickler):
    """Read datasets and matrices saved before the fold modules were renamed."""

    def find_class(self, module, name):
        legacy = re.fullmatch(r"src\.cp\d+_(data|stacking)", module)
        if legacy:
            modules = {"data": "src.nested_folds", "stacking": "src.candidate_stacking"}
            module = modules[legacy[1]]
        return super().find_class(module, name)


def load_artifact(path):
    with path.open("rb") as stream:
        return ArtifactReader(stream).load()


def load_evaluation_data():
    return tuple(load_split(ROOT / "data", split) for split in ("val", "test"))


def evaluate_fold(chats, pools, cutoffs, predictions):
    for chat, pool in zip(chats, pools, strict=True):
        if chat.key in predictions:
            raise ValueError(f"Repeated validation row: {chat.key}")
        predictions[chat.key] = choose(chat, pool, cutoffs)


def export_folds(output, val, test, predictions, test_pools, thresholds):
    if set(predictions) != {chat.key for chat in val}:
        raise ValueError("Validation predictions are incomplete")
    cutoffs = {v: sum(t[v] for t in thresholds) / len(thresholds) for v in VERTICALS}
    pools = blend(test_pools, [1 / len(test_pools)] * len(test_pools))
    answers = [choose(c, p, cutoffs) for c, p in zip(test, pools, strict=True)]
    metrics = scores([c.target for c in val], [predictions[c.key] for c in val], [c.vertical for c in val])
    write_submission(output / "answer.csv", test, answers, exact_buyer=True)
    print(json.dumps(metrics, indent=2), flush=True)
