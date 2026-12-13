"""Reproduce the enhanced bge-m3, Qwen and T-lite submission."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from submission.common import ROOT, load_evaluation_data, parser_for
from src.launch import runtime_environment

MODELS = ("qwen", "tlite")
FINAL = Path("stack_qwen_tlite/enhanced.joblib")
FEATURE_FILES = (
    "bge/fit.json", "bge/held.jsonl", "bge/test.jsonl", "bge/val_raw.jsonl", "bge/test_raw.jsonl",
    "qwen/val_generated.jsonl", "qwen/test_generated.jsonl", "qwen/val_scores.jsonl", "qwen/test_scores.jsonl",
    "tlite/val_generated.jsonl", "tlite/test_generated.jsonl",
)


def run_job(module, env, *args):
    subprocess.run(
        [sys.executable, "-u", "-m", f"src.jobs.llm_ensemble.{module}", *args],
        cwd=ROOT, env=env, check=True,
    )


def copy_features(source, work):
    for relative in FEATURE_FILES:
        destination = work / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, destination)


def export(source, work, output, *, evaluated=False):
    import joblib
    from src.jobs.llm_ensemble import stack
    from src.postprocess import choose
    from src.validation import write_submission

    stack.OUT = work
    lexical = joblib.load(source / "lexical.joblib")
    saved = joblib.load(source / FINAL)
    val, test = load_evaluation_data()
    if evaluated:
        metrics = json.loads((work / FINAL.parent / "metrics.json").read_text())["enhanced"]["scores"]
    else:
        data = stack.load_features("val", MODELS, True, lexical.predict(val))
        metrics, _ = stack.evaluate_variant(data, "shrink")
    chats, features, _, owners, spans = stack.load_features("test", MODELS, True, lexical.predict(test))
    if chats != test:
        raise ValueError("Prediction rows differ from test.csv")
    probabilities = stack.predict_models(saved["models"], features)
    pools = stack.to_pools(list(range(len(test))), owners, spans, probabilities)
    answers = [choose(chat, pool, saved["thresholds"]) for chat, pool in zip(test, pools, strict=True)]
    write_submission(output / "answer.csv", test, answers, exact_buyer=True)
    print(json.dumps(metrics, indent=2), flush=True)


def main():
    parser = parser_for(__doc__, ROOT / "artifacts/llm_stack")
    parser.add_argument("--mode", choices=("train", "weights", "cached"), default="train")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if args.mode != "train" and output == source:
        parser.error("Choose an output directory different from --source")

    env = runtime_environment()
    # Cache pretrained models outside the export directory.
    if "HF_HOME" not in os.environ:
        env.pop("HF_HOME", None)
    with TemporaryDirectory(prefix="avito-submission-") as temp:
        work = Path(temp)
        env["AVITO_STACK_DIR"] = str(work)
        if args.mode == "train":
            sequence = "bge_check,qwen_check,tlite_check,bge,qwen,tlite,qscore_full,stack_full"
            run_job("run", env, "--stages", sequence)
            export(work, work, output, evaluated=True)
        elif args.mode == "weights":
            for task in ("bge", "qwen:generate", "tlite:generate", "qwen:score"):
                run_job("infer", env, task, str(source))
            export(source, work, output)
        else:
            copy_features(source, work)
            export(source, work, output)


if __name__ == "__main__":
    main()
