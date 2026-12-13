from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from src.artifacts import log_experiment, read_pools, score_chats, seed_all
from src.data import NONE, VERTICALS, load_split
from src.ensemble import blend, evaluate
from src.metrics import error_type
from src.postprocess import Guard, apply_guard, choose
from src.validation import diagnostic_rows, diagnostics_markdown, write_submission


GUARD_TRIALS = {
    "raw": Guard(False, False, False, False, False),
    "substring": Guard(True, False, False, False, False),
    "space": Guard(True, False, True, False, False),
    "space_question": Guard(True, False, True, True, False),
    "clean": Guard(),
    "repair": Guard(repair=True),
    "amounts": Guard(candidate_shape=True),
}


def markdown_text(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ↵ ").replace("\r", "")[:220]


def error_report(chats, predictions, probabilities, name, stage) -> str:
    lines = [f"# Ошибки {name} · {stage}", "",
             "В каждой вертикали показано до 30 ошибок по убыванию уверенности лучшего непустого кандидата.", ""]
    for vertical in VERTICALS:
        errors = []
        for chat, prediction, probability in zip(chats, predictions, probabilities, strict=True):
            if chat.vertical == vertical and chat.target != prediction:
                category = error_type(chat.target, prediction, chat.buyers)
                errors.append((probability, chat, prediction, category))
        counts = Counter(entry[3] for entry in errors)
        lines.extend([f"## {vertical}", "",
                      ", ".join(f"{category} – {count}" for category, count in sorted(counts.items())), "",
                      "| chat_id | Класс | Эталон | Ответ | Уверенность | Реплика покупателя |",
                      "|---|---|---|---|---:|---|"])
        for probability, chat, prediction, category in sorted(errors, key=lambda error: -error[0])[:30]:
            evidence = next((turn for turn in chat.buyers
                             if (chat.target != NONE and chat.target in turn)
                             or (prediction != NONE and prediction in turn)), chat.buyers[-1] if chat.buyers else "")
            context = markdown_text(evidence)
            lines.append(f"| {chat.chat_id} | {category} | {markdown_text(chat.target)} | "
                         f"{markdown_text(prediction)} | {probability:.4f} | {context} |")
        lines.append("")
    return "\n".join(lines)


def processed(chats, pools, policy: Guard):
    return [apply_guard(chat, pool, policy) for chat, pool in zip(chats, pools, strict=True)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--reports", type=Path, default=Path("artifacts/evaluation"))
    parser.add_argument("--stage", choices=("val", "oof"), default="val")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--ablate", nargs="*", default=[])
    parser.add_argument("--guard-from", action="append", default=[], metavar="MODEL=HOLDOUT_MODEL")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or not set(args.ablate) <= set(args.models):
        parser.error("models must be unique; --ablate must be a subset")
    if args.stage == "oof" and args.ablate:
        parser.error("select the guard rules using the holdout stage")
    seed_all(args.seed)
    args.reports.mkdir(parents=True, exist_ok=True)
    train, val, test = (load_split(args.data, split) for split in ("train", "val", "test"))
    labeled = val if args.stage == "val" else train + val
    test_source = "test_holdout.jsonl" if args.stage == "val" else "test_cv.jsonl"
    guard_path = args.artifacts / "guard_policies.json"
    saved_policies = json.loads(guard_path.read_text()) if guard_path.exists() else {}
    aliases = {}
    for entry in args.guard_from:
        model, separator, holdout = entry.partition("=")
        if not separator or model not in args.models or holdout not in saved_policies:
            parser.error("--guard-from needs an evaluated model and a saved holdout policy")
        aliases[model] = holdout
    models = []
    test_models = []
    policies = {}
    comparisons = {}
    ablations = []
    diagnostic = {
        "train (gold)": diagnostic_rows(train, [chat.target for chat in train]),
        "val (gold)": diagnostic_rows(val, [chat.target for chat in val]),
    }
    experiment_path = args.reports / "experiments.csv"
    if args.stage == "val":
        train_fingerprints = {chat.fingerprint for chat in train}
        slice_indices = [i for i, chat in enumerate(labeled) if chat.fingerprint not in train_fingerprints]
        slice_name = "val_fresh_text"
    else:
        slice_indices = list(range(len(train), len(labeled)))
        slice_name = "oof_val_slice"

    def timings(names: list[str]) -> tuple[float, float]:
        train_s = inference_s = 0.0
        for name in names:
            directory = args.artifacts / name
            manifests = ([directory / "holdout/run.json"] if args.stage == "val"
                         else sorted(directory.glob("fold_*/run.json")))
            for manifest in manifests:
                if manifest.is_file():
                    metadata = json.loads(manifest.read_text(encoding="utf-8"))
                    train_s += metadata["train_s"]
                    inference_s += metadata["inference_s"]
        return train_s, inference_s

    def record(name, settings, outcome, test_sets):
        metrics, preds, confidence, weights, cutoffs = outcome
        merged_test = blend(test_sets, weights)
        test_pred = [choose(chat, pool, cutoffs) for chat, pool in zip(test, merged_test, strict=True)]
        with TemporaryDirectory() as temp:
            write_submission(Path(temp) / "answer.csv", test, test_pred)
        diagnostic[f"{name} · {args.stage}"] = diagnostic_rows(labeled, preds)
        diagnostic[f"{name} · test"] = diagnostic_rows(test, test_pred)
        train_s, inference_s = timings(args.models if name == "ensemble" else [name])
        log_experiment(experiment_path, name, settings, f"{args.stage}_crossfit", metrics,
                       train_s=train_s, inference_s=inference_s, cutoffs=cutoffs, weights=weights)
        slice_score = score_chats([labeled[i] for i in slice_indices], [preds[i] for i in slice_indices])
        log_experiment(experiment_path, name, settings, slice_name, slice_score,
                       cutoffs=cutoffs, weights=weights)
        comparisons[name] = outcome

    for model in args.models:
        root = args.artifacts / model
        raw = read_pools(root / f"{args.stage}.jsonl", labeled)
        policy = Guard(**saved_policies.get(aliases.get(model, model), asdict(Guard())))
        if model in args.ablate:
            trials = {}
            for label, variant in GUARD_TRIALS.items():
                pools = processed(labeled, raw, variant)
                result = evaluate(labeled, [pools], args.seed)
                trials[label] = result[0]["Macro-F1"]
                log_experiment(experiment_path, model, label, "val_ablation_crossfit", result[0],
                               cutoffs=result[4], weights=result[3])
                ablations.append({"model": model, "policy": label, "macro_f1": trials[label]})
            winner = max(trials, key=lambda key: (trials[key], key in ("substring", "space", "space_question", "clean")))
            policy = GUARD_TRIALS[winner]
            saved_policies[model] = asdict(policy)
        policies[model] = policy
        pools = processed(labeled, raw, policy)
        test_pools = processed(test, read_pools(root / test_source, test), policy)
        models.append(pools)
        test_models.append(test_pools)
        record(model, json.dumps(asdict(policy)), evaluate(labeled, [pools], args.seed), [test_pools])

    if args.ablate:
        guard_path.write_text(json.dumps(saved_policies, indent=2) + "\n")
        file = args.reports / "guard_ablations.csv"
        with file.open("a", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=["model", "policy", "macro_f1"])
            if output.tell() == 0:
                writer.writeheader()
            writer.writerows(ablations)
    if len(models) > 1:
        record("ensemble", "+".join(args.models), evaluate(labeled, models, args.seed), test_models)
    winner = max(comparisons, key=lambda name: comparisons[name][0]["Macro-F1"])
    selection = {"stage": args.stage, "winner": winner}
    metrics, predictions, probability, weights, cutoffs = comparisons[winner]
    names = args.models if winner == "ensemble" else [winner]
    active = [(name, weight) for name, weight in zip(names, weights, strict=True) if weight > 1e-10]
    weight_sum = sum(weight for _, weight in active)
    selection.update({
        "models": [name for name, _ in active],
        "weights": [weight / weight_sum for _, weight in active],
        "thresholds": {key: value if value != float("inf") else 1.0 for key, value in cutoffs.items()},
        "guards": {name: asdict(policies[name]) for name, _ in active},
        "test_artifact": test_source, "crossfit_scores": metrics,
    })
    (args.artifacts / f"selection_{args.stage}.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.reports / f"diagnostics_{args.stage}.md").write_text(diagnostics_markdown(diagnostic), encoding="utf-8")
    (args.reports / f"error_analysis_{args.stage}.md").write_text(
        error_report(labeled, predictions, probability, winner, args.stage), encoding="utf-8"
    )
    if args.stage == "val":
        (args.reports / "error_analysis.md").write_text(
            error_report(labeled, predictions, probability, winner, args.stage), encoding="utf-8"
        )
    for name, (result, _, _, _, _) in comparisons.items():
        print(name, json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
