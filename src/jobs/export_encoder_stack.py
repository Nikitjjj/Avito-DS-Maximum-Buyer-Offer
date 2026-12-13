from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from src.contracts import METRIC_FIELDS, atomic_file, read_json, read_stage_rows, verify_stage_artifacts
from src.data import NONE, VERTICALS
from src.metrics import error_type
from src.postprocess import choose
from src.validation import diagnostics_markdown, validate_submission, write_submission

def write_text(path, content):
    with atomic_file(path) as output:
        output.write(content)


def stage_table(stages):
    columns = ("Goods", "Transport", "Realty", "Services", "Macro-F1")
    fields = ("Этап", "Модель", "Статус", *(f"OOF {v}" for v in columns), *(f"val {v}" for v in columns),
              "Δ OOF к 0,8767", "Обучение, с", "Инференс, с", "VRAM, МиБ")
    rows = ["| " + " | ".join(fields) + " |", "| " + " | ".join(["---"] * len(fields)) + " |"]
    for name, item in stages.items():
        metrics = item.get("metrics")
        row = [item["phase"], name, item["status"]]
        if metrics is not None:
            row += [f"{metrics[view][field]:.4f}" for view in ("oof", "val") for field in METRIC_FIELDS]
            row += [f"{metrics['oof']['Macro-F1'] - .8767:+.4f}", f"{metrics['train_seconds']:.1f}",
                    f"{metrics['inference_seconds']:.1f}", str(metrics["peak_vram_mib"])]
        else:
            row += ["–"] * (len(fields) - len(row))
        rows.append("| " + " | ".join(row) + " |")
    return "\n".join(rows)


def error_report(chats, predictions):
    counts = {v: Counter() for v in VERTICALS}
    examples = {v: [] for v in VERTICALS}
    for chat, prediction in zip(chats, predictions, strict=True):
        category = error_type(chat.target, prediction, chat.buyers)
        counts[chat.vertical][category] += 1
        if category != "correct" and len(examples[chat.vertical]) < 20:
            examples[chat.vertical].append(
                f"- {chat.key}, `{chat.chat_id}`, {category}, эталон `{chat.target!r}`, прогноз `{prediction!r}`"
            )
    names = ("correct", "false_positive", "false_negative", "boundary", "lower_price", "wrong_span")
    rows = ["# nested stacking · ошибки OOF", "", "| Вертикаль | " + " | ".join(names) + " |", "|---|---:|---:|---:|---:|---:|---:|"]
    for vertical, values in counts.items():
        rows.append(f"| {vertical} | " + " | ".join(str(values[name]) for name in names) + " |")
    for vertical, items in examples.items():
        rows.extend(["", f"## {vertical}", "", *items])
    return "\n".join(rows) + "\n"


def finalize(pipeline, predictions, outcomes, metrics):
    from src.nested_stacking import parallel_diagnostics

    context = pipeline.context
    submission = pipeline.root / "answer_encoder_stack.csv"
    write_submission(submission, context.test, outcomes, exact_buyer=True)
    rows = validate_submission(submission, context.test, exact_buyer=True)
    if len(rows) != len(context.test):
        raise ValueError("submission validation returned an incorrect row count")
    diagnostic = parallel_diagnostics(context.chats, predictions, context.test, outcomes)
    macro = metrics["oof"]["Macro-F1"]
    val_macro = metrics["val"]["Macro-F1"]
    replacement = not pipeline.smoke and macro > pipeline.cfg["baseline"]
    root_action = "обновлён" if replacement else "сохранён результат baseline"
    if pipeline.smoke:
        root_action = "изолированный артефакт smoke"
    report = (
        "# nested stacking · валидация CSV\n\n"
        f"- Артефакт: `{submission}`.\n"
        f"- Валидных строк: {len(rows)}. Проверены точные `chat_id`, границы спанов и чтение csv.reader/pandas.\n"
        f"- Macro-F1: OOF {macro:.6f}, исходный val {val_macro:.6f}.\n"
        f"- Корневой CSV: {root_action}. Порог обновления {pipeline.cfg['baseline']:.4f}.\n"
        "- Отправок на платформу: 0.\n\n"
        "## Распределения\n\n" + diagnostics_markdown(diagnostic)
    )
    write_text(pipeline.reports / "submission.md", report)
    write_text(pipeline.reports / "error_analysis_oof.md", error_report(context.chats, predictions))
    stage_notes = [
        f"- `{name}` · {stage['status']} · {str(stage['reason']).splitlines()[0]}"
        for name, stage in pipeline.stages.items() if "reason" in stage
    ]
    deferred = [name for name in pipeline.cfg.get("deferred_models", {}) if name not in pipeline.cfg.get("models", {})]
    plan_note = "Отложены " + ", ".join(f"`{name}`" for name in deferred) + ".\n" if deferred else ""
    summary = f"""# nested stacking

{stage_table(pipeline.stages)}

OOF {macro:.6f}, исходный val {val_macro:.6f}. Обработано {len(context.chats)} размеченных диалогов по {context.count} внешним фолдам. CSV содержит {len(rows)} строк.

Для обучения мета-моделей базовые прогнозы построены на внутренних разбиениях, исключающих внешний фолд. Температуры, веса и пороги подбираются отдельно внутри каждого внешнего фолда. Вероятности и пороги для test усредняются по внешним фолдам.

{plan_note}{chr(10).join(stage_notes)}

```bash
uv sync --locked --extra gpu --extra stacking
source .venv/bin/activate
pytest -q
python -m experiments.ensembles encoder_stack --vram-check
python -m experiments.ensembles encoder_stack --smoke-test
python -m experiments.ensembles encoder_stack --resume
```

[Эксперименты](experiments.csv) · [Проверка CSV](submission.md)
"""
    write_text(pipeline.reports / "summary.md", summary)
    if replacement:
        write_submission(Path("answer.csv"), context.test, outcomes, exact_buyer=True)
    return {"csv_rows": len(rows), "root_answer_replaced": replacement, "output": str(submission)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--include-deferred", action="store_true")
    args = parser.parse_args()
    import yaml
    from src.jobs.run_nested_stacking import preflight_path, selected_config
    from src.nested_folds import create_dataset
    from types import SimpleNamespace

    cfg = selected_config(yaml.safe_load(Path("src/configs/encoder_stack.yaml").read_text(encoding="utf-8")), args.include_deferred)
    root = preflight_path(cfg, "smoke_test") if args.smoke_test else Path("artifacts")
    reports = root / "reports" if args.smoke_test else Path(cfg.get("reports_dir", "reports"))
    ctx = create_dataset(root, Path("data"), smoke=args.smoke_test, seed=cfg["seed"])
    metrics = verify_stage_artifacts("encoder_blend", root, chats=ctx.chats, test=ctx.test, folds=ctx.folds)
    oof = read_stage_rows(root / "encoder_blend" / "oof.jsonl", ctx.chats, ctx.folds)
    test = read_stage_rows(root / "encoder_blend" / "test.jsonl", ctx.test, [-1] * len(ctx.test))
    cuts = metrics["nested_thresholds"]
    average = {v: sum(t[v] for t in cuts.values()) / len(cuts) for v in VERTICALS}
    predictions = [choose(c, p, cuts[str(f)]) for c, p, f in zip(ctx.chats, oof, ctx.folds, strict=True)]
    outcomes = [choose(c, p, average) for c, p in zip(ctx.test, test, strict=True)]
    finalize(SimpleNamespace(root=root, reports=reports, cfg=cfg, context=ctx, smoke=args.smoke_test,
                             stages=read_json(reports / "pipeline_status.json")["stages"]), predictions, outcomes, metrics)


if __name__ == "__main__":
    main()
