"""Train sliding-window ruRoBERTa and stack only its two selected nested stacking peers."""
from __future__ import annotations

import argparse
import fcntl
import signal
import tempfile
from pathlib import Path
from time import monotonic

import numpy as np
import yaml

from src.jobs.run_nested_stacking import log, signature
from src.clean_blend import META_MODELS, apply_clean_blend, deployment_model, tune_clean_blend
from src.clean_features import pragmatic_flags
from src.contracts import (
    atomic_file, atomic_json, digest, read_json, read_stage_rows, save_fold_predictions, verify_stage_artifacts,
)
from src.nested_folds import Dataset, Scenario, create_dataset, stratified_sample
from src.candidate_features import feature_map
from src.nested_stacking import Pipeline, PipelineStopped, atomic_pickle, reproducibility_hash, store_stage, verify_job
from src.worker_process import JobError, run_subprocess
from src.candidate_stacking import candidate_matrix
from src.data import NONE, VERTICALS
from src.ensemble import blend
from src.postprocess import choose, thresholds
from src.validation import validate_submission, write_submission

ARTIFACTS = Path("artifacts")
CONFIG = Path("src/configs/ruroberta_long.yaml")
FOLDS = ARTIFACTS / "folds.parquet"
BASE = ("ruroberta_long", "xlm_roberta", "rubert")
PEERS = BASE[1:]


def smoke_subset(full, seed):
    chats, folds = [], []
    for fold in range(3):
        available = [full.chats[i] for i in full.outer(fold)]
        sampled = stratified_sample(available, 32, seed)
        longest = max(available, key=lambda chat: sum(len(message.text) for message in chat.messages))
        if longest not in sampled:
            sampled.append(longest)
        chats.extend(sampled)
        folds.extend([fold] * len(sampled))
    test = stratified_sample(full.test, 18, seed)
    test_long = max(full.test, key=lambda chat: sum(len(message.text) for message in chat.messages))
    if test_long not in test:
        test.append(test_long)
    active = set(folds)
    outer = {fold: [i for i, value in enumerate(folds) if value == fold] for fold in sorted(active)}
    scenarios = [
        Scenario(f"fold_{fold}", tuple(i for i, f in enumerate(folds) if f != fold), tuple(held), True)
        for fold, held in outer.items()
    ]
    inner = {}
    for fold in outer:
        inner[fold] = []
        for other, held in outer.items():
            if other == fold:
                continue
            a, b = sorted((fold, other))
            name = f"inner_{a}_{b}"
            inner[fold].append((name, held))
            if fold < other:
                fit = tuple(i for i, f in enumerate(folds) if f not in (a, b))
                hold = tuple(i for i, f in enumerate(folds) if f in (a, b))
                scenarios.append(Scenario(name, fit, hold, False))
    return Dataset(chats, test, folds, inner, scenarios, signature(full.signature, [c.key for c in chats + test]))


class CleanStack(Pipeline):
    """Reuse nested stacking's validated worker/Level-2 protocol with fixed inputs and separate outputs."""

    def __init__(self, cfg, root, reports, full, *, smoke, resume, encoder_only=False):
        self.cfg = cfg
        self.config_path = str(CONFIG)
        self.root, self.reports = root, reports
        self.logs = root / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.reports.mkdir(parents=True, exist_ok=True)
        self.smoke, self.resume = smoke, resume
        self.steps = 2 if smoke else None
        self.start = monotonic()
        self.log = log
        self.context = smoke_subset(full, cfg["seed"]) if smoke else full
        self.full = full
        self.scenarios = {item.name: item for item in self.context.scenarios}
        self.full_scenarios = {item.name: item for item in full.scenarios}
        self.dataset_path = root / "dataset.pkl"
        atomic_pickle(self.dataset_path, self.context)
        self.stages = {}
        self.level1_names = list(BASE)
        self.level2_names = []
        self.cfg = {**cfg, "models": dict.fromkeys(BASE)}
        peer_receipts = {}
        for name in (() if encoder_only else PEERS):
            directory = ARTIFACTS / name
            verify_stage_artifacts(name, ARTIFACTS, chats=full.chats, test=full.test, folds=full.folds)
            for case in self.context.scenarios:
                source = directory / case.name
                job = read_json(source / "job.json")
                if job.get("scenario") != case.name or job.get("dependencies") != [] or job.get("steps") is not None:
                    raise ValueError(f"unexpected source training scenario {source}")
                result = verify_job(source, job["signature"], required=("test.jsonl",) if case.final else ())
                peer_receipts[f"{name}/{case.name}"] = {"signature": job["signature"], "files": result["files"]}
        versions = [Path(p) for p in ("src/long_dialogue.py", "src/clean_features.py", "src/clean_blend.py",
                                    "src/models/ruroberta_long.py")]
        self.encoder_identity = signature(
            self.context.signature, digest(FOLDS), reproducibility_hash(cfg),
            {str(path): digest(path) for path in versions},
        )
        self.identity = signature(self.encoder_identity, peer_receipts)
        atomic_json(root / "sources.json", {"folds": str(FOLDS), "folds_sha256": digest(FOLDS),
                                            "level1": BASE, "peer_files": peer_receipts})

    def fold_directory(self, name, case):
        return self.root / case if name == BASE[0] else super().fold_directory(name, case)

    def base_pools(self, name, case_name, selected, *, test=False):
        ctx = self.context
        case = self.scenarios[case_name]
        directory = self.root if name == BASE[0] else ARTIFACTS / name
        source = directory / case_name / ("test.jsonl" if test else "held.jsonl")
        if name in PEERS and self.smoke:
            full_case = self.full_scenarios[case_name]
            full_rows = self.full.test if test else [self.full.chats[i] for i in full_case.held]
            full_folds = [-1] * len(full_rows) if test else [self.full.folds[i] for i in full_case.held]
            pools = read_stage_rows(source, full_rows, full_folds)
            by_key = {c.key: p for c, p in zip(full_rows, pools, strict=True)}
            wanted = ctx.test if test else [ctx.chats[i] for i in selected]
            return [by_key[c.key] for c in wanted]
        rows = ctx.test if test else [ctx.chats[i] for i in case.held]
        folds = [-1] * len(rows) if test else [ctx.folds[i] for i in case.held]
        pools = read_stage_rows(source, rows, folds)
        if test or tuple(selected) == case.held:
            return pools
        lookup = dict(zip(case.held, pools, strict=True))
        return [lookup[i] for i in selected]

    def base_views(self, name, fold):
        case = f"fold_{fold}"
        return (
            [p for inner, group in self.context.inner[fold] for p in self.base_pools(name, inner, group)],
            self.base_pools(name, case, self.context.outer(fold)),
            self.base_pools(name, case, (), test=True),
        )

    def run_encoder(self):
        name = BASE[0]
        cfg = {**self.cfg["encoder"], "seed": self.cfg["seed"]}
        if self.smoke:
            cfg.update(micro_batch=4, gradient_accumulation=1)
        self.record(name, "encoder", "RUNNING")
        timing = []
        for case in self.context.scenarios:
            directory = self.root / case.name
            job = {
                "settings": cfg, "scenario": case.name, "output": str(directory), "dataset": str(self.dataset_path),
                "signature": signature(self.encoder_identity, name, case.name), "steps": self.steps, "resume": self.resume,
                "required": ["test.jsonl"] if case.final else [],
            }
            try:
                # The encoder's public aggregate files and its checkpoints share the same root.
                self.record_fold(name, "encoder", case.name, "RUNNING")
                result = self.gpu_job(job, name, case.name, monotonic() + self.cfg["encoder_timeout"])
                timing.append(result)
                self.record_fold(name, "encoder", case.name, "OK", result)
                log(f"{name}/{case.name}: {result['optimizer_steps']} updates, {result['peak_vram_mib']} MiB")
            except Exception as error:
                self.record_fold(name, "encoder", case.name, "FAILED", reason=error)
                self.stages[name].update(status="FAILED", reason=str(error))
                self.state("encoder")
                raise
        ctx = self.context
        policies, oof, predictions, tests = {}, [{} for _ in ctx.chats], [NONE] * len(ctx.chats), []
        for fold in range(ctx.count):
            fit, held = self.fit_rows(fold), ctx.outer(fold)
            pools, held_pool, test_pool = self.base_views(name, fold)
            tau = thresholds([ctx.chats[i] for i in fit], pools)
            policies[fold] = {"thresholds": tau}
            for i, pool in zip(held, held_pool, strict=True):
                predictions[i], oof[i] = choose(ctx.chats[i], pool, tau), pool
            tests.append(test_pool)
        metrics = store_stage(
            self.root.parent, self.root.name, ctx.chats, ctx.test, ctx.folds, signature(self.encoder_identity, name),
            oof, blend(tests, [1 / ctx.count] * ctx.count), predictions, policies, timing,
        )
        self.record(name, "encoder", "OK", metrics)

    def matrices(self, fold, features):
        ctx = self.context
        fit, held = self.fit_rows(fold), ctx.outer(fold)
        views = [self.base_views(name, fold) for name in BASE]
        partitions = ([ctx.chats[i] for i in fit], [ctx.chats[i] for i in held], ctx.test)
        matrices = [
            candidate_matrix(chats, features, [source[i] for source in views], None,
                             extra_features=pragmatic_flags)
            for i, chats in enumerate(partitions)
        ]
        slices, start = [], 0
        for _, group in ctx.inner[fold]:
            slices.append(np.arange(start, start + len(group)))
            start += len(group)
        return (*matrices, slices, [ctx.folds[i] for i in fit])

    def clean_blend(self):
        ctx = self.context
        name = "clean_blend"
        self.record(name, "blend", "RUNNING")
        oof, predictions, policies, tests, timings = [{} for _ in ctx.chats], [NONE] * len(ctx.chats), {}, [], []
        for fold in range(ctx.count):
            fit, held = self.fit_rows(fold), ctx.outer(fold)
            case = f"fold_{fold}"
            fit_chats, held_chats = [ctx.chats[i] for i in fit], [ctx.chats[i] for i in held]
            views = {model: self.views(model, fold, level2=True) for model in META_MODELS}
            directory = self.root / name / case
            fit_signature = signature(self.identity, name, fold)
            try:
                result = verify_job(directory, fit_signature, required=("test.jsonl",)) if self.resume else None
            except (OSError, ValueError, KeyError, TypeError):
                result = None
            if result is None:
                start = monotonic()
                policy = tune_clean_blend(fit_chats, {m: v[0] for m, v in views.items()},
                                          [ctx.folds[i] for i in fit], self.cfg["regularization"])
                held_pools = apply_clean_blend({m: v[1] for m, v in views.items()}, policy)
                test_pools = apply_clean_blend({m: v[2] for m, v in views.items()}, policy)
                manifest = save_fold_predictions(directory, [
                    ("held.jsonl", held_chats, held_pools, [fold] * len(held)),
                    ("test.jsonl", ctx.test, test_pools, [-1] * len(ctx.test)),
                ])
                result = {**manifest, "status": "OK", "signature": fit_signature, "policy": policy,
                          "train_seconds": monotonic() - start, "inference_seconds": 0., "peak_vram_mib": 0}
                atomic_json(directory / "fit.json", result)
            else:
                policy = result["policy"]
                held_pools = read_stage_rows(directory / "held.jsonl", held_chats, [fold] * len(held))
                test_pools = read_stage_rows(directory / "test.jsonl", ctx.test, [-1] * len(ctx.test))
            self.record_fold(name, "blend", case, "OK", result)
            timings.append(result)
            policies[fold] = policy
            for index, pool in zip(held, held_pools, strict=True):
                oof[index] = pool
                predictions[index] = choose(ctx.chats[index], pool, policy["thresholds"])
            tests.append(test_pools)
        combined = blend(tests, [1 / ctx.count] * ctx.count)
        test_tau = {v: float(np.mean([p["thresholds"][v] for p in policies.values()])) for v in VERTICALS}
        outcomes = [choose(c, p, test_tau) for c, p in zip(ctx.test, combined, strict=True)]
        metrics = store_stage(self.root, name, ctx.chats, ctx.test, ctx.folds, signature(self.identity, name),
                              oof, combined, predictions, policies, timings)
        self.record(name, "blend", "OK", metrics)
        return outcomes, metrics

    def finalize(self, answers, metrics, selected, blend_metrics):
        path = self.root / "answer_window_stack.csv" if self.smoke else ARTIFACTS / "answer_window_stack.csv"
        write_submission(path, self.context.test, answers, exact_buyer=True)
        rows = validate_submission(path, self.context.test, exact_buyer=True)
        oof = metrics["oof"]["Macro-F1"]
        val = metrics["val"]["Macro-F1"]
        replace = not self.smoke and oof > self.cfg["baseline"]
        if replace:
            write_submission(Path("answer.csv"), self.context.test, answers, exact_buyer=True)
        lines = [
            "# ruRoBERTa-long и чистый стек nested stacking", "",
            f"Режим {'smoke' if self.smoke else 'production'}. Внешних фолдов {self.context.count}. Строк CSV {len(rows)}.",
            f"Для test выбран `{selected}`. Его Nested OOF Macro-F1 {oof:.6f}, исходный val {val:.6f}. "
            f"Порог baseline {self.cfg['baseline']:.4f}.",
            f"Прогноз в `{path}`. Корневой CSV {'обновлён' if replace else 'сохранён'}.", "",
            "| Модель | OOF Macro-F1 | val Macro-F1 | Пик VRAM, МиБ |",
            "|---|---:|---:|---:|",
        ]
        for name, stage in self.stages.items():
            if "metrics" in stage:
                m = stage["metrics"]
                lines.append(f"| {name} | {m['oof']['Macro-F1']:.6f} | {m['val']['Macro-F1']:.6f} | {m['peak_vram_mib']} |")
        lines.extend([
            "", "Вход стека – ruRoBERTa-long, XLM-RoBERTa и rubert. Обучение на пяти внешних фолдах использует "
            "десять внутренних сценариев с исключением двух фолдов. Лучший чекпоинт выбирается каждые пол-эпохи на "
            "отдельной групповой выборке из обучающей части каждого сценария.",
            "", "Бленд сравнивается с TabM, CatBoost и LightGBM по внутренним cross-fitted оценкам. "
            "На готовых Nested OOF оценках проверяется выбор варианта для test. При равенстве или проигрыше "
            "бленда используется лучшая одиночная метамодель. Оценки каждого варианта сохранены отдельно. "
            "Повторной настройки весов и порогов по внешним меткам нет.", "",
            "| Фолд | Стратегия | TabM | CatBoost | LightGBM | Бленд |", "|---|---|---:|---:|---:|---:|",
        ])
        for fold, policy in blend_metrics["nested_policies"].items():
            scores = policy["inner_macro_f1"]
            lines.append(f"| {fold} | {policy['selected']} | " +
                         " | ".join(f"{scores[key]:.6f}" for key in (*META_MODELS, "blend")) + " |")
        with atomic_file(self.reports / "summary.md") as handle:
            handle.write("\n".join(lines) + "\n")
        self.stages["finalize"] = {"phase": "finalize", "status": "OK", "csv_rows": len(rows),
                                   "root_answer_replaced": replace, "output": str(path),
                                   "selected_model": selected, "nested_macro_f1": oof}

    def run(self):
        self.state("encoder")
        self.run_encoder()
        self.state("features")
        features = feature_map(self.context.chats + self.context.test, self.cfg["cpu_workers"])
        self.level2_deadline = min(self.start + self.cfg["seconds"], monotonic() + self.cfg["stack_timeout"])
        self.train_meta_models(features)
        if set(self.level2_names) != set(META_MODELS):
            raise RuntimeError("clean stacking requires all three verified Level-2 models")
        self.state("blend")
        answers, blend_metrics = self.clean_blend()
        selected = deployment_model({
            name: self.stages[name]["metrics"]["oof"]["Macro-F1"] for name in (*META_MODELS, "clean_blend")
        })
        metrics = self.stages[selected]["metrics"]
        if selected != "clean_blend":
            ctx = self.context
            pools = read_stage_rows(self.root / selected / "test.jsonl", ctx.test, [-1] * len(ctx.test))
            tau = {v: float(np.mean([p[v] for p in metrics["nested_thresholds"].values()])) for v in VERTICALS}
            answers = [choose(c, p, tau) for c, p in zip(ctx.test, pools, strict=True)]
        self.state("finalize")
        self.finalize(answers, metrics, selected, blend_metrics)
        self.state("COMPLETE")
        log(f"Clean stack selected {selected} with OOF Macro-F1 {metrics['oof']['Macro-F1']:.6f}")


def check_vram(cfg, root, *, encoder_only=False):
    results = {}
    jobs = [
        (BASE[0], cfg["encoder"]),
    ]
    if not encoder_only:
        jobs.append(("l2_tabm", {**cfg["level2"]["l2_tabm"], "upstream_models": len(BASE)}))
    for name, settings in jobs:
        job = {
            "settings": {**settings, "seed": cfg["seed"]}, "output": str(root / name), "vram": True,
            "signature": signature("clean_vram", name, settings), "data": "data",
        }
        result = run_subprocess(job, root / f"{name}.log", monotonic() + 300, measure=True)
        if result.get("optimizer_steps") != 3:
            raise JobError(f"{name}: expected three VRAM training steps")
        results[name] = result
        log(f"{name}: {result['peak_vram_mib']} MiB")
        atomic_json(root / "vram.json", results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--smoke-test", action="store_true")
    modes.add_argument("--vram-check", action="store_true")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--encoder-only", action="store_true", help="Run just the windowed encoder experiment")
    cli.add_argument("--work-dir", type=Path, help="Isolated directory for a smoke or VRAM check")
    args = cli.parse_args()
    verify = args.smoke_test or args.vram_check
    if args.work_dir and not verify:
        cli.error("--work-dir requires a verification mode")
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    root = (args.work_dir or Path(tempfile.mkdtemp(prefix="window_check_", dir=ARTIFACTS))
            if verify else ARTIFACTS / BASE[0])
    reports = root / "reports" if args.smoke_test else Path("artifacts/window_stack")
    root.mkdir(parents=True, exist_ok=True)
    if verify:
        marker = root / ".clean_stack_check"
        mode = "smoke" if args.smoke_test else "vram"
        if any(root.iterdir()) and (not marker.is_file() or marker.read_text().strip() != mode):
            cli.error("verification requires an empty directory or one created for the same check")
        with atomic_file(marker) as handle:
            handle.write(mode + "\n")
    log(f"Working directory {root.resolve()}")

    def stop(signum, frame):
        raise PipelineStopped(signal.Signals(signum).name)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, stop)
    with (ARTIFACTS / ".gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            cli.exit(1, "Another nested stacking job holds the GPU lock\n")
        if args.vram_check:
            check_vram(cfg, root, encoder_only=args.encoder_only)
            return
        if not args.encoder_only and not FOLDS.is_file():
            cli.exit(1, f"Required nested stacking folds are missing: {FOLDS}\n")
        full = create_dataset(ARTIFACTS, Path("data"), smoke=False, seed=cfg["seed"])
        pipeline = CleanStack(cfg, root, reports, full, smoke=args.smoke_test, resume=args.resume,
                              encoder_only=args.encoder_only)
        try:
            if args.encoder_only:
                pipeline.state("encoder")
                pipeline.run_encoder()
                pipeline.state("ENCODER_COMPLETE")
            else:
                pipeline.run()
        except PipelineStopped as error:
            pipeline.state("INTERRUPTED", reason=error)
            raise SystemExit(str(error)) from None
        except Exception as error:
            pipeline.state("FAILED", reason=error)
            raise


if __name__ == "__main__":
    main()
