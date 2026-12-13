"""nested stacking orchestration, artifact verification, resume, and deadline handling."""
from __future__ import annotations

import csv
import json
import math
import multiprocessing
import signal
import os
import pickle
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import monotonic

import numpy as np

from src.jobs.run_blend import apply_blend, tune_blend
from src.jobs.run_nested_stacking import preflight_path, signature
from src.artifacts import score_chats
from src.contracts import (
    METRIC_FIELDS, atomic_file, atomic_json, digest, read_json, read_stage_rows, save_fold_predictions,
    verify_stage_artifacts, write_stage_rows,
)
from src.nested_folds import create_dataset
from src.candidate_features import feature_map
from src.worker_process import VRAM_LIMIT_MIB, JobError, job_environment, run_subprocess
from src.candidate_stacking import candidate_matrix
from src.data import NONE, VERTICALS
from src.ensemble import blend
from src.postprocess import choose, thresholds

BASE_COLUMNS = ("model", "config", "stage", *METRIC_FIELDS, "train_s", "inference_s", "thresholds", "weights")
COLUMNS = (*BASE_COLUMNS, *(f"val_{field}" for field in METRIC_FIELDS), "peak_vram_mib", "status", "reason")
RECOVERABLE = (OSError, ValueError, KeyError, TypeError, JobError, subprocess.SubprocessError)


class PipelineStopped(BaseException):
    pass


def atomic_pickle(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        staging = Path(output.name)
        try:
            pickle.dump(value, output, protocol=pickle.HIGHEST_PROTOCOL)
            output.flush()
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)


def metrics_for(chats, predictions):
    scores = score_chats(chats, predictions)
    return {**{f"F1_{v}": scores[v] for v in VERTICALS}, "Macro-F1": scores["Macro-F1"]}


def store_stage(root, name, chats, test, folds, expected_signature, oof, held_test, predictions, policies, timings):
    directory = root / name
    write_stage_rows(directory / "oof.jsonl", chats, oof, folds)
    write_stage_rows(directory / "test.jsonl", test, held_test, [-1] * len(test))
    val = [i for i, chat in enumerate(chats) if chat.key.startswith("val:")]
    metrics = {
        "oof": metrics_for(chats, predictions),
        "val": metrics_for([chats[i] for i in val], [predictions[i] for i in val]),
        "nested_thresholds": {str(fold): policy["thresholds"] for fold, policy in policies.items()},
        "nested_policies": {str(fold): policy for fold, policy in policies.items()},
        "train_seconds": sum(t["train_seconds"] for t in timings),
        "inference_seconds": sum(t["inference_seconds"] for t in timings),
        "peak_vram_mib": max((t["peak_vram_mib"] for t in timings), default=0),
        "optimizer_steps": sum(t.get("optimizer_steps", 0) for t in timings),
        "evaluated_folds": len(policies),
    }
    atomic_json(directory / "metrics.json", metrics)
    files = {filename: {"sha256": digest(directory / filename), "rows": count} for filename, count in (
        ("oof.jsonl", len(chats)), ("test.jsonl", len(test)),
    )}
    atomic_json(directory / "status.json", {"status": "OK", "signature": expected_signature, "files": files})
    return verify_stage_artifacts(name, root, chats=chats, test=test, folds=folds, signature=expected_signature)


def verify_job(directory, expected_signature, *, required=()):
    result = read_json(directory / "fit.json")
    if expected_signature is not None and result.get("signature") != expected_signature:
        raise ValueError(f"stale fold {directory}")
    files, rows = result.get("files"), result.get("rows")
    if (result.get("status") != "OK" or not isinstance(files, dict) or not isinstance(rows, dict)
            or "held.jsonl" not in rows or not set(required) <= files.keys()
            or set(rows) != set(files) - {"tuning.json"}):
        raise ValueError(f"incomplete fold checkpoint {directory}")
    if any(type(n) is not int or n < 1 for n in rows.values()):
        raise ValueError(f"invalid fold row counts {directory}")
    for key in ("train_seconds", "inference_seconds", "peak_vram_mib"):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {key} in fold checkpoint {directory}")
    if result["peak_vram_mib"] >= VRAM_LIMIT_MIB:
        raise ValueError(f"fold checkpoint exceeds VRAM limit {directory}")
    for name, sha in files.items():
        if name not in {"held.jsonl", "test.jsonl", "inner.jsonl", "tuning.json"} or digest(directory / name) != sha:
            raise ValueError(f"corrupt fold file {directory / name}")
    return result


def cpu_job(job, log_path, deadline):
    directory = Path(job["output"])
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "fit.json").unlink(missing_ok=True)
    atomic_json(directory / "job.json", job)
    env = job_environment()
    threads = str(job["settings"]["threads"])
    env.update(OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads, MKL_NUM_THREADS=threads)
    command = [
        "prlimit", "--as=7516192768", "--", sys.executable, "-m",
        f"src.jobs.run_{job['settings']['runner']}", "--job", str(directory / "job.json"),
    ]
    with open(log_path, "a", encoding="utf-8") as output:
        result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, env=env,
                                timeout=max(1., deadline - monotonic()), stdin=subprocess.DEVNULL)
    if result.returncode:
        raise JobError(f"{job['settings']['runner']} exit={result.returncode}; log {log_path}")
    return verify_job(directory, job["signature"], required=job.get("required", ()))


def parallel_diagnostics(chats, predictions, test, answers):
    from src.validation import diagnostic_rows
    inputs = {
        "train": ([c for c in chats if c.key.startswith("train:")],
                  [c.target for c in chats if c.key.startswith("train:")]),
        "val": ([c for c in chats if c.key.startswith("val:")],
                [c.target for c in chats if c.key.startswith("val:")]),
        "OOF": (chats, predictions),
        "test": (test, answers),
    }
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
        requests = {name: pool.submit(diagnostic_rows, *rows) for name, rows in inputs.items()}
        return {name: job.result() for name, job in requests.items()}


class Pipeline:
    def __init__(self, cfg, *, smoke, resume, log):
        self.cfg = cfg
        self.smoke = smoke
        self.resume = resume
        self.log = log
        self.start = monotonic()
        self.deadline = self.start + (7200 if smoke else cfg["seconds"])
        self.level1_deadline = self.deadline - cfg["reserve_seconds"] if not smoke else self.deadline - 60
        self.level2_deadline = self.deadline - cfg["finalize_seconds"] if not smoke else self.deadline - 30
        self.root = preflight_path(cfg, "smoke_test") if smoke else Path("artifacts")
        self.reports = self.root / "reports" if smoke else Path(cfg.get("reports_dir", "reports"))
        self.logs = self.root / "logs" if smoke else Path(cfg.get("logs_dir", "logs"))
        self.logs.mkdir(parents=True, exist_ok=True)
        self.reports.mkdir(parents=True, exist_ok=True)
        self.context = create_dataset(self.root, Path("data"), smoke=smoke, seed=cfg["seed"])
        self.dataset_path = self.root / "nested_foldsset.pkl"
        atomic_pickle(self.dataset_path, self.context)
        self.identity = signature(self.context.signature, reproducibility_hash(cfg))
        self.stages = {}
        self.level1_names = []
        self.level2_names = []
        self.steps = 2 if smoke else None

    def state(self, phase, reason=None):
        atomic_json(self.reports / "pipeline_status.json", {
            "phase": phase, "smoke": self.smoke, "signature": self.identity,
            "elapsed_seconds": round(monotonic() - self.start, 1),
            "budget_seconds": self.cfg["seconds"], "stages": self.stages,
            "planned_models": [*self.cfg.get("models", {}), *self.cfg.get("level2", {})],
            "deferred_models": [name for name in self.cfg.get("deferred_models", {}) if name not in self.cfg.get("models", {})],
            **({"reason": str(reason)} if reason is not None else {}),
        })

    def fold_directory(self, name, case):
        return self.root / name / case

    def record_fold(self, name, phase, case, status, result=None, reason=None):
        stage = self.stages.setdefault(name, {"phase": phase, "status": "RUNNING", "folds": {}})
        stage["folds"][case] = {
            "status": status, "path": str(self.fold_directory(name, case)),
            **(dict(result) if result is not None else {}),
            **({"reason": str(reason)} if reason is not None else {}),
        }
        self.state(phase)

    def record(self, name, phase, status, metrics=None, reason=None):
        folds = self.stages.get(name, {}).get("folds", {})
        self.stages[name] = {"phase": phase, "status": status, "folds": folds}
        if reason:
            self.stages[name]["reason"] = str(reason)
        if metrics is not None:
            self.stages[name]["metrics"] = metrics
            destination = self.reports / "experiments.csv"
            rows = []
            if destination.exists():
                with destination.open(encoding="utf-8", newline="") as handle:
                    rows = list(csv.DictReader(handle))
            stage = f"nested_{phase}"
            rows = [row for row in rows if (row["model"], row["stage"]) != (name, stage)]
            rows.append({
                "model": name, "config": getattr(self, "config_path", "src/configs/encoder_stack.yaml"), "stage": stage, **metrics["oof"],
                **{f"val_{key}": value for key, value in metrics["val"].items()},
                "train_s": round(metrics["train_seconds"], 3), "inference_s": round(metrics["inference_seconds"], 3),
                "peak_vram_mib": metrics["peak_vram_mib"], "status": status,
                "thresholds": json.dumps(metrics["nested_thresholds"], ensure_ascii=False),
                "weights": json.dumps({fold: policy.get("weights", {}) for fold, policy in metrics["nested_policies"].items()}),
            })
            with atomic_file(destination) as output:
                writer = csv.DictWriter(output, COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
        elif status in ("FAILED", "SKIPPED"):
            atomic_json(self.root / name / "status.json", {
                "status": "FAILED", "disposition": status, "reason": str(reason), "signature": self.identity,
            })
            if status == "FAILED":
                with (self.logs / f"{name}.err").open("a", encoding="utf-8") as output:
                    output.write(str(reason) + "\n")
        self.state(phase)
        self.log(f"{phase} / {name}: {status}" + (f" ({reason})" if reason else ""))

    def resume_stage(self, name, phase, expected):
        if not self.resume:
            return False
        try:
            cases = (
                [f"fold_{fold}" for fold in range(self.context.count)] if phase == "level2" else
                [scenario.name for scenario in self.context.scenarios]
            )
            checkpoints = {
                case: verify_job(
                    self.root / name / case, None,
                    required=("inner.jsonl", "test.jsonl", "tuning.json") if phase == "level2" else
                    ("test.jsonl",) if case.startswith("fold_") else (),
                ) for case in cases
            }
            metrics = verify_stage_artifacts(
                name, self.root, chats=self.context.chats, test=self.context.test, folds=self.context.folds,
                signature=expected,
            )
        except RECOVERABLE:
            return False
        for case, result in checkpoints.items():
            self.record_fold(name, phase, case, "OK", result)
        self.record(name, phase, "OK", metrics)
        return True

    def gpu_job(self, job, stage, case, limit):
        directory = Path(job["output"])
        log_path = self.logs / f"{stage}.{case}.log"
        if self.resume:
            try:
                return verify_job(directory, job["signature"], required=job.get("required", ()))
            except RECOVERABLE:
                pass
        try:
            return run_subprocess(job, log_path, limit, measure=True)
        except JobError as error:
            if not error.oom or monotonic() >= limit:
                raise
            self.log(f"{stage}/{case}: retry after OOM")
            return run_subprocess(job, log_path, limit, auto_reduce=True, measure=True)

    def load_l1(self, name, case_name, indices, partition):
        if partition == "test":
            chats, folds = self.context.test, [-1] * len(self.context.test)
        else:
            case = next(case for case in self.context.scenarios if case.name == case_name)
            chats = [self.context.chats[i] for i in case.held]
            folds = [self.context.folds[i] for i in case.held]
        case_dir = self.root / name / case_name
        pools = read_stage_rows(case_dir / f"{partition}.jsonl", chats, folds)
        if partition == "test" or indices is None:
            return pools
        by_position = dict(zip(case.held, pools, strict=True))
        return [by_position[i] for i in indices]

    def fit_rows(self, outer):
        return [i for _, held in self.context.inner[outer] for i in held]

    def views(self, name, fold, level2=False):
        ctx = self.context
        held = ctx.outer(fold)
        fit = self.fit_rows(fold)
        directory = self.root / name / f"fold_{fold}"
        if level2:
            inner = read_stage_rows(directory / "inner.jsonl", [ctx.chats[i] for i in fit], [ctx.folds[i] for i in fit])
        else:
            inner = [pool for case, group in ctx.inner[fold] for pool in self.load_l1(name, case, group, "held")]
        return (
            inner,
            read_stage_rows(directory / "held.jsonl", [ctx.chats[i] for i in held], [fold] * len(held)),
            read_stage_rows(directory / "test.jsonl", ctx.test, [-1] * len(ctx.test)),
        )

    def assemble(self, name, expected, *, level2=False):
        ctx = self.context
        policies, oof, predictions, tests = {}, [{} for _ in ctx.chats], [NONE] * len(ctx.chats), []
        for fold in range(ctx.count):
            fit = self.fit_rows(fold)
            held = ctx.outer(fold)
            pools, held_pools, test_pools = self.views(name, fold, level2)
            cutoffs = thresholds([ctx.chats[i] for i in fit], pools)
            policies[fold] = {"thresholds": cutoffs}
            for index, pool in zip(held, held_pools, strict=True):
                oof[index] = pool
                predictions[index] = choose(ctx.chats[index], pool, cutoffs)
            tests.append(test_pools)
        cases = [f"fold_{fold}" for fold in range(ctx.count)] if level2 else [case.name for case in ctx.scenarios]
        timings = [verify_job(self.root / name / case, None) for case in cases]
        return store_stage(
            self.root, name, ctx.chats, ctx.test, ctx.folds, expected, oof, blend(tests, [1 / len(tests)] * len(tests)),
            predictions, policies, timings,
        )

    def train_candidate_models(self):
        ctx = self.context
        remaining_credit = 0.
        for name, raw in self.cfg["models"].items():
            settings = {**raw, "seed": self.cfg["seed"]}
            runner = raw["runner"]
            phase = {"encoder": "encoder", "cross_reranker": "cross", "llm": "llm"}[runner]
            dependencies = [] if runner == "encoder" else [
                dep for dep in self.level1_names if dep != "ruroberta_prefix"
            ]
            cases = list(ctx.scenarios)
            expected = signature(self.identity, name, raw, dependencies)
            if self.resume_stage(name, phase, expected):
                self.level1_names.append(name)
                remaining_credit += raw["seconds"]
                continue
            initial = monotonic()
            limit = self.level1_deadline if self.smoke else min(initial + raw["seconds"] + remaining_credit,
                                                                self.level1_deadline)
            if limit - initial < 30:
                self.record(name, phase, "SKIPPED", reason="Level-1 cutoff for the 90-minute reserve")
                continue
            self.record(name, phase, "RUNNING")
            self.log(f"{phase} / {name}: starting {len(cases)} isolated fits")
            try:
                for index, case in enumerate(cases):
                    now = monotonic()
                    # Extra time for outer folds that also produce test predictions.
                    workloads = [1.4 if item.final else 1. for item in cases[index:]]
                    job_limit = min(limit, now + (limit - now) * workloads[0] / sum(workloads))
                    settings["job_until"] = job_limit - 3
                    job = {
                        "encoders": [dep for dep in dependencies if self.cfg["models"][dep]["runner"] == "encoder"],
                        "settings": settings, "scenario": case.name, "output": str(self.root / name / case.name),
                        "dataset": str(self.dataset_path), "dependencies": dependencies, "steps": self.steps,
                        "required": ["test.jsonl"] if case.final else [],
                        "signature": signature(expected, case.name),
                    }
                    self.record_fold(name, phase, case.name, "RUNNING")
                    try:
                        result = self.gpu_job(job, name, case.name, job_limit)
                    except Exception as error:
                        self.record_fold(name, phase, case.name, "FAILED", reason=error)
                        raise
                    self.record_fold(name, phase, case.name, "OK", result)
                    self.log(f"{name}/{case.name}: {result['optimizer_steps']} updates, "
                             f"{result['peak_vram_mib']} MiB")
                    if not self.smoke and index == 0 and name == "ruroberta_prefix":
                        if not self.prefix_gain():
                            self.record(name, phase, "SKIPPED", reason="fold 0 prefix pilot did not improve Macro-F1")
                            break
                else:
                    metrics = self.assemble(name, expected)
                    self.record(name, phase, "OK", metrics)
                    self.level1_names.append(name)
            except Exception as error:
                self.record(name, phase, "FAILED", reason=error)
                if self.smoke:
                    raise
            remaining_credit = max(0., limit - monotonic())

    def prefix_gain(self):
        if "ruroberta_v2" not in self.level1_names:
            return False
        indices = self.context.outer(0)
        chats = [self.context.chats[i] for i in indices]
        values = []
        for name in ("ruroberta_v2", "ruroberta_prefix"):
            pool = self.load_l1(name, "fold_0", None, "held")
            cutoff = dict.fromkeys(VERTICALS, .5)
            values.append(metrics_for(chats, [choose(c, p, cutoff) for c, p in zip(chats, pool)])["Macro-F1"])
        atomic_json(self.root / "ruroberta_prefix" / "pilot.json", {"base_macro_f1": values[0], "prefix_macro_f1": values[1]})
        return values[1] > values[0]

    def level1_for(self, fold):
        # The production prefix pilot uses fold 0 labels for its admission decision.
        return [name for name in self.level1_names if self.smoke or fold != 0 or name != "ruroberta_prefix"]

    def matrices(self, fold, features):
        ctx = self.context
        fit, held = self.fit_rows(fold), ctx.outer(fold)
        names = self.level1_for(fold)
        families = [self.cfg["models"][name]["runner"] for name in names]
        views = [self.views(name, fold) for name in names]
        fit_matrix = candidate_matrix([ctx.chats[i] for i in fit], features, [x[0] for x in views], families)
        held_matrix = candidate_matrix([ctx.chats[i] for i in held], features, [x[1] for x in views], families)
        test_matrix = candidate_matrix(ctx.test, features, [x[2] for x in views], families)
        spans = []
        start = 0
        for _, group in ctx.inner[fold]:
            spans.append(np.arange(start, start + len(group)))
            start += len(group)
        return fit_matrix, held_matrix, test_matrix, spans, [ctx.folds[i] for i in fit]

    def train_meta_models(self, features):
        phase = "level2"
        settings_by_name = self.cfg["level2"]
        expected = {name: signature(self.identity, name, settings, self.level1_names) for name, settings in settings_by_name.items()}
        active = []
        for name in settings_by_name:
            if self.resume_stage(name, phase, expected[name]):
                self.level2_names.append(name)
            else:
                active.append(name)
                self.record(name, phase, "RUNNING")
        if not active:
            return

        failed = {}

        def report_failure(name, case, error):
            failed[name] = error
            self.record_fold(name, phase, case, "FAILED", reason=error)
            self.record(name, phase, "FAILED", reason=error)

        with ProcessPoolExecutor(max_workers=self.cfg["cpu_workers"],
                                 mp_context=multiprocessing.get_context("spawn")) as executor:
            for fold in range(self.context.count):
                names = [name for name in active if name not in failed]
                if not names:
                    break
                case = f"fold_{fold}"
                if monotonic() >= self.level2_deadline:
                    for name in names:
                        report_failure(name, case, "Level-2 cutoff for finalization")
                    break
                path = self.root / "candidate_matrices" / f"{case}.pkl"
                try:
                    atomic_pickle(path, self.matrices(fold, features))
                except Exception as error:
                    for name in names:
                        report_failure(name, case, error)
                    if self.smoke:
                        raise
                    break

                cpu_futures = {}
                tab_job = None
                for name in names:
                    config = {
                        **settings_by_name[name], "seed": self.cfg["seed"],
                        "threads": self.cfg["cpu_model_threads"], "trials": self.cfg["l2_trials"],
                    }
                    directory = self.root / name / case
                    job = {
                        "settings": config, "output": str(directory), "signature": signature(expected[name], fold),
                        "steps": self.steps, "fold": fold, "matrices": str(path),
                        "required": ["inner.jsonl", "test.jsonl", "tuning.json"],
                    }
                    if self.resume:
                        try:
                            result = verify_job(directory, job["signature"], required=job["required"])
                        except RECOVERABLE:
                            pass
                        else:
                            self.record_fold(name, phase, case, "OK", result)
                            continue
                    self.record_fold(name, phase, case, "RUNNING")
                    if config["runner"] == "l2_tabdl":
                        tab_job = (name, job)
                        continue
                    try:
                        cpu_futures[name] = executor.submit(
                            cpu_job, job, self.logs / f"{name}.{case}.log", self.level2_deadline,
                        )
                    except Exception as error:
                        report_failure(name, case, error)
                if tab_job is not None:
                    name, job = tab_job
                    try:
                        result = self.gpu_job(job, name, case, self.level2_deadline)
                        self.record_fold(name, phase, case, "OK", result)
                        self.log(f"{name}/{case}: {result['peak_vram_mib']} MiB")
                    except Exception as error:
                        report_failure(name, case, error)
                for name, future in cpu_futures.items():
                    try:
                        result = future.result()
                        self.record_fold(name, phase, case, "OK", result)
                        self.log(f"{name}/{case}: completed")
                    except Exception as error:
                        report_failure(name, case, error)
                path.unlink(missing_ok=True)
        for name in active:
            if name in failed:
                if self.smoke:
                    raise JobError(str(failed[name]))
                continue
            try:
                metrics = self.assemble(name, expected[name], level2=True)
                self.record(name, phase, "OK", metrics)
                self.level2_names.append(name)
            except Exception as error:
                self.record(name, phase, "FAILED", reason=error)
                if self.smoke:
                    raise

    def fit_ensemble(self):
        ctx = self.context
        expected = signature(self.identity, "encoder_blend", self.level1_names, self.level2_names)
        policies, oof, predictions, tests = {}, [{} for _ in ctx.chats], [NONE] * len(ctx.chats), []
        started = monotonic()
        self.record("encoder_blend", "blend", "RUNNING")
        for fold in range(ctx.count):
            case = f"fold_{fold}"
            directory = self.root / "encoder_blend" / case
            fold_signature = signature(expected, fold)
            held = ctx.outer(fold)
            held_chats = [ctx.chats[i] for i in held]
            result = None
            if self.resume:
                try:
                    result = verify_job(directory, fold_signature, required=("test.jsonl",))
                except RECOVERABLE:
                    pass
            if result is None:
                self.record_fold("encoder_blend", "blend", case, "RUNNING")
                fold_start = monotonic()
                names = self.level1_for(fold) + self.level2_names
                if not names:
                    raise RuntimeError("no verified model available for final blending")
                views = {name: self.views(name, fold, name in self.level2_names) for name in names}
                fit = self.fit_rows(fold)
                trial_count = 2 if self.smoke else self.cfg["blend_trials"]
                policy = tune_blend([ctx.chats[i] for i in fit], {k: v[0] for k, v in views.items()},
                                    self.cfg["seed"] + fold, trial_count)
                held_pools = apply_blend({k: v[1] for k, v in views.items()}, policy)
                test_pools = apply_blend({k: v[2] for k, v in views.items()}, policy)
                checkpoint = save_fold_predictions(directory, [
                    ("held.jsonl", held_chats, held_pools, [fold] * len(held_chats)),
                    ("test.jsonl", ctx.test, test_pools, [-1] * len(ctx.test)),
                ])
                result = {**checkpoint, "policy": policy, "signature": fold_signature, "status": "OK",
                          "train_seconds": monotonic() - fold_start, "inference_seconds": 0., "peak_vram_mib": 0}
                atomic_json(directory / "fit.json", result)
            else:
                policy = result["policy"]
                held_pools = read_stage_rows(directory / "held.jsonl", held_chats, [fold] * len(held_chats))
                test_pools = read_stage_rows(directory / "test.jsonl", ctx.test, [-1] * len(ctx.test))
            self.record_fold("encoder_blend", "blend", case, "OK", result)
            policies[fold] = policy
            for index, pool in zip(held, held_pools, strict=True):
                oof[index] = pool
                predictions[index] = choose(ctx.chats[index], pool, policy["thresholds"])
            tests.append(test_pools)
            self.log(f"blend / {case}: {', '.join(policy['weights'])}")
        combined = blend(tests, [1 / len(tests)] * len(tests))
        tau_test = {v: float(np.mean([p["thresholds"][v] for p in policies.values()])) for v in VERTICALS}
        outcomes = [choose(chat, pool, tau_test) for chat, pool in zip(ctx.test, combined, strict=True)]
        metrics = store_stage(
            self.root, "encoder_blend", ctx.chats, ctx.test, ctx.folds, expected, oof, combined, predictions, policies,
            [{"train_seconds": monotonic() - started, "inference_seconds": 0., "peak_vram_mib": 0}],
        )
        self.record("encoder_blend", "blend", "OK", metrics)
        return predictions, outcomes, metrics


def reproducibility_hash(config):
    sources = [Path("src/jobs/export_encoder_stack.py")] + [
        *sorted(Path("src/jobs").glob("run_*.py")), *sorted(Path("src").glob("*.py")),
        Path("src/amounts.py"), Path("src/data.py"), Path("src/ensemble.py"), Path("src/metrics.py"),
        Path("src/postprocess.py"), Path("src/validation.py"), Path("uv.lock"),
        Path("src/price_parser.py"), Path("src/contracts.py"), Path("src/gpu.py"),
        *(Path("src/models") / name for name in ("encoder_qa.py", "cross_reranker.py", "llm_qlora.py", "tab_mlp.py")),
    ]
    return signature(config, {str(path): digest(path) for path in set(sources)})


def run(config, *, smoke, resume, log):
    from src.jobs.export_encoder_stack import finalize

    if config["max_gpu_workers"] != 1 or config["cpu_workers"] not in (1, 2):
        raise ValueError("nested stacking requires one GPU worker and a CPU pool with one or two workers")
    if not smoke:
        expected = reproducibility_hash(config)
        vram = read_json(preflight_path(config, "vram_check") / "results.json")
        smoke_status = read_json(preflight_path(config, "smoke_test") / "preflight.json")
        gpu_names = set(config["models"]) | {
            name for name, settings in config["level2"].items() if settings["runner"] == "l2_tabdl"
        }
        smoke_names = set(config["models"]) | set(config["level2"]) | {"encoder_blend", "finalize"}
        if (vram.get("source_sha256") != expected or smoke_status.get("source_sha256") != expected
                or set(vram["models"]) != gpu_names or set(smoke_status.get("stages", [])) != smoke_names
                or not all(item["status"] == "OK" and item["optimizer_steps"] == 3 for item in vram["models"].values())
                or smoke_status.get("status") != "OK"):
            raise SystemExit("nested stacking requires successful VRAM and smoke checks for the current configuration and code")
    else:
        (preflight_path(config, "smoke_test") / "preflight.json").unlink(missing_ok=True)
    pipeline = Pipeline(config, smoke=smoke, resume=resume, log=log)
    def stop(signum, frame):
        reason = "nested stacking exhausted its complete execution budget" if signum == signal.SIGALRM else signal.Signals(signum).name
        raise PipelineStopped(reason)

    if not smoke:
        for sig in (signal.SIGALRM, signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, stop)
        signal.setitimer(signal.ITIMER_REAL, max(1., pipeline.deadline - monotonic()))
    pipeline.state("features")
    try:
        ctx = pipeline.context
        log(f"nested stacking {'smoke' if smoke else 'production'}: {len(ctx.chats)} labeled, {len(ctx.test)} test, {ctx.count} folds")
        features = feature_map(ctx.chats + ctx.test, config["cpu_workers"])
        log(f"CPU features ready: {len(features)} dialogues")
        pipeline.train_candidate_models()
        pipeline.train_meta_models(features)
        del features
        predictions, outcomes, metrics = pipeline.fit_ensemble()
        pipeline.state("finalize")
        result = finalize(pipeline, predictions, outcomes, metrics)
        pipeline.stages["finalize"] = {"phase": "finalize", "status": "OK", **result}
        pipeline.state("COMPLETE")
        if smoke:
            atomic_json(pipeline.root / "preflight.json", {
                "status": "OK", "source_sha256": reproducibility_hash(config), "stages": list(pipeline.stages),
                "labeled_rows": len(ctx.chats), "test_rows": len(ctx.test), "folds": ctx.count, "optimizer_steps": 2,
                "macro_f1": metrics["oof"]["Macro-F1"],
            })
        log(f"nested stacking complete: Macro-F1={metrics['oof']['Macro-F1']:.6f}, {result['csv_rows']} validated test rows")
    except PipelineStopped as error:
        pipeline.state("INTERRUPTED", reason=error)
        raise SystemExit(str(error)) from None
    except Exception as error:
        pipeline.state("FAILED", reason=error)
        raise
    finally:
        if not smoke:
            signal.setitimer(signal.ITIMER_REAL, 0.)
