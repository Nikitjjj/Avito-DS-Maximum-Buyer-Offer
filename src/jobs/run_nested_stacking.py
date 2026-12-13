from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
from time import monotonic

import yaml

from src.contracts import atomic_file, atomic_json
from src.worker_process import JobError, run_subprocess

CONFIG = Path("src/configs/encoder_stack.yaml")
DATA = Path("data")
ARTIFACTS = Path("artifacts")


def log(message):
    from datetime import datetime
    print(f"{datetime.now().astimezone().isoformat(timespec='seconds')} {message}", flush=True)


def signature(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def selected_config(config, include_deferred=False):
    if not include_deferred:
        return config
    return {
        **config, "models": {**config["models"], **config.get("deferred_models", {})},
        "reports_dir": "artifacts/encoder_stack_extended/reports", "logs_dir": "artifacts/encoder_stack_extended/logs",
        "preflight_dir": "artifacts/preflight_with_ruroberta",
    }


def preflight_path(config, name):
    return Path(config.get("preflight_dir", "artifacts")) / name


def vram_check(config, disk_config, config_path):
    from src.fold_worker import reduced
    from src.nested_stacking import reproducibility_hash

    root = preflight_path(config, "vram_check")
    root.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, settings in {
        **config["models"], **{k: v for k, v in config["level2"].items() if v["runner"] == "l2_tabdl"},
    }.items():
        log(f"VRAM check {name}")
        adjustments = 0
        while True:
            job = {"vram": True, "data": str(DATA), "output": str(root / name), "settings": {**settings, "seed": config["seed"]},
                   "signature": signature(name, settings)}
            try:
                result = run_subprocess(job, root / f"{name}.log", monotonic() + 1200, measure=True)
                results[name] = {"status": "OK", **result, "adjustments": adjustments,
                                 "micro_batch": settings["micro_batch"], "accumulation": settings["gradient_accumulation"]}
                log(f"VRAM {name}: OK, {result['peak_vram_mib']} MiB, {result['optimizer_steps']} steps")
                break
            except (JobError, ValueError, OSError) as error:
                new_settings = reduced(settings)
                if isinstance(error, JobError) and error.oom and new_settings != settings:
                    adjustments += 1
                    settings.update(new_settings)
                    with atomic_file(config_path) as output:
                        yaml.safe_dump(disk_config, output, sort_keys=False, allow_unicode=True)
                    log(f"VRAM {name}: retry micro_batch={settings['micro_batch']} "
                        f"accumulation={settings['gradient_accumulation']}")
                    continue
                results[name] = {"status": "FAILED", "reason": str(error), "adjustments": adjustments}
                log(f"VRAM {name}: FAILED {error}")
                break
        atomic_json(root / "results.json", {"models": results, "config_sha256": signature(config),
                                             "source_sha256": reproducibility_hash(config)})
    if any(result["status"] != "OK" for result in results.values()):
        raise SystemExit("VRAM check failed")


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--vram-check", action="store_true")
    modes.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--include-deferred", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as source:
        disk_config = yaml.safe_load(source)
    config = selected_config(disk_config, args.include_deferred)
    ARTIFACTS.mkdir(exist_ok=True)
    with (ARTIFACTS / ".gpu.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit("another nested stacking run holds the GPU lock") from error
        if args.vram_check:
            vram_check(config, disk_config, args.config)
        else:
            from src.nested_stacking import run
            run(config, smoke=args.smoke_test, resume=args.resume, log=log)


if __name__ == "__main__":
    main()
