"""One subprocess per GPU fit, with bounded execution and actual device memory sampling."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path
from time import monotonic

from src.contracts import atomic_json, read_json

VRAM_LIMIT_MIB = 7500 * 10**6 / 2**20


class JobError(RuntimeError):
    def __init__(self, detail, *, oom=False):
        super().__init__(detail)
        self.oom = oom


def job_environment():
    env = os.environ.copy()
    env.update({
        "HF_HOME": str(Path(".hf").resolve()), "HF_HUB_DISABLE_PROGRESS_BARS": "1",
        "TOKENIZERS_PARALLELISM": "false", "TRANSFORMERS_VERBOSITY": "error",
        "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": "3",
        "OPENBLAS_NUM_THREADS": "3", "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    })
    return env


def gpu_process_mib(pid):
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=2,
        )
        memory = [int(value.strip()) for line in output.splitlines() if "," in line
                  for process, value in [line.split(",", 1)] if process.strip() == str(pid) and value.strip().isdigit()]
        return max(memory, default=0)
    except (OSError, subprocess.SubprocessError):
        return 0


def run_subprocess(job, log, limit, *, auto_reduce=False, measure=False):
    directory = Path(job["output"])
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "fit.json"
    result_path.unlink(missing_ok=True)
    job_path = directory / "job.json"
    atomic_json(job_path, job)
    log.parent.mkdir(parents=True, exist_ok=True)
    runner = job["settings"]["runner"]
    command = [sys.executable, "-m", f"src.jobs.run_{runner}", "--job", str(job_path)]
    if auto_reduce:
        command.append("--auto-reduce-batch")
    with log.open("a", encoding="utf-8") as output:
        start_offset = output.tell()
        print(f"Job {job['signature'][:12]} reduced_batch={auto_reduce}", file=output, flush=True)
        with subprocess.Popen(command, env=job_environment(), stdout=output, stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL, start_new_session=True) as process:
            peak = 0
            try:
                while process.poll() is None:
                    if monotonic() >= limit:
                        raise JobError(f"deadline for {runner}; log {log}")
                    if measure:
                        peak = max(peak, gpu_process_mib(process.pid))
                    try:
                        process.wait(min(0.30 if measure else 1.0, max(0.01, limit - monotonic())))
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            if process.returncode:
                with log.open("rb") as source:
                    source.seek(max(start_offset, log.stat().st_size - 16_384))
                    errors = source.read().decode(errors="replace")
                oom = any(cue in errors.casefold() for cue in (
                    "cuda out of memory", "cuda error: out of memory", "cudaerroroutofmemory", "cublas_status_alloc_failed",
                ))
                raise JobError(f"{runner} exit={process.returncode}; log {log}\n"
                               + "\n".join(errors.splitlines()[-7:]), oom=oom)
    result = read_json(result_path)
    result["peak_process_mib"] = peak
    if measure and peak > 0:
        result["peak_source"] = "nvidia-smi_and_torch"
    result["peak_vram_mib"] = max(peak, result["peak_reserved_mib"])
    if measure and (peak <= 0 or result["peak_vram_mib"] >= VRAM_LIMIT_MIB):
        result["status"] = "REJECTED"
        atomic_json(result_path, result)
        if peak <= 0:
            raise JobError(f"nvidia-smi did not observe GPU memory for {runner}; log {log}")
        raise JobError(f"VRAM {result['peak_vram_mib']} MiB exceeds the limit; log {log}", oom=True)
    atomic_json(result_path, result)
    return result
