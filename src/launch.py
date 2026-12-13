"""Run an experiment in its own Python process from the project root."""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def runtime_environment():
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(ROOT / ".hf"))
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    env.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(name, "4")
    return env


def run(module, *options):
    os.chdir(ROOT)
    argv = [sys.executable, "-u", "-m", f"src.jobs.{module}", *options]
    os.execve(sys.executable, argv, runtime_environment())


def run_experiment(description, experiments):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("experiment", choices=experiments)
    parser.add_argument("options", nargs=argparse.REMAINDER, help="Options for the selected experiment")
    args = parser.parse_args()
    run(*experiments[args.experiment], *args.options)
