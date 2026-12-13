from __future__ import annotations

import argparse
from pathlib import Path

from src.contracts import atomic_json, read_json
from src.candidate_stacking import run_tree


def main(algorithm):
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True, help="Path to a nested stacking fold job JSON")
    job = read_json(parser.parse_args().job)
    if job["settings"]["runner"] != algorithm:
        raise ValueError("runner differs from job configuration")
    directory = Path(job["output"])
    directory.mkdir(parents=True, exist_ok=True)
    result = run_tree(algorithm, job, job["settings"], directory)
    atomic_json(directory / "fit.json", {**result, "status": "OK", "peak_vram_mib": 0, "peak_source": "cpu"})
