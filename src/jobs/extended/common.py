"""Shared paths and training state for the two auxiliary models."""
import os

from src.jobs.llm_ensemble.common import rng_state
from src.launch import ROOT

OUT = ROOT / "artifacts/auxiliary_models"

def setup_env():
    os.environ.setdefault('HF_HOME', str(ROOT/'.hf'))
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('DISABLE_SAFETENSORS_CONVERSION', '1')
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(name, '4')


def checkpoint_bundle(model, optimizer, scheduler, epoch, next_row):
    return {
        'model': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
        'rng': rng_state(), 'epoch': epoch, 'next_row': next_row,
    }
