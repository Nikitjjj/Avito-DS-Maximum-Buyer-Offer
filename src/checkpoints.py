"""Atomic price refinement model persistence, separate from optimizer checkpoints."""
from __future__ import annotations
import os
import tempfile
from pathlib import Path
import torch


def atomic_torch_save(path, payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd, temporary=tempfile.mkstemp(prefix='.checkpoint-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as handle:
            torch.save(payload,handle)
            handle.flush();os.fsync(handle.fileno())
        os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)


def save_weights(path, module, **metadata):
    weights={name:value.detach().cpu() for name,value in module.state_dict().items()}
    atomic_torch_save(path,{'state_dict':weights,'metadata':metadata})


def save_native_model(path, save_function):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd, temporary=tempfile.mkstemp(prefix='.model-',suffix='.tmp',dir=path.parent);os.close(fd)
    try:
        save_function(temporary)
        with open(temporary,'rb') as handle:os.fsync(handle.fileno())
        os.replace(temporary,path)
    finally:
        if os.path.exists(temporary):os.unlink(temporary)
