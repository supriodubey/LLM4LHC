"""
Miscellaneous low-level utilities used across the JetLLM project.

Contents:
- ``get_device``: returns the CUDA device (rank-aware for DDP).
- ``get_rank``, ``get_local_rank``, ``get_world_size``, ``is_main_process``:
  DDP helper functions that read torchrun environment variables.
- ``unwrap_model``: strips DDP and torch.compile wrappers to get the raw nn.Module.
- ``DTYPE_MAP``: string-to-``torch.dtype`` lookup used by config-driven code.
- ``flatten_dict``: recursively flattens nested dicts into dot-separated keys,
  which is handy for logging hyper-parameters or converting OmegaConf objects.
"""

import logging
import os
from collections.abc import Mapping

import torch

LOGGER = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# DDP utilities (read torchrun-set environment variables)
# ---------------------------------------------------------------------------

def get_rank() -> int:
    """Return the global rank of this process (0 for non-DDP runs)."""
    return int(os.environ.get("RANK", 0))

def get_local_rank() -> int:
    """Return the local rank (GPU index on this node, 0 for non-DDP runs)."""
    return int(os.environ.get("LOCAL_RANK", 0))

def get_world_size() -> int:
    """Return the total number of processes (1 for non-DDP runs)."""
    return int(os.environ.get("WORLD_SIZE", 1))

def is_main_process() -> bool:
    """Return True if this is the rank-0 process (or a non-DDP run)."""
    return get_rank() == 0


def get_device() -> torch.device:
    """Return the CUDA device for this process.

    In DDP mode, each process uses ``cuda:LOCAL_RANK``.
    In single-GPU mode, falls back to ``cuda:0``.
    """
    local_rank = get_local_rank()
    return torch.device(f"cuda:{local_rank}")


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Unwrap any combination of DDP and torch.compile wrappers.

    Both wrap orders occur in this codebase: legacy code used
    ``DDP(compile(raw))``; the current path is ``compile(DDP(raw))``
    (DDP first, then compile, so dynamo's ``DDPOptimizer`` can split
    the graph at allreduce-bucket boundaries). Iterate until neither
    wrapper attribute exists so callers don't need to know the order.
    """
    while True:
        if hasattr(model, "module"):        # DistributedDataParallel
            model = model.module
        elif hasattr(model, "_orig_mod"):   # torch.compile
            model = model._orig_mod
        else:
            return model


# Lookup table that maps human-readable dtype strings (used in YAML configs)
# to the corresponding PyTorch dtype objects.
DTYPE_MAP: dict[str, torch.dtype] = {
      "float32": torch.float32,
      "float16": torch.float16,
      "bfloat16": torch.bfloat16,
      "float64": torch.float64
}


def flatten_dict(d, parent_key="", sep="."):
    """Recursively flatten a nested dictionary with string keys.

    Example::

        >>> flatten_dict({"a": {"b": 1, "c": 2}})
        {"a.b": 1, "a.c": 2}
    """
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, Mapping):
            items.extend(flatten_dict(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)
