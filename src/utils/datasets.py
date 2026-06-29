"""Dataset / iterator helpers used by the cached head-training pipeline.

Two classes are provided:

* :class:`CachedTensorDataset` — a thin :class:`torch.utils.data.Dataset`
  view over a dict of pre-computed tensors. Used when the regular
  PyTorch ``DataLoader`` workflow is desired (e.g. for shuffling /
  multi-worker prefetch via the standard ``DataLoader``).

* :class:`CachedBatchIterator` — a lightweight in-process iterator that
  builds GPU batches directly from CPU-pinned tensors via a
  double-buffered async H2D copy on a dedicated CUDA stream. This
  bypasses ``DataLoader`` entirely and is the fastest way to feed an
  in-memory cache (e.g. cached backbone hidden states) into the head.

Both classes operate on cache dicts of the form
``{key: tensor[N, ...]}`` where the leading dimension is the sample
axis. They are intentionally agnostic about which tensors live in the
cache; the user (typically :class:`Trainer.build_backbone_cache`)
decides what to put in.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch.utils.data import Dataset


class CachedTensorDataset(Dataset):
    """Dataset view over a dict of cached pretrain tensors.

    All tensors must share the same length along the leading axis. Each
    ``__getitem__`` returns a ``{key: tensor[idx]}`` dict that the user's
    collate function can stack into a batch.
    """

    def __init__(self, cache: dict[str, torch.Tensor]):
        keys = list(cache.keys())
        if not keys:
            raise ValueError("CachedTensorDataset requires a non-empty cache dict")
        n = cache[keys[0]].size(0)
        for k in keys:
            if cache[k].size(0) != n:
                raise ValueError(
                    f"CachedTensorDataset: tensor '{k}' has length {cache[k].size(0)} "
                    f"but expected {n}"
                )
        self.cache = cache
        self.keys = keys
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {key: self.cache[key][idx] for key in self.keys}


class CachedBatchIterator:
    """Async-prefetched batch iterator over a CPU-resident cache.

    Used during head-only training phases where the backbone outputs
    have been pre-computed once into a CPU-pinned cache. Standard
    ``DataLoader`` is overkill (and adds worker process overhead) for
    this in-memory case, so we ship a minimal iterator that:

    1. Picks indices for a batch (random permutation if ``shuffle=True``).
    2. Gathers the per-key slices into a pre-allocated pinned staging
       buffer on the CPU side.
    3. Issues an async H2D ``copy_`` on a dedicated CUDA stream so the
       transfer overlaps with the previous batch's compute.

    A pair of staging buffers is double-buffered to avoid the race where
    the CPU writes a new batch into the same pinned buffer that a
    previous DMA read is still consuming. Per-buffer events guard each
    re-use.

    On CPU devices the iterator falls back to a simple synchronous slice
    (useful for unit tests / debugging).
    """

    def __init__(
        self,
        cache,
        batch_size,
        device="cuda",
        shuffle=True,
        postprocess_fn: Optional[Callable[[dict], dict]] = None,
    ):
        self._cache = cache
        self._keys = list(cache.keys())
        self._bs = int(batch_size)
        self._n = cache[self._keys[0]].size(0)
        self._device = torch.device(device)
        self._shuffle = shuffle
        # Called on each batch after the H2D copy has completed (and,
        # on CUDA, after the compute stream has synchronised against
        # the staging stream) — so tensors are live on the compute
        # stream. Typical use: draw fresh CFM ``(t, noise)`` on GPU per
        # batch and / or replicate cached tensors k-fold for multi-noise
        # variance reduction. Runs outside any compiled graph, so
        # stochastic draws do not trigger recompiles.
        self._postprocess_fn = postprocess_fn

        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CachedBatchIterator requires CUDA, but torch.cuda.is_available() is False"
            )

        # Double-buffered staging tensors. Pinned memory enables true
        # async H2D copies on CUDA; on CPU we just allocate plain tensors.
        use_pinned = self._device.type == "cuda"
        self._pin_bufs = [
            {
                k: torch.empty(self._bs, *v.shape[1:], dtype=v.dtype, pin_memory=use_pinned)
                for k, v in cache.items()
            }
            for _ in range(2)
        ]

        if self._device.type == "cuda":
            self._stream = torch.cuda.Stream(device=self._device)
            self._buf_events = [torch.cuda.Event() for _ in range(2)]
            self._buf_in_flight = [False, False]
        else:
            self._stream = None
            self._buf_events = None
            self._buf_in_flight = None

    def __len__(self):
        return self._n // self._bs

    def _prefetch(self, idx, buf_idx):
        """Gather a batch into pin_buf[buf_idx], then queue async H2D."""
        if self._device.type != "cuda":
            return {k: self._cache[k][idx].to(self._device) for k in self._keys}

        # Wait for any previous DMA out of this staging buffer to finish
        # before overwriting it.
        if self._buf_in_flight[buf_idx]:
            self._buf_events[buf_idx].synchronize()

        pin_buf = self._pin_bufs[buf_idx]
        for k in self._keys:
            pin_buf[k].copy_(self._cache[k][idx])

        batch = {}
        with torch.cuda.stream(self._stream):
            for k in self._keys:
                batch[k] = pin_buf[k].to(self._device, non_blocking=True)
            self._buf_events[buf_idx].record(self._stream)

        self._buf_in_flight[buf_idx] = True
        return batch

    def __iter__(self):
        idx = torch.randperm(self._n) if self._shuffle else torch.arange(self._n)
        n_full = len(self) * self._bs
        if n_full == 0:
            return

        # CPU-only fallback
        if self._device.type != "cuda":
            for i in range(0, n_full, self._bs):
                batch = {k: self._cache[k][idx[i : i + self._bs]].to(self._device) for k in self._keys}
                if self._postprocess_fn is not None:
                    batch = self._postprocess_fn(batch)
                yield batch
            return

        current_stream = torch.cuda.current_stream(self._device)
        buf_idx = 0
        next_batch = self._prefetch(idx[: self._bs], buf_idx)

        for i in range(self._bs, n_full, self._bs):
            current_stream.wait_stream(self._stream)
            current = next_batch
            for t in current.values():
                t.record_stream(current_stream)
            buf_idx = 1 - buf_idx
            next_batch = self._prefetch(idx[i : i + self._bs], buf_idx)
            if self._postprocess_fn is not None:
                current = self._postprocess_fn(current)
            yield current

        current_stream.wait_stream(self._stream)
        for t in next_batch.values():
            t.record_stream(current_stream)
        if self._postprocess_fn is not None:
            next_batch = self._postprocess_fn(next_batch)
        yield next_batch
