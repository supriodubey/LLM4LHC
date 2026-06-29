"""Shared-prefix HF DynamicCache subclass for autoregressive sampling.

Why this exists
---------------
``Qwen2ForEventGen.prepare_sampling`` runs the prefix forward at batch=1
(``DynamicCache`` of shape ``(1, H_kv, P, d)`` per layer) and then
``_expand_cache`` repeats it B-fold (``.expand(B, ...).contiguous()``) so
HF's ``DynamicLayer.update`` can ``torch.cat`` along the seq-len axis on
each generation step. At large ``P`` and large sampling ``B`` this
B-fold materialisation eats the whole GPU:

  per-layer K/V cache = B · H_kv · P · d · 2 bytes (bf16) × 2 (K+V)
  across n_layers = B · P · 12 KB ·
  e.g. (B=10000, P=1000, n_layers=24, Qwen2.5-0.5B) ≈ **120 GB**

There's no backward in sampling, so this isn't an *activation* cost —
it's the cache itself being materialised B-fold for the whole
generation loop. Reducing it is the inference-time analog of the
"split prefix attention" memory trick used for training (see
the prefix-KV cache note).

What this cache does
--------------------
For each layer:
  * ``prefix_keys`` / ``prefix_values`` — the original ``(1, H_kv, P, d)``
    tensor returned by the prefix forward; **never B-fold materialised**.
  * ``self.keys`` / ``self.values`` — per-batch *suffix* tensors only,
    shape ``(B, H_kv, t, d)`` where ``t`` is the number of generated
    tokens so far (initially 0).

``update()`` appends new K/V to the suffix only, then assembles the
full ``(B, H_kv, P+t, d)`` K/V on the fly via
``torch.cat([prefix.expand(B, …), suffix], dim=-2)``. The materialisation
is *transient* — used for one attention call and freed before the next
layer runs. Per-step peak memory drops from
``B · (P+t) · n_layers``  to  ``B · (P+t)`` (one layer at a time) plus
``B · t · n_layers`` (suffix only) plus a single ``P``-sized prefix
reference shared across layers.

Usage
-----
Built by patching :func:`Qwen2ForEventGen._expand_cache` to construct a
``SharedPrefixDynamicCache`` instead of an eagerly-expanded
``DynamicCache``. The ``past_key_values=…`` kwarg flows through HF's
forward unchanged — the cache implements the public ``update``,
``get_seq_length``, ``__len__`` interface that the model forward
relies on. Numerically equivalent to the eager DynamicCache to FA-
deterministic noise, since both call the same flash kernel with K/V
tensors that are byte-equal modulo the storage layout (one is built
contiguously upfront, the other contiguously on each call).
"""
from __future__ import annotations

from typing import Any

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer


class _SharedPrefixDynamicLayer(DynamicLayer):
    """Per-layer cache with a shared prefix and a per-batch suffix.

    Storage model:
      * ``prefix_keys`` / ``prefix_values``: ``(1, H_kv, P, d)`` —
        held by reference, NEVER materialised B-fold.
      * ``self.keys`` / ``self.values`` (inherited from DynamicLayer):
        ``(B, H_kv, t, d)`` suffix that grows by one token per
        ``update()`` call.

    ``update()`` returns the full ``(B, H_kv, P+t, d)`` K/V each step,
    materialised on the fly. The materialised tensor is local to the
    attention call and freed before the next layer's attention runs.
    """

    def __init__(self, prefix_keys: torch.Tensor, prefix_values: torch.Tensor):
        super().__init__()
        # Hold by reference — these come from the batch=1 prefix forward
        # and are shared across every event in the sampling batch.
        if prefix_keys.shape[0] != 1 or prefix_values.shape[0] != 1:
            raise ValueError(
                "SharedPrefixDynamicLayer expects prefix tensors of shape "
                f"(1, H_kv, P, d); got K shape {tuple(prefix_keys.shape)} "
                f"and V shape {tuple(prefix_values.shape)}."
            )
        self.prefix_keys = prefix_keys
        self.prefix_values = prefix_values
        self._prefix_len = int(prefix_keys.shape[-2])

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Lazy-init the suffix on the first call, then always cat the
        # new K/V — same flow as HF's ``DynamicLayer.update`` (which
        # initialises ``self.keys`` to a length-0 tensor and lets the
        # cat below extend it on every call). The earlier ``if/else``
        # version skipped the cat on the first call and returned only
        # the prefix.
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)
        self.keys = torch.cat([self.keys, key_states], dim=-2)
        self.values = torch.cat([self.values, value_states], dim=-2)

        # Build the full K/V on the fly. ``expand`` is a stride-0 view
        # (no copy), but ``torch.cat`` materialises a contiguous output.
        # Memory peak is one layer's full K/V — freed when the
        # attention call returns.
        B = self.keys.shape[0]
        prefix_k = self.prefix_keys.expand(B, -1, -1, -1)
        prefix_v = self.prefix_values.expand(B, -1, -1, -1)
        full_keys = torch.cat([prefix_k, self.keys], dim=-2)
        full_values = torch.cat([prefix_v, self.values], dim=-2)
        return full_keys, full_values

    def get_seq_length(self) -> int:
        suffix_len = int(self.keys.shape[-2]) if self.is_initialized else 0
        return self._prefix_len + suffix_len


class SharedPrefixDynamicCache(DynamicCache):
    """``DynamicCache`` whose layers share the prefix K/V across the batch.

    Constructed from an existing batch=1 ``DynamicCache`` (the output of
    the prefix forward) — the per-layer ``(1, H_kv, P, d)`` tensors are
    handed to :class:`_SharedPrefixDynamicLayer` instances and *never*
    materialised B-fold for any value of ``B``. The growing suffix is
    real per-batch storage.

    Public-API-compatible with HF's ``DynamicCache`` for everything the
    Qwen2 sampling forward calls: ``update``, ``get_seq_length``,
    ``__len__``. Other methods are inherited from the base class — most
    are unused at sampling time, and the ones that *are* used
    (``get_seq_length``, ``__len__``) work correctly on the
    ``self.layers`` list our ``__init__`` builds.
    """

    def __init__(self, prefix_cache: DynamicCache):
        # Bypass DynamicCache.__init__'s ddp/config plumbing — sampling
        # rebuilds the cache fresh per call and doesn't need either.
        super().__init__()
        # Replace the auto-generated empty layers with our shared-prefix
        # variant, one per layer in the source prefix cache.
        self.layers = [
            _SharedPrefixDynamicLayer(layer.keys, layer.values)
            for layer in prefix_cache.layers
        ]

    def __len__(self) -> int:
        return len(self.layers)
