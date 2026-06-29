"""Prefix KV cache for position-masked replacement training (CPU-pinned, packed-varlen).

Idea
----
When replacement runs with ``position_mask=physics_only``, the trained
copy runs only at the physics positions; the frozen original runs at the
text-prompt token positions. For a fixed set of backbone weights, the
per-layer key/value tensors at those positions are therefore a
deterministic function of the prefix tokens alone — they do *not* depend
on the replacement copies or on the physics tokens that follow.

This module precomputes the per-layer K,V tensors of the text prefix
**once** at the start of a replacement phase, stores them on pinned CPU memory
(one tensor per (proc, layer) in shape ``(P, H_kv, d)``), and streams
them into the batch via the dataloader. The custom packed flash
attention forward then merges the prefix K,V with the suffix K,V
(produced by the layer's own W_K/W_V projection) via a single
out-of-place ``index_copy``, and calls ``flash_attn_varlen_func`` on
the combined packed tensors.

Why CPU-pinned storage
----------------------
Earlier versions kept one HF ``DynamicCache`` per process on GPU,
which OOM'd with ~1000+ processes and image prefixes. CPU-pinned
storage scales with host RAM (far larger than VRAM), and pinned
memory supports async H2D if profiling ever shows it's the
bottleneck.

Why packed-varlen instead of batched
------------------------------------
The rest of the training pipeline uses ``flash_attn_varlen_func`` via
packed layouts with ``cu_seqlens``. The old prefix-cache path was the
only place that diverged from this (forced batched by HF's
``DynamicCache.update()``). The new path unifies both.

Caveats
-------
- The cache is **per-process**: different processes typically have
  different user-prompt prefixes, so we keep one entry per
  ``proc_idx``.
- The cache is invalidated whenever backbone weights change — i.e.
  rebuilt at every phase entry, never reused across phases.
- GPU non-determinism (BF16 reductions, kernel selection) means two
  fresh forwards through the same prefix produce slightly different KVs.
  We bake in one specific noise realisation and trust the model to
  learn around it. A drift sanity-check is run at build time and a
  warning is emitted if the drift exceeds a configurable threshold.
- Sampling currently rebuilds its own prefix cache via
  ``prepare_sampling``. Long-term, sampling should reuse the
  training-time cache to eliminate train-vs-sample drift; that's a
  follow-up.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from src.utils.logger import LOGGER, get_component_logger

# Force the flash-attn backward path to its deterministic algorithm
# during the prefix-KV cache build.  The build itself is forward-only
# (no backward), so this flag is currently a no-op for FA's runtime —
# but setting it explicitly here documents intent and protects against
# future code paths that route a gradient through the cache build.
# Sampling time deliberately does NOT enable this; per-step sampling
# leaves ``deterministic`` at its existing default.  Use ``setdefault``
# so callers can override via env var before importing the module.
os.environ.setdefault("FLASH_ATTENTION_DETERMINISTIC", "1")


# Single source of truth: maps ``training.prefix_attention_mode`` to the
# ``prefix_attention_kernel`` the dispatcher routes on
# (``src/models/LLM/utils/packed_flash_attention.py``
# ``_prefix_packed_flash_attention_forward``). The public build ships a
# single split kernel (``hydragen_dq_triton``). Consumed by
# ``pack_prefix_into_batch`` (training / test-MSE) and by the opt-in
# sample-time hydragen decode (``partonlevel.experiment.sample_process``).
SPLIT_ATTENTION_MODE_TO_KERNEL = {
    "hydragen_dq_triton": "hydragen_dq_triton",
}


@dataclass
class PrefixKVCache:
    """Per-process precomputed prefix KV tensors on pinned CPU.

    Storage layout is one 4-D tensor per proc of shape
    ``(num_layers, P_proc, H_kv, d)`` — the layer axis is stacked so
    ``pack_prefix_into_batch`` can copy an event's entire prefix (all
    layers) in a single slice-copy instead of a ``num_layers``-iteration
    Python loop. Downstream attention indexes
    ``prefix_k_stacked[layer_idx]`` which is agnostic to this change.

    Attributes
    ----------
    prefix_k : dict[int, Tensor]
        Mapping ``proc_idx -> K`` with ``K`` shape
        ``(num_layers, P_proc, H_kv, d)`` on pinned CPU memory.
    prefix_v : dict[int, Tensor]
        Same for V.
    prefix_lens : dict[int, int]
        Mapping ``proc_idx -> P_proc`` (prefix length in tokens).
    num_layers : int
        Number of attention layers (same for every proc).
    num_kv_heads : int
        Number of KV heads (same for every proc).
    head_dim : int
        Per-head dim (same for every proc).
    dtype : torch.dtype
        dtype used for stored K,V (typically bf16).
    """

    prefix_k: dict[int, torch.Tensor] = field(default_factory=dict)
    prefix_v: dict[int, torch.Tensor] = field(default_factory=dict)
    prefix_lens: dict[int, int] = field(default_factory=dict)
    num_layers: int = 0
    num_kv_heads: int = 0
    head_dim: int = 0
    dtype: torch.dtype = torch.bfloat16

    def __len__(self) -> int:
        return len(self.prefix_k)

    def __contains__(self, proc_idx: int) -> bool:
        return int(proc_idx) in self.prefix_k

    def get(self, proc_idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return ``(k_stacked, v_stacked, prefix_len)`` for the given proc.

        The returned K/V tensors have shape ``(num_layers, P_proc, H_kv, d)``.
        """
        proc_idx = int(proc_idx)
        if proc_idx not in self.prefix_k:
            raise KeyError(f"PrefixKVCache has no entry for proc_idx={proc_idx}")
        return self.prefix_k[proc_idx], self.prefix_v[proc_idx], self.prefix_lens[proc_idx]

    def clear(self) -> None:
        self.prefix_k.clear()
        self.prefix_v.clear()
        self.prefix_lens.clear()


@torch.inference_mode()
def build_prefix_kv_cache(
    model: nn.Module,
    *,
    process_prefixes: dict[int, dict[str, torch.Tensor]],
    device: torch.device,
    drift_threshold: float = 1e-2,
    run_drift_check: bool = True,
    process_names: dict[int, str] | None = None,
) -> PrefixKVCache:
    """Run the (frozen-backbone) model on each unique prefix once and
    populate a :class:`PrefixKVCache` on pinned CPU memory.

    For each process, a temporary HF ``DynamicCache`` is populated by a
    single forward pass over the prefix. Per-layer ``(1, H_kv, P, d)``
    key/value tensors are then reshaped to ``(P, H_kv, d)``, moved to
    pinned CPU, and the GPU ``DynamicCache`` is released before moving
    to the next process. This keeps the peak GPU footprint at one
    prefix worth of KV rather than all processes at once.

    Parameters
    ----------
    model
        The unwrapped backbone model. Must be in eval mode and have its
        backbone weights frozen for the cache to remain valid.
    process_prefixes
        Mapping ``proc_idx -> prefix kwargs``. Each entry is the dict
        the model's forward needs to process the *prefix only* — at
        minimum ``input_ids`` and the special-token position kwargs that
        live within the prefix region. Position-id wiring is handled
        internally.
    device
        The device to run the prefix forward on.
    drift_threshold
        Maximum allowed relative drift between two consecutive prefix
        forwards (used to validate that the cached values aren't
        significantly affected by GPU non-determinism). Exceeding this
        emits a ``LOGGER.warning`` but does not raise.
    run_drift_check
        If ``True``, run a second forward per process to measure drift
        and emit a warning if it exceeds ``drift_threshold``. Doubles
        cache-build compute (including the ViT forward on multimodal
        backbones) — disable for production runs where the drift has
        already been validated.

    Returns
    -------
    PrefixKVCache
        The populated cache with tensors on pinned CPU memory.
    """
    from transformers.cache_utils import DynamicCache

    cache = PrefixKVCache()

    n_procs = len(process_prefixes)
    LOGGER.info(f"[PrefixKVCache] Building cache for {n_procs} processes (CPU-pinned storage)")

    def _proc_logger(proc_idx: int) -> Any:
        if process_names is None:
            return LOGGER
        name = process_names.get(int(proc_idx))
        if not name:
            return LOGGER
        return get_component_logger("process", name)

    # Install an all-False replacement routing mask for every
    # cache-build forward. This makes the cached prefix represent the
    # frozen-original behavior at every prefix position regardless of
    # the trained copy's state — matching the training-time invariant
    # (training caches are built at phase entry, where the replacement
    # ``trained`` copy is init='pretrained' and so equals the frozen
    # original, keeping the cache exact). Without this, an
    # eval-time cache rebuild on a trained model would bake the
    # trained copy's output into chat-template positions and
    # produce different K/V than training. See plan: train/eval cache
    # equivalence.
    from src.networks.replacement import (
        install_position_routing_from_mask,
        clear_position_routing,
    )

    was_training = model.training
    model.eval()
    try:
        drift_max = 0.0
        for i, (proc_idx, prefix_kwargs) in enumerate(sorted(process_prefixes.items())):
            kwargs_dev = {
                k: (v.to(device) if torch.is_tensor(v) else v)
                for k, v in prefix_kwargs.items()
            }

            input_ids = kwargs_dev["input_ids"]
            prefix_len = int(input_ids.shape[-1])
            zero_mask = torch.zeros(
                1, prefix_len, dtype=torch.bool, device=input_ids.device,
            )

            install_position_routing_from_mask(
                model, zero_mask, expected_shape=(1, prefix_len),
            )
            try:
                dyn_cache = DynamicCache()
                _ = model(
                    **kwargs_dev,
                    past_key_values=dyn_cache,
                    use_cache=True,
                    return_dict=True,
                )
            finally:
                clear_position_routing(model)

            if run_drift_check:
                try:
                    install_position_routing_from_mask(
                        model, zero_mask, expected_shape=(1, prefix_len),
                    )
                    check_cache = DynamicCache()
                    _ = model(
                        **kwargs_dev,
                        past_key_values=check_cache,
                        use_cache=True,
                        return_dict=True,
                    )
                    clear_position_routing(model)
                    k0 = dyn_cache.layers[0].keys
                    k1 = check_cache.layers[0].keys
                    drift = ((k0 - k1).abs() / (k0.abs() + 1e-6)).max().item()
                    drift_max = max(drift_max, drift)
                    del check_cache
                except Exception as exc:
                    _proc_logger(proc_idx).warning(
                        f"[PrefixKVCache] Drift check failed for proc_idx={proc_idx}: {exc}"
                    )

            # Extract per-layer K,V: reshape (1, H_kv, P, d) -> (P, H_kv, d),
            # stack along a new leading layer axis, and store one pinned
            # (num_layers, P, H_kv, d) tensor per proc. Allocating the
            # stacked tensor directly (rather than stack-then-pin) guarantees
            # the output is pinned — torch.stack does not inherit pinning.
            num_layers = len(dyn_cache.layers)
            layer0 = dyn_cache.layers[0]
            H_kv = int(layer0.keys.shape[1])
            head_dim = int(layer0.keys.shape[3])
            k_dtype = layer0.keys.dtype

            k_stacked = torch.empty(
                (num_layers, prefix_len, H_kv, head_dim),
                dtype=k_dtype, pin_memory=True,
            )
            v_stacked = torch.empty(
                (num_layers, prefix_len, H_kv, head_dim),
                dtype=k_dtype, pin_memory=True,
            )
            for layer_idx in range(num_layers):
                layer = dyn_cache.layers[layer_idx]
                k_cpu = layer.keys.squeeze(0).permute(1, 0, 2).contiguous().to("cpu")
                v_cpu = layer.values.squeeze(0).permute(1, 0, 2).contiguous().to("cpu")
                k_stacked[layer_idx].copy_(k_cpu)
                v_stacked[layer_idx].copy_(v_cpu)

            if cache.num_layers == 0:
                cache.num_layers = num_layers
                cache.num_kv_heads = H_kv
                cache.head_dim = head_dim
                cache.dtype = k_dtype

            cache.prefix_k[int(proc_idx)] = k_stacked
            cache.prefix_v[int(proc_idx)] = v_stacked
            cache.prefix_lens[int(proc_idx)] = prefix_len

            # Free the GPU cache for this proc before building the next.
            del dyn_cache

            proc_log = _proc_logger(proc_idx)
            proc_log.info(
                f"[PrefixKVCache]  proc_idx={proc_idx} prefix_len={prefix_len} "
                f"({i+1}/{n_procs})"
            )
            if (i == 0 or i == n_procs - 1) and proc_log is not LOGGER:
                LOGGER.info(
                    f"[PrefixKVCache]  proc_idx={proc_idx} prefix_len={prefix_len} "
                    f"({i+1}/{n_procs})"
                )

        # Free GPU scratch after all procs have been processed.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        if was_training:
            model.train()

    if run_drift_check:
        if drift_max > drift_threshold:
            LOGGER.warning(
                f"[PrefixKVCache] Max prefix-KV drift across two forwards = "
                f"{drift_max:.3e}, exceeds threshold {drift_threshold:.1e}. "
                "Cached prefix may not be representative; consider lower "
                "non-determinism (TF32 off, deterministic algorithms) or "
                "rebuild the cache more often."
            )
        else:
            LOGGER.info(
                f"[PrefixKVCache] Max prefix-KV drift = {drift_max:.3e} "
                f"(threshold {drift_threshold:.1e}) — OK"
            )
    else:
        LOGGER.info("[PrefixKVCache] Drift check disabled (run_drift_check=False)")

    return cache


def pack_prefix_into_batch(
    *,
    proc_idx_per_event: list[int],
    suffix_lens_per_event: list[int],
    prefix_kv_cache: PrefixKVCache,
    pin_memory: bool = False,
    single_process: bool = False,
    shared_prefix: bool = True,
    attention_mode: str = "stacked",
) -> dict[str, Any]:
    """Build the packed-varlen prefix tensors + index metadata for a batch.

    Returns a dict of tensors (CPU, pinned by default) that the
    suffix-only collate can merge into its output batch. The trainer's
    ``_to_device_batch`` will then H2D-transfer these alongside every
    other tensor in the batch.

    Tensors produced
    ----------------
    * ``prefix_k_stacked: (num_layers, ΣT_i, H_kv, d)`` — prefix K for
      every layer, pre-placed in the final packed positions. Suffix
      slots are uninitialised (``torch.empty``) and will be filled by
      the attention layer's own projection at forward time.
    * ``prefix_v_stacked: (num_layers, ΣT_i, H_kv, d)`` — same for V.
    * ``prefix_slots: LongTensor(ΣP_i,)`` — indices into the packed
      ``(ΣT_i,)`` layout that hold prefix tokens.
    * ``suffix_slots: LongTensor(ΣS_i,)`` — indices for suffix tokens.
    * ``cu_seqlens_q: Int32Tensor(B+1,)`` = ``[0, S_0, S_0+S_1, …]``.
    * ``cu_seqlens_k: Int32Tensor(B+1,)`` = ``[0, T_0, T_0+T_1, …]``
       where ``T_i = P_i + S_i``.
    * ``max_seqlen_q: int``, ``max_seqlen_k: int``.
    * ``suffix_position_ids: Int64Tensor(ΣS_i,)`` — each suffix token's
      global position in its own sequence, i.e. per event
      ``[P_i, P_i+1, …, P_i+S_i-1]`` concatenated across events. RoPE
      uses these so the suffix K matches the prefix K's positional
      space.

    Parameters
    ----------
    proc_idx_per_event
        One proc_idx per event in the batch. Repeats allowed (e.g.
        ``one_process_per_batch=True`` produces B copies of the same
        proc_idx).
    suffix_lens_per_event
        One suffix length S_i per event.
    prefix_kv_cache
        The CPU-pinned cache.
    pin_memory
        Allocate the output tensors in pinned memory. Default ``False``
        because this helper runs inside DataLoader fork workers where
        CUDA is uninitialised — pinning would raise ``CUDA error:
        initialization error``. The parent DataLoader's
        ``pin_memory=True`` pins the full collated dict after the worker
        returns, so leaving these unpinned is correct and perf-neutral.
        Pass ``True`` only when calling from the main process (e.g.
        unit tests).
    single_process
        When ``True`` the caller guarantees every event shares the same
        ``proc_idx`` (and therefore the same prefix length ``P`` and
        suffix length ``S``). Routes through a ``torch.arange``-based
        fast path that builds every index tensor in O(1) Python work
        and fills ``prefix_{k,v}_stacked`` with a single broadcast
        ``.copy_()`` per K/V. Default ``False`` keeps the per-event
        generic path.
    """
    num_layers = prefix_kv_cache.num_layers
    H_kv = prefix_kv_cache.num_kv_heads
    d = prefix_kv_cache.head_dim
    dtype = prefix_kv_cache.dtype
    B = len(proc_idx_per_event)

    if single_process:
        # Every event has the same P and S; closed-form index tensors.
        p0 = int(proc_idx_per_event[0])
        P = int(prefix_kv_cache.prefix_lens[p0])
        S = int(suffix_lens_per_event[0])
        T = P + S
        total_T = B * T

        b_idx = torch.arange(B, dtype=torch.long)
        row_off = b_idx * T                                     # (B,)
        prefix_slots = (
            row_off[:, None] + torch.arange(P, dtype=torch.long)[None, :]
        ).reshape(-1)                                           # (B*P,)
        suffix_slots = (
            row_off[:, None] + (P + torch.arange(S, dtype=torch.long))[None, :]
        ).reshape(-1)                                           # (B*S,)
        suffix_position_ids_t = (
            P + torch.arange(S, dtype=torch.long)
        ).repeat(B)                                             # (B*S,)

        cu_seqlens_q = (
            torch.arange(B + 1, dtype=torch.int32) * S
        ).contiguous()
        cu_seqlens_k = (
            torch.arange(B + 1, dtype=torch.int32) * T
        ).contiguous()

        max_seqlen_q = S
        max_seqlen_k = T

        common = {
            "prefix_slots": prefix_slots,
            "suffix_slots": suffix_slots,
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_k": cu_seqlens_k,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_k": max_seqlen_k,
            "suffix_position_ids": suffix_position_ids_t,
        }

        _SPLIT_MODES = tuple(SPLIT_ATTENTION_MODE_TO_KERNEL)
        if attention_mode in _SPLIT_MODES:
            # Split prefix-attention path: K_full is rebuilt transiently
            # in both forward and backward instead of being saved as
            # activation. Saved K/V activation per layer drops from
            # ``O(B·(P+S))`` to ``O(B·S)`` plus a single ``P``-sized
            # prefix reference shared with all layers.
            #
            # One kernel, gated on ``prefix_attention_kernel``:
            #
            # - ``"hydragen_dq_triton"``: flash_attn for the frozen prefix
            #   with a Triton dQ-only backward (dK_p / dV_p skipped) + a
            #   compiled suffix einsum + online-softmax merge. K_full is
            #   never materialised.
            return {
                "prefix_k_shared": prefix_kv_cache.prefix_k[p0],
                "prefix_v_shared": prefix_kv_cache.prefix_v[p0],
                "shared_prefix_B": B,
                "shared_prefix_P": P,
                "shared_prefix_S": S,
                # Single-flag opt-in; dispatcher routes on this.
                "use_split_attention": True,
                # Sub-routing inside the split branch:
                "prefix_attention_kernel": SPLIT_ATTENTION_MODE_TO_KERNEL[attention_mode],
                **common,
            }

        if shared_prefix:
            # Emit the cached (num_layers, P, H_kv, d) tensors *by
            # reference*. No B-fold allocation, no B-fold copy, no
            # H2D of a B-duplicated buffer. The attention kernel in
            # _prefix_packed_flash_attention_forward builds the packed
            # K on GPU from this shared source plus the per-event
            # suffix K/V produced by that layer's W_K projection.
            return {
                "prefix_k_shared": prefix_kv_cache.prefix_k[p0],
                "prefix_v_shared": prefix_kv_cache.prefix_v[p0],
                "shared_prefix_B": B,
                "shared_prefix_P": P,
                "shared_prefix_S": S,
                **common,
            }

        # Legacy-stacked path retained for A/B comparison and as a
        # fallback if flash-attn can't consume the shared layout on a
        # given hardware/version combo.
        prefix_k_stacked = torch.empty(
            (num_layers, total_T, H_kv, d), dtype=dtype, pin_memory=pin_memory,
        )
        prefix_v_stacked = torch.empty(
            (num_layers, total_T, H_kv, d), dtype=dtype, pin_memory=pin_memory,
        )
        # torch.empty returns a contiguous tensor → view succeeds.
        cached_k = prefix_kv_cache.prefix_k[p0]  # (num_layers, P, H_kv, d)
        cached_v = prefix_kv_cache.prefix_v[p0]
        prefix_k_stacked.view(num_layers, B, T, H_kv, d)[:, :, :P].copy_(
            cached_k.unsqueeze(1).expand(-1, B, -1, -1, -1)
        )
        prefix_v_stacked.view(num_layers, B, T, H_kv, d)[:, :, :P].copy_(
            cached_v.unsqueeze(1).expand(-1, B, -1, -1, -1)
        )

        return {
            "prefix_k_stacked": prefix_k_stacked,
            "prefix_v_stacked": prefix_v_stacked,
            **common,
        }

    prefix_lens = [prefix_kv_cache.prefix_lens[int(p)] for p in proc_idx_per_event]
    total_lens = [P + S for P, S in zip(prefix_lens, suffix_lens_per_event)]
    total_T = sum(total_lens)

    prefix_slots_list: list[int] = []
    suffix_slots_list: list[int] = []
    suffix_position_ids: list[int] = []
    offset = 0
    for P_i, S_i in zip(prefix_lens, suffix_lens_per_event):
        prefix_slots_list.extend(range(offset, offset + P_i))
        suffix_slots_list.extend(range(offset + P_i, offset + P_i + S_i))
        suffix_position_ids.extend(range(P_i, P_i + S_i))
        offset += P_i + S_i

    prefix_slots = torch.tensor(prefix_slots_list, dtype=torch.long)
    suffix_slots = torch.tensor(suffix_slots_list, dtype=torch.long)
    suffix_position_ids_t = torch.tensor(suffix_position_ids, dtype=torch.long)

    cu_seqlens_q = torch.zeros(B + 1, dtype=torch.int32)
    cu_seqlens_k = torch.zeros(B + 1, dtype=torch.int32)
    for i, (S_i, T_i) in enumerate(zip(suffix_lens_per_event, total_lens)):
        cu_seqlens_q[i + 1] = cu_seqlens_q[i] + S_i
        cu_seqlens_k[i + 1] = cu_seqlens_k[i] + T_i

    max_seqlen_q = int(max(suffix_lens_per_event)) if suffix_lens_per_event else 0
    max_seqlen_k = int(max(total_lens)) if total_lens else 0

    prefix_k_stacked = torch.empty(
        (num_layers, total_T, H_kv, d),
        dtype=dtype,
        pin_memory=pin_memory,
    )
    prefix_v_stacked = torch.empty(
        (num_layers, total_T, H_kv, d),
        dtype=dtype,
        pin_memory=pin_memory,
    )

    event_offset = 0
    for p, P_i, T_i in zip(proc_idx_per_event, prefix_lens, total_lens):
        # Copy the event's full prefix (all layers) in one slice-copy.
        # Suffix slice (event_offset+P_i : event_offset+T_i) is left
        # uninitialised — written by the attention layer at forward time.
        prefix_k_stacked[:, event_offset : event_offset + P_i].copy_(
            prefix_kv_cache.prefix_k[int(p)]
        )
        prefix_v_stacked[:, event_offset : event_offset + P_i].copy_(
            prefix_kv_cache.prefix_v[int(p)]
        )
        event_offset += T_i

    return {
        "prefix_k_stacked": prefix_k_stacked,
        "prefix_v_stacked": prefix_v_stacked,
        "prefix_slots": prefix_slots,
        "suffix_slots": suffix_slots,
        "cu_seqlens_q": cu_seqlens_q,
        "cu_seqlens_k": cu_seqlens_k,
        "max_seqlen_q": max_seqlen_q,
        "max_seqlen_k": max_seqlen_k,
        "suffix_position_ids": suffix_position_ids_t,
    }


def attach_prefix_kv_to_batch(
    batch: dict,
    prefix_kv_cache: "PrefixKVCache | None",
    *,
    attention_mode: str = "stacked",
) -> dict:
    """Resolve worker-emitted prefix markers into prefix K/V + index keys.

    The suffix-only collate runs in DataLoader workers and would otherwise
    have to ship the per-batch prefix K/V tensors (~80 MB) through the
    worker→main IPC queue. To avoid that, the worker instead emits three
    lightweight markers — ``proc_idx_per_event_for_prefix`` (LongTensor B),
    ``suffix_lens_per_event_for_prefix`` (LongTensor B), and
    ``single_process_for_prefix`` (BoolTensor scalar) — and this helper,
    called in the main process before H2D, calls
    :func:`pack_prefix_into_batch` against the already-pinned cache to
    materialize the same keys today's worker-side path produced. The
    fast path (single_process=True, shared_prefix=True) emits prefix K/V
    by reference to the pinned cache tensor — no copy in main. The slow
    (mixed-proc) path does the same CPU stack the worker did today, just
    on the right side of the IPC boundary.

    The ``attention_mode`` parameter selects the layout:
    ``"stacked"`` (default) emits the legacy K_full-style keys and the
    attention forward materialises the joined K/V per layer.
    ``"hydragen_dq_triton"`` emits the split-attention keys (no K_full ever
    materialised; flash for the prefix + a suffix einsum + online-softmax
    merge). Only valid in the single-process / shared-prefix path;
    mixed-proc batches fall back to the stacked layout regardless.

    No-op when ``prefix_kv_cache`` is ``None`` or when the markers are
    absent (any non-PKV code path).
    """
    if prefix_kv_cache is None:
        return batch
    if "proc_idx_per_event_for_prefix" not in batch:
        return batch
    proc_t = batch.pop("proc_idx_per_event_for_prefix")
    suffix_t = batch.pop("suffix_lens_per_event_for_prefix")
    single_t = batch.pop("single_process_for_prefix")
    single_process = bool(single_t.item())
    # Split-attention requires the single-process / shared-prefix layout
    # because Pass 1 treats every suffix query as attending to one shared
    # prefix sequence. Mixed-proc batches still need the legacy K_full
    # path. Silently downgrade rather than raising so a config that
    # opts in still works on edge-case batches.
    effective_mode = attention_mode if single_process else "stacked"
    pack = pack_prefix_into_batch(
        proc_idx_per_event=proc_t.tolist(),
        suffix_lens_per_event=suffix_t.tolist(),
        prefix_kv_cache=prefix_kv_cache,
        pin_memory=True,
        single_process=single_process,
        shared_prefix=True,
        attention_mode=effective_mode,
    )
    batch.update(pack)
    return batch


# Sibling scalar tensors that are filtered in lockstep with their pos_1's
# mask (same map as :class:`SuffixStaticData`'s ``_SIBLING``).
_SUFFIX_BATCH_SIBLING: dict[str, str] = {
    "proc_idx": "proc_pos_1",
    "type_idx": "type_pos_1",
    "mass_values": "proc_pos_1",
}


def _slice_generic_event_tensor(
    v: torch.Tensor,
    *,
    B: int,
    ev_lo: int,
    ev_hi: int,
    tok_lo: int,
    tok_hi: int,
    total_tokens: int,
) -> torch.Tensor | None:
    """Slice a per-event tensor to events ``[ev_lo, ev_hi)``.

    Detects layout by axis lengths:
        * (1, T) where T == total_tokens — token-keyed, slice axis=1 by token range.
        * (1, B*npe, ...) — momenta-like, slice axis=1 by event range × npe.
        * (B, ...) — per-event, slice axis=0.
        * (B*npe, ...) — per-event-multiplied, slice axis=0 by event × npe.
        * (k, B*npe, ...) — multi-noise stack, slice axis=1 by event × npe.
    Returns None when the layout doesn't match any of these (caller passes through).
    """
    if not torch.is_tensor(v) or v.dim() == 0:
        return None
    # (1, T) token-keyed.
    if v.dim() >= 2 and v.shape[0] == 1 and v.shape[1] == total_tokens:
        return v[:, tok_lo:tok_hi].contiguous()
    # (1, B*npe, ...) momenta-like.
    if (
        v.dim() >= 2
        and v.shape[0] == 1
        and v.shape[1] > 0
        and v.shape[1] % B == 0
    ):
        npe = v.shape[1] // B
        return v[:, ev_lo * npe : ev_hi * npe].contiguous()
    # (B, ...) per-event.
    if v.shape[0] == B:
        return v[ev_lo:ev_hi].contiguous()
    # (B*npe, ...) per-event-multiplied.
    if v.shape[0] > 0 and v.shape[0] % B == 0:
        npe = v.shape[0] // B
        return v[ev_lo * npe : ev_hi * npe].contiguous()
    # (k, B*npe, ...) multi-noise stack — match on dim 1.
    if v.dim() >= 2 and v.shape[1] > 0 and v.shape[1] % B == 0:
        npe = v.shape[1] // B
        return v[:, ev_lo * npe : ev_hi * npe].contiguous()
    return None


def slice_suffix_batch(batch: dict, n_micro: int) -> list[dict]:
    """Split a CPU-resident worker-emitted suffix batch into ``n_micro`` event-slices.

    The input must still carry the prefix markers
    (``proc_idx_per_event_for_prefix``, ``suffix_lens_per_event_for_prefix``,
    ``single_process_for_prefix``) — i.e. it has not yet passed through
    :func:`attach_prefix_kv_to_batch`. Each output dict is structurally
    identical to the input but restricted to a contiguous range of events,
    suitable to be fed to ``attach_prefix_kv_to_batch`` and then the model
    forward.

    Sizes are distributed as evenly as possible across the n_micro slices
    — they differ by at most 1 — so per-event reweighting in the gradient
    is minimal (the trainer still applies an exact ``ev_count / B`` weight
    so the gradient remains the per-event mean regardless).

    Mirrors the filter+renumber pattern used by :meth:`SuffixStaticData.from_full`
    (token-axis prefix cut), but along the *event* axis instead.

    Returns ``[batch]`` unchanged when ``n_micro <= 1`` or ``B <= 1``.
    """
    if n_micro <= 1:
        return [batch]

    proc_t = batch.get("proc_idx_per_event_for_prefix")
    suffix_t = batch.get("suffix_lens_per_event_for_prefix")
    single_t = batch.get("single_process_for_prefix")
    if not (torch.is_tensor(proc_t) and torch.is_tensor(suffix_t)):
        return [batch]
    B = int(proc_t.numel())
    if B <= 1:
        return [batch]
    n_micro = min(n_micro, B)

    # Token offsets: cum[i] is the packed-suffix offset of event i.
    cum = torch.zeros(B + 1, dtype=torch.long)
    cum[1:] = torch.cumsum(suffix_t.to(torch.long), dim=0)
    total_tokens = int(cum[B].item())

    # Distribute B as evenly as possible across n_micro slices.
    base, rem = divmod(B, n_micro)
    sizes = [base + (1 if i < rem else 0) for i in range(n_micro)]
    boundaries = [0]
    for s in sizes:
        boundaries.append(boundaries[-1] + s)

    pos1_keys = [k for k in batch if k.endswith("_pos_1")]
    pair_keys = {k for k in pos1_keys} | {k[:-1] + "0" for k in pos1_keys}

    # Keys whose values are derived from physics_position_mask (the collate
    # builds them via .nonzero() — see partonlevel/data.py).
    # We don't slice them directly; we recompute them from the sliced
    # physics_position_mask after the per-tensor pass below.
    derived_index_keys = {"physics_indices", "prefix_indices"}

    handled_static = (
        {"proc_idx_per_event_for_prefix",
         "suffix_lens_per_event_for_prefix",
         "single_process_for_prefix"}
        | set(_SUFFIX_BATCH_SIBLING.keys())
        | pair_keys
        | derived_index_keys
    )

    micros: list[dict] = []
    for i in range(n_micro):
        ev_lo, ev_hi = boundaries[i], boundaries[i + 1]
        if ev_lo >= ev_hi:
            continue
        tok_lo = int(cum[ev_lo].item())
        tok_hi = int(cum[ev_hi].item())

        out: dict = {}

        # Prefix markers — single_t is a 0-D scalar tensor, passes through.
        out["proc_idx_per_event_for_prefix"] = proc_t[ev_lo:ev_hi].contiguous()
        out["suffix_lens_per_event_for_prefix"] = suffix_t[ev_lo:ev_hi].contiguous()
        if torch.is_tensor(single_t):
            out["single_process_for_prefix"] = single_t

        # *_pos_0 / *_pos_1 pairs: filter+renumber along the token axis.
        # Mirrors SuffixStaticData.from_full:185-212.
        pos_masks: dict[str, torch.Tensor] = {}
        for k1 in pos1_keys:
            p1 = batch[k1]
            k0 = k1[:-1] + "0"
            p0 = batch.get(k0)
            if not torch.is_tensor(p1):
                continue
            if p1.numel() == 0:
                pos_masks[k1] = torch.zeros(0, dtype=torch.bool)
                out[k1] = p1.clone()
                if torch.is_tensor(p0):
                    out[k0] = p0.clone()
                continue
            mask = (p1 >= tok_lo) & (p1 < tok_hi)
            out[k1] = (p1[mask] - tok_lo).contiguous()
            if torch.is_tensor(p0):
                out[k0] = p0[mask].contiguous()
            pos_masks[k1] = mask

        # Sibling scalars filtered in lockstep with their pos_1's mask.
        for sib, pos_key in _SUFFIX_BATCH_SIBLING.items():
            t = batch.get(sib)
            if not torch.is_tensor(t):
                continue
            mask = pos_masks.get(pos_key)
            if mask is None or mask.numel() != t.numel():
                out[sib] = t  # untied — passthrough
            else:
                out[sib] = t[mask].contiguous()

        # Generic per-tensor slicing.
        for k, v in batch.items():
            if k in handled_static:
                continue
            sliced = _slice_generic_event_tensor(
                v if torch.is_tensor(v) else None,
                B=B,
                ev_lo=ev_lo,
                ev_hi=ev_hi,
                tok_lo=tok_lo,
                tok_hi=tok_hi,
                total_tokens=total_tokens,
            ) if torch.is_tensor(v) else None
            out[k] = sliced if sliced is not None else v

        # Re-derive physics_indices / prefix_indices from the sliced
        # physics_position_mask, mirroring partonlevel/data.py.
        physics_mask = out.get("physics_position_mask")
        if torch.is_tensor(physics_mask) and (
            "physics_indices" in batch or "prefix_indices" in batch
        ):
            flat = physics_mask.reshape(-1)
            if "physics_indices" in batch:
                out["physics_indices"] = (
                    flat.nonzero(as_tuple=True)[0].to(torch.int64)
                )
            if "prefix_indices" in batch:
                out["prefix_indices"] = (
                    (~flat).nonzero(as_tuple=True)[0].to(torch.int64)
                )

        micros.append(out)
    return micros
