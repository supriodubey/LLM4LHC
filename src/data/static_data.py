"""Static (batch-independent) data generation helpers for LLM-based event generation.

In the JetLLM framework every physics process has a fixed prompt template
that encodes the token sequence structure (which positions hold momentum
values, which hold special tokens, etc.).  This module defines the
``StaticData`` base class that builds that template once and stores the
resulting index tensors so they can be efficiently broadcast across the
batch dimension at training and sampling time.

The key idea: momentum values change per event, but their *positions*
within the sequence are fixed for a given process.  ``StaticData``
pre-computes those positions as pairs of ``(batch_index, seq_index)``
tensors so that ``index_put`` / advanced indexing can inject per-event
momenta into the embedding tensor without recomputing the layout.
"""

from typing import TypedDict

import torch


class StaticInputs(TypedDict, total=False):
    """Type-hint contract for the dict returned by ``gen_static_inputs()``.

    Required keys
    --------------
    input_ids : (seq_len,)
        Tokenized prompt template.  Positive IDs are regular vocabulary
        tokens; *negative* IDs are placeholders for momentum slots that
        will be replaced by continuous embeddings at runtime.
    momenta_pos_0 : (n_momenta,)
        Batch-dimension indices for every momentum token.
    momenta_pos_1 : (n_momenta,)
        Sequence-dimension indices for every momentum token.
    pred_pos_0 : (n_pred,)
        Batch-dimension indices for the prediction-target positions
        (where the CFM head reads its conditioning vector).
    pred_pos_1 : (n_pred,)
        Sequence-dimension indices for prediction targets.
    position_ids : (seq_len,)
        Positional encoding indices fed to rotary embeddings.

    Dynamic keys (one pair per entry in ``special_tokens_id``)
    -----------------------------------------------------------
    {token_name}_pos_0 : (n,)
        Batch indices for the named special token.
    {token_name}_pos_1 : (n,)
        Sequence indices for the named special token.

    Optional keys (when ``vector_embd_config.use_vector_embedding=True``)
    ----------------------------------------------------------------------
    proc_pos_0, proc_pos_1 : positions where process embeddings are added.
    proc_idx : (n,) -- process index used to look up the embedding.
    type_pos_0, type_pos_1 : positions where particle-type embeddings are added.
    type_idx : (n,) -- particle type index per position.
    """

    input_ids: torch.Tensor
    momenta_pos_0: torch.Tensor
    momenta_pos_1: torch.Tensor
    pred_pos_0: torch.Tensor
    pred_pos_1: torch.Tensor
    position_ids: torch.Tensor
    proc_pos_0: torch.Tensor
    proc_pos_1: torch.Tensor
    proc_idx: torch.Tensor
    type_pos_0: torch.Tensor
    type_pos_1: torch.Tensor
    type_idx: torch.Tensor
    # Per_diagram mode of the diagram_token feature (one entry per
    # <|diagram|> slot in the prompt template); see
    # the diagram-token note.
    diag_pos_0: torch.Tensor
    diag_pos_1: torch.Tensor
    diag_subidx: torch.Tensor      # which diagram within this process (0..D_count(p)-1)
    diag_proc_idx: torch.Tensor    # proc_id per slot (length-matched to diag_pos_*)


class StaticData:
    """Base class for pre-computed, batch-independent prompt templates.

    Subclasses (one per LLM backend, e.g. Qwen2, Qwen3-VL) override
    ``gen_static_inputs`` to produce the index tensors that map momentum
    slots and special tokens to their fixed positions in the sequence.

    Typical lifecycle::

        static = MyStaticData.generate(processor=proc, event_length=6, ...)
        # static.data is a dict[str, Tensor] matching StaticInputs

    In prefix-KV-cached phases the full static dict is used once to
    build the cache, then :class:`SuffixStaticData` replaces it in the
    DataLoader so per-batch IPC no longer pickles prefix-only fields
    (the prompt's `input_ids`, image tensors, and image masks).
    """

    def __init__(self, data: dict):
        self.data = data  # Dict of pre-computed index tensors (see StaticInputs)

    @classmethod
    def generate(cls, **kwargs) -> "StaticData":
        """Convenience factory: build the static inputs and wrap them."""
        return cls(data=cls.gen_static_inputs(**kwargs))

    @classmethod
    @torch.no_grad()
    def gen_static_inputs(cls, **kwargs) -> dict:
        """Build the static token template for one dataset/process.

        This is the main method that subclasses must implement.  It
        tokenizes the prompt, identifies momentum-slot positions, and
        returns the full set of index tensors.

        Common kwargs (backend-specific implementations may add more):
            processor -- tokenizer/processor for the LLM
            special_tokens_id: dict[str, int] -- {name: token_id}
            event_length: int -- number of momentum tokens per event
            vector_embd_config: VectorEmbeddingConfig
            proc_id: int | None -- process index (for multi-process training)
            type_idx: list[int] | None -- particle type indices

        Returns:
            dict matching the ``StaticInputs`` structure.
        """
        raise NotImplementedError()


# Keys that the suffix forward never reads: their content lives entirely
# in the cached prefix K/V or on the ViT side and must not pay per-batch
# IPC cost. Dropped wholesale from SuffixStaticData.
_PREFIX_ONLY_KEYS: frozenset[str] = frozenset({
    "image",        # ViT pixel tensor (Qwen3-VL)
    "image_grid",   # (T, H, W) patch grid (Qwen3-VL)
    "image_mask",   # token-level image mask (Qwen3-VL); all False in suffix
})


class SuffixStaticData(StaticData):
    """Minimal static data for per-batch use under a prefix-KV cache.

    Derived from a :class:`StaticData` (a.k.a. ``FullStaticData``) at
    phase-enter via :meth:`from_full`. The derivation slices and
    filters every field so the DataLoader worker never touches
    prefix-only tensors (images, the prompt half of ``input_ids``,
    etc.) during a prefix-cached phase. The suffix-only collate reads
    this and tiles it per batch.

    Contract: ``.data`` is a strict subset of the full dict with
    every tensor restricted to suffix semantics:

    - ``input_ids``, ``position_ids``, ``physics_position_mask`` pre-sliced
      to ``[safe_prefix_len:]``.
    - Every ``*_pos_0`` / ``*_pos_1`` pair filtered to entries with
      ``pos_1 >= safe_prefix_len`` and renumbered (``pos_1 -=
      safe_prefix_len``).
    - ``proc_idx``, ``type_idx``, ``mass_values`` filtered in lockstep
      with their position-tensor sibling (``proc_pos_*``,
      ``type_pos_*``, ``proc_pos_*`` respectively).
    - Image fields (``image``, ``image_grid``, ``image_mask``) dropped
      entirely — their content is baked into the prefix K/V by
      ``build_prefix_kv_cache`` once at phase-enter.
    """

    @classmethod
    def from_full(
        cls,
        full: "StaticData",
        safe_prefix_len: int,
        special_tokens_id: dict,
    ) -> "SuffixStaticData":
        """Derive a SuffixStaticData from a full :class:`StaticData`.

        Generic over backend variants (Qwen2, Qwen3-VL, …) — no
        hardcoded key list. Works by pattern: every ``*_pos_0`` /
        ``*_pos_1`` pair is filtered and renumbered; sibling scalar
        tensors (``proc_idx`` / ``type_idx`` / ``mass_values``) are
        filtered in lockstep with the `_pos_1` mask they share a
        physical meaning with.
        """
        src = full.data
        out: dict = {}

        # Packed per-token tensors get sliced at the prefix boundary.
        for key in ("input_ids", "position_ids", "physics_position_mask"):
            t = src.get(key)
            if torch.is_tensor(t):
                out[key] = t[safe_prefix_len:].contiguous()

        # Build the masks used for every *_pos_0/1 pair, then for the
        # sibling scalar tensors that share physical semantics with
        # a particular pair.
        def _pair_and_mask(key_pos1: str) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor] | None:
            """Return (pos_0_filtered, pos_1_renumbered, mask) or None."""
            p1 = src.get(key_pos1)
            if not torch.is_tensor(p1):
                return None
            key_pos0 = key_pos1[:-1] + "0"  # "_pos_1" -> "_pos_0"
            p0 = src.get(key_pos0)
            if p1.numel() == 0:
                mask = torch.zeros(0, dtype=torch.bool)
                return (p0, p1.clone(), mask) if p0 is not None else (None, p1.clone(), mask)
            mask = p1 >= safe_prefix_len
            new_p1 = p1[mask] - safe_prefix_len
            new_p0 = p0[mask] if p0 is not None else None
            return (new_p0, new_p1, mask)

        # All *_pos_1 keys currently present.
        pos1_keys = [k for k in src if k.endswith("_pos_1")]
        pos_masks: dict[str, torch.Tensor] = {}
        for k1 in pos1_keys:
            result = _pair_and_mask(k1)
            if result is None:
                continue
            p0, p1_new, mask = result
            out[k1] = p1_new
            k0 = k1[:-1] + "0"
            if p0 is not None:
                out[k0] = p0
            pos_masks[k1] = mask

        # Scalar-per-position tensors that need to be filtered in
        # lockstep with their position sibling's mask.
        _SIBLING = {
            "proc_idx": "proc_pos_1",
            "type_idx": "type_pos_1",
            "mass_values": "proc_pos_1",
            # diagram_token per_diagram mode: filter the per-slot subidx
            # and proc_idx in lockstep with diag_pos_1's prefix mask.
            "diag_subidx": "diag_pos_1",
            "diag_proc_idx": "diag_pos_1",
        }
        for sib_key, pos_key in _SIBLING.items():
            t = src.get(sib_key)
            if not torch.is_tensor(t):
                continue
            mask = pos_masks.get(pos_key)
            if mask is None or mask.numel() != t.numel():
                # If the sibling's mask is missing (e.g. proc_pos_1
                # absent) keep the tensor as-is; it was never tied to
                # a prefix-filtered position in the first place.
                out[sib_key] = t
            else:
                out[sib_key] = t[mask]

        # Every other key that isn't prefix-only and we haven't
        # already placed gets passed through unchanged (e.g. scalar
        # metadata). This keeps the contract open for future keys
        # without the derivation becoming a maintenance hazard.
        _HANDLED = set(out) | {k[:-1] + "0" for k in pos1_keys} | set(_SIBLING)
        for k, v in src.items():
            if k in _HANDLED:
                continue
            if k in _PREFIX_ONLY_KEYS:
                continue
            if k.endswith("_pos_0") or k.endswith("_pos_1"):
                # Already handled via _pair_and_mask.
                continue
            out[k] = v

        return cls(out)
