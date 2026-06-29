"""
Custom packed Flash Attention for variable-length sequence batching.

Background: In standard batched attention, all sequences in a batch are
padded to the same length, wasting compute on padding tokens. "Packed"
sequences concatenate all sequences end-to-end into a single long sequence
(batch dim = 1) and use cumulative sequence lengths (cu_seqlens) to tell
Flash Attention where each individual sequence starts and ends.

This is critical for the LLM training pipeline because particle physics
events have different numbers of particles (tokens). Packing avoids
quadratic waste from padding short sequences to the longest one.

Two attention backends are provided:
  1. packed_flash_attention_forward: Uses flash_attn_varlen_func for
     packed sequences with cu_seqlens. Used during training when
     multiple events are packed into one sequence.
  2. custom_flash_attention_forward: Uses standard flash_attn_func for
     single-sequence inference (no packing needed at generation time).

Both are registered into HuggingFace's ALL_ATTENTION_FUNCTIONS registry
so they can be selected via model.config._attn_implementation.
"""

import os
import torch
from typing import Optional, Tuple

from src.utils.logger import LOGGER


from transformers.utils import is_flash_attn_2_available, is_flash_attn_greater_or_equal, is_flash_attn_greater_or_equal_2_10
from transformers.modeling_flash_attention_utils import fa_peft_integration_check
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


_flash_attn_available = is_flash_attn_2_available()

if _flash_attn_available:
    # Clear caches to ensure fresh version checks
    is_flash_attn_greater_or_equal_2_10.cache_clear()
    _use_top_left_mask = not is_flash_attn_greater_or_equal_2_10()

    is_flash_attn_greater_or_equal.cache_clear()
    flash_241 = is_flash_attn_greater_or_equal("2.4.1")

    from flash_attn import flash_attn_func, flash_attn_varlen_func
else:
    _use_top_left_mask = True
    flash_241 = False

# Global deterministic flag, settable via environment variable
deterministic_g = os.environ.get("FLASH_ATTENTION_DETERMINISTIC", "0") == "1"


### Copied from flash_attention.py in Qwen and modified to use packed squences directly ###
def packed_flash_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    softcap: Optional[float] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    """Flash attention dispatch for packed / prefix-cached / batched layouts.

    Three layouts, distinguished by kwargs:

    * **Prefix-cached packed-varlen** (``prefix_k_stacked`` present) —
      the collate emits per-layer prefix K,V in packed layout plus
      ``suffix_slots``/``cu_seqlens_q``/``cu_seqlens_k``. This layer's
      suffix projection is merged with its prefix slice via one
      out-of-place ``index_copy`` per tensor, and
      ``flash_attn_varlen_func`` is called with asymmetric Q/K lengths.
      Used by the prefix-KV-cached replacement training and eval paths.
    * **Packed** (``cu_seqlens`` present) — query/key/value come in with
      shape ``(1, H, B*L, d)`` and all sequences are concatenated along
      the token dim. Dispatches to ``flash_attn_varlen_func`` using the
      caller-provided cumulative sequence lengths. Symmetric Q/K
      (self-attention without prefix cache).
    * **Batched** (neither present) — query/key/value come in with
      shape ``(B, H, S, d)`` (or ``(B, H, S_q, d)`` for Q and
      ``(B, H_kv, S_k, d)`` for K/V when ``past_key_values`` is threaded
      in by HF; ``S_k = prefix_len + S_q``). Dispatches to
      ``flash_attn_func`` which natively handles asymmetric Q/K lengths
      with causal masking aligned to the end of K. Used by
      autoregressive sampling.

    Returns ``(attn_output, None)``. Output layout matches the input
    layout.
    """

    seq_len = query.shape[2]

    # FA2 uses non-transposed inputs: (B, H, T, d) -> (B, T, H, d)
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    target_dtype = None
    if query.dtype == torch.float32:
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        # Handle the case where the model is quantized
        elif hasattr(module.config, "_pre_quantization_dtype"):
            target_dtype = module.config._pre_quantization_dtype
        else:
            target_dtype = next(layer for layer in module.modules() if isinstance(layer, torch.nn.Linear)).weight.dtype

    # FA2 always relies on the value set in the module, so remove it if present in kwargs to avoid passing it twice
    kwargs.pop("is_causal", None)

    if "prefix_k_stacked" in kwargs or "prefix_k_shared" in kwargs:
        # Prefix-cached packed-varlen: the collate emits per-layer prefix
        # K,V tensors with suffix slots to be filled by this layer's own
        # W_K/W_V projection. Two schemas:
        # - stacked: ``prefix_k_stacked`` already contains B copies of
        #   the prefix concatenated in the packed layout;
        #   ``_prefix_packed_flash_attention_forward`` writes suffix
        #   slots via ``index_copy``. Used for mixed-proc batches.
        # - shared-prefix: ``prefix_k_shared`` carries a single
        #   ``(num_layers, P, H_kv, d)`` reference (no B-fold CPU copy,
        #   no H2D bloat). The helper assembles the packed K on GPU
        #   once per layer from that shared source plus the per-event
        #   suffix K/V. Used for single-proc batches.
        attn_output = _prefix_packed_flash_attention_forward(
            module=module,
            query=query,
            key=key,
            value=value,
            is_causal=module.is_causal,
            dropout=dropout,
            softmax_scale=scaling,
            softcap=softcap,
            target_dtype=target_dtype,
            **kwargs,
        )
    elif "cu_seqlens" in kwargs:
        attn_output = _packed_flash_attention_forward(
            query,
            key,
            value,
            query_length=seq_len,
            is_causal=module.is_causal,
            dropout=dropout,
            softmax_scale=scaling,
            sliding_window=sliding_window,
            softcap=softcap,
            use_top_left_mask=_use_top_left_mask,
            target_dtype=target_dtype,
            **kwargs,
        )
    else:
        # Batched layout (B, T, H, d). Handles both equal-length Q/K
        # (standard causal) and asymmetric K > Q (past_key_values
        # prefix-cache case); flash_attn_func aligns causal masking to
        # the end of K so each query token attends to its prefix plus
        # causal suffix.
        query, key, value = fa_peft_integration_check(query, key, value, target_dtype)
        flash_kwargs = {}
        if flash_241:
            flash_kwargs["deterministic"] = deterministic_g
        if softcap is not None:
            flash_kwargs["softcap"] = softcap
        attn_output = flash_attn_func(
            query,
            key,
            value,
            dropout_p=dropout,
            softmax_scale=scaling,
            causal=module.is_causal,
            **flash_kwargs,
        )

    return attn_output, None


def _packed_flash_attention_forward(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    query_length: int,
    is_causal: bool,
    dropout: float = 0.0,
    softmax_scale: Optional[float] = None,
    sliding_window: Optional[int] = None,
    use_top_left_mask: bool = False,
    softcap: Optional[float] = None,
    deterministic: bool = None,
    target_dtype: Optional[torch.dtype] = None,
    **kwargs,
):
    """Low-level packed flash attention using flash_attn_varlen_func.

    flash_attn_varlen_func is the core Flash Attention kernel for
    variable-length sequences. It takes:
      - Flat tensors of shape (total_tokens, num_heads, head_dim)
      - cu_seqlens: cumulative sequence lengths, e.g. [0, 5, 12, 20]
        for three sequences of lengths 5, 7, 8
      - max_seqlen: the longest sequence length in the batch

    The kernel applies causal masking *within* each sequence (not across
    sequences), so sequence boundaries are respected even though all
    tokens are concatenated.
    """
    # Get cu_seqlens and max_seqlen from kwargs (set by the collate function)
    cu_seqlens = kwargs.get("cu_seqlens")
    max_seqlen = kwargs.get("max_seqlen")

    if cu_seqlens is None or max_seqlen is None:
        raise ValueError(
            "packed_flash_attn requires 'cu_seqlens' and 'max_seqlen' in kwargs. "
            "Make sure your collate function produces these and they flow through via **kwargs."
        )

    causal = is_causal

    # Build flash attention kwargs
    flash_kwargs = {}

    if flash_241:
        if deterministic is None:
            deterministic = deterministic_g
        flash_kwargs["deterministic"] = deterministic

    if softcap is not None:
        flash_kwargs["softcap"] = softcap

    # PEFT possibly silently casts tensors to fp32, this potentially reconverts to correct dtype or is a no op
    query_states, key_states, value_states = fa_peft_integration_check(
        query_states, key_states, value_states, target_dtype
    )

    # Remove the dummy batch dimension: (1, total_tokens, H, d) -> (total_tokens, H, d)
    q = query_states.squeeze(0)
    k = key_states.squeeze(0)
    v = value_states.squeeze(0)

    # Ensure cu_seqlens is on correct device and dtype (int32 required by Flash Attention)
    cu_seqlens = cu_seqlens.to(device=q.device, dtype=torch.int32)

    # Call the variable-length Flash Attention kernel
    # cu_seqlens_q == cu_seqlens_k because this is self-attention
    attn_output = flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        dropout_p=dropout,
        softmax_scale=softmax_scale,
        causal=causal,
        **flash_kwargs,
    )

    # Restore dummy batch dimension: (total_tokens, H, d) -> (1, total_tokens, H, d)
    attn_output = attn_output.unsqueeze(0)

    return attn_output


# ---------------------------------------------------------------------------
# Prefix dQ-only attention: custom_op + register_autograd
# ---------------------------------------------------------------------------
# Previously these were ``torch.autograd.Function`` subclasses. The Function
# boundary blocked Inductor's shape-symbol unification under
# ``torch.compile(dynamic=True)``: every new (P, S, BS) tuple invented a
# fresh symbolic graph instead of reusing one, producing 100+ Inductor
# recompiles per epoch — hours of wall.
#
# Registering the forward + backward via ``torch.library.custom_op`` +
# ``register_fake`` + ``register_autograd`` turns the op into a first-class
# FX node. AOTAutograd captures forward AND backward into a single joint
# graph, Inductor traces through the boundary using the fake impl for shape
# inference, and shape symbols unify across calls — one compile covers the
# dynamic range. Same math; cleaner compile.
#
# One op pair backs the ``hydragen_dq_triton`` prefix-attention mode:
#   - ``jetllm::prefix_dq_fwd_triton``   — forward (a flash_attn_func call).
#   - ``jetllm::dq_only_bwd_triton``     — the dQ-only backward via Triton
#     (prefix K/V are frozen, so only dQ flows back).

def _prefix_dq_fwd_impl(
    Q_packed: torch.Tensor, K_p_b: torch.Tensor, V_p_b: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from flash_attn import flash_attn_func
    # ``no_grad`` keeps flash_attn's own autograd graph from being retained
    # inside the custom op body. The custom op handles backward via the
    # registered autograd handler below; flash_attn's backward is never
    # invoked.
    with torch.no_grad():
        out, lse, _ = flash_attn_func(
            Q_packed.detach(), K_p_b.detach(), V_p_b.detach(),
            dropout_p=0.0, softmax_scale=softmax_scale,
            causal=False, return_attn_probs=True,
        )
    return out, lse


def _prefix_dq_fwd_fake(
    Q_packed: torch.Tensor, K_p_b: torch.Tensor, V_p_b: torch.Tensor,
    softmax_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Shape inference for the prefix-attention forward (a flash_attn_func
    call): out matches Q_packed; lse is (1, H_q, B*S) in fp32."""
    # Q_packed: (1, B*S, H_q, d) ⇒ out: same shape, lse: (1, H_q, B*S) fp32.
    one, BS, H_q, _d = Q_packed.shape
    out = torch.empty_like(Q_packed)
    lse = torch.empty((one, H_q, BS), dtype=torch.float32, device=Q_packed.device)
    return out, lse


def _dq_only_bwd_triton_impl(
    Q_packed: torch.Tensor, K_p_b: torch.Tensor, V_p_b: torch.Tensor,
    dout: torch.Tensor, lse: torch.Tensor, dlse: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    """dQ-only backward for the prefix attention, via the Triton kernel
    (bf16 matmul with fp32 register intermediates). Prefix K/V are frozen,
    so only dQ is returned."""
    from src.models.LLM.utils.dq_only_triton import _dq_only_backward_triton

    Q = Q_packed.squeeze(0).contiguous()
    K = K_p_b.squeeze(0).contiguous()
    V = V_p_b.squeeze(0).contiguous()
    dout_s = dout.squeeze(0).contiguous()
    lse_s = lse.squeeze(0).transpose(0, 1).contiguous()
    dlse_s = dlse.squeeze(0).transpose(0, 1).contiguous()

    BS, H_q_local, d_local = Q.shape
    _, H_kv_local, _ = K.shape
    group = H_q_local // H_kv_local

    Q_v = Q.reshape(BS, H_kv_local, group, d_local)
    dout_v = dout_s.reshape(BS, H_kv_local, group, d_local)
    lse_v = lse_s.reshape(BS, H_kv_local, group, 1)
    dlse_v = dlse_s.reshape(BS, H_kv_local, group, 1)

    dQ_v = _dq_only_backward_triton(Q_v, K, V, dout_v, lse_v, dlse_v, softmax_scale)
    return dQ_v.reshape(BS, H_q_local, d_local).unsqueeze(0)


def _dq_only_bwd_fake(
    Q_packed: torch.Tensor, K_p_b: torch.Tensor, V_p_b: torch.Tensor,
    dout: torch.Tensor, lse: torch.Tensor, dlse: torch.Tensor,
    softmax_scale: float,
) -> torch.Tensor:
    return torch.empty_like(Q_packed)


# Register the op pair + autograd handler. Done once at module import
# (idempotent: re-importing the module is a no-op because the ops are
# already in the jetllm namespace).
torch.library.custom_op(
    "jetllm::prefix_dq_fwd_triton", mutates_args=()
)(_prefix_dq_fwd_impl)  # plain flash_attn forward; backward is the Triton dQ-only op
torch.library.register_fake(
    "jetllm::prefix_dq_fwd_triton"
)(_prefix_dq_fwd_fake)

torch.library.custom_op(
    "jetllm::dq_only_bwd_triton", mutates_args=()
)(_dq_only_bwd_triton_impl)
torch.library.register_fake(
    "jetllm::dq_only_bwd_triton"
)(_dq_only_bwd_fake)


def _setup_ctx(ctx, inputs, output):
    Q_packed, K_p_b, V_p_b, softmax_scale = inputs
    _out, lse = output
    ctx.save_for_backward(Q_packed, K_p_b, V_p_b, lse)
    ctx.softmax_scale = softmax_scale


def _backward_triton(ctx, dout, dlse):
    Q_packed, K_p_b, V_p_b, lse = ctx.saved_tensors
    dQ = torch.ops.jetllm.dq_only_bwd_triton(
        Q_packed, K_p_b, V_p_b, dout, lse, dlse, ctx.softmax_scale,
    )
    return dQ, None, None, None


torch.library.register_autograd(
    "jetllm::prefix_dq_fwd_triton",
    _backward_triton, setup_context=_setup_ctx,
)


def _hydragen_inner(Q, K_s, V_s, out_p, lse_p, B, S, H_q, H_kv, d, scale):
    """Suffix attention via einsum-bmm (S² compute) + online-softmax merge
    with the prefix-attn output. Inductor-friendly so the entire suffix +
    merge runs as 1-2 fused kernels.

    Numerical precision: softmax math runs in fp32 (Q, K_s, V_s cast up at
    the top). The natural "FlashAttention canonical" pattern (bf16 matmul
    → cast to fp32 → softmax in fp32) does NOT work in PyTorch:
    ``einsum(bf16, bf16)`` rounds the matmul output to bf16 BEFORE our
    ``.float()`` cast can promote it (the fp32 accumulator inside the
    tensor core is not exposed). Empirically, bf16 matmul here regressed
    val_loss from 1.34 → 1.80 with grad-norm explosion within 5 steps.

    Inputs:
      Q     (B, S, H_q,  d)            — suffix queries (= the same Q as prefix)
      K_s, V_s (B, S, H_kv, d)         — per-event suffix K, V
      out_p (1, B*S, H_q, d)           — prefix-attn output from flash (bf16)
      lse_p (1, H_q,  B*S)             — prefix-attn log-sum-exp from flash (fp32)
    Returns out (B, S, H_q, d) in Q.dtype.
    """
    group = H_q // H_kv
    Q_v = Q.view(B, S, H_kv, group, d).float()
    K_s_f = K_s.float()
    V_s_f = V_s.float()
    scores_s = torch.einsum("bqhgd,bthd->bhgqt", Q_v, K_s_f) * scale       # fp32 (B, H_kv, g, S, S)
    causal_off = torch.triu(
        torch.full((S, S), -float("inf"), device=Q.device, dtype=scores_s.dtype),
        diagonal=1,
    )
    scores_s = scores_s + causal_off
    max_s = scores_s.amax(dim=-1, keepdim=True)
    exp_s = (scores_s - max_s).exp()
    sum_s = exp_s.sum(-1, keepdim=True)
    out_s_v = torch.einsum("bhgqt,bthd->bhgqd", exp_s, V_s_f) / sum_s      # fp32 (B, H_kv, g, S, d)
    out_s = out_s_v.permute(0, 3, 1, 2, 4).reshape(B, S, H_q, d)
    lse_s = (max_s.squeeze(-1) + sum_s.squeeze(-1).log()).permute(0, 3, 1, 2).reshape(B, S, H_q)

    # Repack suffix to (1, H_q, B*S, …) layout for the merge.
    out_p_packed = out_p.permute(0, 2, 1, 3).float()                       # (1, H_q, B*S, d), fp32
    out_s_packed = out_s.reshape(B * S, H_q, d).permute(1, 0, 2).unsqueeze(0)
    lse_s_packed = lse_s.reshape(B * S, H_q).T.contiguous().unsqueeze(0)

    # Online-softmax merge in fp32.
    m = torch.maximum(lse_p, lse_s_packed)
    f_p = (lse_p - m).exp().unsqueeze(-1)
    f_s = (lse_s_packed - m).exp().unsqueeze(-1)
    out = (f_p * out_p_packed + f_s * out_s_packed) / (f_p + f_s)
    return out.squeeze(0).transpose(0, 1).reshape(B, S, H_q, d).to(Q.dtype)


# Eagerly initialised compiled suffix+merge inner (module-load init so the
# first call doesn't trigger a Dynamo recompile of the outer forward).
# ``dynamic=True``: one compiled graph covers all (P, S, B) tuples via
# Inductor symbolic-shape sharing. ``dynamic=False`` here previously hung
# in SymPy simplify() for 55+ min on complex divmod expressions.
_HYDRAGEN_INNER_COMPILED = torch.compile(
    _hydragen_inner,
    dynamic=True, fullgraph=True,
)


def _get_hydragen_inner_compiled():
    return _HYDRAGEN_INNER_COMPILED


def _prefix_hydragen_dq_triton_attention(
    q: torch.Tensor,
    suffix_k: torch.Tensor,
    suffix_v: torch.Tensor,
    prefix_k_layer: torch.Tensor,
    prefix_v_layer: torch.Tensor,
    B: int,
    P: int,
    S: int,
    softmax_scale: float,
    softcap: float = 0.0,
) -> torch.Tensor:
    """``hydragen_dq_triton`` split prefix-attention.

    Hydragen-style decomposition (Snell et al., NeurIPS 2024) with a
    dQ-only custom-autograd op for the shared prefix: flash_attn for the
    prefix (backward via the Triton dQ-only kernel — prefix K/V frozen) +
    the compiled suffix einsum-bmm + online-softmax merge
    (``_hydragen_inner``). ``K_full`` is never materialised, so saved
    activation per layer is O(B*S) rather than O(B*(P+S)).

    softcap is accepted for signature compatibility but not applied here
    (current models pass softcap=0). Returns (B*S, H_q, d).
    """
    # Force head/dim args to concrete Python ints to break the symbolic
    # divmod chain Inductor would otherwise emit inside the compiled
    # ``_hydragen_inner`` (a SymPy-codegen hang at dynamic=True).
    H_kv = int(prefix_k_layer.shape[-2])
    d = int(prefix_k_layer.shape[-1])
    H_q = int(q.size(1))

    Q = q.reshape(B, S, H_q, d)
    K_s = suffix_k.reshape(B, S, H_kv, d)
    V_s = suffix_v.reshape(B, S, H_kv, d)

    Q_packed = Q.reshape(1, B * S, H_q, d)
    K_p_b = prefix_k_layer.unsqueeze(0)
    V_p_b = prefix_v_layer.unsqueeze(0)
    out_p, lse_p = torch.ops.jetllm.prefix_dq_fwd_triton(
        Q_packed, K_p_b, V_p_b, softmax_scale,
    )

    out = _get_hydragen_inner_compiled()(
        Q, K_s, V_s, out_p, lse_p, B, S, H_q, H_kv, d, softmax_scale,
    )
    return out.reshape(B * S, H_q, d)


def _prefix_packed_flash_attention_forward(
    *,
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    is_causal: bool,
    dropout: float = 0.0,
    softmax_scale: Optional[float] = None,
    softcap: Optional[float] = None,
    target_dtype: Optional[torch.dtype] = None,
    **kwargs,
) -> torch.Tensor:
    """Packed-varlen flash attention with a precomputed prefix KV.

    Inputs (post-transpose by the outer dispatcher):
      * ``query``: ``(1, ΣS_i, H_q, d)`` — suffix queries.
      * ``key``, ``value``: ``(1, ΣS_i, H_kv, d)`` — this layer's W_K/W_V
        projection of the suffix hidden states only. The prefix half is
        NOT passed through ``key``/``value``; it comes from kwargs.

    Expected kwargs (placed there by the suffix-only collate; see
    :func:`src.networks.prefix_kv_cache.pack_prefix_into_batch`):
      * ``prefix_k_stacked``: ``(L, ΣT_i, H_kv, d)`` — prefix K for
        every layer, pre-placed in the final packed positions. This
        layer's slice is taken via ``module.layer_idx``.
      * ``prefix_v_stacked``: same for V.
      * ``suffix_slots``: ``(ΣS_i,)`` — indices into the ``ΣT_i`` axis
        where this layer's suffix K,V should be written.
      * ``cu_seqlens_q``, ``cu_seqlens_k``, ``max_seqlen_q``,
        ``max_seqlen_k``.

    Merge strategy
    --------------
    One **out-of-place** ``index_copy`` per tensor per layer:

        K_full = prefix_k_stacked[layer_idx].index_copy(0, suffix_slots, suffix_k)

    Out-of-place keeps autograd clean: the returned tensor has prefix
    slots that don't require grad and suffix slots whose backward flows
    back to ``suffix_k`` (the W_K projection) — exactly the semantics
    we want.
    """
    layer_idx = module.layer_idx
    query, key, value = fa_peft_integration_check(query, key, value, target_dtype)

    q = query.squeeze(0)            # (ΣS_i, H_q, d)
    suffix_k = key.squeeze(0)       # (ΣS_i, H_kv, d)
    suffix_v = value.squeeze(0)

    # ── Split prefix-attention fast path ──────────────────────────────
    # When the suffix-only collate emits ``use_split_attention=True``
    # (single-process / shared-prefix batches), route attention through
    # the ``hydragen_dq_triton`` kernel below. It is mathematically the
    # same attention as the legacy K_full branch (same K/V values), but
    # ``K_full`` / ``V_full`` are never materialised or saved as
    # activations: the prefix is attended directly from the cached
    # ``(P, H_kv, d)`` shared tensor and merged with the suffix via an
    # online softmax. Saved per-layer activation shrinks from
    # O(B*(P+S)) to O(B*S).
    if bool(kwargs.get("use_split_attention", False)):
        prefix_k_layer = kwargs["prefix_k_shared"][layer_idx]  # (P, H_kv, d)
        prefix_v_layer = kwargs["prefix_v_shared"][layer_idx]
        prefix_k_layer = prefix_k_layer.to(device=q.device, dtype=q.dtype)
        prefix_v_layer = prefix_v_layer.to(device=q.device, dtype=q.dtype)

        B = int(kwargs["shared_prefix_B"])
        P = int(kwargs["shared_prefix_P"])
        S = int(kwargs["shared_prefix_S"])

        # ``softmax_scale=None`` would otherwise default to ``q.shape[-1] **
        # -0.5`` inside FA / Flex — pre-compute it here so forward and
        # backward (and across kernel choices) see the same value.
        if softmax_scale is None:
            softmax_scale = q.shape[-1] ** -0.5

        # Only the canonical ``hydragen_dq_triton`` split kernel is
        # supported: flash_attn for the shared prefix (with a custom
        # dQ-only backward through a Triton kernel) + a compiled suffix
        # einsum-bmm + online-softmax merge. The mode -> kernel mapping
        # lives in ``src.networks.prefix_kv_cache``.
        kernel = str(kwargs.get("prefix_attention_kernel", "hydragen_dq_triton"))
        if kernel != "hydragen_dq_triton":
            raise ValueError(
                f"Unsupported prefix_attention_kernel={kernel!r}; the public "
                f"build ships only the 'hydragen_dq_triton' split kernel."
            )

        out = _prefix_hydragen_dq_triton_attention(
            q,
            suffix_k,
            suffix_v,
            prefix_k_layer,
            prefix_v_layer,
            B,
            P,
            S,
            float(softmax_scale),
            float(softcap) if softcap is not None else 0.0,
        )
        return out.unsqueeze(0)

    # ── Legacy K_full path (stacked / shared-prefix) ──────────────────
    suffix_slots = kwargs["suffix_slots"]
    cu_seqlens_q = kwargs["cu_seqlens_q"]
    cu_seqlens_k = kwargs["cu_seqlens_k"]
    max_seqlen_q = int(kwargs["max_seqlen_q"])
    max_seqlen_k = int(kwargs["max_seqlen_k"])

    suffix_slots_dev = suffix_slots.to(q.device, dtype=torch.long)

    if "prefix_k_shared" in kwargs:
        # Shared-prefix path (single-proc batch): build the packed
        # K/V on GPU from one (num_layers, P, H_kv, d) source plus
        # the per-event suffix K/V. Only one (ΣT, H_kv, d)
        # materialization per layer — the B-fold CPU buffer of the
        # stacked path is gone. Prefix slots are filled via an
        # on-GPU scatter from the shared source expanded stride-0
        # along the batch axis.
        prefix_k_shared = kwargs["prefix_k_shared"][layer_idx]  # (P, H_kv, d)
        prefix_v_shared = kwargs["prefix_v_shared"][layer_idx]
        B = int(kwargs["shared_prefix_B"])
        P = int(kwargs["shared_prefix_P"])
        S = int(kwargs["shared_prefix_S"])
        total_T = B * (P + S)

        # Ensure device/dtype alignment with the W_K / W_V projection
        # output. The shared tensor lives on pinned CPU after the
        # phase-enter build; _to_device_batch pushes it to GPU once
        # per batch (the shared (P, H_kv, d) copy is B× smaller
        # than the legacy (B*T, H_kv, d) buffer).
        prefix_k_shared = prefix_k_shared.to(device=q.device, dtype=q.dtype)
        prefix_v_shared = prefix_v_shared.to(device=q.device, dtype=q.dtype)

        # Expand the shared prefix along a new batch axis (stride-0
        # view; no B-fold GPU allocation here), flatten into packed
        # layout, then materialize once via index_copy_.
        H_kv = prefix_k_shared.shape[-2]
        d_kv = prefix_k_shared.shape[-1]
        prefix_expanded_k = prefix_k_shared.unsqueeze(0).expand(B, P, H_kv, d_kv).reshape(B * P, H_kv, d_kv)
        prefix_expanded_v = prefix_v_shared.unsqueeze(0).expand(B, P, H_kv, d_kv).reshape(B * P, H_kv, d_kv)

        prefix_slots_dev = kwargs["prefix_slots"].to(q.device, dtype=torch.long)

        K_full = torch.empty((total_T, H_kv, d_kv), device=q.device, dtype=q.dtype)
        V_full = torch.empty((total_T, H_kv, d_kv), device=q.device, dtype=q.dtype)
        # Two scatters per K, V: prefix (shared, stride-0 expanded)
        # into prefix_slots, suffix (per-event) into suffix_slots.
        # ``index_copy_`` materializes the stride-0 expand into the
        # contiguous dest in one kernel.
        K_full.index_copy_(0, prefix_slots_dev, prefix_expanded_k)
        K_full.index_copy_(0, suffix_slots_dev, suffix_k)
        V_full.index_copy_(0, prefix_slots_dev, prefix_expanded_v)
        V_full.index_copy_(0, suffix_slots_dev, suffix_v)
    else:
        # Legacy-stacked path: the collate pre-filled prefix slots in
        # a (num_layers, ΣT, H_kv, d) CPU buffer; this layer's suffix
        # K/V is written via one out-of-place index_copy per tensor.
        prefix_k_stacked = kwargs["prefix_k_stacked"]
        prefix_v_stacked = kwargs["prefix_v_stacked"]
        K_prefix_slice = prefix_k_stacked[layer_idx]   # (ΣT_i, H_kv, d)
        V_prefix_slice = prefix_v_stacked[layer_idx]

        # Ensure the prefix slice shares q's device and dtype before the
        # autograd-tracked index_copy. The H2D copy happened in
        # _to_device_batch, so this is a no-op in the common case —
        # kept for defensive parity with the PEFT dtype fixup above.
        K_prefix_slice = K_prefix_slice.to(device=q.device, dtype=q.dtype)
        V_prefix_slice = V_prefix_slice.to(device=q.device, dtype=q.dtype)

        K_full = K_prefix_slice.index_copy(0, suffix_slots_dev, suffix_k)
        V_full = V_prefix_slice.index_copy(0, suffix_slots_dev, suffix_v)

    cu_seqlens_q_dev = cu_seqlens_q.to(q.device, dtype=torch.int32)
    cu_seqlens_k_dev = cu_seqlens_k.to(q.device, dtype=torch.int32)

    flash_kwargs = {}
    if flash_241:
        flash_kwargs["deterministic"] = deterministic_g
    if softcap is not None:
        flash_kwargs["softcap"] = softcap

    attn_output = flash_attn_varlen_func(
        q=q,
        k=K_full,
        v=V_full,
        cu_seqlens_q=cu_seqlens_q_dev,
        cu_seqlens_k=cu_seqlens_k_dev,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        dropout_p=dropout,
        softmax_scale=softmax_scale,
        causal=is_causal,
        **flash_kwargs,
    )
    return attn_output.unsqueeze(0)


def _qwen2_attention_forward_static_shapes(
    self,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    cache_position=None,
    **kwargs,
):
    """Drop-in replacement for ``transformers.models.qwen2.Qwen2Attention.forward``
    that replaces the polymorphic ``view(*input_shape, -1, head_dim)`` with two
    explicit-dim views (one for Q with ``num_attention_heads``, one for K/V
    with ``num_key_value_heads``), and the final ``reshape(*input_shape, -1)``
    with an explicit ``reshape(*input_shape, num_attention_heads * head_dim)``.

    Why this matters: under ``torch.compile(dynamic=True, max-autotune-no-cudagraphs)``,
    the polymorphic ``-1`` forces Inductor to derive the implied dim symbolically
    as ``numel // (product(input_shape) * head_dim)``. Combined with the
    ``q_proj`` (out=896) vs ``k_proj`` / ``v_proj`` (out=128) sharing the SAME
    ``hidden_shape`` expression, Inductor accumulates a divmod chain per
    decoder layer that compounds across 24 layers into a multi-thousand-symbol
    SymPy hang at AOT-backward codegen — observed v6–v12 as repeated guards
    of the form ``Eq((896 // (896 // s_k)), (128 // (128 // s_k)))``.

    Explicit dims give the views a concrete numel-equality check that Inductor
    handles cleanly. Math is identical (``num_attention_heads * head_dim ==
    q_proj.out_features`` by construction at ``Qwen2Attention.__init__``).
    """
    input_shape = hidden_states.shape[:-1]
    num_q_heads = int(self.config.num_attention_heads)
    num_kv_heads = int(self.config.num_key_value_heads)
    head_dim = int(self.head_dim)

    q_shape = (*input_shape, num_q_heads, head_dim)
    kv_shape = (*input_shape, num_kv_heads, head_dim)

    query_states = self.q_proj(hidden_states).view(q_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(kv_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(kv_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = _qwen2_apply_rotary_pos_emb_ref(
        query_states, key_states, cos, sin
    )

    if past_key_values is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_values.update(
            key_states, value_states, self.layer_idx, cache_kwargs
        )

    attention_interface = _qwen2_eager_attention_forward_ref
    if self.config._attn_implementation != "eager":
        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    # Explicit reshape — ``-1`` would resolve to ``num_q_heads * head_dim``
    # at trace time and create the same divmod chain as the q/k/v views.
    attn_output = attn_output.reshape(*input_shape, num_q_heads * head_dim).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights


def _patch_qwen2_attention_static_shapes():
    """Replace ``Qwen2Attention.forward`` with the static-shape variant."""
    from transformers.models.qwen2.modeling_qwen2 import (
        Qwen2Attention,
        apply_rotary_pos_emb as _stock_apply_rotary_pos_emb,
        eager_attention_forward as _stock_eager_attention_forward,
    )
    # Re-export the HF helpers under module-private names so the patched
    # forward can call them without re-importing per call.
    global _qwen2_apply_rotary_pos_emb_ref, _qwen2_eager_attention_forward_ref
    _qwen2_apply_rotary_pos_emb_ref = _stock_apply_rotary_pos_emb
    _qwen2_eager_attention_forward_ref = _stock_eager_attention_forward

    if getattr(Qwen2Attention.forward, "_jetllm_static_shapes", False):
        return  # already patched
    _qwen2_attention_forward_static_shapes._jetllm_static_shapes = True  # type: ignore[attr-defined]
    Qwen2Attention.forward = _qwen2_attention_forward_static_shapes
    LOGGER.info(
        "Patched Qwen2Attention.forward to use explicit num_heads / "
        "num_key_value_heads shapes (eliminates ``-1`` view divmod chain "
        "that hangs Inductor at 24 layers × 3 projections)."
    )


# Module-private refs filled in by ``_patch_qwen2_attention_static_shapes``.
_qwen2_apply_rotary_pos_emb_ref = None
_qwen2_eager_attention_forward_ref = None


def register_packed_flash_attention():
    """
    Register packed flash attention in HuggingFace's attention registry.

    After calling this, set model.config._attn_implementation = "packed_flash_attn"
    """
    if not is_flash_attn_2_available():
        raise RuntimeError(
            "Flash Attention 2 is not available. Install with:\n"
            "  pip install flash-attn --no-build-isolation"
        )

    ALL_ATTENTION_FUNCTIONS["packed_flash_attn"] = packed_flash_attention_forward
    _patch_qwen2_attention_static_shapes()
    LOGGER.info("Registered packed flash attention.")


def custom_flash_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    dropout: float = 0.0,
    scaling: Optional[float] = None,
    sliding_window: Optional[int] = None,
    softcap: Optional[float] = None,
    **kwargs,
) -> Tuple[torch.Tensor, None]:
    """Standard (non-packed) Flash Attention for single-sequence inference.

    Used during autoregressive generation where sequences are not packed,
    AND during ``keep_train_attn_kernel=false`` evaluation runs that pair
    this kernel with the suffix-only prefix-KV-cache loader. In the
    latter case the loader passes a per-process shared prefix via
    ``prefix_k_shared`` / ``prefix_v_shared`` kwargs; we prepend it to
    the current-call K/V here so FA2's causal mask handles
    "suffix attends to prefix + earlier suffix" automatically via the
    ``Q_len < K_len`` rule (each Q position ``i`` attends to
    K positions ``[0, prefix_len + i]``).
    """
    # This is before the transpose
    seq_len = query.shape[2]

    # FA2 expects (B, T, H, d) layout, not (B, H, T, d)
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    # Prefix-cache integration (shared-prefix path, matches the
    # training kernel's ``prefix_k_shared`` consumer at line ~1577).
    # ``prefix_k_shared`` is shape ``(num_layers, P, H_kv, d_kv)``;
    # per-layer slice + B-fold stride-0 expand keeps the prefix
    # materialization to one shared (P, H_kv, d) buffer (no per-batch
    # allocation). The ``prefix_k_stacked`` path is varlen-only and
    # not supported here — we just ignore it (the custom_flash kernel
    # runs on the standard batched layout, not varlen).
    if "prefix_k_shared" in kwargs:
        layer_idx = int(getattr(module, "layer_idx", 0))
        prefix_k = kwargs.pop("prefix_k_shared")[layer_idx]
        prefix_v = kwargs.pop("prefix_v_shared")[layer_idx]
        # Drop the rest of the prefix-cache plumbing — it's all
        # varlen-flavored (slots, cu_seqlens helpers) that the
        # standard batched flash kernel doesn't consume.
        for _k in (
            "shared_prefix_B", "shared_prefix_P", "shared_prefix_S",
            "prefix_slots", "suffix_slots",
            "prefix_k_stacked", "prefix_v_stacked",
        ):
            kwargs.pop(_k, None)
        # Match suffix K's device/dtype (the shared prefix lives on
        # pinned CPU after the per-phase build; H2D once per batch).
        prefix_k = prefix_k.to(device=key.device, dtype=key.dtype)
        prefix_v = prefix_v.to(device=key.device, dtype=key.dtype)
        # Stride-0 expand across batch + concat onto suffix K/V along
        # the sequence dim. ``cat`` materializes the expand to a
        # contiguous tensor in one kernel.
        B = key.shape[0]
        P, H_kv, d_kv = prefix_k.shape
        prefix_k_b = prefix_k.unsqueeze(0).expand(B, P, H_kv, d_kv)
        prefix_v_b = prefix_v.unsqueeze(0).expand(B, P, H_kv, d_kv)
        key = torch.cat([prefix_k_b, key], dim=1)      # (B, P+S, H_kv, d)
        value = torch.cat([prefix_v_b, value], dim=1)

    # In PEFT, usually we cast the layer norms in float32 for training stability reasons
    # therefore the input hidden states gets silently casted in float32. Hence, we need
    # cast them back in the correct dtype just to be sure everything works as expected.
    # This might slowdown training & inference so it is recommended to not cast the LayerNorms
    # in fp32. (usually our RMSNorm modules handle it correctly)
    target_dtype = None
    if query.dtype == torch.float32:
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        # Handle the case where the model is quantized
        elif hasattr(module.config, "_pre_quantization_dtype"):
            target_dtype = module.config._pre_quantization_dtype
        else:
            target_dtype = next(layer for layer in module.modules() if isinstance(layer, torch.nn.Linear)).weight.dtype

    # FA2 always relies on the value set in the module, so remove it if present in kwargs to avoid passing it twice
    kwargs.pop("is_causal", None)

    attn_output = _custom_flash_attention_forward(
        query,
        key,
        value,
        attention_mask,
        query_length=seq_len,
        is_causal=module.is_causal,
        dropout=dropout,
        softmax_scale=scaling,
        sliding_window=sliding_window,
        softcap=softcap,
        use_top_left_mask=_use_top_left_mask,
        target_dtype=target_dtype,
        **kwargs,
    )

    return attn_output, None


def _custom_flash_attention_forward(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    attention_mask: torch.Tensor,
    query_length: int,
    is_causal: bool,
    dropout: float = 0.0,
    position_ids: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    sliding_window: Optional[int] = None,
    use_top_left_mask: bool = False,
    softcap: Optional[float] = None,
    deterministic: bool = None,
    cu_seq_lens_q: Optional[torch.LongTensor] = None,
    cu_seq_lens_k: Optional[torch.LongTensor] = None,
    max_length_q: Optional[int] = None,
    max_length_k: Optional[int] = None,
    target_dtype: Optional[torch.dtype] = None,
    **kwargs,
):
    """Low-level standard flash attention call for non-packed sequences.

    Simply calls flash_attn_func with the provided tensors. This is used
    during inference/generation where each sample is its own sequence
    (no packing needed).
    """
    causal = is_causal
    flash_kwargs = {}

    if flash_241:
        if deterministic is None:
            deterministic = deterministic_g
        flash_kwargs["deterministic"] = deterministic

    if softcap is not None:
        flash_kwargs["softcap"] = softcap

    # PEFT possibly silently casts tensors to fp32, this potentially reconverts to correct dtype or is a no op
    query_states, key_states, value_states = fa_peft_integration_check(
        query_states, key_states, value_states, target_dtype
    )

    attn_output = flash_attn_func(
        query_states, key_states, value_states, dropout_p=dropout, softmax_scale=softmax_scale, causal=causal, **flash_kwargs
    )

    return attn_output


def register_custom_flash_attention():
    """Register standard (non-packed) flash attention in HuggingFace's registry.

    After calling this, set model.config._attn_implementation = "custom_flash_attn"
    to use flash_attn_func during inference/generation (no sequence packing).
    """
    if not is_flash_attn_2_available():
        raise RuntimeError(
            "Flash Attention 2 is not available. Install with:\n"
            "  pip install flash-attn --no-build-isolation"
        )

    ALL_ATTENTION_FUNCTIONS["custom_flash_attn"] = custom_flash_attention_forward
    LOGGER.info("Registered custom flash attention.")


