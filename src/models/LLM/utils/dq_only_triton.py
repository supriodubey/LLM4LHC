"""Triton dQ-only backward kernel for the prefix attention path.

Computes the prefix dQ-only backward with a Triton kernel that follows
the FlashAttention precision pattern:

    bf16 inputs → tl.dot(out_dtype=tl.float32) → fp32 register
    intermediates (softmax + reductions) → bf16 dQ output

Why a custom kernel: PyTorch's ``torch.einsum(bf16, bf16)`` returns
bf16 — the WGMMA tensor-core's fp32 accumulator output isn't exposed
through the einsum API. Casting the result to fp32 after the matmul
loses precision (bf16 round-trip), which we measured to be catastrophic
at long-prefix scale (validation loss diverging and grad-norms exploding
within a few steps). A Triton kernel exposes the fp32 accumulator
directly via ``tl.dot(..., out_dtype=tl.float32)`` and keeps softmax
intermediates in registers — no memory writeback, no precision loss.

Shape contract:
    Q_v    : (BS, H_kv, group, d)  bf16
    K, V   : (P,  H_kv, d)         bf16
    dout_v : (BS, H_kv, group, d)  bf16
    lse_v  : (BS, H_kv, group, 1)  fp32
    dlse_v : (BS, H_kv, group, 1)  fp32
    returns: (BS, H_kv, group, d)  bf16

P is small enough at production (≤220) that K, V live in shared
memory once per BS-tile — no recomputation, no atomics, no FA-style
online softmax tiling needed.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


# Autotune with a shared workspace cache: the per-(BS, P, HEAD_DIM)
# benchmark sweep is paid once across all runs and reused via the
# shared TRITON_CACHE_DIR. The configs below include a small-BLOCK_M
# (BLOCK_M=32, num_stages=2) entry as an SMEM-fallback for long-prefix
# shapes — without this, the kernel can hit Triton's
# ``OutOfResources: shared memory`` at P ≳ 1500 (~280 KB SMEM required,
# vs the ~232 KB per-SM limit of an 80GB-class data-center GPU). The
# autotuner skips configs that don't fit.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M":  64}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M":  64}, num_warps=4, num_stages=4),
        triton.Config({"BLOCK_M":  64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M":  32}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M":  32}, num_warps=4, num_stages=2),  # SMEM fallback
    ],
    key=["BS", "P", "HEAD_DIM"],
)
@triton.jit
def _dq_only_backward_kernel(
    Q_ptr, K_ptr, V_ptr, dout_ptr, lse_ptr, dlse_ptr, dQ_ptr,
    BS, H_kv, group, P,
    stride_q_bs, stride_q_h, stride_q_g, stride_q_d,
    stride_k_p, stride_k_h, stride_k_d,
    stride_v_p, stride_v_h, stride_v_d,
    stride_do_bs, stride_do_h, stride_do_g, stride_do_d,
    stride_lse_bs, stride_lse_h, stride_lse_g,
    stride_dlse_bs, stride_dlse_h, stride_dlse_g,
    stride_dq_bs, stride_dq_h, stride_dq_g, stride_dq_d,
    scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)            # which BS tile
    pid_h = tl.program_id(1)            # which (h_kv, g) head
    h_kv = pid_h // group
    g    = pid_h %  group

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < BS
    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < P
    offs_d = tl.arange(0, HEAD_DIM)

    q_off = (offs_m[:, None] * stride_q_bs
             + h_kv * stride_q_h
             + g * stride_q_g
             + offs_d[None, :] * stride_q_d)
    do_off = (offs_m[:, None] * stride_do_bs
              + h_kv * stride_do_h
              + g * stride_do_g
              + offs_d[None, :] * stride_do_d)
    k_off = (offs_n[:, None] * stride_k_p
             + h_kv * stride_k_h
             + offs_d[None, :] * stride_k_d)
    v_off = (offs_n[:, None] * stride_v_p
             + h_kv * stride_v_h
             + offs_d[None, :] * stride_v_d)
    lse_off  = offs_m * stride_lse_bs  + h_kv * stride_lse_h  + g * stride_lse_g
    dlse_off = offs_m * stride_dlse_bs + h_kv * stride_dlse_h + g * stride_dlse_g

    # bf16 loads. K, V get reused across all rows in the BS tile and
    # all groups within (h_kv) — Triton's shared-memory cache and
    # num_stages pipelining handle the reuse automatically.
    Q    = tl.load(Q_ptr    + q_off,    mask=mask_m[:, None] & (offs_d[None, :] < HEAD_DIM), other=0.0)
    dout = tl.load(dout_ptr + do_off,   mask=mask_m[:, None] & (offs_d[None, :] < HEAD_DIM), other=0.0)
    K    = tl.load(K_ptr    + k_off,    mask=mask_n[:, None] & (offs_d[None, :] < HEAD_DIM), other=0.0)
    V    = tl.load(V_ptr    + v_off,    mask=mask_n[:, None] & (offs_d[None, :] < HEAD_DIM), other=0.0)
    lse  = tl.load(lse_ptr  + lse_off,  mask=mask_m, other=0.0)
    dlse = tl.load(dlse_ptr + dlse_off, mask=mask_m, other=0.0)

    # Force fp32 for lse/dlse downstream math. (Loaded as fp32 already
    # since the source tensors are fp32.)
    lse  = lse.to(tl.float32)
    dlse = dlse.to(tl.float32)

    # All matmul intermediates stay in fp32 registers via out_dtype=fp32.
    scores = tl.dot(Q, tl.trans(K), out_dtype=tl.float32) * scale         # fp32
    scores = tl.where(mask_n[None, :], scores, -float("inf"))             # mask invalid K
    attn   = tl.exp(scores - lse[:, None])                                # fp32

    dP   = tl.dot(dout, tl.trans(V), out_dtype=tl.float32)                # fp32
    rsum = tl.sum(attn * dP, axis=1)                                      # fp32
    dS   = attn * (dP - rsum[:, None] + dlse[:, None])                    # fp32

    # Cast dS back to bf16 for the second matmul. The matmul itself
    # uses fp32 accumulator inside the tensor core; out_dtype=fp32
    # captures it directly without a bf16 round-trip.
    dS_bf = dS.to(tl.bfloat16)
    dQ    = tl.dot(dS_bf, K, out_dtype=tl.float32) * scale                # fp32

    dq_off = (offs_m[:, None] * stride_dq_bs
              + h_kv * stride_dq_h
              + g * stride_dq_g
              + offs_d[None, :] * stride_dq_d)
    tl.store(dQ_ptr + dq_off, dQ.to(tl.bfloat16),
             mask=mask_m[:, None] & (offs_d[None, :] < HEAD_DIM))


# ---------------------------------------------------------------------------
# Tiled (long-prefix) variant: P-streaming with single-pass online accumulation.
#
# Why a separate kernel: the fast kernel above loads ``next_pow2(P)`` rows of
# K and V into SMEM in one tile. With a ~232 KB per-SM SMEM limit, even at
# num_stages=2, 2 * BLOCK_N * HEAD_DIM * 2 (bf16) bytes exceeds the limit once
# ``next_pow2(P) > 256`` for HEAD_DIM=64 — empirically a 540 KB SMEM request
# at a prefix length of P~800.
#
# Math (single-pass, no two-pass redundancy):
#   dQ_i = scale * Σ_j attn_ij * (dP_ij - rsum_i + dlse_i) * K_j
#        = scale * [A_i + (dlse_i - rsum_i) * B_i]
#   where
#     A_i    = Σ_j (attn_ij * dP_ij) * K_j   (HEAD_DIM)
#     B_i    = Σ_j  attn_ij           * K_j   (HEAD_DIM)
#     rsum_i = Σ_j  attn_ij * dP_ij           (scalar)
# All three accumulators are sums over j, so they can be built incrementally
# in one P-loop. Final ``dQ = scale * (A + (dlse - rsum)[:, None] * B)``.
#
# Per-iter matmul count: 4 (Q@K_t^T, dout@V_t^T, (attn*dP)@K_t, attn@K_t).
# vs 3 for the fast single-tile path — that's the ~33% per-iter cost of the
# tiled formulation. Dispatching only when the fast kernel would OOR keeps
# short prefixes (P ≤ 35) on the fast path; only long prefixes pay the tile cost.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M":  64, "BLOCK_N": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M":  64, "BLOCK_N": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M":  64, "BLOCK_N": 256}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 128}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M":  32, "BLOCK_N": 128}, num_warps=4, num_stages=3),
        triton.Config({"BLOCK_M":  32, "BLOCK_N":  64}, num_warps=4, num_stages=3),
    ],
    key=["BS", "P", "HEAD_DIM"],
)
@triton.jit
def _dq_only_backward_kernel_tiled(
    Q_ptr, K_ptr, V_ptr, dout_ptr, lse_ptr, dlse_ptr, dQ_ptr,
    BS, H_kv, group, P,
    stride_q_bs, stride_q_h, stride_q_g, stride_q_d,
    stride_k_p, stride_k_h, stride_k_d,
    stride_v_p, stride_v_h, stride_v_d,
    stride_do_bs, stride_do_h, stride_do_g, stride_do_d,
    stride_lse_bs, stride_lse_h, stride_lse_g,
    stride_dlse_bs, stride_dlse_h, stride_dlse_g,
    stride_dq_bs, stride_dq_h, stride_dq_g, stride_dq_d,
    scale,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    h_kv = pid_h // group
    g    = pid_h %  group

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < BS
    offs_d = tl.arange(0, HEAD_DIM)

    # Q, dout, lse, dlse are constants across the P-loop — load once.
    q_off = (offs_m[:, None] * stride_q_bs
             + h_kv * stride_q_h
             + g * stride_q_g
             + offs_d[None, :] * stride_q_d)
    do_off = (offs_m[:, None] * stride_do_bs
              + h_kv * stride_do_h
              + g * stride_do_g
              + offs_d[None, :] * stride_do_d)
    lse_off  = offs_m * stride_lse_bs  + h_kv * stride_lse_h  + g * stride_lse_g
    dlse_off = offs_m * stride_dlse_bs + h_kv * stride_dlse_h + g * stride_dlse_g

    Q    = tl.load(Q_ptr    + q_off,    mask=mask_m[:, None] & (offs_d[None, :] < HEAD_DIM), other=0.0)
    dout = tl.load(dout_ptr + do_off,   mask=mask_m[:, None] & (offs_d[None, :] < HEAD_DIM), other=0.0)
    lse  = tl.load(lse_ptr  + lse_off,  mask=mask_m, other=0.0).to(tl.float32)
    dlse = tl.load(dlse_ptr + dlse_off, mask=mask_m, other=0.0).to(tl.float32)

    # Accumulators — fp32 throughout.
    A    = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    B    = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    rsum = tl.zeros((BLOCK_M,),          dtype=tl.float32)

    # P-loop: stream K, V tiles of size BLOCK_N. Loop count = cdiv(P, BLOCK_N).
    # At short P, this is a single iteration (the dispatcher only routes here
    # when single-tile would OOR, so in practice n_tiles >= 2).
    for j_start in range(0, P, BLOCK_N):
        offs_n = j_start + tl.arange(0, BLOCK_N)
        mask_n = offs_n < P

        k_off = (offs_n[:, None] * stride_k_p
                 + h_kv * stride_k_h
                 + offs_d[None, :] * stride_k_d)
        v_off = (offs_n[:, None] * stride_v_p
                 + h_kv * stride_v_h
                 + offs_d[None, :] * stride_v_d)

        K_t = tl.load(K_ptr + k_off, mask=mask_n[:, None] & (offs_d[None, :] < HEAD_DIM), other=0.0)
        V_t = tl.load(V_ptr + v_off, mask=mask_n[:, None] & (offs_d[None, :] < HEAD_DIM), other=0.0)

        scores = tl.dot(Q, tl.trans(K_t), out_dtype=tl.float32) * scale       # fp32
        scores = tl.where(mask_n[None, :], scores, -float("inf"))
        attn   = tl.exp(scores - lse[:, None])                                # fp32  (BLOCK_M, BLOCK_N)

        dP = tl.dot(dout, tl.trans(V_t), out_dtype=tl.float32)                # fp32  (BLOCK_M, BLOCK_N)

        attn_dP = attn * dP                                                   # fp32
        rsum += tl.sum(attn_dP, axis=1)                                       # fp32  (BLOCK_M,)

        # A += (attn * dP) @ K_t  — bf16 inputs to tl.dot, fp32 accumulator.
        A += tl.dot(attn_dP.to(tl.bfloat16), K_t, out_dtype=tl.float32)       # fp32  (BLOCK_M, HEAD_DIM)
        # B += attn @ K_t
        B += tl.dot(attn.to(tl.bfloat16), K_t, out_dtype=tl.float32)          # fp32  (BLOCK_M, HEAD_DIM)

    # Final combine: dQ_i = scale * (A_i + (dlse_i - rsum_i) * B_i)
    dQ = (A + (dlse - rsum)[:, None] * B) * scale                             # fp32

    dq_off = (offs_m[:, None] * stride_dq_bs
              + h_kv * stride_dq_h
              + g * stride_dq_g
              + offs_d[None, :] * stride_dq_d)
    tl.store(dQ_ptr + dq_off, dQ.to(tl.bfloat16),
             mask=mask_m[:, None] & (offs_d[None, :] < HEAD_DIM))


# Conservative SMEM headroom for a ~232 KB per-SM budget: keep 75% for K/V
# tiles to leave room for Q/dout staging + register spill. Per autotune entry, the
# K+V SMEM is ``2 * BLOCK_N * HEAD_DIM * 2 (bf16) * num_stages``. With
# num_stages=3 (the typical fast-path config), the bound is
# ``BLOCK_N * HEAD_DIM * 12 <= 174_000`` (≈ 75% of 232 KB).
_FAST_KERNEL_SMEM_BUDGET_BYTES = 174_000


def _dq_only_backward_triton(
    Q_v: torch.Tensor,         # (BS, H_kv, group, d)  bf16
    K:   torch.Tensor,         # (P,  H_kv, d)         bf16
    V:   torch.Tensor,         # (P,  H_kv, d)         bf16
    dout_v: torch.Tensor,      # (BS, H_kv, group, d)  bf16
    lse_v:  torch.Tensor,      # (BS, H_kv, group, 1)  fp32
    dlse_v: torch.Tensor,      # (BS, H_kv, group, 1)  fp32
    scale: float,
) -> torch.Tensor:
    """Triton-kernel dQ-only backward for the prefix attention. Returns
    dQ in (BS, H_kv, group, d), bf16.

    Dispatches between two kernels based on P:

    * **Fast (single-tile)**: ``_dq_only_backward_kernel`` — loads
      ``next_pow2(P)`` rows of K, V into SMEM once per BS tile, fuses the
      full dS in one pass. ~3 matmuls per kernel call. Used when the K+V
      footprint fits the per-SM SMEM budget — covers short prefixes (P≤35).
    * **Tiled (long-prefix)**: ``_dq_only_backward_kernel_tiled`` — streams K, V
      in BLOCK_N-sized tiles, accumulates ``A``, ``B``, ``rsum`` online,
      combines at the end. ~4 matmuls per tile (one extra to separate the
      ``attn * dP`` and ``attn`` paths so a single P-pass suffices).
      Used when single-tile would exceed SMEM — covers long prefixes (P up to ~2000).

    The dispatch threshold derives from the ~232 KB per-SM SMEM limit of an
    80GB-class data-center GPU; see ``_FAST_KERNEL_SMEM_BUDGET_BYTES``. The two
    kernels are numerically equivalent up to ~1–2 bf16 ulp on dQ (the tiled path
    performs one extra bf16 cast on ``attn * dP`` to feed the second matmul)."""
    assert Q_v.dim() == 4 and dout_v.dim() == 4
    assert K.dim() == 3 and V.dim() == 3
    assert lse_v.dim() == 4 and dlse_v.dim() == 4
    assert lse_v.dtype == torch.float32 and dlse_v.dtype == torch.float32

    BS, H_kv, group, d = Q_v.shape
    P = K.shape[0]
    assert K.shape == (P, H_kv, d)
    assert V.shape == (P, H_kv, d)
    assert dout_v.shape == (BS, H_kv, group, d)
    assert lse_v.shape  == (BS, H_kv, group, 1)
    assert dlse_v.shape == (BS, H_kv, group, 1)

    dQ_v = torch.empty_like(Q_v)
    grid = lambda meta: (triton.cdiv(BS, meta["BLOCK_M"]), H_kv * group)

    # Pick fast vs tiled. Fast requires K + V (next_pow2(P) tile) to fit SMEM.
    fast_block_n = max(16, triton.next_power_of_2(P))
    fits_fast = fast_block_n * d * 12 <= _FAST_KERNEL_SMEM_BUDGET_BYTES

    if fits_fast:
        _dq_only_backward_kernel[grid](
            Q_v, K, V, dout_v, lse_v, dlse_v, dQ_v,
            BS, H_kv, group, P,
            Q_v.stride(0),    Q_v.stride(1),    Q_v.stride(2),    Q_v.stride(3),
            K.stride(0),      K.stride(1),      K.stride(2),
            V.stride(0),      V.stride(1),      V.stride(2),
            dout_v.stride(0), dout_v.stride(1), dout_v.stride(2), dout_v.stride(3),
            lse_v.stride(0),  lse_v.stride(1),  lse_v.stride(2),
            dlse_v.stride(0), dlse_v.stride(1), dlse_v.stride(2),
            dQ_v.stride(0),   dQ_v.stride(1),   dQ_v.stride(2),   dQ_v.stride(3),
            scale,
            BLOCK_N=fast_block_n, HEAD_DIM=d,
        )
    else:
        _dq_only_backward_kernel_tiled[grid](
            Q_v, K, V, dout_v, lse_v, dlse_v, dQ_v,
            BS, H_kv, group, P,
            Q_v.stride(0),    Q_v.stride(1),    Q_v.stride(2),    Q_v.stride(3),
            K.stride(0),      K.stride(1),      K.stride(2),
            V.stride(0),      V.stride(1),      V.stride(2),
            dout_v.stride(0), dout_v.stride(1), dout_v.stride(2), dout_v.stride(3),
            lse_v.stride(0),  lse_v.stride(1),  lse_v.stride(2),
            dlse_v.stride(0), dlse_v.stride(1), dlse_v.stride(2),
            dQ_v.stride(0),   dQ_v.stride(1),   dQ_v.stride(2),   dQ_v.stride(3),
            scale,
            HEAD_DIM=d,
            # BLOCK_M, BLOCK_N, num_warps, num_stages come from @triton.autotune.
        )
    return dQ_v
