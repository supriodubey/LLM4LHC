"""Chunk-vectorized multi-noise CFM loss for full-phase training.

Variance reduction for the CFM head by averaging the loss over ``k``
independent ``(t, noise)`` draws per event. The naive implementation
would run the backbone ``k`` times, which is wasteful: the backbone
output (``cond_states``) is identical across draws because the draws
only change the downstream CFM input pair ``(x_t, t)``.

:func:`multi_noise_cfm_loss` threads the k-fold sampling through the
head only. The backbone runs exactly once forward and exactly once
backward; ``cond_states`` is shared across all k draws and its gradient
accumulates across them through standard autograd.

Why chunk-vectorized (not a per-draw loop, not one giant call)
--------------------------------------------------------------
The original implementation looped ``for i in range(k)`` and ran the
head once per draw (each wrapped in ``checkpoint``). That bounded peak
head-activation memory to 1x a single draw, but it issued ``3k``
separate head kernel-launch sequences per optimizer step (k forward +
k checkpoint recompute + k backward), all in eager mode (this function
is ``@torch._dynamo.disable``; see below). At ``k = 64`` that launch
overhead -- *not* FLOPs -- dominated the step: the head is ~0.3 % of
backbone FLOPs but its per-launch Python/CUDA-dispatch cost made the
head several x the backbone wall time.

Fully vectorizing (one head call on a ``(k*N, ...)`` batch) removes the
launch overhead but OOMs: the head's parameters are tiny, but its
*activations* scale as ``k * N * style_dim`` with
``style_dim = time_embed_dim + cond_dim`` (~960, dominated by the LLM
conditioning, not the 128-wide hidden). Each of the ``n_layers`` DiT
blocks applies ``SiLU(style)`` -> a ``(k*N, style_dim)`` tensor saved
for backward, so the head activation reaches tens of GiB at ``k = 64``
on top of the ~100 GiB backbone -- over the device ceiling.

This version processes the draws in **chunks** of ``chunk_size`` draws:
one batched head call per chunk on a ``(chunk*N, ...)`` batch, each
wrapped in ``checkpoint`` so its activations are recomputed in backward
and freed before the next chunk. Peak head activation is therefore
``chunk * N`` (not ``k * N``), while the launch count drops to
``~3 * k / chunk`` -- e.g. 24 batched launches at ``k=64, chunk=8`` vs
the old 192 small ones. ``cond_states`` is broadcast across the chunk's
draw axis and its gradient accumulates across chunks.

The result is numerically identical to the old per-draw loop up to
floating-point reduction order: within a chunk, row ``i*N + j`` carries
``(xt[i,j], cond[j], t[i,j], labels[i,j])`` -- exactly draw ``i`` of
particle ``j`` against the shared ``cond[j]`` -- and the per-particle
losses are summed over all k draws and divided by k, matching
``stack(per_draw_losses).mean(dim=0)``.

Why ``@torch._dynamo.disable``
------------------------------
Kept from the previous implementation. Tracing the head replay under
``torch.compile`` hit two interacting upstream bugs: (1) an earlier
``torch.autograd.Function`` form was inlined by Dynamo >=2.4 and, with
``compile(dynamic=True)`` + ``DDPOptimizer``, failed AOT-Autograd
``pre_compile`` with ``'float' object has no attribute 'meta'``;
(2) routing the head through ``checkpoint`` tripped a separate Dynamo
assertion (``lift_tracked_freevar_to_input``) when tracing into
``GaussianFourierProjection.forward`` (``2 * math.pi * matmul(...)``).
Keeping Dynamo out of this function sidesteps both: the backbone
forward (compiled) produces ``cond_states``, this function runs in
eager, and the backbone backward (compiled) consumes the accumulated
``cond_states.grad``. With the head replay now chunk-vectorized, the
eager cost is a handful of large batched kernels rather than ``3k``
small ones, so staying eager costs essentially nothing.

Draw sourcing
-------------
All randomness is drawn in the data collator (CPU) and delivered as
pre-built ``(xt_stack, t_stack, cfm_labels_stack)`` tensors of shape
``(k, N, ...)``.
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

# Default number of (t, noise) draws processed per batched head call.
# Bounds peak head activation to ``chunk * N * style_dim``; lower it if a
# larger ``k`` / batch / cond_dim combination approaches the device limit,
# raise it (toward ``k``) to trade memory for fewer launches.
_DEFAULT_DRAW_CHUNK = 8


@torch._dynamo.disable
def multi_noise_cfm_loss(
    cond_states: torch.Tensor,
    xt_stack: torch.Tensor,
    t_stack: torch.Tensor,
    cfm_labels_stack: torch.Tensor,
    head: torch.nn.Module,
    k: int,
    chunk_size: int = _DEFAULT_DRAW_CHUNK,
) -> torch.Tensor:
    """Compute the k-fold averaged CFM loss via chunked batched head calls.

    Args:
        cond_states: Backbone-derived conditioning, shape ``(N, cond_dim)``.
            Must require grad during full / replacement phases so the backbone
            receives a gradient; this function does not detach it.
        xt_stack: Pre-drawn interpolated states, shape ``(k, N, state_dim)``.
        t_stack: Pre-drawn flow times, shape ``(k, N, 1)``.
        cfm_labels_stack: Pre-drawn velocity labels, shape ``(k, N, state_dim)``.
        head: The CFM head module. Must return a dict with a ``"loss"`` key
            of shape ``(B,)`` for a ``(B, ...)`` input batch.
        k: Number of independent draws. Must equal ``xt_stack.size(0)``.
        chunk_size: Number of draws per batched head call. Caps peak head
            activation at ``chunk_size * N``. Clamped to ``[1, k]``.

    Returns:
        Per-particle loss of shape ``(N,)`` averaged over the k draws. The
        caller reduces with ``.mean()`` as usual.
    """
    if k < 1:
        raise ValueError(f"multi_noise_cfm_loss requires k >= 1, got {k}")
    if xt_stack.size(0) != k:
        raise ValueError(
            f"xt_stack.size(0)={xt_stack.size(0)} does not match k={k}"
        )

    n = cond_states.size(0)
    cond_dim = cond_states.size(-1)
    c = max(1, min(int(chunk_size), k))

    # Accumulate the per-particle SUM over draws, then divide by k once at
    # the end -> the mean over draws, matching ``stack(losses).mean(dim=0)``.
    loss_sum = cond_states.new_zeros(n)
    for start in range(0, k, c):
        end = min(start + c, k)
        cc = end - start
        # (cc, N, D) -> (cc*N, D); row i*N + j is chunk-draw i of particle j.
        xt_c = xt_stack[start:end].reshape(cc * n, *xt_stack.shape[2:])
        t_c = t_stack[start:end].reshape(cc * n, *t_stack.shape[2:])
        labels_c = cfm_labels_stack[start:end].reshape(cc * n, *cfm_labels_stack.shape[2:])
        # Broadcast the shared cond across this chunk's draw axis, matching
        # the row order above (row i*N + j -> cond[j]). ``expand`` is a view;
        # the following ``reshape`` copies, and its backward sums the
        # per-draw gradients back into ``cond_states``.
        cond_c = (
            cond_states.unsqueeze(0)
            .expand(cc, n, cond_dim)
            .reshape(cc * n, cond_dim)
        )
        # checkpoint: this chunk's head activations are recomputed in
        # backward and freed afterwards, so peak head activation stays at
        # one chunk's worth regardless of k.
        out = checkpoint(head, xt_c, cond_c, t_c, labels_c, use_reentrant=False)
        loss_sum = loss_sum + out["loss"].reshape(cc, n).sum(dim=0)

    return loss_sum / k
