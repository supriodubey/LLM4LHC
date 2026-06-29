"""Continuous scalar-parameter conditioning for the event generator.

The `MassAdapter` replaces (or complements) the categorical
`process_embedding` with a learned map from a single float parameter
(e.g. the Z-boson pole mass in GeV) to a hidden-size embedding. It is
injected additively at the same sequence positions as the process
embedding, so that processes differing only in one physics scalar form
a continuous axis the model can interpolate along — including to
values held out from training.

Kept deliberately small: a 2-layer MLP with a single input feature
(the scalar divided by a reference value for stability). Easy to
extend with Fourier features or multi-scalar inputs later.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import nn


class MassAdapter(nn.Module):
    """MLP mapping a scalar physics parameter to a hidden-size embedding.

    Parameters
    ----------
    hidden_size
        Embedding width matching the backbone hidden dimension. Wired
        from ``config.hidden_size`` by the model factory — not a user
        knob.
    mlp_bottleneck_dim
        Width of the MLP's inner layer. This is a capacity / regulariser
        knob on the function ``mass -> embedding`` and is intentionally
        independent of (and much smaller than) ``hidden_size`` — with a
        handful of training masses, a tiny bottleneck is plenty.
    mass_reference
        Divisor applied to the raw scalar before the MLP, so the input
        magnitude lives near 1.0. For DY with mz in [80, 120] GeV a
        reference of 100.0 is a reasonable default.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        mlp_bottleneck_dim: int = 128,
        mass_reference: float = 100.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.mlp_bottleneck_dim = int(mlp_bottleneck_dim)
        self.mass_reference = float(mass_reference)

        self.mlp = nn.Sequential(
            nn.Linear(1, self.mlp_bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.mlp_bottleneck_dim, self.hidden_size),
        )

    def forward(
        self,
        inputs_embeds: torch.FloatTensor,
        mass_values: Optional[torch.FloatTensor] = None,
        positions: Optional[Tuple[torch.LongTensor, torch.LongTensor]] = None,
    ) -> torch.FloatTensor:
        """Add the mass embedding at `positions` to `inputs_embeds`.

        `mass_values` must be a 1-D tensor with one entry per position
        (i.e. same length as `positions[0]`). `positions` is a
        `(batch_idx, seq_idx)` tuple matching the conventions used by
        :class:`OneHotVectorEmbedding`.
        """
        if positions is None or mass_values is None:
            return inputs_embeds
        pos0, pos1 = positions
        if pos0 is None or pos0.numel() == 0:
            return inputs_embeds

        # Keep the MLP in float32 for numerical stability (small continuous
        # input); cast back to the sequence dtype at the index_put boundary.
        scalar = (mass_values.to(dtype=torch.float32) / self.mass_reference).view(-1, 1)
        embd = self.mlp(scalar)
        embd = embd.to(device=inputs_embeds.device, dtype=inputs_embeds.dtype)
        return inputs_embeds.index_put((pos0, pos1), embd, accumulate=True)
