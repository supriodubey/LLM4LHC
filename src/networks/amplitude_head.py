"""
Regression head of the amplitude experiment, AmplitudeHead: log|M|^2 of an
event from the backbone's hidden states at its momentum slots.

The backbone forward applies the final norm and ``cond_proj`` (hidden ->
cond_dim) to every momentum slot, then calls this head. With cond_dim = 256
the chain norm -> cond_proj -> SiLU -> Linear -> SiLU -> Linear is, for
Qwen2.5-0.5B, Linear(896, 256) - SiLU - Linear(256, 256) - SiLU - Linear(256, 1),
with cond_proj as its first layer.

Readouts (per event):
  last  the last momentum slot, the one position that has attended to the
        prompt and every particle under the causal mask
  sum   the sum over all momentum slots of the per-slot output (cf. Butter et
        al. 2412.12074)
  mean  their average (permutation invariant; with mu_n carrying the
        multiplicity trend)
"""

from __future__ import annotations

import torch
from torch import nn

VALID_READOUTS = ("last", "sum", "mean")


class AmplitudeHead(nn.Module):
    def __init__(self, cond_dim: int, hidden_dim: int, readout: str,
                 coordinates_num_angles: int = 0, angles_to_trigonometry: bool = False):
        """coordinates_num_angles / angles_to_trigonometry are written into every
        head config by PartonExperiment.init_model; the head reads only the
        backbone states, so they do not enter here (the angle -> (cos, sin)
        expansion happens in the momentum embedding)."""
        super().__init__()
        if readout not in VALID_READOUTS:
            raise ValueError(f"readout={readout!r}; valid: {VALID_READOUTS}")
        self.cond_dim = cond_dim
        self.readout = readout
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, hidden_dim), nn.SiLU(),
                                 nn.Linear(hidden_dim, 1))
        self.coordinates = None          # set by EventGenerator.set_coordinates; the embedding
                                         # reads it for angles_to_trigonometry

    def post_init(self) -> None:
        """Called by the EventGenerator after its own post_init, which already gave
        the MLP's Linear layers the HF init (normal with std initializer_range,
        zero bias); nothing to add."""

    def forward(self, cond_states: torch.Tensor, event_idx: torch.Tensor,
                n_events: int) -> torch.Tensor:
        """cond_states (M, cond_dim) for the M momentum slots of the batch;
        event_idx (M,) the event of each slot, slots of one event in sequence
        order. Returns (n_events,) standardised log|M|^2."""
        per_slot = self.mlp(cond_states).squeeze(-1)                    # (M,)
        if self.readout in ("sum", "mean"):
            total = per_slot.new_zeros(n_events).index_add(0, event_idx, per_slot)
            if self.readout == "sum":
                return total
            count = per_slot.new_zeros(n_events).index_add(0, event_idx, torch.ones_like(per_slot))
            return total / count
        slot = torch.arange(event_idx.numel(), device=event_idx.device)
        last = torch.full((n_events,), -1, dtype=torch.long, device=event_idx.device)
        # every event has >= 1 slot (AmplitudeData collate); no host sync here
        last = last.scatter_reduce(0, event_idx, slot, reduce="amax")
        return per_slot[last]
