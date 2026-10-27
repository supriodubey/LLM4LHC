"""
Particle adapter of the amplitude experiment, ParticleAdapter: each particle's
quantum numbers, as numbers, at its momentum slot; quantum_number_table builds
the standardised table it reads.

Per slot the adapter adds, on top of the momentum embedding,

    MLP( standardised quantum numbers [, standardised log alpha_s] ) + E_PDG(type)

with the quantum numbers (charge, colour Casimir C_F / C_A, colour sign, spin,
mass in GeV, incoming +1 / outgoing -1) of the particle in that slot. The MLP
has the MassAdapter shape, Linear(d, 128) - GELU - Linear(128, hidden).

The quantum numbers are standardised over the particle slots of the TRAINING
processes only (held-out processes never enter a fitted statistic).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

QN_DIM = 6

# SM quantum numbers, textbook values keyed by the particle's own name; the
# antiparticle flips charge and colour sign.
_CHARGE = {
    "u": 2 / 3, "c": 2 / 3, "t": 2 / 3,
    "d": -1 / 3, "s": -1 / 3, "b": -1 / 3,
    "e-": -1.0, "mu-": -1.0, "ta-": -1.0,
    "ve": 0.0, "vm": 0.0, "vt": 0.0,
    "g": 0.0, "a": 0.0, "z": 0.0, "w+": 1.0, "h": 0.0,
}
_QUARKS = {"u", "d", "s", "c", "b", "t"}
_SPIN = {"g": 1.0, "a": 1.0, "z": 1.0, "w+": 1.0, "h": 0.0}
CASIMIR_QUARK = 4 / 3     # C_F
CASIMIR_GLUON = 3.0       # C_A


def _split_antiparticle(name: str) -> tuple[str, bool]:
    """MadGraph particle name -> (particle name, is_antiparticle)."""
    if name.endswith("~"):
        return name[:-1], True
    if name in ("e+", "mu+", "ta+"):
        return name[:-1] + "-", True
    if name == "w-":
        return "w+", True
    return name, False


def quantum_numbers(name: str, is_incoming: bool, mass_gev: float) -> list[float]:
    """[charge, colour Casimir, colour sign, spin, mass (GeV), +1 in / -1 out]."""
    base, is_anti = _split_antiparticle(name)
    if base not in _CHARGE:
        raise ValueError(f"no SM quantum numbers known for particle {name!r} (base {base!r})")
    sign = -1.0 if is_anti else 1.0
    if base in _QUARKS:
        casimir, colour_sign, spin = CASIMIR_QUARK, sign, 0.5
    elif base == "g":
        casimir, colour_sign, spin = CASIMIR_GLUON, 0.0, 1.0
    else:
        casimir, colour_sign = 0.0, 0.0
        spin = _SPIN.get(base, 0.5)                 # the remaining entries are leptons
    return [_CHARGE[base] * sign, casimir, colour_sign, spin, float(mass_gev),
            1.0 if is_incoming else -1.0]


def quantum_number_table(particles: list[dict], training_slots: list[tuple[str, bool]]) -> torch.Tensor:
    """(num_particles, 2, QN_DIM) standardised quantum numbers; [:, 0] incoming,
    [:, 1] outgoing. particles: the registry (particles.json "particles", each
    with id / name / mass_gev); training_slots: (name, is_incoming) of every
    particle slot of every training process."""
    mass = {p["name"]: p["mass_gev"] for p in particles}
    pool = np.array([quantum_numbers(n, inc, mass[n]) for n, inc in training_slots])
    mean, sd = pool.mean(axis=0), pool.std(axis=0)
    sd[sd == 0] = 1.0              # a property constant over the training slots stays 0
    table = torch.zeros(len(particles), 2, QN_DIM)
    for p in particles:
        base, _ = _split_antiparticle(p["name"])
        if base not in _CHARGE:
            continue               # no SM quantum numbers: never a slot of our processes
        for col, inc in ((0, True), (1, False)):
            table[p["id"], col] = torch.tensor(
                (np.array(quantum_numbers(p["name"], inc, p["mass_gev"])) - mean) / sd)
    return table


class ParticleAdapter(nn.Module):
    """Adds MLP(quantum numbers [+ log alpha_s]) + E_PDG(type) at momentum slots.

    gated: the added vector is scaled by a learnable scalar that starts at 0, so
    the model starts as the one without adapter and the adapter only grows as
    far as it lowers the loss. Without it the added vector competes with the
    momentum embedding at the same slot, and with momentum inputs of order 1 it
    drowns the kinematics."""

    def __init__(self, hidden_size: int, num_particles: int, mlp_bottleneck_dim: int,
                 log_alpha_s: bool, gated: bool = False):
        super().__init__()
        self.log_alpha_s = log_alpha_s
        # a bare Parameter: the HF init (Linear / Embedding / norms) leaves it at 0
        self.gate = nn.Parameter(torch.zeros(())) if gated else None
        self.mlp = nn.Sequential(nn.Linear(QN_DIM + int(log_alpha_s), mlp_bottleneck_dim), nn.GELU(),
                                 nn.Linear(mlp_bottleneck_dim, hidden_size))
        self.pdg_embedding = nn.Embedding(num_particles, hidden_size)
        # filled once from the training processes (AmplitudeExperiment.init_model)
        self.register_buffer("qn_table", torch.zeros(num_particles, 2, QN_DIM))

    def forward(self, inputs_embeds: torch.Tensor, positions: tuple[torch.Tensor, torch.Tensor],
                type_idx: torch.Tensor, is_incoming: torch.Tensor,
                log_alpha_s_per_slot: torch.Tensor | None) -> torch.Tensor:
        """positions (pos_0, pos_1) of the M momentum slots; type_idx, is_incoming
        (bool) and log_alpha_s_per_slot (float) per slot, in the same order."""
        if (log_alpha_s_per_slot is None) == self.log_alpha_s:
            raise ValueError(f"particle adapter built with log_alpha_s={self.log_alpha_s}, "
                             f"got log_alpha_s_per_slot={'None' if log_alpha_s_per_slot is None else 'a tensor'}")
        type_idx = type_idx.long()
        qn = self.qn_table[type_idx, (~is_incoming.bool()).long()]           # col 0 in, 1 out
        if self.log_alpha_s:
            qn = torch.cat([qn, log_alpha_s_per_slot.to(qn.dtype).unsqueeze(-1)], dim=-1)
        added = self.mlp(qn) + self.pdg_embedding(type_idx)
        if self.gate is not None:
            added = self.gate * added
        return inputs_embeds.index_put(positions, added.to(inputs_embeds.dtype), accumulate=True)
