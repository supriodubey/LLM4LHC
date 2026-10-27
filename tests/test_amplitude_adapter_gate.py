"""
Amplitude experiment, the gate of the particle adapter (src/models/LLM/particle_adapter.py,
amplitude.adapter_gate), on the CPU:

1. gated adapter at initialisation: gate = 0, the inputs pass unchanged (the
   model starts as the one without adapter);
2. the loss gradient reaches the gate, so it can grow;
3. with the gate at 1 the output equals the ungated adapter's (same weights);
4. ungated: no extra parameter (old checkpoints keep loading).

    python tests/test_amplitude_adapter_gate.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.LLM.particle_adapter import QN_DIM, ParticleAdapter  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        FAILS.append(what)


def inputs(gen):
    emb = torch.randn(2, 7, 16, generator=gen)
    pos = (torch.tensor([0, 0, 0, 1, 1, 1, 1]), torch.tensor([2, 3, 4, 2, 3, 4, 5]))
    type_idx = torch.tensor([1, 2, 3, 1, 2, 4, 5])
    incoming = torch.tensor([1, 1, 0, 1, 1, 0, 0], dtype=torch.bool)
    las = torch.randn(7, generator=gen)
    return emb, pos, type_idx, incoming, las


def main() -> None:
    print("== adapter gate")
    gen = torch.Generator().manual_seed(0)
    gated = ParticleAdapter(16, 8, 4, log_alpha_s=True, gated=True)
    plain = ParticleAdapter(16, 8, 4, log_alpha_s=True)
    plain.load_state_dict({k: v for k, v in gated.state_dict().items() if k != "gate"})
    table = torch.randn(8, 2, QN_DIM, generator=gen)
    with torch.no_grad():
        for m in (gated, plain):
            m.qn_table.copy_(table)
    emb, pos, type_idx, incoming, las = inputs(gen)
    out = gated(emb, pos, type_idx, incoming, las)
    check(float(gated.gate.detach()) == 0.0 and torch.equal(out, emb),
          "gated adapter at initialisation: gate 0, inputs unchanged")
    out.pow(2).sum().backward()
    check(gated.gate.grad is not None and float(gated.gate.grad.abs()) > 0,
          f"gradient reaches the gate ({float(gated.gate.grad):+.3f})")
    with torch.no_grad():
        gated.gate.fill_(1.0)
    check(torch.allclose(gated(emb, pos, type_idx, incoming, las), plain(emb, pos, type_idx, incoming, las)),
          "gate 1: identical to the ungated adapter with the same weights")
    check("gate" not in plain.state_dict() and plain.gate is None,
          "ungated adapter has no gate parameter (checkpoint-compatible)")
    check(gated.gate.requires_grad and any(n == "gate" for n, _ in gated.named_parameters()),
          "the gate is a trainable parameter of the adapter module (trained with it)")


if __name__ == "__main__":
    main()
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)
