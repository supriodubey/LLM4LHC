"""
Amplitude experiment, amplitude.momentum_scaling (CPU):

1. global_scale: every component over one scale, the RMS of the training
   momenta (unit-RMS inputs), nothing subtracted; held-out
   processes (no training events) do not enter the scale; invariant masses
   are only rescaled.
2. per_component: identical to the parton experiment's normalisation.
3. normalization.pt records the scaling: a resumed run reloads it, and a
   run with the other scaling on the same run_dir raises.
4. partonic_frame: events built in their rest frame and boosted along the
   beam come back exactly (incoming (1, 0, 0, +-1)/2, outgoing / sqrt(shat)),
   log shat appended, invariants / shat; on real data the outgoing momenta
   sum to (1, 0, 0, 0); normalisation: unit RMS for the four components,
   log shat standardised; the momentum embedding reads 5 inputs.
5. config: the draft's configs use partonic_frame, and the key is part of the
   validated amplitude block.

    python tests/test_amplitude_momentum_scaling.py
"""

from __future__ import annotations

import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from amplitude_paths import AMPLITUDE_DIR, ROOT

from src.experiments.amplitude.data import AmplitudeData, global_momentum_scale  # noqa: E402
from src.experiments.amplitude.dataset import to_partonic_frame  # noqa: E402
from src.models.LLM.embedding import MomentumEmbedding  # noqa: E402
from src.models.base_config import BaseConfig  # noqa: E402
from src.experiments.amplitude.experiment import AMPLITUDE_KEYS  # noqa: E402
from src.experiments.partonlevel.data import PartonData  # noqa: E402
from src.utils.coordinates import Fourmomenta  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        FAILS.append(what)


def on_shell(n_events: int, masses: list[float], gen: torch.Generator) -> torch.Tensor:
    """(n_events, n_particles, 4) on-shell (E, px, py, pz) in GeV."""
    p = 200.0 * torch.randn(n_events, len(masses), 3, generator=gen, dtype=torch.float64)
    m = torch.tensor(masses, dtype=torch.float64)
    e = torch.sqrt((p ** 2).sum(-1) + m ** 2)
    return torch.cat([e.unsqueeze(-1), p], dim=-1)


def datasets(gen: torch.Generator) -> list[SimpleNamespace]:
    """Two training processes (2->2, 2->3) and one held-out process."""
    out = []
    for n_train, masses in ((3000, [0, 0, 173, 173]), (2500, [0, 0, 173, 173, 125]), (0, [0, 0, 91.2, 91.2])):
        ev = on_shell(n_train + 400, masses, gen)
        out.append(SimpleNamespace(train_events=ev[:n_train], val_events=ev[n_train:n_train + 200],
                                   test_events=ev[n_train + 200:], n_momenta=len(masses)))
    return out


def manager(cls, scaling: str, run_dir: str, dsets: list) -> PartonData:
    m = object.__new__(cls)
    m.cfg = OmegaConf.create({"run_dir": run_dir, "save": True, "coordinates": "Fourmomenta",
                              "amplitude": {"momentum_scaling": scaling, "alpha_s_input": "none"}})
    m.coordinates = Fourmomenta()
    m.datasets = [SimpleNamespace(**vars(d)) for d in dsets]
    m.means, m.stds, m.normalized = [], [], False
    return m


def minkowski_sq(ev: torch.Tensor) -> torch.Tensor:
    return ev[..., 0] ** 2 - (ev[..., 1:] ** 2).sum(-1)


def test_global_scale() -> None:
    print("== global_scale")
    gen = torch.Generator().manual_seed(0)
    dsets = datasets(gen)
    with tempfile.TemporaryDirectory() as d:
        m = manager(AmplitudeData, "global_scale", d, dsets)
        m.setup_normalization()
        m.normalize()
        pooled = np.concatenate([ds.train_events[:2000].numpy().reshape(-1) for ds in dsets if len(ds.train_events)])
        rms = float(np.sqrt((pooled ** 2).mean()))
        scale = global_momentum_scale([ds.train_events for ds in dsets if len(ds.train_events)])
        check(abs(scale - rms) <= 1e-9 * rms, f"scale = RMS of the training components ({scale:.3f} GeV)")
        check(abs(np.sqrt(((pooled / scale) ** 2).mean()) - 1) < 1e-9, "scaled training inputs have unit RMS")
        median = float(np.median(np.abs(pooled)))
        med = global_momentum_scale([ds.train_events for ds in dsets if len(ds.train_events)], "median")
        check(abs(med - median) <= 1e-9 * median, f"global_median = the median |component| ({med:.3f} GeV)")
        check(all(torch.all(s == scale) for s in m.stds) and all(torch.all(mu == 0) for mu in m.means),
              "one scale for all four components, nothing subtracted, every process")
        for raw, ds in zip(dsets, m.datasets):
            for split in ("train_events", "val_events", "test_events"):
                a, b = getattr(ds, split), getattr(raw, split)
                if len(b):
                    check(torch.allclose(a, b / scale, rtol=1e-12, atol=0),
                          f"n={raw.n_momenta} {split}: normalised = raw / scale")
        ds, raw = m.datasets[1], dsets[1]
        check(torch.allclose(minkowski_sq(ds.test_events) * scale ** 2, minkowski_sq(raw.test_events),
                             rtol=1e-9, atol=1e-6),
              "invariant masses only rescaled (m^2 -> m^2 / scale^2)")
        with_heldout = global_momentum_scale([ds.train_events for ds in dsets])
        check(with_heldout == scale, "held-out process (no training events) does not enter the scale")

        again = manager(AmplitudeData, "global_scale", d, dsets)
        again.setup_normalization()
        check(all(torch.equal(a, b) for a, b in zip(again.stds, m.stds)),
              "resume: normalization.pt reloaded, same scale")
        other = manager(AmplitudeData, "per_component", d, dsets)
        try:
            other.setup_normalization()
            check(False, "resume with per_component on a global_scale run_dir raises")
        except ValueError:
            check(True, "resume with per_component on a global_scale run_dir raises")


def test_per_component() -> None:
    print("== per_component")
    gen = torch.Generator().manual_seed(1)
    dsets = datasets(gen)
    with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
        amp = manager(AmplitudeData, "per_component", d1, dsets)
        ref = manager(PartonData, "per_component", d2, dsets)
        for x in (amp, ref):
            x.setup_normalization()
            x.normalize()
        check(all(torch.equal(a, b) for a, b in zip(amp.means + amp.stds, ref.means + ref.stds)),
              "means / stds identical to PartonData.setup_normalization")
        check(all(torch.equal(a.test_events, b.test_events) for a, b in zip(amp.datasets, ref.datasets)),
              "normalised events identical to PartonData")
        other = manager(AmplitudeData, "global_scale", d1, dsets)
        try:
            other.setup_normalization()
            check(False, "resume with global_scale on a per_component run_dir raises")
        except ValueError:
            check(True, "resume with global_scale on a per_component run_dir raises")


def boosted_events(n: int, gen: torch.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2 -> 2 massless events built in the partonic rest frame (sqrt(shat) in
    [50, 3000] GeV, random angles) and boosted along z by a random rapidity.
    Returns (lab momenta, rest-frame momenta / sqrt(shat), shat)."""
    g = np.random.default_rng(int(torch.randint(0, 2**31, (1,), generator=gen)))
    rs = np.exp(g.uniform(np.log(50.0), np.log(3000.0), n))
    ct, ph = g.uniform(-1, 1, n), g.uniform(0, 2 * np.pi, n)
    st = np.sqrt(1 - ct ** 2)
    k = np.stack([np.ones(n), st * np.cos(ph), st * np.sin(ph), ct], -1) / 2   # unit-sqrt(shat) momentum
    rest = np.stack([np.array([.5, 0, 0, .5]).repeat(n).reshape(4, n).T,
                     np.array([.5, 0, 0, -.5]).repeat(n).reshape(4, n).T,
                     k, k * np.array([1, -1, -1, -1])], axis=1)                   # (n, 4, 4)
    y = g.uniform(-2, 2, n)[:, None]
    ch, sh = np.cosh(y), np.sinh(y)
    lab = rest * rs[:, None, None]
    lab = np.stack([ch * lab[..., 0] + sh * lab[..., 3], lab[..., 1], lab[..., 2],
                    sh * lab[..., 0] + ch * lab[..., 3]], -1)
    return lab, rest, rs ** 2


def test_partonic_frame() -> None:
    print("== partonic_frame")
    gen = torch.Generator().manual_seed(2)
    lab, rest, shat = boosted_events(5000, gen)
    q = to_partonic_frame(lab)
    check(q.shape == (5000, 4, 5), "(E, px, py, pz) / sqrt(shat) + log shat: 5 columns")
    check(np.allclose(q[..., :4], rest, atol=1e-9), "boosted events come back in their rest frame, / sqrt(shat)")
    check(np.allclose(q[:, 0, :4], [.5, 0, 0, .5]) and np.allclose(q[:, 1, :4], [.5, 0, 0, -.5]),
          "incoming partons -> (1, 0, 0, +-1) / 2")
    check(np.allclose(q[..., 4], np.log(shat)[:, None]), "log shat appended to every particle")
    check(to_partonic_frame(lab[:0]).shape == (0, 4, 5), "empty split (held-out process) -> (0, particles, 5)")
    dot = lambda a, b: a[..., 0] * b[..., 0] - (a[..., 1:4] * b[..., 1:4]).sum(-1)
    check(np.allclose(dot(q[:, 0], q[:, 2]), dot(lab[:, 0], lab[:, 2]) / shat, rtol=1e-9),
          "invariants only rescaled: p'_i.p'_j = p_i.p_j / shat")
    d = np.load(AMPLITUDE_DIR / "processes/uux_ttxh/data_running_alpha.npy", mmap_mode="r")[:500]
    n_part = (d.shape[1] - 2) // 4
    qr = to_partonic_frame(np.asarray(d[:, :4 * n_part], dtype=np.float64).reshape(-1, n_part, 4))
    check(np.allclose(qr[:, 2:, :4].sum(1), [1, 0, 0, 0], atol=1e-6),
          "real u u~ > t t~ h: outgoing momenta sum to (1, 0, 0, 0) in the partonic frame")

    # normalisation branch on two synthetic training processes + one held out
    dsets = []
    for n_train in (3000, 2500, 0):
        l, _, _ = boosted_events(n_train + 400, gen)
        ev = torch.from_numpy(to_partonic_frame(l))
        dsets.append(SimpleNamespace(train_events=ev[:n_train], val_events=ev[n_train:n_train + 200],
                                     test_events=ev[n_train + 200:], n_momenta=4))
    with tempfile.TemporaryDirectory() as d:
        m = manager(AmplitudeData, "partonic_frame", d, dsets)
        m.setup_normalization()
        m.normalize()
        tr = torch.cat([ds.train_events[:2000] for ds in m.datasets if len(ds.train_events)])
        check(abs(float(tr[..., :4].pow(2).mean().sqrt()) - 1) < 1e-9,
              "four components: one common factor, unit RMS on training events")
        check(float(m.means[0][0, :4].abs().max()) == 0.0, "four components: nothing subtracted")
        ls = tr[:, 0, 4]
        check(abs(float(ls.mean())) < 1e-9 and abs(float(ls.std()) - 1) < 1e-9,
              "log shat standardised (mean 0, std 1) on training events")
        other = manager(AmplitudeData, "global_scale", d, dsets)
        try:
            other.setup_normalization()
            check(False, "resume with global_scale on a partonic_frame run_dir raises")
        except ValueError:
            check(True, "resume with global_scale on a partonic_frame run_dir raises")

    cfg = SimpleNamespace(hidden_size=8)
    check(MomentumEmbedding(cfg, BaseConfig()).in_dim == 4, "momentum embedding: 4 inputs by default")
    check(MomentumEmbedding(cfg, BaseConfig(momentum_extra_features=1)).in_dim == 5,
          "momentum embedding: 5 inputs with log shat")


def test_config() -> None:
    print("== config")
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        cfg = compose(config_name="amplitude_qwen2_in_out")
    check(cfg.amplitude.momentum_scaling == "partonic_frame", "the draft's configs: momentum_scaling = partonic_frame")
    check("momentum_scaling" in AMPLITUDE_KEYS, "momentum_scaling is a validated amplitude key")


if __name__ == "__main__":
    test_global_scale()
    test_per_component()
    test_partonic_frame()
    test_config()
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)
