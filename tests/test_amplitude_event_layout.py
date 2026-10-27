"""
CPU checks of the event layout of the draft's runs: incoming partons as tokens in
the partonic frame, log alpha_s as its own token at <|event_start|>
(amplitude.alpha_s_input=event_token), last-outgoing readout, rotation
augmentation in the partonic frame.

1. Config guards: the three alpha_s_input values and the former booleans, the
   rotation combinations, the readout with incoming slots.
2. Data on real processes (in-out, partonic frame, incoming slots, alpha_s token):
   token layout and shapes; incoming tokens (1/2, 0, 0, +-1/2, ln shat) before the
   global scale (b quarks: E' = 1/2, pz' = +-sqrt(1/4 - m_b^2/shat)); outgoing
   momenta sum to (1, 0, 0, 0); invariants p_i'.p_j' = p_i.p_j / shat; no particle
   token carries ln alpha_s; the collate carries ln alpha_s per event.
3. Rotation: E', pz', ln shat and the incoming tokens unchanged, (px', py') of
   all particles of an event rotated by one angle, invariants unchanged, fresh
   angles per batch, the stored events untouched.
4. readout=last picks the last slot of every event, an outgoing particle.
5. Model (Qwen2.5-0.5B, float32): the alpha_s token's w starts uniform in [-1, 1], is trainable
   in the replacement phase, sits in the embedding optimizer group without weight
   decay, and keeps the prefix-KV cut at <|event_start|>; the input vector at
   <|event_start|> is b + w z for every event; log alpha_s reaches the prediction;
   the guards on log_alpha_s raise.
6. Model (Qwen3-VL-2B, float32): the input vector at <|event_start|> is b + w z
   (through the text-model forward).

    python tests/test_amplitude_event_layout.py
    python tests/test_amplitude_event_layout.py --qwen3vl     # 6. only (Qwen3-VL-2B: more memory and time)
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from amplitude_paths import AMPLITUDE_DIR, MODELS, ROOT

AMP_DIR = str(AMPLITUDE_DIR)
FAILS: list[str] = []
NEW = {"coordinates": "Fourmomenta", "angles_to_trigonometry": False,
       "amplitude.momentum_scaling": "partonic_frame", "amplitude.incoming_slots": True,
       "amplitude.alpha_s_input": "event_token", "amplitude.readout": "last",
       "model.head.readout": "last", "amplitude.rotation_augmentation": True}
SMALL = {"data.processes": ["uux_ttxh", "gg_ttx", "bbx_aa", "bbx_bbxh", "gg_ttxh"],
         "data.exclude_from_training_file": None, "data.exclude_from_training": ["gg_ttxh"],
         "data.max_events_per_process": 120000}


def check(ok: bool, label: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {label}", flush=True)
    if not ok:
        FAILS.append(label)


def compose(name: str, overrides: dict):
    from hydra import compose as hydra_compose, initialize_config_dir
    from omegaconf import open_dict
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        cfg = hydra_compose(config_name=name)
    with open_dict(cfg):
        cfg.data.amplitude_dir = AMP_DIR
        cfg.base_dir = str(ROOT)
        cfg.run_dir = tempfile.mkdtemp()
        cfg.save = False
        cfg.dataloader.num_workers = 0
        for key, value in overrides.items():
            node = cfg
            *path, leaf = key.split(".")
            for k in path:
                node = node[k]
            node[leaf] = value
    return cfg


def raises(fn, text: str) -> bool:
    try:
        fn()
    except ValueError as exc:
        return text in str(exc)
    return False


def make_experiment(overrides: dict):
    """init_physics / init_data and the static data (prompt templates) with the
    real tokenizer -- no model."""
    from transformers import AutoTokenizer
    from src.experiments.registry import EXPERIMENTS
    from src.models.base_config import VectorEmbeddingConfig
    from src.models.LLM.Qwen2.processing import EventProcessor
    from src.utils.coordinates import COORDINATES
    cfg = compose("amplitude_qwen2_in_out", overrides)
    exp = EXPERIMENTS[cfg.exp_type](cfg)
    exp.dtype = torch.float32
    exp.init_physics()
    exp.coordinates = COORDINATES[cfg.coordinates]()
    exp.init_data()
    tok = AutoTokenizer.from_pretrained(str(MODELS / "qwen2.5-0.5b"))
    tok.add_special_tokens({"additional_special_tokens": ["<|event_start|>"]})
    exp.data.init_static_data(processor=EventProcessor(tok),
                              special_tokens_id={"event_start": tok.convert_tokens_to_ids("<|event_start|>")},
                              vector_embd_config=VectorEmbeddingConfig())
    return exp


def minkowski(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return a[..., 0] * b[..., 0] - (a[..., 1:4] * b[..., 1:4]).sum(-1)


# ---------------------------------------------------------------- 1. config guards
def test_config_guards() -> None:
    print("== 1. config guards")
    from src.experiments.amplitude.dataset import alpha_s_input_mode
    from src.experiments.amplitude.experiment import AmplitudeExperiment
    check([alpha_s_input_mode(v) for v in ("none", "particles", "event_token", False, True)]
          == ["none", "particles", "event_token", "none", "particles"],
          "alpha_s_input: none / particles / event_token; false -> none, true -> particles")
    check(raises(lambda: alpha_s_input_mode("token"), "valid"), "alpha_s_input=token raises")
    AmplitudeExperiment(compose("amplitude_qwen2_in_out", NEW))
    check(True, "new layout composes (partonic frame, incoming slots, event_token, last, rotation)")
    check(raises(lambda: AmplitudeExperiment(compose("amplitude_qwen2_in_out",
                                                     {**NEW, "amplitude.readout": "sum",
                                                      "model.head.readout": "sum"})),
                 "reads every momentum slot"), "incoming slots + readout=sum raises")
    check(raises(lambda: AmplitudeExperiment(compose("amplitude_qwen2_in_out",
                                                     {**NEW, "amplitude.momentum_scaling": "per_component"})),
                 "rotation_augmentation needs"), "rotation with per-component (E, p) raises")
    check(raises(lambda: AmplitudeExperiment(compose("amplitude_qwen2_in_out",
                                                     {**NEW, "amplitude.momentum_scaling": "global_scale"})),
                 "rotation_augmentation needs"), "rotation with global_scale (not requested) raises")
    check(raises(lambda: AmplitudeExperiment(compose("amplitude_qwen2_in_out",
                                                     {**NEW, "amplitude.particle_adapter": True,
                                                      "amplitude.log_alpha_s_into_adapter": True})),
                 "not both"), "alpha_s token + log alpha_s in the adapter raises")
    cfm_coordinates = {"coordinates": "LogPtPhiEtaLogM2", "angles_to_trigonometry": True,
             "amplitude.momentum_scaling": "per_component", "amplitude.incoming_slots": False,
             "amplitude.alpha_s_input": True, "amplitude.rotation_augmentation": True,
             "amplitude.readout": "sum", "model.head.readout": "sum"}
    AmplitudeExperiment(compose("amplitude_qwen2_in_out", cfm_coordinates))
    check(True, "cfm_head coordinates with alpha_s_input=true, phi rotation and sum readout compose")


# ---------------------------------------------------------------- 2. data
def test_data(exp) -> None:
    print("== 2. data: token layout, partonic frame, alpha_s token")
    from src.experiments.amplitude.dataset import to_partonic_frame
    ds = {Path(d.data_path).parent.name: d for d in exp.data.datasets}
    ok_shapes = all(d.n_momenta == 2 + d.n_final and d.first_outgoing_slot == 2
                    and (len(d.test_events) == 0 or d.test_events.shape[1:] == (2 + d.n_final, 5))
                    for d in ds.values())
    check(ok_shapes, "every process: 2 + N slots of (E', px', py', pz', ln shat), no ln alpha_s column")
    for folder in ("uux_ttxh", "bbx_aa"):
        d = ds[folder]
        sd = d.static_data.data
        es, mp = int(sd["event_start_pos_1"][0]), sd["momenta_pos_1"]
        check(sd["event_start_pos_1"].numel() == 1
              and torch.equal(mp, es + 1 + torch.arange(d.n_momenta, dtype=mp.dtype)),
              f"{folder}: sequence ... <|event_start|> in1 in2 out1..out{d.n_final} (slots right after it)")
    # raw data, before any standardisation
    meta_mass = {p["name"]: p["mass_gev"] for p in
                 json.loads((ROOT / "data/parton/metadata/particles.json").read_text())["particles"]}
    for folder in ("uux_ttxh", "gg_ttx", "bbx_aa", "bbx_bbxh"):
        d = ds[folder]
        raw = np.load(d.data_path, mmap_mode="r")[:2000]
        n = d.n_momenta
        p = np.asarray(raw[:, :4 * n], dtype=np.float64).reshape(-1, n, 4)
        q = to_partonic_frame(p)
        shat = np.exp(q[:, 0, 4])
        m_in = meta_mass[exp.processes_meta[folder]["incoming_names"][0]]
        e_in, pz_in = 0.5, np.sqrt(0.25 - m_in ** 2 / shat)
        ok_in = (np.allclose(q[:, :2, 0], e_in, atol=1e-9) and np.allclose(q[:, :2, 1:3], 0.0, atol=1e-12)
                 and np.allclose(q[:, 0, 3], pz_in, atol=1e-9) and np.allclose(q[:, 1, 3], -pz_in, atol=1e-9))
        check(ok_in, f"{folder}: incoming tokens (1/2, 0, 0, +-{'sqrt(1/4 - m^2/shat)' if m_in else '1/2'}, ln shat)"
                     f"{f', m = {m_in} GeV, |pz| min {pz_in.min():.6f}' if m_in else ''}")
        # outgoing sum = (1, 0, 0, 0) up to the data's own momentum non-conservation, which the
        # boost carries over: Delta = sum p_out - sum p_in (lab), boosted and / sqrt(shat)
        out_sum = q[:, 2:, :4].sum(axis=1)
        delta = p[:, 2:].sum(axis=1) - p[:, :2].sum(axis=1)
        P = p[:, :2].sum(axis=1)
        beta = P[:, 3] / P[:, 0]
        gamma = 1.0 / np.sqrt(1.0 - beta ** 2)
        delta_cm = np.stack([gamma * (delta[:, 0] - beta * delta[:, 3]), delta[:, 1], delta[:, 2],
                             gamma * (delta[:, 3] - beta * delta[:, 0])], axis=-1) / np.sqrt(shat)[:, None]
        dev = out_sum - [1.0, 0.0, 0.0, 0.0]
        check(np.allclose(dev, delta_cm, atol=1e-12, rtol=0),
              f"{folder}: outgoing four-momenta sum to (1, 0, 0, 0); the deviation (max {np.abs(dev).max():.1e}) "
              f"is the data's momentum non-conservation, boosted (max |Delta|/sqrt(shat) "
              f"{(np.abs(delta) / np.sqrt(shat)[:, None]).max():.1e})")
        pt, qt = torch.from_numpy(p), torch.from_numpy(q[..., :4])
        i, j = torch.triu_indices(n, n, 1)
        inv_lab = minkowski(pt[:, i], pt[:, j]) / torch.from_numpy(shat)[:, None]
        inv_cm = minkowski(qt[:, i], qt[:, j])
        rel = ((inv_cm - inv_lab).abs() / inv_lab.abs().clamp_min(1e-12)).max().item()
        check(rel < 1e-9, f"{folder}: p_i'.p_j' = p_i.p_j / shat for all {len(i)} pairs (max rel {rel:.1e})")
    # standardised inputs: one global scale, nothing subtracted; ln shat standardised
    d = ds["uux_ttxh"]
    mean, std = exp.data.means[0][0], exp.data.stds[0][0]
    ev = d.train_events[:2000]
    check(bool((mean[:4] == 0).all()) and len(set(std[:4].tolist())) == 1,
          f"(E', px', py', pz') / one scale {float(std[0]):.4f}, nothing subtracted; ln shat: "
          f"mean {float(mean[4]):.3f}, std {float(std[4]):.3f}")
    ok_norm_in = (torch.allclose(ev[:, :2, 0], torch.full_like(ev[:, :2, 0], 0.5 / float(std[0])), atol=1e-5)
                  and bool((ev[:, :2, 1:3] == 0).all())
                  and torch.allclose(ev[:, 0, 3], torch.full_like(ev[:, 0, 3], 0.5 / float(std[0])), atol=1e-5))
    check(ok_norm_in, "standardised incoming tokens: (1/2, 0, 0, +-1/2) / scale exactly, px = py = 0")
    # the collate carries ln alpha_s per event (in event order); no particle token does
    w = d.get_train_dataset()
    collate = exp.data._get_collate_fct(pad_token_id=0, special_tokens_id=exp.data.special_tokens_id,
                                        vector_embd_config=exp.data.vector_embd_config,
                                        rotation_augmentation=False, pad_sequence=False)
    other = ds["bbx_aa"].get_train_dataset()
    samples = w.__getitems__([0, 1, 2]) + other.__getitems__([0, 1])
    batch = collate(samples)
    la = torch.stack([s["log_alpha_s"] for s in samples])
    check(torch.equal(batch["log_alpha_s"], la) and float(la.std()) > 0
          and batch["event_start_pos_1"].numel() == len(samples),
          f"mixed batch of 5 events: one ln alpha_s per event ({la.numpy().round(3).tolist()}), "
          "one <|event_start|> per event")
    check(batch["momenta"].shape[-1] == 5, "batch momenta: 5 features per slot (no ln alpha_s)")


# ---------------------------------------------------------------- 3. rotation
def test_rotation(exp) -> None:
    print("== 3. rotation augmentation in the partonic frame")
    ds = {Path(d.data_path).parent.name: d for d in exp.data.datasets}
    kw = dict(pad_token_id=0, special_tokens_id=exp.data.special_tokens_id,
              vector_embd_config=exp.data.vector_embd_config, pad_sequence=False)
    rot, plain = (exp.data._get_collate_fct(rotation_augmentation=r, **kw) for r in (True, False))
    samples = (ds["uux_ttxh"].get_train_dataset().__getitems__(list(range(6)))
               + ds["gg_ttx"].get_train_dataset().__getitems__(list(range(4))))
    stored = [s["event"].clone() for s in samples]
    torch.manual_seed(11)
    a = rot(samples)
    b = plain(samples)
    check(all(torch.equal(s["event"], t) for s, t in zip(samples, stored)), "stored events untouched")
    pa, pb, idx = a["momenta"][0], b["momenta"][0], a["momenta_event_idx"]
    check(torch.equal(pa[:, [0, 3, 4]], pb[:, [0, 3, 4]]), "E', pz', ln shat unchanged")
    n_slots = torch.bincount(idx)
    slot_in_event = torch.arange(idx.numel()) - torch.repeat_interleave(torch.cumsum(n_slots, 0) - n_slots, n_slots)
    incoming = slot_in_event < 2
    check(torch.equal(pa[incoming], pb[incoming]), "incoming tokens unchanged (px' = py' = 0)")
    phi_a, phi_b = torch.atan2(pa[:, 2], pa[:, 1]), torch.atan2(pb[:, 2], pb[:, 1])
    dphi = torch.remainder(phi_a - phi_b, 2 * torch.pi)
    spread, angles = [], []
    for e in range(len(samples)):
        sel = (idx == e) & ~incoming & (pb[:, 1].hypot(pb[:, 2]) > 1e-3)
        d = dphi[sel]
        d = torch.remainder(d - d[0] + torch.pi, 2 * torch.pi) - torch.pi   # relative to the first
        spread.append(float(d.abs().max()))
        angles.append(float(dphi[sel][0]))
    check(max(spread) < 1e-5, f"one angle per event for all its outgoing particles (max spread {max(spread):.1e} rad)")
    check(len({round(x, 3) for x in angles}) == len(samples), "different angles for different events")
    check(torch.allclose(pa[:, 1].hypot(pa[:, 2]), pb[:, 1].hypot(pb[:, 2]), rtol=1e-5, atol=1e-6),
          "transverse momentum of every particle unchanged")
    ok_inv = True
    for e in range(len(samples)):
        qa, qb = pa[idx == e, :4].double(), pb[idx == e, :4].double()
        i, j = torch.triu_indices(qa.shape[0], qa.shape[0], 1)
        ia, ib = minkowski(qa[i], qa[j]), minkowski(qb[i], qb[j])
        ok_inv &= bool(((ia - ib).abs() <= 1e-5 * ib.abs().clamp_min(1e-3)).all())
    check(ok_inv, "invariants p_i.p_j of every event unchanged (float32)")
    torch.manual_seed(12)
    a2 = rot(samples)
    check(not torch.allclose(a2["momenta"][0], pa), "a new batch draws new angles")
    check(torch.equal(plain(samples)["momenta"], b["momenta"]), "validation / test collate does not rotate")


# ---------------------------------------------------------------- 4. readout
def test_last_readout(exp) -> None:
    print("== 4. readout=last reads the last outgoing particle")
    from src.networks.amplitude_head import AmplitudeHead
    ds = {Path(d.data_path).parent.name: d for d in exp.data.datasets}
    collate = exp.data._get_collate_fct(pad_token_id=0, special_tokens_id=exp.data.special_tokens_id,
                                        vector_embd_config=exp.data.vector_embd_config,
                                        rotation_augmentation=False, pad_sequence=False)
    batch = collate(ds["uux_ttxh"].get_train_dataset().__getitems__([0, 1])
                    + ds["gg_ttx"].get_train_dataset().__getitems__([0])
                    + ds["bbx_bbxh"].get_train_dataset().__getitems__([0]))
    idx = batch["momenta_event_idx"]
    head = AmplitudeHead(cond_dim=1, hidden_dim=1, readout="last")
    head.mlp = torch.nn.Identity()                   # per-slot output = its slot index
    picked = head(torch.arange(idx.numel(), dtype=torch.float32)[:, None], idx, 4).long()
    n_slots = torch.bincount(idx)
    last = torch.cumsum(n_slots, 0) - 1
    start = last + 1 - n_slots
    check(torch.equal(picked, last), f"picked slots {picked.tolist()} = last slot of each event")
    check(bool((picked - start >= 2).all()) and (n_slots.tolist() == [5, 5, 4, 5]),
          "the picked slot is behind the two incoming slots (5, 5, 4, 5 slots per event)")
    exp._check_readout_slots()
    check(True, "_check_readout_slots passes on every process")
    fake = type("D", (), {"n_momenta": 2, "first_outgoing_slot": 2, "data_path": "fake"})()
    saved = exp.data.datasets
    exp.data.datasets = [fake]
    try:
        check(raises(exp._check_readout_slots, "would read an incoming slot"),
              "a process without an outgoing slot after the incoming ones raises")
    finally:
        exp.data.datasets = saved


# ---------------------------------------------------------------- 5. Qwen2 model
def build_qwen2(alpha_s_token: bool, extra_features: int):
    from src.models.LLM.Qwen2.construct_model import get_llm
    from src.networks.amplitude_head import AmplitudeHead
    from src.networks.replacement import apply_replacement, resolve_replacement_target_modules
    from src.utils.coordinates import COORDINATES
    torch.manual_seed(0)
    head = AmplitudeHead(cond_dim=256, hidden_dim=256, readout="last")
    with tempfile.TemporaryDirectory() as tmp:
        model, processor = get_llm(
            LLM_DIR=str(MODELS / "qwen2.5-0.5b"), SAVE_DIR=tmp, head=head,
            model_config={"from_scratch": False, "num_process_tokens": 1501, "num_type_tokens": 30,
                          "use_usr_prompt": True, "angles_to_trigonometry": False,
                          "coordinates_num_angles": 0, "momentum_extra_features": extra_features,
                          "alpha_s_token": alpha_s_token},
            attn_implementation="sdpa", dtype=torch.float32, device="cpu", logger=None)
    model.set_coordinates(COORDINATES["Fourmomenta"]())
    model.set_multi_dtype(momentum_embedding_dtype=torch.float32, base_dtype=torch.float32,
                          head_dtype=torch.float32)
    model.set_attn_implementation("sdpa")
    apply_replacement(model, target_modules=resolve_replacement_target_modules(model, "all"),
                      init="pretrained")
    return model.eval(), processor


def one_process_batch(model, processor, gen_static, prompt: str, events: torch.Tensor, log_alpha,
                      with_positions: bool = True):
    """B events of one process as B rows (no packing); Qwen2 with explicit position_ids,
    Qwen3-VL without."""
    B, N, F = events.shape
    ev_id = model.special_token_id["event_start"]
    sd = gen_static(processor=processor, special_tokens_id={"event_start": ev_id}, event_length=N,
                    vector_embd_config=model.exp_config.vector_embedding_config, proc_id=2,
                    type_idx=list(range(N)), user_prompt=prompt, strip_last_event_token=False)
    L = sd["input_ids"].numel()
    rows = torch.arange(B)
    kw = {"input_ids": sd["input_ids"].expand(B, L).clone(), "momenta": events.reshape(1, B * N, F),
          "momenta_pos_0": rows.repeat_interleave(N), "momenta_pos_1": sd["momenta_pos_1"].repeat(B),
          "event_start_pos_0": rows, "event_start_pos_1": sd["event_start_pos_1"].repeat(B),
          "momenta_event_idx": rows.repeat_interleave(N)}
    if with_positions:
        kw["position_ids"] = sd["position_ids"].expand(B, L).clone()
    if log_alpha is not None:
        kw["log_alpha_s"] = log_alpha
    return kw, sd


@torch.no_grad()
def forward_capture(model, layer0, kw, sd):
    """Prediction and the input vectors of the first decoder layer."""
    from src.networks.replacement import clear_position_routing, install_position_routing_from_mask
    seen = {}
    hook = layer0.register_forward_pre_hook(lambda mod, args, kwargs: seen.update(h=(args[0] if args else
                                                                                    kwargs["hidden_states"]).clone()),
                                            with_kwargs=True)
    B, L = kw["input_ids"].shape
    install_position_routing_from_mask(model, sd["physics_position_mask"].expand(B, L))
    try:
        pred = model(**kw)["prediction"]
    finally:
        clear_position_routing(model)
        hook.remove()
    return pred, seen["h"]


def test_qwen2_model(exp) -> None:
    print("== 5. Qwen2: the alpha_s token")
    from src.models.LLM.Qwen2.gen_static_data import StaticDataQwen2
    from src.utils.helpers import create_optimizer_groups, resolve_phases, upstream_trainable_modules
    model, processor = build_qwen2(alpha_s_token=True, extra_features=1)
    w = model.alpha_s_embedding.weight
    check(w.dtype == torch.float32 and float(w.abs().max()) <= 1.0 and abs(float(w.std()) - 3 ** -0.5) < 0.05
          and model.momentum_embedding.in_dim == 5,
          "w built uniform in [-1, 1] (std 1/sqrt 3), float32; momentum embedding reads 5 features (4 + ln shat)")
    model.freeze_backbone(keep_replacement_trainable=True, keep_custom_embeddings_trainable=True)
    up = upstream_trainable_modules(model)
    check(w.requires_grad and "alpha_s_embedding" in up["custom"] and not up["force_zero"],
          "w trainable in the replacement phase; a custom upstream module (no force-zero)")
    tags = tuple(resolve_phases(exp)[0]["no_decay_name_tags"])     # as the trainer reads it
    groups = create_optimizer_groups(model, lr=5e-5, weight_decay=0.005, no_decay_name_tags=tags)
    g = next(g for g in groups if any(p is w for p in g["params"]))
    check(g["weight_decay"] == 0.0, f"w in the optimizer without weight decay ({g.get('name', 'group')})")
    # prefix-KV cut: with only w trainable upstream (b frozen) it still ends before <|event_start|>
    model.special_token_embds.requires_grad_(False)
    model.momentum_embedding.requires_grad_(False)
    cuts = exp.data.get_prefix_lengths_per_process(model=model)
    ok_cut = all(cuts[d.proc_id] == int(d.static_data.data["event_start_pos_1"][0])
                 for d in exp.data.datasets)
    check(ok_cut, "prefix-KV cut at <|event_start|> for every process (w alone trainable upstream)")
    model.special_token_embds.requires_grad_(True)
    model.momentum_embedding.requires_grad_(True)
    # the input vector at <|event_start|> is b + w z, per event
    d = next(d for d in exp.data.datasets if Path(d.data_path).parent.name == "uux_ttxh")
    wrapped = d.get_val_dataset()
    order = torch.argsort(wrapped.log_alpha_s)[[0, len(wrapped.log_alpha_s) // 2, -1]]
    events, la = wrapped.events[order], wrapped.log_alpha_s[order]
    kw, sd = one_process_batch(model, processor, StaticDataQwen2.gen_static_inputs, "u u~ > t t~ h", events, la)
    pred, h = forward_capture(model, model.layers[0], kw, sd)
    b = model.special_token_embds["event_start"].token_embd[0]
    got = h[kw["event_start_pos_0"], kw["event_start_pos_1"]]
    want = b[None] + la[:, None] * w[None]
    check(torch.allclose(got, want, atol=1e-6), "input at <|event_start|> = b + w z for each of 3 events")
    check(float((got[0] - got[2]).norm()) > 1.0, f"events with z = {la[0]:.2f} / {la[2]:.2f} get different vectors")
    pred_flat, _ = forward_capture(model, model.layers[0], {**kw, "log_alpha_s": torch.zeros_like(la)}, sd)
    check(not torch.allclose(pred, pred_flat), "ln alpha_s reaches the prediction (z = 0 changes it)")
    check(raises(lambda: forward_capture(model, model.layers[0], {k: v for k, v in kw.items() if k != "log_alpha_s"}, sd),
                 "needs log_alpha_s"), "missing log_alpha_s raises")
    del model
    plain, processor = build_qwen2(alpha_s_token=False, extra_features=1)
    check(plain.alpha_s_embedding is None, "alpha_s_input != event_token: no alpha_s module")
    check(raises(lambda: forward_capture(plain, plain.layers[0], kw, sd), "neither the particle adapter"),
          "log_alpha_s given to a model without the alpha_s token raises")


# ---------------------------------------------------------------- 6. Qwen3-VL model
def test_qwen3vl_model(exp) -> None:
    print("== 6. Qwen3-VL: the alpha_s token through the text-model forward")
    from src.models.LLM.Qwen3VL.construct_model import get_llm
    from src.models.LLM.Qwen3VL.gen_static_data import StaticDataQwen3VL
    from src.networks.amplitude_head import AmplitudeHead
    from src.networks.replacement import apply_replacement, resolve_replacement_target_modules
    from src.utils.coordinates import COORDINATES
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        model, processor = get_llm(
            LLM_DIR=str(MODELS / "qwen3-vl-2b"), SAVE_DIR=tmp,
            head=AmplitudeHead(cond_dim=256, hidden_dim=256, readout="last"),
            model_config={"from_scratch": False, "num_process_tokens": 1501, "num_type_tokens": 30,
                          "use_usr_prompt": True, "angles_to_trigonometry": False,
                          "coordinates_num_angles": 0, "momentum_extra_features": 1, "alpha_s_token": True},
            attn_implementation="sdpa", dtype=torch.float32, device="cpu", logger=None)
    model.set_coordinates(COORDINATES["Fourmomenta"]())
    model.set_multi_dtype(momentum_embedding_dtype=torch.float32, base_dtype=torch.float32,
                          head_dtype=torch.float32)
    model.set_attn_implementation("sdpa")
    apply_replacement(model, target_modules=resolve_replacement_target_modules(model, "all"), init="pretrained")
    model.eval()
    w = model.alpha_s_embedding.weight
    check(w.dtype == torch.float32 and float(w.abs().max()) <= 1.0 and abs(float(w.std()) - 3 ** -0.5) < 0.05,
          "w built uniform in [-1, 1] (std 1/sqrt 3), float32")
    d = next(d for d in exp.data.datasets if Path(d.data_path).parent.name == "uux_ttxh")
    wrapped = d.get_val_dataset()
    events, la = wrapped.events[:3], wrapped.log_alpha_s[:3]
    kw, sd = one_process_batch(model, processor, StaticDataQwen3VL.gen_static_inputs, "u u~ > t t~ h", events, la,
                               with_positions=False)
    pred, h = forward_capture(model, model.language_model.layers[0], kw, sd)
    b = model.special_token_embds["event_start"].token_embd[0]
    got = h[kw["event_start_pos_0"], kw["event_start_pos_1"]]
    check(torch.allclose(got, b[None] + la[:, None] * w[None], atol=1e-6),
          "input at <|event_start|> = b + w z for each event")
    check(torch.isfinite(pred).all() and pred.shape == (3,), "one finite prediction per event")


if __name__ == "__main__":
    exp = make_experiment({**NEW, **SMALL})
    if "--qwen3vl" in sys.argv:          # on its own: Qwen3-VL-2B on the CPU needs more memory and time
        test_qwen3vl_model(exp)
    else:
        test_config_guards()
        test_data(exp)
        test_rotation(exp)
        test_last_readout(exp)
        test_qwen2_model(exp)
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)
