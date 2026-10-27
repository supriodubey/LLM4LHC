"""
CPU checks of the pID embedding for prompt encodings (amplitude.type_vectors): a text / image encoding gets the
one-hot encoding's particle-type vector e_a (one learned row per species, particles.json id) at every momentum
slot, incoming and outgoing, without the process vector.

1. Config guards: default false; true composes for in-out; one-hot + true, a non-bool value and true together
   with the particle adapter raise; the experiment hands the switch to the model (init_model on the CPU).
2. Data (in-out and edge-list, partonic frame, incoming slots, real processes): in every process's static data
   the type positions are the momentum slots and type_idx is the particles.json id of the incoming + outgoing
   particles; the suffix-only static data (cut at <|event_start|>) keeps all of them, renumbered; single-process
   (fast path) and mixed batches carry them; every species of a held-out process occurs in a training process,
   so its row is trained (full split, all processes).
3. Model (Qwen2.5-0.5B, float32, CPU), in-out and edge-list, true vs false with the same weights: the first-layer
   input differs by exactly type_embedding[type_idx] at every momentum slot and nowhere else (no process
   vector); the prediction changes; in the replacement phase type_embedding is trainable, gets a gradient on the
   batch's species rows only (none with false), and sits in the same optimizer group as in the one-hot model;
   the prefix-KV cut stays at <|event_start|>; build_prefix_kwargs refuses a cut beyond a particle slot; the
   model refuses one-hot + true and sampling with true.
4. (--qwen3vl) Qwen3-VL-2B, float32, CPU: the same embedding difference through the text-model forward.
5. (--onehot-notv) One-hot without type vectors (amplitude.onehot_type_vectors=false): config guards; with false
   the first-layer input of the one-hot model equals that with true minus e_a at every momentum slot, the
   process vector stays at <|event_start|> (b + w z + P exactly); no gradient on the type rows, a gradient on the
   process row; the prompt-only forward is unchanged; the model refuses false with a prompt.

    python tests/test_amplitude_type_vectors.py [--qwen3vl | --onehot-notv]      (CPU only)
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import torch

from amplitude_paths import AMPLITUDE_DIR, MODELS, ROOT

AP = argparse.ArgumentParser()
AP.add_argument("--qwen3vl", action="store_true")
AP.add_argument("--onehot-notv", dest="onehot_notv", action="store_true")
ARGS = AP.parse_args()

FAILS: list[str] = []
NEW = {"coordinates": "Fourmomenta", "angles_to_trigonometry": False,
       "amplitude.momentum_scaling": "partonic_frame", "amplitude.incoming_slots": True,
       "amplitude.alpha_s_input": "event_token", "amplitude.readout": "last",
       "model.head.readout": "last", "amplitude.rotation_augmentation": True}
SMALL = {"data.processes": ["uux_ttxh", "gg_ttx", "bbx_aa", "bbx_bbxh", "gg_ttxh"],
         "data.exclude_from_training_file": None, "data.exclude_from_training": ["gg_ttxh"],
         "data.max_events_per_process": 120000}
FORWARD_PROCS = ("uux_ttxh", "bbx_aa", "gg_ttxh")       # seen 2->3, b-quark beams 2->2, held-out 2->3
CONFIGS = {"in-out": "amplitude_qwen2_in_out", "edge-list": "amplitude_qwen2_edge_list",
           "one-hot": "amplitude_qwen2_onehot"}


def check(ok: bool, label: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {label}", flush=True)
    if not ok:
        FAILS.append(label)


def raises(fn, text: str, exc_type=ValueError) -> bool:
    try:
        fn()
    except exc_type as exc:
        return text in str(exc)
    return False


def compose(name: str, overrides: dict):
    from hydra import compose as hydra_compose, initialize_config_dir
    from omegaconf import open_dict
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        cfg = hydra_compose(config_name=name)
    with open_dict(cfg):
        cfg.data.amplitude_dir = str(AMPLITUDE_DIR)
        cfg.base_dir = str(ROOT)
        cfg.model.LLM_DIR = str(MODELS / Path(cfg.model.LLM_DIR).name)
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


def make_experiment(name: str, overrides: dict):
    """init_physics / init_data and the static data with the real tokenizer -- no model."""
    from transformers import AutoTokenizer
    from src.experiments.registry import EXPERIMENTS
    from src.models.base_config import VectorEmbeddingConfig
    from src.models.LLM.Qwen2.processing import EventProcessor
    from src.utils.coordinates import COORDINATES
    cfg = compose(name, overrides)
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


def dataset(exp, folder: str):
    return next(d for d in exp.data.datasets if Path(d.data_path).parent.name == folder)


def events_of(exp, folder: str, n: int = 3):
    d = dataset(exp, folder)
    w = d.get_val_dataset() if len(d.val_events) else d.get_test_dataset()
    return d, w, w.events[:n], w.log_alpha_s[:n], w.target[:n]


def build_qwen2(use_usr_prompt: bool, type_vectors: bool | None, onehot_type_vectors: bool | None = None):
    """The event-layout test's builder (alpha_s token, ln shat, replacement 'all'); None leaves a switch
    out of the model config (the model's default)."""
    from src.models.LLM.Qwen2.construct_model import get_llm
    from src.networks.amplitude_head import AmplitudeHead
    from src.networks.replacement import apply_replacement, resolve_replacement_target_modules
    from src.utils.coordinates import COORDINATES
    mc = {"from_scratch": False, "num_process_tokens": 1501, "num_type_tokens": 30,
          "use_usr_prompt": use_usr_prompt, "angles_to_trigonometry": False, "coordinates_num_angles": 0,
          "momentum_extra_features": 1, "alpha_s_token": True}
    if type_vectors is not None:
        mc["type_vectors"] = type_vectors
    if onehot_type_vectors is not None:
        mc["onehot_type_vectors"] = onehot_type_vectors
    torch.manual_seed(0)
    head = AmplitudeHead(cond_dim=256, hidden_dim=256, readout="last")
    with tempfile.TemporaryDirectory() as tmp:
        model, processor = get_llm(LLM_DIR=str(MODELS / "qwen2.5-0.5b"), SAVE_DIR=tmp, head=head,
                                   model_config=mc, attn_implementation="sdpa", dtype=torch.float32,
                                   device="cpu", logger=None)
    model.set_coordinates(COORDINATES["Fourmomenta"]())
    model.set_multi_dtype(momentum_embedding_dtype=torch.float32, base_dtype=torch.float32,
                          head_dtype=torch.float32)
    model.set_attn_implementation("sdpa")
    apply_replacement(model, target_modules=resolve_replacement_target_modules(model, "all"), init="pretrained")
    return model.eval(), processor


def rows_batch(sd: dict, events, la, target=None) -> dict:
    """B events of one process as B rows (CPU / sdpa), from the production static data: the same prompt,
    positions, process and type keys as the collate's, without packing."""
    B, N, F = events.shape
    L = sd["input_ids"].numel()
    rows = torch.arange(B)
    kw = {"input_ids": sd["input_ids"].expand(B, L).clone(), "position_ids": sd["position_ids"].expand(B, L).clone(),
          "momenta": events.reshape(1, B * N, F), "momenta_pos_0": rows.repeat_interleave(N),
          "momenta_pos_1": sd["momenta_pos_1"].repeat(B), "event_start_pos_0": rows,
          "event_start_pos_1": sd["event_start_pos_1"].repeat(B), "momenta_event_idx": rows.repeat_interleave(N),
          "log_alpha_s": la}
    for name in ("proc", "type"):
        n = sd[name + "_pos_1"].numel()
        kw[name + "_pos_0"] = rows.repeat_interleave(n)
        kw[name + "_pos_1"] = sd[name + "_pos_1"].repeat(B)
        kw[name + "_idx"] = sd[name + "_idx"].repeat(B).long()
    if target is not None:
        kw["amp_target"] = target
    return kw


def run_model(model, kw, sd, grad: bool = False):
    """Prediction (and loss) and the input vectors of the first decoder layer."""
    from src.networks.replacement import clear_position_routing, install_position_routing_from_mask
    seen = {}
    layer0 = model.layers[0] if hasattr(model, "layers") else model.language_model.layers[0]
    hook = layer0.register_forward_pre_hook(
        lambda mod, args, kwargs: seen.update(h=(args[0] if args else kwargs["hidden_states"]).detach().clone()),
        with_kwargs=True)
    B, L = kw["input_ids"].shape
    install_position_routing_from_mask(model, sd["physics_position_mask"].expand(B, L))
    try:
        with torch.set_grad_enabled(grad):
            out = model(**kw)
    finally:
        clear_position_routing(model)
        hook.remove()
    return out, seen["h"]


def prefix_cache(model, sd: dict, cut: int) -> list:
    """The prompt-only forward of build_prefix_kv_cache (no momenta, no physics positions); its keys / values."""
    from transformers import DynamicCache
    from src.networks.replacement import clear_position_routing, install_position_routing_from_mask
    kws = model.build_prefix_kwargs(sd, cut)
    install_position_routing_from_mask(model, torch.zeros(1, cut, dtype=torch.bool), expected_shape=(1, cut))
    try:
        cache = DynamicCache()
        with torch.no_grad():
            model(**kws, past_key_values=cache, use_cache=True, return_dict=True)
    finally:
        clear_position_routing(model)
    if hasattr(cache, "layers"):
        return [t for layer in cache.layers for t in (layer.keys, layer.values)]
    return list(cache.key_cache) + list(cache.value_cache)


def collate_pair(exp) -> dict:
    """A single-process batch (fast path) and a mixed batch (generic path), production collate, no rotation."""
    col = exp.data._get_collate_fct(pad_token_id=0, special_tokens_id=exp.data.special_tokens_id,
                                    vector_embd_config=exp.data.vector_embd_config, rotation_augmentation=False,
                                    pad_sequence=False)
    w = {f: events_of(exp, f)[1] for f in ("uux_ttxh", "gg_ttx", "bbx_bbxh", "gg_ttxh")}
    single = col(w["uux_ttxh"].__getitems__([0, 1, 2]))
    mixed = col(w["uux_ttxh"].__getitems__([0, 1]) + w["gg_ttx"].__getitems__([0])
                + w["bbx_bbxh"].__getitems__([0]) + w["gg_ttxh"].__getitems__([0]))
    return {"single": single, "mixed": mixed}


# ---------------------------------------------------------------- 1. config guards
def test_config_guards() -> None:
    print("== 1. config guards")
    from omegaconf import open_dict
    from src.experiments.registry import EXPERIMENTS
    from src.utils.misc import unwrap_model
    cfg = compose("amplitude_qwen2_in_out", NEW)
    check(cfg.amplitude.type_vectors is False, "default amplitude.type_vectors = false")
    EXPERIMENTS["amplitude"](compose("amplitude_qwen2_in_out", {**NEW, "amplitude.type_vectors": True}))
    check(True, "in-out + type_vectors=true composes and passes the experiment's checks")
    check(raises(lambda: EXPERIMENTS["amplitude"](compose("amplitude_qwen2_onehot",
                                                          {**NEW, "amplitude.type_vectors": True})),
                 "has them already"), "one-hot + type_vectors=true raises")
    check(raises(lambda: EXPERIMENTS["amplitude"](compose("amplitude_qwen2_in_out",
                                                          {**NEW, "amplitude.type_vectors": "yes"})),
                 "expected true or false"), "a non-bool value raises")
    check(raises(lambda: EXPERIMENTS["amplitude"](compose("amplitude_qwen2_in_out",
                                                          {**NEW, "amplitude.type_vectors": True,
                                                           "amplitude.particle_adapter": True})),
                 "use one"), "type_vectors + particle_adapter raises")
    # the experiment's own model construction carries the switch to the model (CPU, no compile)
    for tv in (True, False):
        exp = make_experiment("amplitude_qwen2_in_out", {**NEW, **SMALL, "amplitude.type_vectors": tv,
                                                         "backend.use_torch_compile": False,
                                                         "model.attn_implementation": "sdpa",
                                                         "model.device": "cpu"})   # CPU
        cfg = exp.cfg
        with open_dict(cfg):
            cfg.model.model_config.pop("type_vectors", None)
        exp._init_backend()                       # dtypes, as a run does first
        exp.device = torch.device("cpu")          # get_device() is CUDA-only; this check runs on the CPU
        try:
            exp.init_model()
        except RuntimeError as err:               # on the CPU init_model stops at the training attention
            if "Flash Attention" not in str(err):  # (FlashAttention-2), after the model is built; the full
                raise                              # path runs on a GPU (any run, test_amplitude_prefix_cache_gpu.py)
        m = unwrap_model(exp._model)
        check(m.exp_config.type_vectors is tv and cfg.model.model_config.type_vectors is tv,
              f"init_model: amplitude.type_vectors={tv} -> model_config -> model.exp_config")
        del exp, m
        shutil.rmtree(cfg.run_dir)                # init_model saved a model copy (~1.9 GB) there


# ---------------------------------------------------------------- 2. data
def test_data(exps: dict) -> None:
    print("== 2. data: type positions and ids in static data, suffix cut, collate; held-out species")
    import json
    from src.data.static_data import SuffixStaticData
    particles = {p["name"]: p["id"] for p in json.load(open(ROOT / "data/parton/metadata/particles.json"))["particles"]}
    for label, exp in exps.items():
        ok_pos = ok_idx = ok_sfx = True
        for d in exp.data.datasets:
            sd = d.static_data.data
            meta = exp.processes_meta[Path(d.data_path).parent.name]
            want = [particles[n] for n in meta["incoming_names"] + meta["outgoing_names"]]
            ok_pos &= (torch.equal(sd["type_pos_1"], sd["momenta_pos_1"])
                       and torch.equal(sd["type_pos_0"], sd["momenta_pos_0"]))
            ok_idx &= sd["type_idx"].tolist() == want and sd["momenta_pos_1"].numel() == len(want)
            cut = int(sd["event_start_pos_1"][0])
            sfx = SuffixStaticData.from_full(d.static_data, cut, exp.data.special_tokens_id)
            sfx = getattr(sfx, "data", sfx)
            ok_sfx &= (torch.equal(sfx["type_pos_1"], sd["type_pos_1"] - cut)
                       and torch.equal(sfx["type_idx"], sd["type_idx"]))
        n = len(exp.data.datasets)
        check(ok_pos, f"{label}: type positions = momentum slots, incoming + outgoing ({n} processes)")
        check(ok_idx, f"{label}: type_idx = particles.json id of the incoming + outgoing names")
        check(ok_sfx, f"{label}: suffix static data (cut at <|event_start|>) keeps every type slot, renumbered")
        for kind, b in collate_pair(exp).items():
            ok = ("type_idx" in b and torch.equal(b["type_pos_1"], b["momenta_pos_1"])
                  and torch.equal(b["type_pos_0"], b["momenta_pos_0"])
                  and b["type_idx"].numel() == b["momenta_pos_1"].numel())
            check(ok, f"{label}: {kind} batch carries type_idx / type positions on every momentum slot "
                      f"({b['momenta_pos_1'].numel()} slots, procs {sorted(set(b['proc_idx'].tolist()))})")
    # every species of a held-out process occurs in a training process (full split)
    from src.experiments.registry import EXPERIMENTS
    full = EXPERIMENTS["amplitude"](compose("amplitude_qwen2_in_out", NEW))
    full.init_physics()
    held = set(full.cfg.data.exclude_from_training)
    seen_species = {i for f, m in full.processes_meta.items() if f not in held for i in m["type_idx"]}
    missing = {f: sorted(set(m["type_idx"]) - seen_species) for f, m in full.processes_meta.items()
               if f in held and set(m["type_idx"]) - seen_species}
    inv = {v: k for k, v in particles.items()}
    check(not missing, f"held-out processes ({len(held & set(full.processes_meta))}) use trained species rows "
                       f"only ({len(seen_species)} of 30 species in training"
                       + (f"; untrained: {{{', '.join(f'{f}: {[inv[i] for i in s]}' for f, s in missing.items())}}}"
                          if missing else "") + ")")
    print(f"     species never in a training process: {sorted(inv[i] for i in set(range(30)) - seen_species)}")


# ---------------------------------------------------------------- 3. model
def test_model(exps: dict) -> None:
    print("== 3. Qwen2 model: true vs false, same weights")
    from src.utils.helpers import create_optimizer_groups, resolve_phases, upstream_trainable_modules
    on, _ = build_qwen2(use_usr_prompt=True, type_vectors=True)
    off, _ = build_qwen2(use_usr_prompt=True, type_vectors=False)
    same = all(torch.equal(p, q) for (_, p), (_, q) in zip(on.named_parameters(), off.named_parameters()))
    check(same, "true and false models have identical weights (no new parameter, same init)")
    T = on.type_embedding.embedding.weight
    check(float(T.std()) > 0.01, f"type rows start random (std {float(T.std()):.4f}, HF init N(0, 0.02^2))")
    for label, exp in exps.items():
        for folder in FORWARD_PROCS:
            d, _, ev, la, _ = events_of(exp, folder)
            sd = d.static_data.data
            kw = rows_batch(sd, ev, la)
            o_on, h_on = run_model(on, kw, sd)
            o_off, h_off = run_model(off, kw, sd)
            want = h_off.index_put((kw["type_pos_0"], kw["type_pos_1"]), T[kw["type_idx"]].detach(), accumulate=True)
            mask = torch.zeros(h_on.shape[:2], dtype=torch.bool)
            mask[kw["type_pos_0"], kw["type_pos_1"]] = True
            check(torch.equal(h_on, want) and torch.equal(h_on[~mask], h_off[~mask]),
                  f"{label} {folder}: first-layer input = false + e_a at the {int(mask.sum())} momentum slots "
                  f"exactly, unchanged at the other {int((~mask).sum())} positions (no process vector)")
            check(not torch.allclose(o_on["prediction"], o_off["prediction"]), f"{label} {folder}: prediction changes")
    # trainable, gradient on the batch's species rows, optimizer group as in one-hot, prefix cut
    exp = exps["in-out"]
    for m in (on, off):
        m.freeze_backbone(keep_replacement_trainable=True, keep_custom_embeddings_trainable=True)
    check(T.requires_grad and "type_embedding" in upstream_trainable_modules(on)["custom"],
          "replacement phase: type_embedding trainable, a custom upstream module")
    d, _, ev, la, tgt = events_of(exp, "uux_ttxh")
    sd = d.static_data.data
    for m in (on, off):
        m.zero_grad(set_to_none=True)
        o, _ = run_model(m, rows_batch(sd, ev, la, tgt), sd, grad=True)
        o["loss"].mean().backward()
    g = T.grad
    rows = sorted(set(sd["type_idx"].tolist()))
    nz = sorted(torch.nonzero(g.abs().sum(1)).flatten().tolist()) if g is not None else []
    check(nz == rows, f"true: gradient on exactly the rows of the batch's species {rows} (got {nz})")
    check(off.type_embedding.embedding.weight.grad is None, "false: no gradient on type_embedding (unused)")
    onehot, _ = build_qwen2(use_usr_prompt=False, type_vectors=False)
    onehot.freeze_backbone(keep_replacement_trainable=True, keep_custom_embeddings_trainable=True)
    tags = tuple(resolve_phases(exp)[0]["no_decay_name_tags"])     # as the trainer reads it
    def group_of(m):
        groups = create_optimizer_groups(m, lr=5e-5, weight_decay=0.005, no_decay_name_tags=tags)
        g = next(g for g in groups if any(p is m.type_embedding.embedding.weight for p in g["params"]))
        return g.get("name"), g["lr"], g["weight_decay"]
    check(group_of(on) == group_of(onehot), f"type rows in the same optimizer group as one-hot: {group_of(on)}")
    cuts = exp.data.get_prefix_lengths_per_process(model=on)
    check(all(cuts[x.proc_id] == int(x.static_data.data["event_start_pos_1"][0]) for x in exp.data.datasets),
          "prefix-KV cut at <|event_start|> for every process (type positions in the suffix)")
    cut = int(sd["event_start_pos_1"][0])
    kws = on.build_prefix_kwargs(sd, cut)
    check(not any(k.startswith("type_") for k in kws), "prefix kwargs carry no type positions at the production cut")
    check(raises(lambda: on.build_prefix_kwargs(sd, int(sd["momenta_pos_1"][0]) + 1), "inside the cached prefix"),
          "a cut beyond a particle slot raises")
    for label, e in exps.items():                 # the prompt-only forward of the prefix-KV build
        for folder in FORWARD_PROCS:
            sdx = dataset(e, folder).static_data.data
            c = int(sdx["event_start_pos_1"][0])
            k_on, k_off = prefix_cache(on, sdx, c), prefix_cache(off, sdx, c)
            check(len(k_on) == len(k_off) > 0 and all(torch.equal(a, b) for a, b in zip(k_on, k_off)),
                  f"{label} {folder}: prompt-only forward (prefix-KV build, {c} tokens) runs with type vectors on "
                  f"and gives the same keys / values as off ({len(k_on)} tensors)")
    check(raises(lambda: build_qwen2(use_usr_prompt=False, type_vectors=True), "prompt encodings"),
          "the model refuses one-hot + type_vectors")
    check(raises(lambda: on.prepare_sampling(proc_id=0, batch_size=1, device="cpu", dtype=torch.float32,
                                             static_input=sd, special_tokens_pos={}), "sampling",
                 NotImplementedError), "sampling refuses type_vectors")
    kw = rows_batch(sd, ev, la)
    kw.pop("type_idx")
    check(raises(lambda: run_model(on, kw, sd), "no type_idx"), "a batch without type_idx raises (no silent skip)")


# ---------------------------------------------------------------- 5. one-hot without type vectors
def test_onehot_without_type_vectors() -> None:
    print("== 5. one-hot without type vectors (amplitude.onehot_type_vectors=false)")
    from src.experiments.registry import EXPERIMENTS
    cfg = compose("amplitude_qwen2_onehot", NEW)
    check(cfg.amplitude.onehot_type_vectors is True, "default amplitude.onehot_type_vectors = true")
    EXPERIMENTS["amplitude"](compose("amplitude_qwen2_onehot", {**NEW, "amplitude.onehot_type_vectors": False}))
    check(True, "one-hot + onehot_type_vectors=false composes and passes the experiment's checks")
    check(raises(lambda: EXPERIMENTS["amplitude"](compose("amplitude_qwen2_in_out",
                                                          {**NEW, "amplitude.onehot_type_vectors": False})),
                 "has none"), "in-out + onehot_type_vectors=false raises")
    check(raises(lambda: EXPERIMENTS["amplitude"](compose("amplitude_qwen2_onehot",
                                                          {**NEW, "amplitude.onehot_type_vectors": "no"})),
                 "expected true or false"), "a non-bool value raises")
    exp = make_experiment("amplitude_qwen2_onehot", {**NEW, **SMALL, "amplitude.onehot_type_vectors": False})
    with_t, _ = build_qwen2(use_usr_prompt=False, type_vectors=None, onehot_type_vectors=True)
    without, _ = build_qwen2(use_usr_prompt=False, type_vectors=None, onehot_type_vectors=False)
    same = all(torch.equal(p, q) for (_, p), (_, q) in zip(with_t.named_parameters(), without.named_parameters()))
    check(same and without.exp_config.onehot_type_vectors is False, "true / false models: identical weights")
    T = with_t.type_embedding.embedding.weight
    P = without.process_embedding.embedding.weight
    for folder in FORWARD_PROCS:
        d, _, ev, la, _ = events_of(exp, folder)
        sd = d.static_data.data
        kw = rows_batch(sd, ev, la)
        o_t, h_t = run_model(with_t, kw, sd)
        o_n, h_n = run_model(without, kw, sd)
        want = h_n.index_put((kw["type_pos_0"], kw["type_pos_1"]), T[kw["type_idx"]].detach(), accumulate=True)
        es = (kw["event_start_pos_0"], kw["event_start_pos_1"])
        b = without.special_token_embds["event_start"].token_embd[0]
        w = without.alpha_s_embedding.weight
        p_want = b[None] + la[:, None] * w[None] + P[kw["proc_idx"][:len(la)]]
        check(torch.equal(h_t, want), f"{folder}: input with type vectors = input without + e_a at the "
                                      f"{kw['type_pos_1'].numel()} momentum slots exactly")
        check(torch.allclose(h_n[es], p_want, atol=1e-6, rtol=0),
              f"{folder}: without type vectors the process vector stays: input at <|event_start|> = b + w z + P")
        check(not torch.allclose(o_t["prediction"], o_n["prediction"]), f"{folder}: prediction changes")
    d, _, ev, la, tgt = events_of(exp, "uux_ttxh")
    sd = d.static_data.data
    without.freeze_backbone(keep_replacement_trainable=True, keep_custom_embeddings_trainable=True)
    without.zero_grad(set_to_none=True)
    o, _ = run_model(without, rows_batch(sd, ev, la, tgt), sd, grad=True)
    o["loss"].mean().backward()
    gP = without.process_embedding.embedding.weight.grad
    check(without.type_embedding.embedding.weight.grad is None and gP is not None and float(gP.abs().sum()) > 0,
          "false: no gradient on the type rows, a gradient on the process rows")
    cut = int(sd["event_start_pos_1"][0])
    k_t, k_n = prefix_cache(with_t, sd, cut), prefix_cache(without, sd, cut)
    check(len(k_t) == len(k_n) > 0 and all(torch.equal(a, b) for a, b in zip(k_t, k_n)),
          f"prompt-only forward ({cut} tokens): same keys / values with and without type vectors")
    check(raises(lambda: build_qwen2(use_usr_prompt=True, type_vectors=None, onehot_type_vectors=False),
                 "one-hot encoding"), "the model refuses onehot_type_vectors=false with a prompt")


# ---------------------------------------------------------------- 4. Qwen3-VL
def test_qwen3vl(exp) -> None:
    print("== 4. Qwen3-VL: the type vectors through the text-model forward")
    from src.models.LLM.Qwen3VL.construct_model import get_llm
    from src.models.LLM.Qwen3VL.gen_static_data import StaticDataQwen3VL
    from src.networks.amplitude_head import AmplitudeHead
    from src.networks.replacement import apply_replacement, resolve_replacement_target_modules
    from src.utils.coordinates import COORDINATES
    models = {}
    for tv in (True, False):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            m, processor = get_llm(
                LLM_DIR=str(MODELS / "qwen3-vl-2b"), SAVE_DIR=tmp,
                head=AmplitudeHead(cond_dim=256, hidden_dim=256, readout="last"),
                model_config={"from_scratch": False, "num_process_tokens": 1501, "num_type_tokens": 30,
                              "use_usr_prompt": True, "angles_to_trigonometry": False, "coordinates_num_angles": 0,
                              "momentum_extra_features": 1, "alpha_s_token": True, "type_vectors": tv},
                attn_implementation="sdpa", dtype=torch.float32, device="cpu", logger=None)
        m.set_coordinates(COORDINATES["Fourmomenta"]())
        m.set_multi_dtype(momentum_embedding_dtype=torch.float32, base_dtype=torch.float32, head_dtype=torch.float32)
        m.set_attn_implementation("sdpa")
        apply_replacement(m, target_modules=resolve_replacement_target_modules(m, "all"), init="pretrained")
        models[tv] = m.eval()
    d, _, ev, la, _ = events_of(exp, "bbx_aa")
    meta = exp.processes_meta["bbx_aa"]
    names = meta["incoming_names"] + meta["outgoing_names"]
    ev_id = models[True].special_token_id["event_start"]
    sd = StaticDataQwen3VL.gen_static_inputs(processor=processor, special_tokens_id={"event_start": ev_id},
                                             event_length=len(names),
                                             vector_embd_config=models[True].exp_config.vector_embedding_config,
                                             proc_id=2, type_idx=d.type_idx, user_prompt="b b~ > a a",
                                             strip_last_event_token=False)
    B, N = ev.shape[:2]
    rows = torch.arange(B)
    kw = {"input_ids": sd["input_ids"].expand(B, -1).clone(), "momenta": ev.reshape(1, B * N, -1),
          "momenta_pos_0": rows.repeat_interleave(N), "momenta_pos_1": sd["momenta_pos_1"].repeat(B),
          "event_start_pos_0": rows, "event_start_pos_1": sd["event_start_pos_1"].repeat(B),
          "momenta_event_idx": rows.repeat_interleave(N), "log_alpha_s": la,
          "type_pos_0": rows.repeat_interleave(N), "type_pos_1": sd["type_pos_1"].repeat(B),
          "type_idx": sd["type_idx"].repeat(B).long()}
    o_on, h_on = run_model(models[True], kw, sd)
    o_off, h_off = run_model(models[False], kw, sd)
    T = models[True].type_embedding.embedding.weight.detach()
    want = h_off.index_put((kw["type_pos_0"], kw["type_pos_1"]), T[kw["type_idx"]], accumulate=True)
    check(torch.allclose(h_on, want, atol=1e-6, rtol=0) and not torch.allclose(h_on, h_off),
          f"first-layer input = false + e_a at the {B * N} momentum slots ({names}, type ids {d.type_idx})")
    check(not torch.allclose(o_on["prediction"], o_off["prediction"]), "prediction changes")
    cut = int(sd["event_start_pos_1"][0])
    k_on, k_off = prefix_cache(models[True], sd, cut), prefix_cache(models[False], sd, cut)
    check(len(k_on) == len(k_off) > 0 and all(torch.equal(a, b) for a, b in zip(k_on, k_off)),
          f"prompt-only forward (prefix-KV build, {cut} tokens) runs with type vectors on, same keys / values as off")


if __name__ == "__main__":
    if ARGS.onehot_notv:                  # part 5 only
        test_onehot_without_type_vectors()
    else:
        exps = {label: make_experiment(CONFIGS[label], {**NEW, **SMALL, "amplitude.type_vectors": True})
                for label in ("in-out", "edge-list")}
        if ARGS.qwen3vl:                  # on its own: Qwen3-VL-2B on the CPU needs more memory and time
            test_qwen3vl(exps["in-out"])
        else:
            test_config_guards()
            test_data(exps)
            test_model(exps)
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
