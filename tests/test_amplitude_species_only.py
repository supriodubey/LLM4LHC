"""
CPU checks of the pID-embedding baseline (amplitude.onehot_process_vector=false,
config/amplitude_qwen2_pid_only.yaml): the one-hot encoding without its process vector -- no prompt, no process
vector; the particle-type vectors (one learned row per species, i.e. per PDG id, at its particles.json id) at every
momentum slot are the only process information, next to the four-momenta and ln alpha_s at <|event_start|>.

1. Config guards: default true; amplitude_qwen2_pid_only (false, no embed_finetuning) composes and passes the
   experiment's checks; false with a prompt (in-out), with embed_finetuning, and a non-bool value raise.
2. Static data (one-hot, real processes): the tokens before <|event_start|> are the same for every process (chat
   template only), so the cached keys / values carry no process information; the type positions are the momentum
   slots and the type ids the particles.json ids of the incoming + outgoing particles.
3. Model (Qwen2.5-0.5B, float32, CPU; same weights for every switch setting): with false the first-layer input
   equals the input with true minus P[process] at <|event_start|> and nowhere else, and equals the input with
   neither vector plus T[species] at every momentum slot; the prediction changes; with false the prediction does
   not depend on the process id (another id, same events: identical bit for bit), with true it does; a gradient
   on the batch's type rows, none on the process rows; the prompt-only forward is unchanged; the model refuses
   false with a prompt.
4. Held-out leakage (test_amplitude_heldout_leakage.py, case C): species only, zero-shot -- the held-out process
   has test events only; normalisation and target standardisation from the training processes alone.

    python tests/test_amplitude_species_only.py      (CPU only)
"""
import json
import sys
import tempfile
from pathlib import Path

sys.argv = [sys.argv[0]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch

import test_amplitude_type_vectors as T                  # compose, make_experiment, rows_batch, run_model
import test_amplitude_heldout_leakage as LK               # the leakage check, part 4
from amplitude_paths import MODELS, ROOT

check, raises, FAILS = T.check, T.raises, T.FAILS
SPECIES = {"amplitude.onehot_process_vector": False}
PID_ONLY = "amplitude_qwen2_pid_only"


def build(use_usr_prompt: bool = False, process_vector: bool = True, type_vectors: bool = True):
    """T.build_qwen2 with the species switch: the same seed, so every setting gets identical weights."""
    from src.models.LLM.Qwen2.construct_model import get_llm
    from src.networks.amplitude_head import AmplitudeHead
    from src.networks.replacement import apply_replacement, resolve_replacement_target_modules
    from src.utils.coordinates import COORDINATES
    mc = {"from_scratch": False, "num_process_tokens": 1501, "num_type_tokens": 30,
          "use_usr_prompt": use_usr_prompt, "angles_to_trigonometry": False, "coordinates_num_angles": 0,
          "momentum_extra_features": 1, "alpha_s_token": True,
          "onehot_process_vector": process_vector, "onehot_type_vectors": type_vectors}
    torch.manual_seed(0)
    head = AmplitudeHead(cond_dim=256, hidden_dim=256, readout="last")
    with tempfile.TemporaryDirectory() as tmp:
        model, _ = get_llm(LLM_DIR=str(MODELS / "qwen2.5-0.5b"), SAVE_DIR=tmp, head=head, model_config=mc,
                           attn_implementation="sdpa", dtype=torch.float32, device="cpu", logger=None)
    model.set_coordinates(COORDINATES["Fourmomenta"]())
    model.set_multi_dtype(momentum_embedding_dtype=torch.float32, base_dtype=torch.float32,
                          head_dtype=torch.float32)
    model.set_attn_implementation("sdpa")
    apply_replacement(model, target_modules=resolve_replacement_target_modules(model, "all"), init="pretrained")
    return model.eval()


def test_config() -> None:
    print("== 1. config guards")
    from src.experiments.registry import EXPERIMENTS
    cfg = T.compose("amplitude_qwen2_onehot", T.NEW)
    check(cfg.amplitude.onehot_process_vector is True, "default amplitude.onehot_process_vector = true")
    cfg = T.compose(PID_ONLY, T.NEW)
    check(cfg.amplitude.onehot_process_vector is False and not cfg.embed_finetuning.enabled
          and not cfg.use_usr_prompt, f"{PID_ONLY}: onehot_process_vector=false, no prompt, embed_finetuning off")
    EXPERIMENTS["amplitude"](cfg)
    check(True, f"{PID_ONLY} composes and passes the experiment's checks")
    check(raises(lambda: EXPERIMENTS["amplitude"](T.compose("amplitude_qwen2_in_out", {**T.NEW, **SPECIES})),
                 "has none"), "in-out + onehot_process_vector=false raises")
    check(raises(lambda: EXPERIMENTS["amplitude"](T.compose("amplitude_qwen2_onehot",
                                                            {**T.NEW, **SPECIES, "embed_finetuning.enabled": True})),
                 "disable it"), "onehot_process_vector=false + embed_finetuning raises")
    check(raises(lambda: EXPERIMENTS["amplitude"](T.compose("amplitude_qwen2_onehot",
                                                            {**T.NEW, "amplitude.onehot_process_vector": "no"})),
                 "expected true or false"), "a non-bool value raises")


def test_static_data(exp) -> None:
    print("== 2. static data: the same prompt for every process; type slots and ids")
    reg = json.load(open(ROOT / "data/parton/metadata/particles.json"))["particles"]
    pid_of = {p["name"]: p["id"] for p in reg}
    pdg_of = {p["id"]: p["pdg_id"] for p in reg}
    cat = {c["folder"]: c for c in json.load(open(ROOT / "data/parton/process_catalog_sm.json"))}
    prompts = set()
    for d in exp.data.datasets:
        sd = d.static_data.data
        folder = Path(d.data_path).parent.name
        cut = int(sd["event_start_pos_1"][0])
        prompts.add(tuple(sd["input_ids"][:cut].tolist()))
        want = [pid_of[n] for n in cat[folder]["incoming"] + cat[folder]["outgoing"]]
        check(torch.equal(sd["type_pos_1"], sd["momenta_pos_1"]) and sd["type_idx"].tolist() == want,
              f"{folder}: type vectors at the {len(want)} momentum slots, species "
              f"{[pdg_of[i] for i in want]} (PDG) in sequence order")
        check(sd["proc_pos_1"].tolist() == [cut], f"{folder}: the (unused) process slot is <|event_start|> only")
    check(len(prompts) == 1, f"tokens before <|event_start|>: one sequence for all {len(exp.data.datasets)} "
                             f"processes ({len(next(iter(prompts)))} tokens, chat template only)")


def test_model(exp) -> None:
    print("== 3. Qwen2 model: process vector on / off / neither, same weights")
    on = build(process_vector=True)
    off = build(process_vector=False)
    neither = build(process_vector=False, type_vectors=False)
    same = all(torch.equal(p, q) for (_, p), (_, q) in zip(on.named_parameters(), off.named_parameters()))
    check(same and off.exp_config.onehot_process_vector is False, "on / off models: identical weights")
    P = on.process_embedding.embedding.weight
    Tw = on.type_embedding.embedding.weight
    for folder in T.FORWARD_PROCS:
        d, _, ev, la, _ = T.events_of(exp, folder)
        sd = d.static_data.data
        kw = T.rows_batch(sd, ev, la)
        o_on, h_on = T.run_model(on, kw, sd)
        o_off, h_off = T.run_model(off, kw, sd)
        o_nn, h_nn = T.run_model(neither, kw, sd)
        es = (kw["event_start_pos_0"], kw["event_start_pos_1"])
        check(torch.equal(h_on, h_off.index_put(es, P[kw["proc_idx"]].detach(), accumulate=True)),
              f"{folder}: input with the process vector = input without + P at <|event_start|>, nowhere else")
        b = off.special_token_embds["event_start"].token_embd[0]
        w = off.alpha_s_embedding.weight
        check(torch.allclose(h_off[es], b[None] + la[:, None] * w[None], atol=1e-6, rtol=0),
              f"{folder}: without it the input at <|event_start|> is b + w z exactly")
        tp = (kw["type_pos_0"], kw["type_pos_1"])
        check(torch.equal(h_off, h_nn.index_put(tp, Tw[kw["type_idx"]].detach(), accumulate=True)),
              f"{folder}: species only = no vectors + T[species] at the {kw['type_pos_1'].numel()} momentum slots")
        check(not torch.allclose(o_on["prediction"], o_off["prediction"]), f"{folder}: prediction changes")
        other = dict(kw, proc_idx=(kw["proc_idx"] + 7) % 1501)
        o_off2, h_off2 = T.run_model(off, other, sd)
        o_on2, _ = T.run_model(on, other, sd)
        check(torch.equal(o_off["prediction"], o_off2["prediction"]) and torch.equal(h_off, h_off2),
              f"{folder}: species only does not depend on the process id (another id: identical bit for bit)")
        check(not torch.allclose(o_on["prediction"], o_on2["prediction"]),
              f"{folder}: with the process vector it does (sensitivity of this check)")
    d, _, ev, la, tgt = T.events_of(exp, "uux_ttxh")
    sd = d.static_data.data
    off.freeze_backbone(keep_replacement_trainable=True, keep_custom_embeddings_trainable=True)
    off.zero_grad(set_to_none=True)
    o, _ = T.run_model(off, T.rows_batch(sd, ev, la, tgt), sd, grad=True)
    o["loss"].mean().backward()
    gT = off.type_embedding.embedding.weight.grad
    rows = sorted(set(sd["type_idx"].tolist()))
    nz = sorted(int(i) for i in torch.nonzero(gT.abs().sum(1)).flatten()) if gT is not None else []
    check(off.process_embedding.embedding.weight.grad is None and nz == rows,
          f"species only: no gradient on the process rows, a gradient on exactly the batch's species rows {rows}")
    cut = int(sd["event_start_pos_1"][0])
    k_on, k_off = T.prefix_cache(on, sd, cut), T.prefix_cache(off, sd, cut)
    check(len(k_on) == len(k_off) > 0 and all(torch.equal(a, b) for a, b in zip(k_on, k_off)),
          f"prompt-only forward ({cut} tokens): same keys / values with and without the process vector")
    check(raises(lambda: build(use_usr_prompt=True, process_vector=False), "one-hot encoding"),
          "the model refuses onehot_process_vector=false with a prompt")


if __name__ == "__main__":
    test_config()
    exp = T.make_experiment(PID_ONLY, {**T.NEW, **T.SMALL})
    test_static_data(exp)
    test_model(exp)
    LK.run("C. species only, zero-shot (onehot_process_vector=false)", PID_ONLY, {})
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
