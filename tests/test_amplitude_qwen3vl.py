"""
Amplitude path on the Qwen3-VL backbone (CPU, float32):

1. Static-shape text attention (patch_text_attention_static_shapes, the attention forward
   of the amplitude image runs): one attention layer with the Qwen3-VL-2B text config and
   random weights gives a bit-identical output to the stock Qwen3VLTextAttention.forward
   (sdpa); patching twice changes nothing. The stock forward is restored afterwards, so
   parts 2 and 3 run the stock path.
2. Prompt-only forward (build_prefix_kv_cache), with images: fills the KV cache, no
   prediction.
3. The particle adapter is trainable after Qwen3-VL's freeze_backbone and in the
   optimizer's embedding group, with the module names the amplitude experiment adds
   to the cfm_head helpers' lists when a run starts.

The CFM path against the cfm_head commit: tests/test_amplitude_cfm_unchanged.py --qwen3vl.

    python tests/test_amplitude_qwen3vl.py
"""

from __future__ import annotations

import gc
import logging
import sys
import tempfile

import torch

from amplitude_paths import AMPLITUDE_DIR, MODELS

from src.experiments.partonlevel.data import PartonData  # noqa: E402
from src.models.LLM.Qwen3VL.construct_model import get_llm  # noqa: E402
from src.models.LLM.Qwen3VL.gen_static_data import StaticDataQwen3VL  # noqa: E402
from src.networks.amplitude_head import AmplitudeHead  # noqa: E402
from src.networks.replacement import apply_replacement, resolve_replacement_target_modules  # noqa: E402
from src.utils.coordinates import COORDINATES  # noqa: E402

AMP_DIR = AMPLITUDE_DIR / "processes"
QWEN3VL_DIR = MODELS / "qwen3-vl-2b"
IMAGE_DIR = "without_couplings_adaptive"
FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
    if not ok:
        FAILS.append(what)


def model_config(use_usr_prompt: bool, adapter: bool) -> dict:
    return {"from_scratch": False, "num_process_tokens": 1501, "num_type_tokens": 30,
            "use_usr_prompt": use_usr_prompt, "angles_to_trigonometry": False, "coordinates_num_angles": 0,
            "particle_adapter_config": {"enabled": adapter, "log_alpha_s": adapter}}


def images_of(folder: str) -> tuple[torch.Tensor, torch.Tensor]:
    """pixel_values / image_grid through the cfm_head loader (PartonData._load_images)."""
    paths = sorted(str(p) for p in (AMP_DIR / folder / "diagrams" / IMAGE_DIR).glob("*.png"))
    return PartonData._load_images(None, paths, str(QWEN3VL_DIR), logging.getLogger("test"))


# ---------------------------------------------------------------- 1. static-shape text attention
@torch.no_grad()
def test_static_shape_attention() -> None:
    print("== 1. static-shape text attention vs the stock forward", flush=True)
    from transformers import AutoConfig
    from transformers.models.qwen3_vl import modeling_qwen3_vl
    from src.models.LLM.Qwen3VL.static_shape_attention import patch_text_attention_static_shapes
    cfg = AutoConfig.from_pretrained(str(QWEN3VL_DIR)).text_config
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    attn = modeling_qwen3_vl.Qwen3VLTextAttention(cfg, layer_idx=0).eval()
    B, L = 2, 7
    x = torch.randn(B, L, cfg.hidden_size)
    cos_sin = modeling_qwen3_vl.Qwen3VLTextRotaryEmbedding(cfg)(x, torch.arange(L)[None, None].expand(3, B, L))
    stock = modeling_qwen3_vl.Qwen3VLTextAttention.forward
    want, _ = attn(x, cos_sin, None)
    try:
        patch_text_attention_static_shapes()
        patched = modeling_qwen3_vl.Qwen3VLTextAttention.forward
        got, _ = attn(x, cos_sin, None)
        patch_text_attention_static_shapes()
        twice = modeling_qwen3_vl.Qwen3VLTextAttention.forward
        again, _ = attn(x, cos_sin, None)
    finally:
        modeling_qwen3_vl.Qwen3VLTextAttention.forward = stock     # parts 2 and 3 run the stock forward
    check(patched is not stock and torch.equal(got, want),
          f"patched forward: output bit-identical to the stock forward ({B} x {L} tokens, "
          f"{cfg.num_attention_heads} query / {cfg.num_key_value_heads} key-value heads, float32, sdpa)")
    check(twice is patched and torch.equal(again, want), "patching twice changes nothing")


def build_amplitude_model(tmp: str, readout: str, use_usr_prompt: bool, adapter: bool):
    head = AmplitudeHead(cond_dim=256, hidden_dim=256, readout=readout)
    model, processor = get_llm(
        LLM_DIR=str(QWEN3VL_DIR), SAVE_DIR=tmp, head=head,
        model_config=model_config(use_usr_prompt, adapter),
        attn_implementation="sdpa", dtype=torch.float32, device="cpu", logger=None)
    model.set_coordinates(COORDINATES["Fourmomenta"]())
    model.set_multi_dtype(momentum_embedding_dtype=torch.float32, base_dtype=torch.float32,
                          head_dtype=torch.float32)
    model.set_attn_implementation("sdpa")
    apply_replacement(model, target_modules=resolve_replacement_target_modules(model, "all"),
                      init="pretrained")
    return model.eval(), processor


# ------------------------------------------------------------- 2. prompt-only forward
@torch.no_grad()
def prompt_only_forward(model, processor) -> None:
    from transformers.cache_utils import DynamicCache
    pix, grid = images_of("uux_ttxh")
    ev_id = model.special_token_id["event_start"]
    sd = StaticDataQwen3VL.gen_static_inputs(
        processor=processor, special_tokens_id={"event_start": ev_id}, event_length=5,
        vector_embd_config=model.exp_config.vector_embedding_config, proc_id=5,
        type_idx=[1, 2, 3, 4, 5], user_prompt="u u~ > t t~ h", strip_last_event_token=False,
        image=pix, image_grid=grid)
    P = int(sd["event_start_pos_1"][0]) + 1                 # prompt + <|event_start|>, as the cache cut
    kw = model.build_prefix_kwargs(sd, P)
    cache = DynamicCache()
    out = model(**kw, past_key_values=cache, use_cache=True, return_dict=True)
    n_layers = len(model.language_model.layers)
    check(out["prediction"] is None and len(cache.layers) == n_layers
          and cache.layers[0].keys.shape[2] == P,
          f"prompt-only forward with images fills the KV cache ({P} tokens, {len(cache.layers)} "
          f"layers), no prediction")


# ------------------------------------------------------------- 3. adapter trains
def adapter_trains(model) -> None:
    from src.experiments.amplitude.experiment import register_amplitude_modules
    register_amplitude_modules()                  # as the amplitude experiment does when a run starts
    from src.utils.helpers import _EMBEDDING_NAME_TAGS, create_optimizer_groups, upstream_trainable_modules
    model.freeze_backbone(keep_replacement_trainable=True, keep_custom_embeddings_trainable=True)
    names = [n for n, _ in model.named_parameters() if n.startswith("particle_adapter.")]
    params = [p for n, p in model.named_parameters() if n.startswith("particle_adapter.")]
    cls = upstream_trainable_modules(model)
    in_opt = {id(p) for g in create_optimizer_groups(model, lr=5e-5, weight_decay=0.005) for p in g["params"]}
    embedding_group = all(any(tag in n for tag in _EMBEDDING_NAME_TAGS) for n in names)
    check(bool(params) and all(p.requires_grad for p in params) and "particle_adapter" in cls["custom"]
          and all(id(p) in in_opt for p in params) and embedding_group,
          f"adapter trainable after Qwen3-VL freeze_backbone ({len(params)} tensors), in the optimizer "
          f"(embedding group: {embedding_group})")


def main() -> None:
    from transformers.utils import logging as hl
    hl.set_verbosity_error()
    test_static_shape_attention()
    print("== 2. prompt-only forward with images", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        model, processor = build_amplitude_model(tmp, "last", True, False)
    prompt_only_forward(model, processor)
    del model
    gc.collect()
    print("== 3. particle adapter after Qwen3-VL's freeze_backbone", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        model, _ = build_amplitude_model(tmp, "sum", True, True)
    adapter_trains(model)
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
