"""
General helper functions for the JetLLM training pipeline.

Contains utilities for:
- Freezing / unfreezing model parameters (used during fine-tuning strategies).
- Building per-component optimizer parameter groups (head / embedding / backbone)
  with separate learning rates and weight decay.
- Resolving multi-phase training schedules.
- Resolving evaluation output directories from the Hydra config.
"""

from __future__ import annotations

import torch
import numpy as np

from pathlib import Path
from typing import Any

from omegaconf import OmegaConf


# ---------------------------------------------------------------------------
# Parameter freezing
# ---------------------------------------------------------------------------

def freeze_llm_embedding(model):
    """Freeze the pretrained text token embedding table of the LLM backbone.

    Used so the pretrained word-embedding table is never updated during
    training. The ``momentum_embedding`` module is a standalone linear
    projection and is *not* affected.
    """
    model.embed_tokens.requires_grad_(False)


# Names of the outer-model-resident custom embedding modules that feed
# ``inputs_embeds`` upstream of the pred-pos extraction. Kept as a single
# tuple so the trainability helpers and every EventGenerator's
# ``freeze_backbone`` agree on exactly which modules count as "custom
# upstream" (i.e. have a knowable first-touch position).
_CUSTOM_UPSTREAM_MODULES = (
    "momentum_embedding",
    "process_embedding",
    "type_embedding",
    "special_token_embds",
    "mass_adapter",
    "diagram_encoder",
)


def _any_upstream_param_trainable(model) -> bool:
    """Return True iff any parameter upstream of the pred-pos extraction
    still requires a gradient.

    "Upstream" means every parameter that is NOT in the downstream
    allowlist reported by ``model._downstream_modules()``. The downstream
    set is the CFM head, the backbone-to-head projection, and the
    post-backbone LayerNorm — everything whose outputs flow only from
    ``hidden_states`` after the pred-pos slice. Every EventGenerator
    subclass implements ``_downstream_modules()`` because the attribute
    paths differ per backbone (e.g. ``self.norm`` vs
    ``self.language_model.norm``).

    Replacement-module trained copies count as upstream here: they live
    in the decoder body, so when they are trainable the ``.detach()`` at
    the extraction boundary in ``modeling.forward`` MUST NOT fire,
    otherwise their gradients would be silently blocked. That is exactly
    the condition this flag gates.
    """
    downstream_ids: set[int] = set()
    for mod in model._downstream_modules():
        for p in mod.parameters():
            downstream_ids.add(id(p))
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in downstream_ids:
            continue
        return True
    return False


# Custom upstream module -> the `_pos_1` static_data key(s) whose values mark
# where that module writes into ``inputs_embeds``. Used by
# :func:`upstream_trainable_modules` to report, for each trainable upstream
# module, which position tensor determines its ``first_touch`` (the earliest
# sequence position at which its output contributes). The prefix-KV-cache
# safe cut is ``min(first_touch(M) for M trainable upstream)``.
#
# ``special_token_embds`` maps to ``None`` because the key set is dynamic —
# one pair per entry in the experiment's ``special_tokens_id`` dict. The
# caller resolves those keys against the actual static_data.
_UPSTREAM_MODULE_TO_POS_KEY: dict[str, str | None] = {
    "momentum_embedding": "momenta_pos_1",
    "process_embedding": "proc_pos_1",
    "mass_adapter": "proc_pos_1",
    # diagram_encoder: pooled mode injects at proc_pos_1; per_diagram mode
    # injects at diag_pos_1 (which sits before event_start_pos by prompt
    # layout). The consumer (:func:`...data.BaseData.get_prefix_lengths_per_process`)
    # picks the right key by reading ``model.diagram_encoder.mode``; the
    # ``proc_pos_1`` mapping here is the pooled-mode default.
    "diagram_encoder": "proc_pos_1",
    "type_embedding": "type_pos_1",
    "special_token_embds": None,
}


# Modules whose outputs are structurally excluded from the prefix-KV cache,
# regardless of whether their parameters are trainable. These show up in
# ``upstream_trainable_modules()["custom"]`` even when frozen, so the
# safe-prefix-len calculation always shortens to before their first_touch.
# The diagram_encoder sits here because the user wants diagram tokens
# recomputed every forward (defensive — accommodates trainability toggles
# across phases without invalidating the cache).
_FORCE_UNCACHED_UPSTREAM_MODULES: tuple[str, ...] = (
    "diagram_encoder",
)


def upstream_trainable_modules(model) -> dict[str, Any]:
    """Classify every trainable upstream parameter into two buckets.

    Returns a dict::

        {
            "custom":     list[str]   # e.g. ["mass_adapter", "process_embedding"]
            "force_zero": list[str]   # e.g. ["layers", "visual"]
        }

    where:

    - ``custom`` lists the subset of :data:`_CUSTOM_UPSTREAM_MODULES` that
      still carry ``requires_grad=True``. These have a knowable
      ``first_touch`` position (see :data:`_UPSTREAM_MODULE_TO_POS_KEY`)
      so the prefix-KV cut can shorten to accommodate them.
    - ``force_zero`` lists every other trainable upstream module, grouped
      by top-level attribute name as it appears in
      ``model.named_parameters()``. Any non-empty ``force_zero`` means
      the prefix cannot be cached at all — the caller
      (:meth:`src.experiments.data.BaseData.get_prefix_lengths_per_process`)
      raises with the offending names so the config is actionable.

    "Upstream" = any trainable parameter that is NOT in the downstream
    allowlist reported by ``model._downstream_modules()`` AND is not a
    replacement-module trained copy (``.trained.``). Replacement copies
    are excluded because their cache-validity is gated orthogonally by
    ``physics_position_mask='physics_only'`` — the trained copy only
    fires at physics (suffix) positions, so the prefix cache stays
    numerically exact regardless of its trainability. That guard fires in
    :meth:`src.experiments.experiment.BaseExperiment._setup_prefix_kv_cache_phase`.

    Safe-by-default: a future backbone with an uncatalogued trainable
    upstream module (e.g. ``audio_encoder``, ``vit_v2``, ...) lands in
    ``force_zero`` with its real attribute name. The loud refusal is the
    right behavior — better than a silently stale cache.
    """
    downstream_ids: set[int] = set()
    for mod in model._downstream_modules():
        for p in mod.parameters():
            downstream_ids.add(id(p))

    custom_set = set(_CUSTOM_UPSTREAM_MODULES)
    custom: list[str] = []
    force_zero: list[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if id(p) in downstream_ids:
            continue
        # Replacement-wrapper trainable params live under ``.trained.``
        # and are excluded because the wrapper only fires at physics
        # positions, so cache validity holds when every True position in
        # ``physics_position_mask`` is in the suffix (the existing
        # safe_prefix_len invariant covers this whenever
        # ``special_token_embds`` is trainable). The ``.frozen.`` siblings
        # are ``requires_grad=False`` and were already filtered above.
        if ".trained." in name:
            continue
        top = name.split(".", 1)[0]
        if top in custom_set:
            if top not in custom:
                custom.append(top)
        else:
            if top not in force_zero:
                force_zero.append(top)

    # Force-include modules that are present on the model but structurally
    # excluded from the cache, regardless of their parameter trainability.
    # diagram_encoder only counts under per_diagram mode — that is the only
    # mode where the diagram token occupies its own prompt slot (between
    # the user prompt and <|event_start|>); pooled mode co-locates at
    # proc_pos_* and falls back to the normal trainability check.
    for mod_name in _FORCE_UNCACHED_UPSTREAM_MODULES:
        if mod_name in custom:
            continue
        mod = getattr(model, mod_name, None)
        if mod is None:
            continue
        if mod_name == "diagram_encoder" and getattr(mod, "mode", None) != "per_diagram":
            continue
        custom.append(mod_name)
    return {"custom": custom, "force_zero": force_zero}


# ---------------------------------------------------------------------------
# Optimizer parameter groups
# ---------------------------------------------------------------------------

# Substring tags identifying which "component" a parameter belongs to.
# Match must be on the qualified name (model.named_parameters() output).
_HEAD_NAME_TAGS = ("head.", "cond_proj.")
_EMBEDDING_NAME_TAGS = (
    "momentum_embedding.",
    "process_embedding.",
    "type_embedding.",
    "special_token_embds.",
    "mass_adapter.",
    "diagram_encoder.",
)
# Replacement-module parameters live as ``...trained.weight`` /
# ``...trained.bias`` inside a :class:`ReplacementWrapper`. They are routed
# to a dedicated optimizer group with their own LR multiplier and weight
# decay (see :func:`create_optimizer_groups`).
_REPLACEMENT_NAME_TAGS = (".trained.",)


def create_optimizer_groups(
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float,
    head_lr_mult: float = 1.0,
    embedding_lr_mult: float = 1.0,
    replacement_lr_mult: float = 1.0,
    head_weight_decay: float | None = None,
    embedding_weight_decay: float | None = None,
    replacement_weight_decay: float | None = None,
    no_decay_keywords: tuple[str, ...] = ("bias", "norm"),
    no_decay_name_tags: tuple[str, ...] = (),
    logger=None,
) -> list[dict]:
    """Build AdamW-style parameter groups partitioned by component.

    Four components are recognised by name substring:

    * ``replacement`` — replacement-module trained copies (``...trained.*``
                      inside a :class:`ReplacementWrapper`). Routed first so
                      a copy inside an attention block ends up in the
                      replacement group, not in ``backbone``.
    * ``head``      — anything matching :data:`_HEAD_NAME_TAGS`
                      (the CFM head + the cond_proj projection layer).
    * ``embedding`` — the custom particle / process / type / special-token
                      embeddings (see :data:`_EMBEDDING_NAME_TAGS`).
    * ``backbone``  — everything else that still has ``requires_grad=True``
                      (transformer layers, ``norm``, ``rotary_emb``).

    Each component is then further split into a *decay* and *no-decay*
    sub-group based on whether the parameter name contains any of
    ``no_decay_keywords`` or any of ``no_decay_name_tags``. The default
    keyword list (`bias`, `norm`) is the standard transformer convention;
    ``no_decay_name_tags`` is additive and lets the config exempt
    specific modules (e.g. categorical embeddings) from weight decay
    without touching the keyword list.

    Per-component LR multipliers and per-component weight decay overrides
    let phase configs balance "train head harder" vs. "leave backbone
    alone" vs. "ramp the replacement copies" without rebuilding the
    optimizer manually.

    Frozen parameters (``requires_grad=False``) are silently dropped, so
    this function is safe to call after ``freeze_backbone`` for head-only
    phases.
    """
    groups: dict[str, dict[str, list]] = {
        "replacement": {"decay": [], "no_decay": [], "decay_names": [], "no_decay_names": []},
        "head":        {"decay": [], "no_decay": [], "decay_names": [], "no_decay_names": []},
        "embedding":   {"decay": [], "no_decay": [], "decay_names": [], "no_decay_names": []},
        "backbone":    {"decay": [], "no_decay": [], "decay_names": [], "no_decay_names": []},
    }

    lr_map = {
        "replacement": lr * float(replacement_lr_mult),
        "head":        lr * float(head_lr_mult),
        "embedding":   lr * float(embedding_lr_mult),
        "backbone":    lr,
    }
    wd_map = {
        "replacement": float(replacement_weight_decay) if replacement_weight_decay is not None else float(weight_decay),
        "head":        float(head_weight_decay) if head_weight_decay is not None else float(weight_decay),
        "embedding":   float(embedding_weight_decay) if embedding_weight_decay is not None else float(weight_decay),
        "backbone":    float(weight_decay),
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Order matters: a replacement copy inside ``layers.12.self_attn.q_proj``
        # would otherwise be routed to "backbone". Match replacement tags first.
        if any(tag in name for tag in _REPLACEMENT_NAME_TAGS):
            key = "replacement"
        elif any(tag in name for tag in _HEAD_NAME_TAGS):
            key = "head"
        elif any(tag in name for tag in _EMBEDDING_NAME_TAGS):
            key = "embedding"
        else:
            key = "backbone"

        is_no_decay = (
            any(kw in name for kw in no_decay_keywords)
            or any(tag in name for tag in no_decay_name_tags)
        )
        if is_no_decay:
            groups[key]["no_decay"].append(param)
            groups[key]["no_decay_names"].append(name)
        else:
            groups[key]["decay"].append(param)
            groups[key]["decay_names"].append(name)

    if logger is not None:
        for key, g in groups.items():
            n_wd = sum(p.numel() for p in g["decay"])
            n_nwd = sum(p.numel() for p in g["no_decay"])
            if n_wd == 0 and n_nwd == 0:
                continue
            logger.info(
                f"Optimizer group '{key}': lr={lr_map[key]:.2e}, wd={wd_map[key]:.1e}, "
                f"decay={n_wd:,} params, no_decay={n_nwd:,} params"
            )

    param_groups: list[dict] = []
    for key, g in groups.items():
        if g["decay"]:
            param_groups.append({
                "params": g["decay"],
                "weight_decay": wd_map[key],
                "lr": lr_map[key],
                "param_names": g["decay_names"],
            })
        if g["no_decay"]:
            param_groups.append({
                "params": g["no_decay"],
                "weight_decay": 0.0,
                "lr": lr_map[key],
                "param_names": g["no_decay_names"],
            })

    return param_groups


# ---------------------------------------------------------------------------
# Phase resolution
# ---------------------------------------------------------------------------

def _normalize_replacement_modules_targets(value):
    """Normalize ``replacement_modules_targets`` for phase resolution.

    Preset names stay as strings (resolved per-backbone at apply time via
    ``REPLACEMENT_TARGET_PRESETS``); explicit lists are materialised
    so ``list("norm_only")`` doesn't silently shred the preset name.
    """
    if isinstance(value, str):
        return value
    return list(value)


def _phase_global_defaults(train_cfg) -> dict[str, Any]:
    """Default values pulled from cfg.training that apply to *all* phases."""
    def g(key, default=None):
        return getattr(train_cfg, key, default)

    # Back-compat shim: old configs used ``validate_times_per_epoch`` to
    # control validation frequency. The new contract is
    # ``validate_every_n_epochs``. Synthesise it when missing so existing
    # configs keep working untouched.
    val_every = g("validate_every_n_epochs", None)
    if val_every is None:
        v_times = g("validate_times_per_epoch", 1) or 1
        val_every = max(1, int(round(1.0 / float(v_times))))
    val_every = int(val_every)

    head_wd = g("head_weight_decay", None)
    emb_wd = g("embedding_weight_decay", None)
    replacement_wd = g("replacement_weight_decay", None)
    return {
        "lr": float(train_cfg.lr),
        "optimizer": train_cfg.optimizer,
        "weight_decay": float(train_cfg.weight_decay),
        "betas": list(g("betas", [0.9, 0.999])),
        "eps": float(g("eps", 1e-8)),
        "head_lr_mult": float(g("head_lr_mult", 1.0)),
        "embedding_lr_mult": float(g("embedding_lr_mult", 1.0)),
        "replacement_lr_mult": float(g("replacement_lr_mult", 1.0)),
        "head_weight_decay": (float(head_wd) if head_wd is not None else None),
        "embedding_weight_decay": (float(emb_wd) if emb_wd is not None else None),
        "replacement_weight_decay": (float(replacement_wd) if replacement_wd is not None else None),
        "no_decay_name_tags": list(g("no_decay_name_tags", [
            "process_embedding.",
            "type_embedding.",
            "special_token_embds.",
        ])),
        # Full-rank replacement modules (the adaptation path). Preset-or-list
        # spec; applied to all decoder layers.
        "replacement_modules_targets": _normalize_replacement_modules_targets(
            g("replacement_modules_targets", "none")
        ),
        "replacement_modules_init": str(g("replacement_modules_init", "fresh")),
        "use_prefix_kv_cache": bool(g("use_prefix_kv_cache", False)),
        "prefix_cache_special_token": str(g("prefix_cache_special_token", "event_start")),
        "prefix_cache_drift_threshold": float(g("prefix_cache_drift_threshold", 1e-2)),
        "prefix_attention_mode": str(g("prefix_attention_mode", "hydragen_dq_triton")),
        "clip_grad_norm": g("clip_grad_norm", None),
        "gradient_accumulation_steps": int(g("gradient_accumulation_steps", 1)),
        "head_noise_repeats": int(g("head_noise_repeats", 1)),
        "full_noise_repeats": int(g("full_noise_repeats", 1)),
        "validate_every_n_epochs": val_every,
        "log_epoch_fraction": float(g("log_epoch_fraction", 0.1)),
        "tb_every_n_steps": int(g("tb_every_n_steps", 1)),
        "tb_flush_every_n_steps": int(g("tb_flush_every_n_steps", 200)),
        "scheduler": (str(train_cfg.scheduler) if train_cfg.scheduler else None),
        "warmup_frac": float(g("warmup_frac", 0.1)),
        "decay_frac": float(g("decay_frac", 0.1)),
        "onecycle_pct_start": float(g("onecycle_pct_start", 0.3)),
        "cosanneal_eta_min": float(g("cosanneal_eta_min", 0.0)),
        "reduceplateau_factor": float(g("reduceplateau_factor", 0.5)),
        "reduceplateau_patience": int(g("reduceplateau_patience", 10)),
        "es_patience": g("es_patience", None),
        "min_delta": float(g("min_delta", 0.0)),
        "load_best_model": True,
        "save_final": True,
    }


_HEAD_TYPE_DEFAULTS = {
    "es_patience": 5,
}
_FULL_TYPE_DEFAULTS: dict[str, Any] = {}
# A replacement phase is a frozen-backbone phase that trains full-rank
# replacement copies (plus the CFM head and custom embeddings). No extra
# type-level defaults beyond the global ones.
_REPLACEMENT_TYPE_DEFAULTS: dict[str, Any] = {}


def resolve_phases(experiment) -> list[dict]:
    """Resolve ``cfg.training.phases`` into a list of fully-merged phase dicts.

    The merge order (later overrides earlier) is::

        global defaults  ->  type defaults  ->  per-phase config

    where "type defaults" is :data:`_HEAD_TYPE_DEFAULTS` for head phases and
    :data:`_FULL_TYPE_DEFAULTS` for full phases.

    Back-compat:
    * If ``cfg.training.phases`` is unset/empty, a single ``full`` phase is
      synthesised from ``cfg.training.epochs`` so the legacy single-phase
      training path keeps working.
    * If ``cfg.training.validate_times_per_epoch`` is set but
      ``validate_every_n_epochs`` is not, the latter is derived as
      ``ceil(1 / validate_times_per_epoch)`` (only meaningful for the
      synthesised single-phase fallback).
    """
    train_cfg = experiment.cfg.training
    # Fail loud on removed keys (see the fail-loud config rule).
    _REMOVED_TRAINING_KEYS = {
        "log_every_n_steps": (
            "use 'log_epoch_fraction' (main-log progress cadence) and "
            "'tb_every_n_steps' / 'tb_flush_every_n_steps' (TensorBoard cadence) instead"
        ),
    }
    # The structured schema is not applied to the flat phase configs, so
    # resolve_phases is the only fail-loud boundary for these — it must catch
    # them both at the top level and inside each phase dict.
    for old, msg in _REMOVED_TRAINING_KEYS.items():
        if getattr(train_cfg, old, None) is not None or old in getattr(train_cfg, "__dict__", {}):
            raise ValueError(
                f"training.{old} was removed from the config schema — {msg}"
            )

    GLOBAL_DEFAULTS = _phase_global_defaults(train_cfg)

    raw_phases = getattr(train_cfg, "phases", None)
    if raw_phases is None:
        # Synthesised single-phase fallback (legacy single-phase training).
        epochs = int(train_cfg.epochs)
        single_phase = {"type": "full", "epochs": epochs}
        raw_phases = [single_phase]
    else:
        try:
            raw_phases = OmegaConf.to_container(raw_phases, resolve=True)
        except Exception:
            raw_phases = list(raw_phases)
        if not isinstance(raw_phases, list) or len(raw_phases) == 0:
            raise ValueError("cfg.training.phases must be a non-empty list")

    phases: list[dict] = []
    for p in raw_phases:
        if "type" not in p:
            raise ValueError(f"Phase config missing 'type' field: {p}")
        for old, msg in _REMOVED_TRAINING_KEYS.items():
            if old in p:
                raise ValueError(
                    f"Phase config sets removed key '{old}' (phase={p.get('type')!r}) — {msg}"
                )
        ptype = p["type"]
        if ptype == "head":
            type_defaults = _HEAD_TYPE_DEFAULTS
        elif ptype == "replacement":
            type_defaults = _REPLACEMENT_TYPE_DEFAULTS
        elif ptype == "full":
            type_defaults = _FULL_TYPE_DEFAULTS
        else:
            raise ValueError(
                f"Unknown training phase type {ptype!r} (phase={p}). "
                f"Valid types: ['head', 'full', 'replacement']."
            )
        merged = {**GLOBAL_DEFAULTS, **type_defaults, **p}
        mode = merged.get("prefix_attention_mode")
        if mode != "hydragen_dq_triton":
            raise ValueError(
                f"training.prefix_attention_mode={mode!r} (phase={ptype!r}) is not "
                f"supported. The public build ships only the 'hydragen_dq_triton' "
                f"split-attention kernel."
            )
        phases.append(merged)
    return phases


# ---------------------------------------------------------------------------
# Eval directory resolution (unchanged)
# ---------------------------------------------------------------------------

def get_eval_dir(cfg) -> str:
    """Return the evaluation output directory derived from the Hydra config.

    Behavior:
    - If ``cfg.eval_dir`` is empty, fall back to ``cfg.run_dir`` (in-place eval).
    - If ``cfg.eval_dir`` already contains ``exp_name`` or ``run_name``,
      return it as-is (already fully qualified).
    - Otherwise append ``exp_name/run_name`` so that evaluation artefacts
      mirror the training run folder structure.
    """

    eval_dir = getattr(cfg, "eval_dir", None)
    if eval_dir is None or str(eval_dir).strip() == "":
        return str(Path(cfg.run_dir).resolve())

    p = Path(eval_dir)
    run_name = getattr(cfg, "run_name", None)
    exp_name = getattr(cfg, "exp_name", None)

    parts = tuple(p.parts)
    if run_name and run_name in parts:
        return str(p.resolve(strict=False))
    if exp_name and exp_name in parts:
        return str(p.resolve(strict=False))

    if exp_name and run_name:
        return str((p / exp_name / run_name).resolve(strict=False))

    return str(p.resolve(strict=False))
