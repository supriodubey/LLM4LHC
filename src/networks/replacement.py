"""Replacement modules: the JetLLM backbone adaptation mechanism.

At the sequence positions where ``physics_position_mask`` is ``True``
(the "physics" positions — momenta, prediction, special structural
tokens), the wrapped module runs as a fully trainable parallel copy; at
every other position the frozen original runs unchanged. The mechanism
is not restricted to ``nn.Linear`` — norms (LayerNorm, RMSNorm) are also
supported. There is no low-rank delta; the trained copy is the full
parameterization of the underlying module shape.

Forward routing is gather-scatter:

    out[prefix_indices] = frozen(x[prefix_indices])
    out[physics_indices] = trained(x[physics_indices])

Both index tensors are precomputed in the data collator from the boolean
``physics_position_mask`` — so the model forward never calls
``.nonzero()`` and never moves data between host and device.

Position routing is installed via a side-channel:
``set_replacement_indices(model, physics_indices, prefix_indices)`` walks
every :class:`ReplacementWrapper` in the model and writes both
attributes; the call site clears them in a ``finally`` block at the end
of every forward.
"""

from __future__ import annotations

import copy
import re
from typing import Iterable

import torch
from torch import nn


# Match decoder-layer indices in qualified parameter names like
# "model.layers.12.self_attn.q_proj" or "language_model.layers.7.mlp.up_proj".
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def _resolve_layer_index(qualified_name: str) -> int | None:
    """Parse the decoder layer index from a qualified parameter name.

    Returns ``None`` if the name does not contain a ``layers.<n>.`` segment
    (e.g. for the global ``embed_tokens`` or the post-backbone norm).
    """
    m = _LAYER_INDEX_RE.search(qualified_name)
    return int(m.group(1)) if m else None


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    """``setattr`` along a dotted path: ``a.b.c`` → ``root.a.b.c = new_module``."""
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)

# Class-name-based norm-type detection. Norm classes live in different
# HF submodules per backbone family (Qwen2RMSNorm, Qwen3VLRMSNorm,
# LlamaRMSNorm, ...) and we don't want to import them all here. The
# wrapper's correctness only depends on shape preservation (``out_dim
# == in_dim``); that's the property we enforce, not subclass identity.
_NORM_CLASS_NAME_SUFFIXES = ("LayerNorm", "RMSNorm")


def _is_norm_module(m: nn.Module) -> bool:
    """``True`` iff *m* is a recognised norm module by class-name suffix."""
    return any(type(m).__name__.endswith(s) for s in _NORM_CLASS_NAME_SUFFIXES)


_ROUTING_KINDS = ("flat", "per_head")


class ReplacementWrapper(nn.Module):
    """Position-routed full-rank parallel copy of an underlying module.

    Holds two siblings:

    * ``self.frozen`` — the original module, ``requires_grad_(False)``.
      Runs at every position not in ``_physics_indices``.
    * ``self.trained`` — a parallel copy with the same shape and dtype.
      Runs at the positions in ``_physics_indices``.

    Forward routing requires both ``_physics_indices`` and
    ``_prefix_indices`` to be installed via
    :func:`set_replacement_indices` before the call. When neither is
    installed (``None``) or no physics positions exist, the wrapper
    falls through to ``self.frozen(x)``. When both are installed, the
    forward partitions the position dim and runs each sub-module
    exactly on its share of rows — no redundant compute.

    Two routing kinds are supported, picked once at construction:

    * ``routing_kind="flat"`` — input shape ``(..., in_dim)``; every
      leading axis is treated as a position. Used for ``nn.Linear`` and
      the per-decoder-layer norms (input_layernorm,
      post_attention_layernorm) whose input is ``(B, S, hidden)``.

    * ``routing_kind="per_head"`` — input shape ``(B, S, H, D)``; only
      the first two axes are positions, ``H`` is an extra leading dim
      that is held constant under routing (every head of a position
      goes to the same branch). Used for Qwen3-style ``q_norm`` /
      ``k_norm`` whose RMSNorm weight has shape ``(D,)`` and applies
      identically across heads. The per-head wrapper preserves the
      mathematical per-token semantics by keeping ``(H, D)`` together
      as the feature axis under gather/scatter on dim 0.

    All shape/kind decisions are made at ``__init__`` time:

    * ``self._out_dim`` is precomputed (``out_features`` for Linear,
      else preserved from input).
    * ``self._forward_impl`` is bound to the specialized method.

    The forward path itself does no class-name dispatch, no
    ``x.numel()`` divide, and no per-call partition validation — those
    invariants are established at install time
    (:func:`install_position_routing_from_mask`) and at apply time
    (:func:`apply_replacement`).
    """

    def __init__(
        self,
        base: nn.Module,
        *,
        init: str = "fresh",
        routing_kind: str = "flat",
    ):
        super().__init__()
        if not (isinstance(base, nn.Linear) or _is_norm_module(base)):
            raise TypeError(
                f"ReplacementWrapper expects nn.Linear or a norm module "
                f"(class name ending in {_NORM_CLASS_NAME_SUFFIXES}); "
                f"got {type(base).__name__}"
            )
        if init not in ("fresh", "pretrained"):
            raise ValueError(
                f"ReplacementWrapper init must be 'fresh' or 'pretrained', got {init!r}"
            )
        if routing_kind not in _ROUTING_KINDS:
            raise ValueError(
                f"ReplacementWrapper routing_kind must be one of "
                f"{_ROUTING_KINDS}, got {routing_kind!r}"
            )
        if routing_kind == "per_head" and isinstance(base, nn.Linear):
            raise TypeError(
                "routing_kind='per_head' is for per-head norms (q_norm, k_norm); "
                "nn.Linear leaves use routing_kind='flat'."
            )

        self.frozen = base
        for p in self.frozen.parameters():
            p.requires_grad = False

        # Deep-copy gives us an independently parameterised module of
        # identical shape. For ``init='pretrained'`` we keep the copy.
        # For ``init='fresh'`` the per-backbone hook
        # (``_init_replacement_module``) reinitialises in-place after
        # construction; this happens in :func:`apply_replacement`,
        # which has the model handle that owns the init hook.
        self.trained = copy.deepcopy(base)
        for p in self.trained.parameters():
            p.requires_grad = True

        self.init_mode = init
        self._routing = routing_kind
        self._wrapped_kind = (
            "Linear" if isinstance(base, nn.Linear) else type(base).__name__
        )

        # Cached at init: CONCRETE in/out channel counts read from the
        # wrapped module's parameters. The forward MUST NOT read these
        # off ``x.shape`` — under ``torch.compile(dynamic=True)`` that
        # produces fresh symbolic dims, and Inductor's downstream shape
        # analysis (reshape compatibility, vectorisation) tries to relate
        # those symbols to constants like 896 (hidden) / 128 (kv-dim) via
        # divmod chains like ``s_a // (s_a // s_b)``. At 216 wrappers
        # that compounds into a SymPy hang during Inductor codegen.
        # Caching here keeps the wrapper's reshape signatures
        # ``reshape(B*S, 896_concrete)`` instead of
        # ``reshape(B*S, sym_in_dim)``.
        if isinstance(base, nn.Linear):
            self._in_features: int = int(base.in_features)
            self._out_features: int = int(base.out_features)
        elif hasattr(base, "normalized_shape"):
            # nn.LayerNorm-style: normalized_shape is a tuple of ints.
            d = int(base.normalized_shape[-1])
            self._in_features = d
            self._out_features = d
        elif getattr(base, "weight", None) is not None:
            # RMSNorm-style: ``weight`` is a 1D parameter of length C.
            d = int(base.weight.shape[-1])
            self._in_features = d
            self._out_features = d
        else:
            raise TypeError(
                f"ReplacementWrapper cannot determine the channel dim of "
                f"{type(base).__name__}: expected nn.Linear or a norm with "
                "``normalized_shape`` / ``weight``."
            )

        # Hot-path fast bool. When ``True`` the wrapper short-circuits
        # to ``self.trained(x)`` — no per-token routing, no
        # ``index_select`` / ``index_copy``, no mask blend; just a
        # single Linear / norm call that Inductor can compile and fuse
        # like any regular op. The trainer flips this once per batch
        # from the precomputed ``physics_position_mask.all()`` check. In
        # suffix-only training (``prefix_kv_cache: true``) the mask is
        # structurally all-True and this branch is always taken.
        self._all_physics: bool = False

        # Per-token routing tensors, consulted only when ``_all_physics``
        # is False. Together they partition the position dim:
        # ``phys.numel() + pref.numel() == B * S``. Both ``None`` means
        # "no routing installed" → behave as the bare frozen module
        # (sample-time prefix-KV-cache build, or any non-replacement
        # phase). When both are tensors the wrapper does gather-scatter
        # routing via ``_forward_impl``.
        self._physics_indices: torch.Tensor | None = None
        self._prefix_indices: torch.Tensor | None = None

        # Bind the specialized routing impl once.
        self._forward_impl = (
            self._forward_per_head if routing_kind == "per_head" else self._forward_flat
        )

    def extra_repr(self) -> str:
        if isinstance(self.frozen, nn.Linear):
            return (
                f"in_features={self.frozen.in_features}, "
                f"out_features={self.frozen.out_features}, "
                f"wrapped={self._wrapped_kind}, init={self.init_mode}, "
                f"routing={self._routing}"
            )
        return (
            f"wrapped={self._wrapped_kind}, init={self.init_mode}, "
            f"routing={self._routing}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Dispatch on the precomputed ``_all_physics`` bool first; only
        consult the per-token indices on the slow path.

        * ``self._all_physics is True`` — every position in the current
          forward is a physics position. Just run
          ``self.trained(x)``. The compiled graph contains exactly one
          Linear / norm call per wrapper — no ``index_select`` /
          ``index_copy``, no symbolic-shape work for Inductor. This is
          the hot path in suffix-only training
          (``prefix_kv_cache: true``).
        * Else if both routing indices are ``None`` — no routing
          installed. Behave as the bare frozen module. Used at
          sample-time prefix-KV-cache build, or in any phase where
          replacement is not active.
        * Else — mixed batch: gather-scatter routing via
          ``_forward_impl``. Each branch runs only on its share of
          positions (1× total compute), but the
          ``reshape → index_select → … → index_copy → view`` chain
          generates many symbolic dims under
          ``torch.compile(dynamic=True)``. Currently only exercised
          off the compiled hot path (sample / non-cached eval), so the
          extra symbolic dims do not affect the compiled training path.
        """
        if self._all_physics:
            return self.trained(x)
        phys = self._physics_indices
        pref = self._prefix_indices
        if phys is None and pref is None:
            return self.frozen(x)
        return self._forward_impl(x, phys, pref)

    def _forward_flat(
        self,
        x: torch.Tensor,
        phys: torch.Tensor,
        pref: torch.Tensor,
    ) -> torch.Tensor:
        """Route over the flattened ``(B, S)`` axis. Input: ``(B, S, in_dim)``.

        All channel dims (``in_dim``, ``out_dim``) come from the cached
        concrete ``_in_features`` / ``_out_features`` set at ``__init__``,
        NOT from ``x.shape``. Reading them off ``x.shape`` under
        ``torch.compile(dynamic=True)`` would produce fresh symbolic
        dims that Inductor then has to relate to the actual constants
        via divmod chains during downstream shape analysis — at 216
        wrappers this compounded into a SymPy hang during Inductor
        codegen for the joint backward graph.
        """
        # No ``.numel() > 0`` guards: empty index ⇒ 0-row select / linear /
        # norm / index_copy are all no-ops, and the guards would force
        # ``torch.compile(dynamic=True)`` to specialize per shape.
        B = x.shape[0]
        S = x.shape[1]
        in_dim = self._in_features      # concrete int
        out_dim = self._out_features    # concrete int
        x_flat = x.reshape(B * S, in_dim)
        out = x.new_empty(B * S, out_dim)
        out.index_copy_(0, pref, self.frozen(x_flat.index_select(0, pref)))
        out.index_copy_(0, phys, self.trained(x_flat.index_select(0, phys)))
        return out.view(B, S, out_dim)

    def _forward_per_head(
        self,
        x: torch.Tensor,
        phys: torch.Tensor,
        pref: torch.Tensor,
    ) -> torch.Tensor:
        """Route over the position dim only; keep ``(H, D)`` as feature.

        Input shape is ``(B, S, H, D)``. Collapsing the first two dims
        gives ``(B*S, H, D)``; gather/scatter on dim 0 partitions by
        position. The frozen / trained branches receive
        ``(n_pref, H, D)`` and ``(n_phys, H, D)`` — RMSNorm with weight
        ``(D,)`` handles the extra ``H`` dim natively because it
        normalises only the last dim.
        """
        # No ``.numel() > 0`` guards: see _forward_flat for the rationale.
        B, S, H, D = x.shape
        x_flat = x.reshape(B * S, H, D)
        out = x.new_empty(B * S, H, D)
        out.index_copy_(0, pref, self.frozen(x_flat.index_select(0, pref)))
        out.index_copy_(0, phys, self.trained(x_flat.index_select(0, phys)))
        return out.view(B, S, H, D)


# ---------------------------------------------------------------------------
# Iteration / introspection
# ---------------------------------------------------------------------------

def iter_replacement_modules(model: nn.Module) -> Iterable[ReplacementWrapper]:
    """Yield every :class:`ReplacementWrapper` instance in *model*."""
    for m in model.modules():
        if isinstance(m, ReplacementWrapper):
            yield m


def has_replacement(model: nn.Module) -> bool:
    """``True`` iff *model* contains at least one :class:`ReplacementWrapper`."""
    return any(True for _ in iter_replacement_modules(model))


def count_replacement_params(model: nn.Module) -> int:
    """Total trainable parameter count across every replacement copy."""
    n = 0
    for m in iter_replacement_modules(model):
        for p in m.trained.parameters():
            n += p.numel()
    return n


def collect_replacement_meta(model: nn.Module) -> dict | None:
    """Collect per-module metadata for every replacement wrapper.

    Returns ``{module_qualname: {"init": str, "wrapped_kind": str,
    "routing": str}}`` or ``None`` if the model has no replacement
    wrappers. Stored in checkpoints alongside the model state so the
    load path can reconstruct the wrapped module structure (calling
    :func:`apply_replacement_from_meta`) before ``load_state_dict``
    runs. The ``routing`` field round-trips the wrapper's per-token vs.
    per-head routing kind.
    """
    out: dict[str, dict] = {}
    for name, m in model.named_modules():
        if isinstance(m, ReplacementWrapper):
            out[name] = {
                "init": m.init_mode,
                "wrapped_kind": m._wrapped_kind,
                "routing": m._routing,
            }
    return out or None


def set_replacement_indices(
    model: nn.Module,
    physics_indices: torch.Tensor | None,
    prefix_indices: torch.Tensor | None,
) -> None:
    """Broadcast the routing indices to every wrapper in *model*.

    Pass ``physics_indices=None, prefix_indices=None`` to clear (call
    this in a ``finally`` block at the end of forward to avoid leaking
    state across calls under ``torch.compile`` or DDP).
    """
    for m in iter_replacement_modules(model):
        m._physics_indices = physics_indices
        m._prefix_indices = prefix_indices


def set_replacement_all_physics(model: nn.Module, all_physics: bool) -> None:
    """Set the ``_all_physics`` fast-path bool on every wrapper.

    When ``True``, each wrapper's forward short-circuits to
    ``self.trained(x)`` — a single Linear / norm call with no routing
    overhead, fully visible to Inductor. The trainer flips this once
    per batch from the ``physics_position_mask.all().item()`` check. In
    suffix-only training (``prefix_kv_cache: true``) the mask is
    structurally all-True and this is always ``True``.
    """
    for m in iter_replacement_modules(model):
        m._all_physics = bool(all_physics)


def freeze_replacement(model: nn.Module) -> None:
    """Freeze every replacement copy's trainable params."""
    for m in iter_replacement_modules(model):
        for p in m.trained.parameters():
            p.requires_grad = False


def unfreeze_replacement(model: nn.Module) -> None:
    """Unfreeze every replacement copy's trainable params."""
    for m in iter_replacement_modules(model):
        for p in m.trained.parameters():
            p.requires_grad = True


def install_position_routing_from_mask(
    model: nn.Module,
    mask: torch.Tensor,
    *,
    expected_shape: tuple[int, int] | None = None,
) -> None:
    """Install replacement routing on *model* from a single mask.

    *mask* is the boolean ``physics_position_mask`` produced by
    ``gen_static_data`` and packed by the collate. Shape may be ``(N,)``,
    ``(B, S)``, or ``(B, S, 1)``; it is flattened for the position probe.
    *expected_shape* is an optional ``(B, S)``; when given, the mask is
    reshaped to it first, which also asserts it has ``B * S`` elements.

    The structurally-uniform-mask cases are detected and the
    ``_all_physics`` fast-path bool is flipped via
    :func:`set_replacement_all_physics` so the wrapper compiles to a
    single ``self.trained(x)`` (all-physics) or short-circuits to
    ``self.frozen(x)`` (all-prefix), without the ``index_select`` /
    ``index_copy`` overhead. Otherwise (truly mixed mask) per-token
    routing indices are derived and pushed via
    :func:`set_replacement_indices`.

    Detecting the uniform-mask cases here matters for evaluation /
    sampling / prefix-KV-cache build, which all go through this helper
    (not the trainer's batch install path). One ``.all().item()`` sync
    per call is cheap and unlocks the same Inductor-friendly compile
    graph the trainer enjoys for the hot path.

    The companion :func:`clear_position_routing` reverts it.
    """
    if not has_replacement(model):
        return

    if expected_shape is not None:
        mask = mask.reshape(*expected_shape)
    flat = mask.reshape(-1)
    device = flat.device
    bool_flat = flat.to(dtype=torch.bool)
    # Uniform-mask detection — same single ``.item()`` sync the trainer's
    # batch install does. Skip the ``not all_physics`` short circuit on
    # the all-prefix probe so we always run at most one extra reduction.
    all_physics = bool(bool_flat.all().item())
    all_prefix = (not all_physics) and bool((~bool_flat).all().item())

    if all_physics:
        # Fast path: wrapper short-circuits to ``self.trained(x)``.
        set_replacement_all_physics(model, True)
        set_replacement_indices(model, None, None)
    elif all_prefix:
        # Fast path: wrapper short-circuits to ``self.frozen(x)`` via the
        # ``phys is None and pref is None`` fall-through.
        set_replacement_all_physics(model, False)
        set_replacement_indices(model, None, None)
    else:
        phys = bool_flat.nonzero(as_tuple=True)[0].to(device=device, dtype=torch.long)
        pref = (~bool_flat).nonzero(as_tuple=True)[0].to(device=device, dtype=torch.long)
        # Position-partition invariant: every position is exactly one of
        # physics or prefix. The wrapper's forward trusts this so it can
        # drop the per-call partition check.
        if phys.numel() + pref.numel() != flat.numel():
            raise RuntimeError(
                "install_position_routing_from_mask: physics_indices + "
                f"prefix_indices ({phys.numel()} + {pref.numel()}) do not "
                f"partition the position dim ({flat.numel()}). The mask "
                "must be a clean boolean partition."
            )
        set_replacement_all_physics(model, False)
        set_replacement_indices(model, phys, pref)


def clear_position_routing(model: nn.Module) -> None:
    """Clear any installed replacement routing state on *model*."""
    if has_replacement(model):
        set_replacement_all_physics(model, False)
        set_replacement_indices(model, None, None)


def resolve_replacement_mask_mode(model: nn.Module) -> str | None:
    """Return ``model._replacement_mask_mode``, raising if unset while needed.

    The mode is the model's record of how replacement routing was
    trained: ``"physics_only"`` means the trained copies fire only at
    physics positions (the precomputed ``physics_position_mask``);
    ``"all"`` means they fire at every position. Every read site that
    consumes the mode to decide forward-time behavior
    (``Trainer._install_replacement_routing``, the test-MSE eval forward,
    the checkpoint save) must call this helper rather than
    ``getattr(model, "_replacement_mask_mode", "all")``.

    Contract:

    * Returns the attribute value when set (a ``str``).
    * Returns ``None`` when the attribute is missing or ``None`` *and* no
      replacement modules are installed — there is genuinely no routing
      to configure, so callers can short-circuit.
    * Raises ``RuntimeError`` when the attribute is missing or ``None``
      while ``has_replacement(model)``. The mode is set by
      :meth:`Trainer.run_phase` when a replacement phase starts; a
      missing value here means a forward would silently fall back to
      ``"all"`` semantics, diverging from the trained regime.

    Does not validate the string value — call sites do their own
    ``mode == "physics_only"`` / membership checks.
    """
    mode = getattr(model, "_replacement_mask_mode", None)
    if mode is not None:
        return mode
    if has_replacement(model):
        raise RuntimeError(
            "_replacement_mask_mode is not set on the model, but "
            "replacement modules are installed. The mode must be set "
            "explicitly before any forward / save reads it (set by "
            "Trainer.run_phase when a replacement phase starts). A read "
            "here means a forward would silently fall back to 'all' "
            "semantics, diverging from the trained regime."
        )
    return None


def freeze_replacement_frozen_branch(model: nn.Module) -> None:
    """Re-pin every wrapper's ``frozen`` submodule to ``requires_grad=False``.

    Called by :meth:`unfreeze_backbone` so the gather-scatter routing
    stays semantically meaningful after a full unfreeze (otherwise both
    the frozen and trained branches would receive gradients
    independently and drift apart with no shared anchor).
    """
    for m in iter_replacement_modules(model):
        for p in m.frozen.parameters():
            p.requires_grad = False


# ---------------------------------------------------------------------------
# Preset resolution
# ---------------------------------------------------------------------------

def resolve_replacement_target_modules(
    model: nn.Module,
    spec: "str | list[str] | tuple[str, ...]",
) -> tuple[str, ...]:
    """Resolve a ``replacement_modules_targets`` spec to a tuple of leaf names.

    Accepts either an explicit list/tuple of leaf names or a preset name
    looked up in ``type(model).REPLACEMENT_TARGET_PRESETS`` (per
    the per-backbone implementation rule — every backbone declares
    its own preset map because the available leaf names differ per
    family). Unknown preset names raise with the valid list.

    The string ``"none"`` resolves to an empty tuple regardless of the
    backbone — a convenience for "replacement off".
    """
    if isinstance(spec, (list, tuple)):
        return tuple(spec)
    if not isinstance(spec, str):
        raise TypeError(
            f"replacement_modules_targets must be a list/tuple of leaf names "
            f"or a preset name (str); got {type(spec).__name__}"
        )
    if spec == "none":
        return ()
    cls = type(model)
    presets = getattr(cls, "REPLACEMENT_TARGET_PRESETS", None)
    if presets is None:
        raise AttributeError(
            f"{cls.__name__} does not declare REPLACEMENT_TARGET_PRESETS; cannot resolve "
            f"preset name '{spec}'. Either pass an explicit list, or add a "
            f"REPLACEMENT_TARGET_PRESETS class attribute to this backbone "
            f"(see the per-backbone implementation rule)."
        )
    if spec not in presets:
        raise ValueError(
            f"Unknown replacement preset '{spec}' for {cls.__name__}. "
            f"Valid presets: {sorted(presets)}."
        )
    return tuple(presets[spec])


# ---------------------------------------------------------------------------
# Injection
# ---------------------------------------------------------------------------

# Imported lazily inside apply_replacement to avoid a static circular
# import (``src/utils/helpers.py`` imports nothing from networks today,
# but the upstream-module list naturally lives next to the trainability
# helpers).
def _upstream_module_top_names() -> tuple[str, ...]:
    from src.utils.helpers import _CUSTOM_UPSTREAM_MODULES
    # ``embed_tokens`` is structurally upstream too — explicitly forbid
    # replacement on it so a future preset cannot accidentally reach it.
    return tuple(_CUSTOM_UPSTREAM_MODULES) + ("embed_tokens",)


def apply_replacement(
    model: nn.Module,
    *,
    target_modules: tuple[str, ...],
    init: str = "fresh",
    layer_indices: list[int] | None = None,
) -> list[str]:
    """Wrap target leaves with :class:`ReplacementWrapper` in-place.

    Walks ``model.named_modules`` and, for every module whose leaf name
    is in ``target_modules`` and whose decoder layer index is in
    ``layer_indices`` (or any layer when ``layer_indices is None``),
    swaps the original module for a :class:`ReplacementWrapper`. Only
    ``nn.Linear`` and norm modules are accepted — other types raise
    with the accepted set.

    Idempotent: leaves that are already :class:`ReplacementWrapper` are
    skipped.

    For ``init='fresh'``, the trained copy is reinitialised after
    construction by calling ``model._init_replacement_module(trained)``
    (a per-backbone hook on each ``EventGenerator`` subclass). For
    ``init='pretrained'``, the copy keeps the deep-copied original
    weights.

    Returns the list of qualified names of every replaced module.
    """
    if init not in ("fresh", "pretrained"):
        raise ValueError(f"init must be 'fresh' or 'pretrained', got {init!r}")
    target_set = set(target_modules)
    if not target_set:
        return []
    layer_set = set(layer_indices) if layer_indices is not None else None
    upstream_top = _upstream_module_top_names()
    # Per-backbone declaration of which leaves take per-head input
    # (``(B, S, num_heads, head_dim)``) instead of the standard
    # per-token ``(B, S, hidden)``. Read once here; the wrapper itself
    # never sees the leaf name.
    per_head_set = set(getattr(type(model), "REPLACEMENT_PER_HEAD_LEAVES", ()))

    candidates: list[tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if isinstance(module, ReplacementWrapper):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in target_set:
            continue
        # Refuse upstream-module collisions: the safe-prefix-len
        # invariant assumes upstream modules' first-touch positions
        # bound the cache cut. Replacing them inside-the-graph would
        # invalidate that analysis.
        top = name.split(".", 1)[0]
        if top in upstream_top:
            raise RuntimeError(
                f"replacement_modules target '{leaf}' resolves to an upstream "
                f"module ('{name}', top='{top}'); upstream replacement is "
                "forbidden because it would invalidate the prefix-KV "
                "safe_prefix_len analysis. Allowed top-level scopes are the "
                "transformer body (e.g. 'model', 'language_model')."
            )
        if not (isinstance(module, nn.Linear) or _is_norm_module(module)):
            raise TypeError(
                f"replacement target '{name}' is a {type(module).__name__}; "
                f"only nn.Linear and norm modules (class name ending in "
                f"{_NORM_CLASS_NAME_SUFFIXES}) are supported."
            )
        li = _resolve_layer_index(name)
        if layer_set is not None and (li is None or li not in layer_set):
            continue
        candidates.append((name, module))

    init_hook = getattr(model, "_init_replacement_module", None)
    if init == "fresh" and init_hook is None:
        raise AttributeError(
            f"{type(model).__name__} does not implement "
            "_init_replacement_module(self, module); cannot apply "
            "replacement_modules with init='fresh'. Add the per-backbone "
            "hook (see the per-backbone implementation rule)."
        )

    replaced: list[str] = []
    for name, base in candidates:
        leaf = name.rsplit(".", 1)[-1]
        routing_kind = "per_head" if leaf in per_head_set else "flat"
        wrapper = ReplacementWrapper(base, init=init, routing_kind=routing_kind)
        if init == "fresh":
            init_hook(wrapper.trained)
            # _init_weights does not enforce requires_grad; the wrapper
            # constructor already set trained.* trainable, but a backbone
            # init that touches requires_grad would reset it. Re-pin.
            for p in wrapper.trained.parameters():
                p.requires_grad = True
        _set_submodule(model, name, wrapper)
        replaced.append(name)
    return replaced


def apply_replacement_from_meta(model: nn.Module, meta: dict) -> list[str]:
    """Wrap leaves identified in *meta* with :class:`ReplacementWrapper`.

    Used by checkpoint-load paths that need the wrapper structure in
    place *before* ``load_state_dict`` (the saved state_dict keys go
    ``...frozen.weight`` / ``...trained.weight``, which a plain
    ``nn.Linear`` cannot accept). At load time the ``init`` mode is
    informational — the saved state_dict overwrites ``trained.*``
    regardless — so we always use ``init='pretrained'`` here to avoid
    invoking the per-backbone init hook (which the target model may not
    expose if it's a stripped-down build).

    The ``routing`` field in *meta* is restored when present (older
    checkpoints predate per-head routing and default to ``"flat"``).
    """
    replaced: list[str] = []
    for qual_name, info in meta.items():
        parts = qual_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf_attr = parts[-1]
        existing = getattr(parent, leaf_attr)
        if isinstance(existing, ReplacementWrapper):
            continue
        routing = str(info.get("routing", "flat"))
        if routing not in _ROUTING_KINDS:
            raise ValueError(
                f"replacement meta for '{qual_name}' has unknown routing "
                f"kind {routing!r}; expected one of {_ROUTING_KINDS}."
            )
        wrapper = ReplacementWrapper(
            existing, init="pretrained", routing_kind=routing
        )
        # Preserve the originally-recorded init mode for round-trip
        # (so a subsequent ``collect_replacement_meta`` reports it).
        recorded = str(info.get("init", "pretrained"))
        if recorded in ("fresh", "pretrained"):
            wrapper.init_mode = recorded
        setattr(parent, leaf_attr, wrapper)
        replaced.append(qual_name)
    return replaced
