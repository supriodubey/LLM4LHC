"""
Training loop for the JetLLM framework.

This module implements the ``Trainer`` class, which handles:

    - Optimizer setup with per-component learning rates and weight decay
      (head / embedding / backbone groups, see :func:`create_optimizer_groups`).
    - Learning-rate scheduler setup (OneCycleLR, CosineAnnealing,
      ReduceLROnPlateau, WarmupStableDecay).
    - The training loop with periodic validation, early stopping, gradient
      clipping, prefetched batches, gradient accumulation, and TensorBoard
      logging.
    - Multi-phase training: ``train()`` resolves ``cfg.training.phases`` and
      runs each phase via :meth:`run_phase`. Phases can freeze the backbone
      (``type: head``) and reuse a cached backbone forward, or train the
      whole model (``type: full``). A single full phase is synthesised
      automatically when no phases are configured, so the legacy
      single-phase code path keeps working unchanged.
    - Cached head training: :meth:`build_backbone_cache` runs the frozen
      backbone over a loader once and stores the per-particle ``momentum_states``
      in CPU pinned memory. The model's ``momentum_states=`` shortcut then bypasses
      the backbone for every step of the head phase.
    - Checkpointing: atomic, async saves with backup for crash safety
      (``save_latest``), best-model tracking (``save_best``), per-phase
      final checkpoints, and a global-best promotion at the end of training.

The ``TrainState`` dataclass tracks the current step, best validation loss,
and early-stopping patience counter, plus phase tracking fields used by
multi-phase resume.
"""

from __future__ import annotations

import gc
import os
import time
import threading
from dataclasses import dataclass
from typing import Any, Callable
from collections.abc import Mapping
import json
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

from src.configs.training import TrainingConfig
from src.utils.logger import LOGGER, get_component_logger
from src.utils.scheduler import get_wsd_schedule
from src.utils.misc import is_main_process, unwrap_model
from src.utils.helpers import (
    create_optimizer_groups,
    resolve_phases,
)
from src.networks.replacement import (
    apply_replacement,
    collect_replacement_meta,
    count_replacement_params,
    has_replacement,
    resolve_replacement_mask_mode,
    resolve_replacement_target_modules,
    set_replacement_indices,
    set_replacement_all_physics,
)
from src.networks.prefix_kv_cache import (
    PrefixKVCache,
    attach_prefix_kv_to_batch,
    build_prefix_kv_cache,
    slice_suffix_batch,
)
import torch.distributed as dist


def apply_phase_replacement(model: nn.Module, phase_cfg: dict) -> None:
    """Install full-rank replacement modules on *model* per a replacement phase.

    Idempotent: re-entry is a no-op when replacement is already installed
    (driven by the ``has_replacement`` check). Sets
    ``model._replacement_mask_mode = "physics_only"`` — the only supported
    routing, so the cached prefix represents the frozen original at every
    cached position (train == eval).

    Called both from :meth:`Trainer.run_phase` (during fresh training)
    and from :meth:`PartonExperiment.init_model` (during resume / warm-
    start, before ``load_state_dict``) so the model topology matches
    the saved checkpoint's keys.

    Raises ``ValueError`` if ``phase_cfg['type'] != 'replacement'`` — callers
    are expected to filter on phase type.
    """
    ptype = phase_cfg.get("type")
    if ptype != "replacement":
        raise ValueError(
            f"apply_phase_replacement expects a replacement-type phase_cfg, "
            f"got type={ptype!r}"
        )

    # Replacement copies fire at momentum + special-token positions only, so
    # the cached prefix represents the frozen original at every cached
    # position. Position routing is therefore always physics-only.
    model._replacement_mask_mode = "physics_only"

    # ---- Replacement-modules injection (idempotent). Wrapped leaves get a
    # fully trainable parallel copy that fires at physics positions only.
    if not has_replacement(model):
        replacement_spec = phase_cfg.get("replacement_modules_targets", "none")
        replacement_targets = resolve_replacement_target_modules(
            model, replacement_spec,
        )
        if replacement_targets:
            init_mode = str(phase_cfg.get("replacement_modules_init", "fresh"))
            replaced_repl = apply_replacement(
                model,
                target_modules=replacement_targets,
                init=init_mode,
                layer_indices=None,
            )
            n_repl_params = count_replacement_params(model)
            LOGGER.info(
                f"Injected replacement modules into {len(replaced_repl)} leaves "
                f"(targets={replacement_targets} (spec={replacement_spec!r}), "
                f"init={init_mode}): {n_repl_params:,} trainable params"
            )


class _nullcontext:
    """Minimal no-op context manager (avoids importing contextlib)."""
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass


@dataclass
class TrainState:
    """Mutable training state that is checkpointed alongside model weights.

    ``step``, ``best_val_loss``, ``best_step`` and ``patience`` are the
    "what's happening right now in the loop" fields. ``phase_idx`` and
    ``phase_step_offset`` are added so a multi-phase run can resume in the
    correct phase with a continuous global TensorBoard step axis.
    """
    step: int = 0
    best_val_loss: float = 1e10
    best_step: int = 0
    patience: int = 0
    phase_idx: int = 0
    phase_step_offset: int = 0

    @classmethod
    def from_checkpoint(cls, ts: dict[str, Any] | None) -> "TrainState":
        """Restore a TrainState from a checkpoint dict (or create a fresh one).

        Handles legacy key names (``smallest_val_loss`` -> ``best_val_loss``)
        for backward compatibility with older checkpoints. ``phase_idx`` and
        ``phase_step_offset`` default to 0 when missing (i.e. legacy
        single-phase checkpoints resume in phase 0 with no offset).
        """
        if not isinstance(ts, Mapping):
            LOGGER.warning("Starting with fresh training state")
            return cls()

        best_val_loss = ts.get("best_val_loss", ts.get("smallest_val_loss", 1e10))
        best_step = ts.get("best_val_loss_step", ts.get("smallest_val_loss_step", 0))

        state = cls(
            step=int(ts.get("step", 0)),
            best_val_loss=float(best_val_loss),
            best_step=int(best_step),
            patience=int(ts.get("patience", 0)),
            phase_idx=int(ts.get("phase_idx", 0)),
            phase_step_offset=int(ts.get("phase_step_offset", 0)),
        )
        LOGGER.info(
            f"Loaded training state: step={state.step}, "
            f"phase_idx={state.phase_idx}, "
            f"best_val_loss={state.best_val_loss:.6f}"
        )
        return state

    def update(self, step: Any, best_val_loss: Any, best_step: Any, patience: Any) -> None:
        """Update the in-loop fields after each validation."""
        self.step, self.best_val_loss, self.best_step, self.patience = (
            step,
            best_val_loss,
            best_step,
            patience,
        )


class Trainer:
    """Orchestrates training: optimizer/scheduler, loop, validation, early
    stopping, logging, checkpointing.

    Two entry points are supported:

    * :meth:`train` (default) resolves ``cfg.training.phases`` (or
      synthesises a single full phase from ``cfg.training``) and runs each
      phase by calling :meth:`run_phase`. This is the public entry point
      called from ``BaseExperiment.train``.
    * :meth:`run_phase` runs exactly one phase given an explicit
      ``phase_cfg`` dict. ``BaseExperiment.train`` (when it
      needs to swap loaders between phases, e.g. for cached head training)
      calls this directly.

    Weight decay is selectively disabled for parameters whose names contain
    any of :data:`_NO_DECAY_KEYWORDS` (bias and norm scales). The CFM head's
    MLP weight matrices stay in the decay group, which is what we want.
    """

    # Substrings exempt from weight decay. NOTE: deliberately narrower than
    # the historical "(bias, token, norm, head)" list — the old "head"
    # keyword was a footgun that excluded the entire CFM head from weight
    # decay during head-only training. The current list matches Karpathy /
    # nanoGPT convention. Per-component overrides live in the phase config
    # via head_lr_mult / head_weight_decay.
    _NO_DECAY_KEYWORDS = ("bias", "norm")
    # Schedulers that step every training iteration
    _STEP_SCHEDULERS = {"OneCycleLR", "CosineAnnealingLR", "WarmupStableDecay"}
    # Schedulers that step based on validation loss (plateau detection)
    _PLATEAU_SCHEDULERS = {"ReduceLROnPlateau"}

    def __init__(
        self,
        *,
        train_cfg: TrainingConfig,
        model: torch.nn.Module,
        train_loader: torch.utils.data.DataLoader | None = None,
        val_loader: torch.utils.data.DataLoader | None = None,
        run_dir: str,
        run_idx: int,
        proc_id_to_name: dict[int, str],
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
        tb_writer: Any | None = None,
        save: bool = True,
        save_latest_ckpt: bool = True,
        device: torch.device | None = None,
        resume_checkpoint: dict[str, Any] | None = None,
        eval_dir: str | None = None,
        on_new_best: Callable[[int, float], None] | None = None,
    ):
        self.train_cfg = train_cfg
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.run_dir = str(run_dir)
        self.run_idx = int(run_idx)
        # Canonical {proc_id: name} mapping covering every loaded process
        # (including hold-outs). Per-process metric labels resolve a
        # per-batch proc_id through this dict at write time. The set of
        # *active* proc_ids per loader lives on the loader itself
        # (loader.active_proc_ids) — see ``_active_proc_id_set``.
        self.proc_id_to_name: dict[int, str] = {int(k): str(v) for k, v in proc_id_to_name.items()}

        self.save = bool(save)
        self.save_latest_ckpt = bool(save_latest_ckpt)
        self.eval_dir = eval_dir
        self.resume_checkpoint = resume_checkpoint or None
        self._on_new_best = on_new_best

        # Restore training state from checkpoint (or start fresh)
        self.state = TrainState.from_checkpoint(
            (self.resume_checkpoint or {}).get("training_state")
        )

        # Training history -- appended to during training. Multi-phase runs
        # accumulate everything into the same lists so plotting / printing
        # behaves like a single long run.
        self.train_lr: list[float] = []
        self.train_loss: list[float] = []
        self.val_loss: list[float] = []
        self.train_grad_norm: list[float] = []
        # ``val_metrics`` has one ``"{name}.mse"`` key per *active* proc_id
        # in the val loader (i.e. only procs that the val sampler actually
        # iterates — hold-outs filtered out by _get_concat_val_dataset are
        # absent). Built by ``_rebuild_val_metric_keys`` which is called
        # here and again from ``set_loaders`` whenever the val loader
        # changes (full ↔ head phase).
        self.val_metrics: dict[str, list[float]] = {}
        self._active_proc_id_set: set[int] = set()
        self._rebuild_val_metric_keys()
        # Per-phase summary records, populated by run_phase().
        self.phase_results: list[dict[str, Any]] = []

        # Pending (deferred-sync) per-step metrics. Each entry is
        #   (step, fused_2D_tensor, tb_write, tb_flush, lr_at_step)
        # where ``fused_2D_tensor`` is a 0-D-stacked GPU tensor of shape
        # (2,) carrying ``[loss, grad_norm]``. Drained via
        # ``_drain_metrics`` (single ``.tolist()`` per drain). See
        # ``training.metrics_sync_every_n_steps`` for the cadence knob.
        self._pending_metrics: list[
            tuple[int, torch.Tensor, bool, bool, float]
        ] = []
        self._metrics_sync_every_n_steps: int = 1

        # Optimizer / scheduler are recreated per phase, so the kwargs the
        # caller passed in (legacy) only apply to a synthesised single-phase
        # run.
        self._initial_optimizer = optimizer
        self._initial_scheduler = scheduler
        self.optimizer: torch.optim.Optimizer | None = optimizer
        self.scheduler: torch.optim.lr_scheduler._LRScheduler | None = scheduler
        self.tb_writer = tb_writer

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Cadence knobs (set per-phase by ``run_phase``).
        self._log_every_frac_steps: int = 1
        self._tb_every_n_steps: int = 1
        self._tb_flush_every_n_steps: int = 200
        self._steps_per_epoch: int = 1
        self._progress_loss_ema: float | None = None
        self._progress_ema_alpha: float = 1.0
        self._prefetch_stream: torch.cuda.Stream | None = None  # For async H2D transfer
        self._loader_iter = None  # Stored iterator for gradient accumulation micro-batches

        # Per-epoch resample (opt-in fix for the dynamic_subsample sampler bug
        # documented at the dynamic-subsample known issue).
        # Cached from ``cfg.training.per_epoch_resample`` at ``_run_loop`` entry; the
        # accompanying counter tracks the epoch index we last seeded the train
        # sampler with via ``set_epoch``. Default-False reproduces the original
        # bug, keeping every existing run bit-identical.
        self._per_epoch_resample: bool = False
        self._train_epoch_idx: int = 0

        # ----- Phase tracking (set by _set_phase / run_phase) -----
        self._phase_idx: int = 0
        self._phase_type: str = "full"
        self._phase_step_offset: int = 0
        self._scheduler_name: str | None = None
        self._step_scheduler: bool = False
        self._clip_grad_norm: float | None = None
        self._grad_accum_steps: int = 1

        # ----- Prefix-KV cache (replacement-phase fast path) -----
        # Set by ``set_prefix_kv_cache`` from the experiment's phase
        # setup. The cache is now consumed entirely by the suffix-only
        # collate (see :func:`pack_prefix_into_batch`); the trainer
        # keeps a reference solely for lifecycle/teardown.
        self.prefix_kv_cache: PrefixKVCache | None = None
        # Attention path used inside the suffix-only forward when the
        # batch is single-process. Set by the experiment's prefix-cache
        # phase setup from ``cfg.training.prefix_attention_mode``. Default
        # "stacked" is the legacy non-split path; "hydragen_dq_triton"
        # routes through the split prefix-attention kernel.
        self.prefix_attention_mode: str = "stacked"

    # ------------------------------------------------------------------
    # Loader management (used by phase loop in BaseExperiment)
    # ------------------------------------------------------------------

    def set_prefix_kv_cache(self, cache: PrefixKVCache | None) -> None:
        """Install a precomputed :class:`PrefixKVCache` (or clear it).

        With the CPU-pinned + packed-varlen prefix path, the cache is
        baked into each batch by the suffix-only collate. This hook
        tracks the cache lifetime (for teardown and diagnostics) but
        does not participate in the per-step forward.
        """
        self.prefix_kv_cache = cache
        if cache is not None:
            LOGGER.info(
                f"[Trainer] Installed prefix KV cache for "
                f"{len(cache)} processes; suffix-only fast path enabled"
            )
        else:
            # Reset attention mode to default whenever the cache clears,
            # so a split-mode phase does not silently leak into a
            # subsequent non-pkv or head phase that didn't intend to opt
            # in. The phase setup hook re-sets the mode if needed.
            self.prefix_attention_mode = "stacked"
            LOGGER.info("[Trainer] Cleared prefix KV cache; back to standard forward")

    def set_loaders(
        self,
        *,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
    ) -> None:
        """Replace the trainer's data loaders.

        Used by the phase loop to swap from the regular DataLoader (full
        backbone phases) to a cached iterator (head-only phases) and back.
        Resets any in-flight prefetch state so the next ``run_phase`` starts
        from a clean iterator.
        """
        self.train_loader = train_loader
        self.val_loader = val_loader
        self._loader_iter = None
        self._prefetch_stream = None
        # Rebuild per-process metric keys from the new val loader's
        # active_proc_ids. Existing histories for matching keys are
        # preserved; keys for procs absent from the new loader stay
        # untouched (they just stop receiving appends).
        self._rebuild_val_metric_keys()
        LOGGER.info(
            f"Updated trainer loaders: "
            f"train={type(train_loader).__name__} (len={len(train_loader) if hasattr(train_loader, '__len__') else '?'}), "
            f"val={type(val_loader).__name__} (len={len(val_loader) if hasattr(val_loader, '__len__') else '?'})"
        )

    def _rebuild_val_metric_keys(self) -> None:
        """Initialise / extend ``val_metrics`` from the val loader's
        ``active_proc_ids``.

        Hold-out procs (filtered out of ``_get_concat_val_dataset`` because
        ``is_finetune_excluded=True`` or ``len(val_events) == 0``) are
        absent from the loader's active list, so they never get a
        ``val_metrics`` key. Cached lookup set ``_active_proc_id_set`` is
        consumed by ``_validate`` to fail-loud on any leak.
        """
        active = []
        if self.val_loader is not None:
            active = list(getattr(self.val_loader, "active_proc_ids", []) or [])
        self._active_proc_id_set = {int(pid) for pid in active}
        for pid in active:
            name = self.proc_id_to_name.get(int(pid), str(int(pid)))
            self.val_metrics.setdefault(f"{name}.mse", [])

    # ------------------------------------------------------------------
    # Optimizer / scheduler (phase-aware)
    # ------------------------------------------------------------------

    def init_optimizer(
        self,
        *,
        lr: float,
        phase_cfg: dict,
        resume_checkpoint: dict | None = None,
    ) -> None:
        """Build the optimizer for the current phase.

        Reads from ``phase_cfg`` (with sensible fallbacks to the global
        TrainingConfig):

        * ``optimizer``                  -- name (e.g. "AdamW")
        * ``weight_decay``               -- base weight decay
        * ``head_lr_mult``               -- multiplier for head + cond_proj LR
        * ``embedding_lr_mult``          -- multiplier for custom embedding LR
        * ``head_weight_decay``          -- override for head group (None inherits)
        * ``embedding_weight_decay``     -- override for embedding group (None inherits)
        * ``betas``, ``eps``             -- Adam[W] hyperparameters

        Frozen parameters (``requires_grad=False``) are skipped, so this
        method is safe to call after :func:`freeze_backbone` for head-only
        phases.
        """
        raw_model = unwrap_model(self.model)
        weight_decay = float(phase_cfg.get("weight_decay", self.train_cfg.weight_decay))
        head_lr_mult = float(phase_cfg.get("head_lr_mult", 1.0))
        embedding_lr_mult = float(phase_cfg.get("embedding_lr_mult", 1.0))
        replacement_lr_mult = float(phase_cfg.get("replacement_lr_mult", 1.0))
        head_wd_raw = phase_cfg.get("head_weight_decay", None)
        emb_wd_raw = phase_cfg.get("embedding_weight_decay", None)
        replacement_wd_raw = phase_cfg.get("replacement_weight_decay", None)
        head_weight_decay = float(head_wd_raw) if head_wd_raw is not None else None
        embedding_weight_decay = float(emb_wd_raw) if emb_wd_raw is not None else None
        replacement_weight_decay = float(replacement_wd_raw) if replacement_wd_raw is not None else None

        no_decay_name_tags = phase_cfg.get(
            "no_decay_name_tags",
            getattr(self.train_cfg, "no_decay_name_tags", []),
        )

        param_groups = create_optimizer_groups(
            model=raw_model,
            lr=lr,
            weight_decay=weight_decay,
            head_lr_mult=head_lr_mult,
            embedding_lr_mult=embedding_lr_mult,
            replacement_lr_mult=replacement_lr_mult,
            head_weight_decay=head_weight_decay,
            embedding_weight_decay=embedding_weight_decay,
            replacement_weight_decay=replacement_weight_decay,
            no_decay_keywords=self._NO_DECAY_KEYWORDS,
            no_decay_name_tags=tuple(no_decay_name_tags or ()),
            logger=LOGGER,
        )
        if not param_groups:
            raise RuntimeError(
                "init_optimizer: no trainable parameters found "
                "(did freeze_backbone leave nothing trainable?)"
            )

        opt_name = phase_cfg.get("optimizer", self.train_cfg.optimizer)
        raw_betas = phase_cfg.get("betas", getattr(self.train_cfg, "betas", (0.9, 0.999)))
        betas = tuple(float(x) for x in raw_betas)
        eps = float(phase_cfg.get("eps", getattr(self.train_cfg, "eps", 1e-8)))

        if opt_name == "Adam":
            self.optimizer = torch.optim.Adam(param_groups, betas=betas, eps=eps)
        elif opt_name == "AdamW":
            fused_ok = (self.device.type == "cuda")
            try:
                self.optimizer = torch.optim.AdamW(
                    param_groups, betas=betas, eps=eps, fused=fused_ok,
                )
            except TypeError:
                self.optimizer = torch.optim.AdamW(param_groups, betas=betas, eps=eps)
        else:
            raise ValueError(f"Optimizer {opt_name} not implemented")

        # Resume optimizer state when resuming mid-phase
        opt_state = (resume_checkpoint or {}).get("optimizer")
        if isinstance(opt_state, dict):
            try:
                self.optimizer.load_state_dict(opt_state)
                LOGGER.info("Loaded optimizer state from checkpoint")
            except Exception as e:
                LOGGER.warning(
                    f"Failed to load optimizer state (likely a phase shape change): {e}. "
                    "Starting phase with a fresh optimizer state."
                )

        opt_log = get_component_logger("optimizer")
        opt_log.info(f"==== Optimizer {opt_name} param groups ====")
        total_params = 0
        for pg in self.optimizer.param_groups:
            n = sum(p.numel() for p in pg["params"])
            total_params += n
            preview = (pg.get("param_names") or [])[:5]
            opt_log.info(
                f"  Group: lr={pg['lr']:.2e}, wd={pg['weight_decay']:.1e}, "
                f"params={n:,}, e.g. {preview}"
            )
        opt_log.info("==== End of param groups ====")
        LOGGER.info(
            f"Optimizer {opt_name}: {len(self.optimizer.param_groups)} groups, "
            f"{total_params:,} total trainable params — details in logs/optimizer.log"
        )

    def init_scheduler(
        self,
        *,
        name: str | None,
        total_steps: int,
        phase_cfg: dict,
        resume_checkpoint: dict | None = None,
        start_step: int = 0,
    ) -> None:
        """Build the LR scheduler for the current phase.

        ``total_steps`` is in *optimizer* steps (not micro-steps), so the
        caller must divide by ``gradient_accumulation_steps`` before passing.
        ``OneCycleLR`` receives ``max_lr`` as a per-group list so the
        per-component LR multipliers from :meth:`init_optimizer` survive.
        ``start_step`` is the optimizer step the next ``.step()`` call
        should evaluate; for step-based schedulers this fast-forwards a
        fresh scheduler when no scheduler state was saved in the prior
        checkpoint (e.g. previous phase ran with ``scheduler: null`` but
        the new phase config adds a scheduler).
        """
        if name is None:
            self.scheduler = None
            return

        # Mid-phase resume into a phase that newly adds a scheduler: the
        # optimizer state loaded from the prior checkpoint has no
        # ``initial_lr`` on its param groups (the prior phase ran with
        # ``scheduler: null``), and torch's ``_LRScheduler.__init__``
        # raises ``KeyError("param 'initial_lr' is not specified ...")``
        # whenever it is constructed with ``last_epoch != -1``. The fresh
        # construction with ``last_epoch=-1`` would auto-populate
        # ``initial_lr`` via ``setdefault``; for the fast-forward path we
        # do it explicitly so the existing optimizer LR becomes the
        # schedule's peak.
        if start_step > 0 and name in self._STEP_SCHEDULERS:
            for group in self.optimizer.param_groups:
                group.setdefault("initial_lr", group["lr"])

        if name == "OneCycleLR":
            max_lr_per_group = [pg["lr"] for pg in self.optimizer.param_groups]
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=max_lr_per_group,
                pct_start=float(
                    phase_cfg.get(
                        "warmup_frac",
                        phase_cfg.get("onecycle_pct_start", 0.3),
                    )
                ),
                total_steps=int(total_steps),
                last_epoch=start_step - 1,
            )
        elif name == "CosineAnnealingLR":
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=int(total_steps),
                eta_min=float(phase_cfg.get("cosanneal_eta_min", 0.0)),
                last_epoch=start_step - 1,
            )
        elif name == "ReduceLROnPlateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                factor=float(phase_cfg.get("reduceplateau_factor", 0.5)),
                patience=int(phase_cfg.get("reduceplateau_patience", 10)),
            )
        elif name == "WarmupStableDecay":
            warmup_frac = float(phase_cfg.get("warmup_frac", 0.1))
            decay_frac = float(phase_cfg.get("decay_frac", 0.1))
            num_warmup = int(warmup_frac * total_steps)
            num_decay = int(decay_frac * total_steps)
            num_stable = int(total_steps) - num_warmup - num_decay
            LOGGER.info(
                "WarmupStableDecay scheduler: "
                f"warmup={num_warmup}, stable={num_stable}, decay={num_decay}"
            )
            self.scheduler = get_wsd_schedule(
                self.optimizer,
                num_warmup_steps=num_warmup,
                num_stable_steps=num_stable,
                num_decay_steps=num_decay,
                last_step=start_step,
            )
        else:
            raise ValueError(f"Learning rate scheduler {name} not implemented")

        sched_state = (resume_checkpoint or {}).get("scheduler")
        loaded_from_checkpoint = False
        if self.scheduler is not None and isinstance(sched_state, dict):
            try:
                self.scheduler.load_state_dict(sched_state)
                loaded_from_checkpoint = True
                LOGGER.info("Loaded scheduler state from checkpoint")
            except Exception as e:
                LOGGER.warning(
                    f"Failed to load scheduler state (likely a phase config change): {e}"
                )
        if (
            self.scheduler is not None
            and not loaded_from_checkpoint
            and name in self._STEP_SCHEDULERS
            and start_step > 0
        ):
            LOGGER.info(
                f"[scheduler] fresh {name} scheduler fast-forwarded to step {start_step}"
            )

    # ------------------------------------------------------------------
    # Public training entry point
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run all training phases.

        Phases are resolved from ``self.train_cfg.phases`` (via
        :func:`resolve_phases`). When no explicit phase list is configured,
        a single full phase is synthesised from the legacy
        ``cfg.training`` fields, so existing single-phase configs run
        through this method unchanged.

        :class:`BaseExperiment` may also call :meth:`run_phase` directly
        when it needs to swap loaders between phases (e.g. cached head
        training).
        """
        # Wrap a tiny shim so resolve_phases can read attributes like an experiment
        class _Holder:
            pass
        holder = _Holder()
        holder.cfg = type("X", (), {"training": self.train_cfg})()
        phases = resolve_phases(holder)

        resume_ts = (self.resume_checkpoint or {}).get("training_state") or {}
        start_phase_idx = int(resume_ts.get("phase_idx", 0))
        step_offset = int(resume_ts.get("phase_step_offset", 0))
        phase_resume = self.resume_checkpoint if self.resume_checkpoint else None

        for idx, phase_cfg in enumerate(phases):
            if idx < start_phase_idx:
                LOGGER.info(f"Skipping completed phase {idx} ({phase_cfg['type']})")
                continue
            resume_ckpt = phase_resume if idx == start_phase_idx else None
            phase_resume = None  # only consume once
            _, _, final_step = self.run_phase(
                phase_cfg=phase_cfg,
                phase_idx=idx,
                step_offset=step_offset,
                resume_checkpoint=resume_ckpt,
            )
            step_offset += int(final_step)

        # Promote the global best across phases (best across all phases)
        self._promote_global_best()

        if self.save and is_main_process():
            self.save_model()
            if self.eval_dir is not None and Path(self.eval_dir).resolve() != Path(self.run_dir).resolve():
                self.save_model(target_dir=str(self.eval_dir))
                LOGGER.info(f"Saved final model copy to {self.eval_dir}/models")

    # ------------------------------------------------------------------
    # Per-phase entry point
    # ------------------------------------------------------------------

    def run_phase(
        self,
        *,
        phase_cfg: dict,
        phase_idx: int,
        step_offset: int = 0,
        resume_checkpoint: dict | None = None,
    ) -> tuple[dict[str, list[float]], float, int]:
        """Run a single training phase. Returns ``(history, best_val_loss, final_step)``.

        Phase setup, in order:

        1. Register the phase index / type / step offset for logging and
           checkpoint naming.
        2. Freeze or unfreeze the backbone via the model's
           ``freeze_backbone`` / ``unfreeze_backbone`` methods (only if the
           model exposes them — Qwen2 and Qwen3VL do).
        3. Set ``_full_noise_repeats`` on the model (full-phase multi-noise;
           head phases replicate inside the cached-loader postprocess).
        4. Read epoch count and LR from the phase config (LR falls back to
           ``train_cfg.lr`` so a phase that just changes other settings
           does not need to repeat the base LR).
        5. Build the optimizer and scheduler for this phase.
        6. Run the inner loop via :meth:`_run_loop`, which is the same loop
           historically used by :meth:`train`.
        7. Optionally reload the phase's best checkpoint and save a final
           per-phase checkpoint named
           ``model_run{R}_phase{I}_{type}_final.pt``.
        """
        ptype = str(phase_cfg["type"])
        is_head = (ptype == "head")
        is_replacement = (ptype == "replacement")
        is_full = (ptype == "full")
        raw_model = unwrap_model(self.model)

        # ---- Phase metadata ----
        self._phase_idx = int(phase_idx)
        self._phase_type = ptype
        self._phase_step_offset = int(step_offset)

        # ---- Replacement-module injection (idempotent; shared with the
        # init_model resume / warm-start install walk so the saved
        # checkpoint's topology can be replayed before load_state_dict).
        if is_replacement:
            apply_phase_replacement(raw_model, phase_cfg)

        # Cache once per phase so we don't traverse the model tree every batch.
        self._repl_active_cached = has_replacement(raw_model)
            

        # Pull the flag from the phase config dict, defaulting to the global train_cfg object
        use_checkpointing = phase_cfg.get(
            "gradient_checkpointing", 
            getattr(self.train_cfg, "gradient_checkpointing", False)
        )
        # Apply the setting to the raw base model
        if hasattr(raw_model, "text_model"):
            raw_model.text_model.gradient_checkpointing = use_checkpointing
        elif hasattr(raw_model, "gradient_checkpointing_enable"):
            if use_checkpointing:
                raw_model.gradient_checkpointing_enable()
            else:
                raw_model.gradient_checkpointing_disable()
        else:
            raw_model.gradient_checkpointing = use_checkpointing
            
        # Log the status so you can verify it in your console
        LOGGER.info(f"Gradient Checkpointing set to: {use_checkpointing}")
            
            
        # ---- Freeze / unfreeze backbone ----
        # Only models that expose freeze_backbone() get the special treatment;
        # everything else (e.g. simple feed-forward baselines) just trains
        # normally even with type=head.
        if hasattr(raw_model, "freeze_backbone") and hasattr(raw_model, "unfreeze_backbone"):
            if is_head:
                # Backbone fully frozen, so the cache builder can run it
                # once and replay its output for every step of the phase.
                raw_model.freeze_backbone()
            elif is_replacement:
                # Backbone layers frozen; replacement ``trained`` copies, the
                # CFM head, and the custom embeddings (momentum / process /
                # type / special_token) stay trainable. ``embed_tokens`` stays
                # frozen so the pretrained text embedding table is never
                # disturbed.
                raw_model.freeze_backbone(
                    keep_replacement_trainable=has_replacement(raw_model),
                    keep_custom_embeddings_trainable=True,
                )
            else:
                raw_model.unfreeze_backbone()
                # In a full phase the layer walk set every backbone param
                # trainable. Nothing extra to do.

        # ---- Full-phase multi-noise (variance reduction in CFM head) ----
        # Consumed by the Qwen2 / Qwen3VL forwards via
        # ``src/networks/multi_noise_cfm.py``. Head phases ignore this
        # attribute and use ``head_noise_repeats`` via the cached-loader
        # postprocess. Eval always uses k=1.
        default_full_k = int(getattr(self.train_cfg, "full_noise_repeats", 1))
        raw_model._full_noise_repeats = int(phase_cfg.get("full_noise_repeats", default_full_k))
        # Chunk size for the batched head replay inside multi_noise_cfm_loss
        # (memory/perf knob; results identical for any value). Mirrors the
        # full_noise_repeats threading: phase override > top-level default.
        default_full_chunk = int(getattr(self.train_cfg, "full_noise_repeats_chunk", 8))
        raw_model._full_noise_chunk = int(phase_cfg.get("full_noise_repeats_chunk", default_full_chunk))
        # Opt-in torch.compile of the CFM head for the multi-noise path.
        # Same phase-override>default resolution. The model lazily compiles
        # and caches its head on first use of this flag.
        default_compile_head = bool(getattr(self.train_cfg, "compile_cfm_head", False))
        raw_model._compile_cfm_head = bool(phase_cfg.get("compile_cfm_head", default_compile_head))

        # ---- Phase loop config ----
        epochs = int(phase_cfg["epochs"])
        lr = float(phase_cfg.get("lr", self.train_cfg.lr))
        micro_batches_per_epoch = len(self.train_loader)

        clip_raw = phase_cfg.get("clip_grad_norm", getattr(self.train_cfg, "clip_grad_norm", None))
        self._clip_grad_norm = float(clip_raw) if clip_raw else None
        self._scheduler_name = phase_cfg.get("scheduler", self.train_cfg.scheduler)
        self._step_scheduler = self._scheduler_name in self._STEP_SCHEDULERS
        self._grad_accum_steps = max(
            1,
            int(
                phase_cfg.get(
                    "gradient_accumulation_steps",
                    getattr(self.train_cfg, "gradient_accumulation_steps", 1),
                )
            ),
        )
        self._adaptive_micro_enabled = bool(phase_cfg.get(
            "adaptive_micro_batch_enabled",
            getattr(self.train_cfg, "adaptive_micro_batch_enabled", False),
        ))
        self._adaptive_micro_token_budget = int(phase_cfg.get(
            "adaptive_micro_batch_token_budget",
            getattr(self.train_cfg, "adaptive_micro_batch_token_budget", 100_000),
        ))

        # ---- Restore step / patience for this phase ----
        if resume_checkpoint is not None:
            self.state = TrainState.from_checkpoint(resume_checkpoint.get("training_state"))
        else:
            # Fresh phase: every counter resets, including best_val_loss.
            # The "best across phases" is reconstructed at the end of
            # training by ``_promote_global_best`` from
            # ``self.phase_results``, so we don't need to carry the
            # global best inside ``state``. Resetting it here ensures the
            # phase's "best at step X" log line and the per-phase
            # save_best checkpoint reflect the *phase-local* best, not a
            # carried-over value from an earlier phase that the new phase
            # may legitimately fail to beat.
            self.state = TrainState(
                step=0,
                best_val_loss=1e10,
                best_step=0,
                patience=0,
                phase_idx=int(phase_idx),
                phase_step_offset=int(step_offset),
            )

        # ---- Optimizer + scheduler ----
        # If an optimizer was supplied to __init__ (e.g. by embed_finetuning
        # with a standalone parameter not in model.parameters()), preserve it.
        # Otherwise build a fresh one from the phase config.
        if self._initial_optimizer is not None:
            self.optimizer = self._initial_optimizer
        else:
            self.optimizer = None
            self.init_optimizer(lr=lr, phase_cfg=phase_cfg, resume_checkpoint=resume_checkpoint)

        accum = self._grad_accum_steps
        # Everything below counts *optimizer* steps: the outer loop calls
        # _step() once per optimizer update, which internally consumes
        # ``accum`` micro-batches and calls scheduler.step() once.
        steps_per_epoch = -(micro_batches_per_epoch // -accum)  # ceil
        total_steps = epochs * steps_per_epoch
        self.scheduler = None
        self.init_scheduler(
            name=self._scheduler_name,
            total_steps=total_steps,
            phase_cfg=phase_cfg,
            resume_checkpoint=resume_checkpoint,
            start_step=int(self.state.step),
        )

        # ---- Validation / logging frequency ----
        validate_every_n_epochs = max(1, int(phase_cfg.get("validate_every_n_epochs", 1)))
        validate_every = steps_per_epoch * validate_every_n_epochs
        # Main-log progress cadence: every fraction-of-epoch (clamped to >=1
        # step).  Validation, step==1, and end-of-epoch always log
        # regardless of this cadence.
        log_epoch_fraction = float(phase_cfg.get(
            "log_epoch_fraction", getattr(self.train_cfg, "log_epoch_fraction", 0.1)
        ))
        self._log_every_frac_steps = max(1, int(steps_per_epoch * log_epoch_fraction))
        # TensorBoard cadence: scalars every N steps, flush every M steps.
        # ``add_scalar`` is cheap (in-memory queue); the cost is in
        # ``flush()`` which performs the actual disk write.
        self._tb_every_n_steps = max(1, int(phase_cfg.get(
            "tb_every_n_steps", getattr(self.train_cfg, "tb_every_n_steps", 1)
        )))
        self._tb_flush_every_n_steps = max(1, int(phase_cfg.get(
            "tb_flush_every_n_steps", getattr(self.train_cfg, "tb_flush_every_n_steps", 200)
        )))
        # Per-step metrics-sync cadence (defer ``.tolist()`` to every Nth
        # step). 1 = legacy behaviour. Larger values amortise the
        # ``cudaStreamSynchronize`` over multiple steps so the CPU can
        # keep dispatching kernels while the GPU is still working.
        self._metrics_sync_every_n_steps = max(1, int(phase_cfg.get(
            "metrics_sync_every_n_steps",
            getattr(self.train_cfg, "metrics_sync_every_n_steps", 1),
        )))
        # Phase-fresh queue. The previous phase's ``_drain_metrics`` call
        # at run_phase end always empties this; the reassignment is
        # belt-and-suspenders for resume-from-checkpoint paths.
        self._pending_metrics = []
        # Cache for the progress-line EMA — reset at every phase boundary
        # so a new phase does not inherit stale loss from the previous one.
        self._steps_per_epoch = int(steps_per_epoch)
        self._progress_loss_ema: float | None = None
        self._progress_ema_alpha = min(1.0, max(1e-3, 1.0 / self._log_every_frac_steps))

        es_patience_raw = phase_cfg.get("es_patience", self.train_cfg.es_patience)
        es_patience = int(es_patience_raw) if es_patience_raw is not None else None
        min_delta = float(phase_cfg.get("min_delta", getattr(self.train_cfg, "min_delta", 0.0)))

        LOGGER.info(
            f"=== Phase {phase_idx} ({self._phase_type}): "
            f"{epochs} epochs ({total_steps} steps, {steps_per_epoch} steps/epoch), "
            f"lr={lr:.2e}, scheduler={self._scheduler_name}, "
            f"validate_every={validate_every}, "
            f"log_every_frac_steps={self._log_every_frac_steps}, "
            f"tb_every_n_steps={self._tb_every_n_steps}, "
            f"tb_flush_every_n_steps={self._tb_flush_every_n_steps}, "
            f"grad_accum={accum}, "
            f"es_patience={es_patience}, min_delta={min_delta}, "
            f"head_noise_repeats={int(phase_cfg.get('head_noise_repeats', 1))}, "
            f"full_noise_repeats={raw_model._full_noise_repeats} ==="
        )

        # ---- Run the inner loop ----
        t0 = time.time()
        # Best + latest checkpoint saving is mandatory — never config-
        # controlled. ``_run_loop`` saves both every validation cycle.
        final_step, best_val_loss, best_step, _ = self._run_loop(
            total_steps=total_steps,
            start_step=self.state.step,
            steps_per_epoch=steps_per_epoch,
            validate_every=validate_every,
            es_patience=es_patience,
            min_delta=min_delta,
        )
        dt = time.time() - t0
        LOGGER.info(
            f"=== Phase {phase_idx} complete after {dt/60:.2f}min "
            f"(best val={best_val_loss:.6f} at step {best_step}) ==="
        )

        # ---- Optionally reload best phase checkpoint ----
        self._wait_for_save()
        if bool(phase_cfg.get("load_best_model", True)) and best_step > 0:
            best_path = os.path.join(self._models_dir(), self._ckpt_name("best"))
            try:
                ckpt = torch.load(best_path, map_location=self.device, weights_only=False)
                state_dict = ckpt["model"]
                if any(k.startswith("_orig_mod.") for k in state_dict):
                    state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
                # drop duplicate compiled-head keys (see _load_checkpoint_into_model)
                state_dict = {k: v for k, v in state_dict.items() if not k.startswith("_compiled_cfm_head.")}
                unwrap_model(self.model).load_state_dict(state_dict)
                del ckpt
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                LOGGER.info(f"Loaded best phase {phase_idx} model from {best_path}")
            except FileNotFoundError:
                LOGGER.warning(f"Cannot load best model: {best_path}")

        # ---- Final per-phase checkpoint ----
        if bool(phase_cfg.get("save_final", True)) and self.save and is_main_process():
            self.save_checkpoint(
                step=final_step,
                filename=self._ckpt_name("final"),
                full=False, atomic=False, backup=False, log=True, async_save=False,
            )

        # ---- Cleanup: drop optimizer/scheduler state to free GPU ----
        if is_head and hasattr(raw_model, "unfreeze_backbone"):
            raw_model.unfreeze_backbone()
        self.model.zero_grad(set_to_none=True)
        del self.optimizer, self.scheduler
        self.optimizer = None
        self.scheduler = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Record per-phase summary for global-best promotion
        self.phase_results.append({
            "phase_idx": int(phase_idx),
            "type": self._phase_type,
            "best_val_loss": float(best_val_loss),
            "final_step": int(final_step),
        })

        # Drain any per-step metrics still queued from the inner loop
        # so the returned ``history`` lists are complete. Fail-loud
        # guard catches a future code path that bypasses the drain.
        self._drain_metrics()
        assert not self._pending_metrics, (
            f"_pending_metrics non-empty at phase end: "
            f"{len(self._pending_metrics)} entries leaked"
        )

        history = {
            "train/loss": list(self.train_loss),
            "train/lr": list(self.train_lr),
            "train/grad_norm": list(self.train_grad_norm),
            "val/loss": list(self.val_loss),
            **{f"val/{k}": list(v) for k, v in self.val_metrics.items()},
        }
        return history, float(best_val_loss), int(final_step)

    # ------------------------------------------------------------------
    # Inner training loop (shared by run_phase)
    # ------------------------------------------------------------------

    def _run_loop(
        self,
        *,
        total_steps: int,
        start_step: int,
        steps_per_epoch: int,
        validate_every: int,
        es_patience: int | None,
        min_delta: float,
    ) -> tuple[int, float, int, bool]:
        """Run ``total_steps`` optimizer steps with periodic validation /
        early stopping. Returns ``(final_step, best_val_loss, best_step,
        early_stopped)``."""
        best_val_loss = self.state.best_val_loss
        best_step = self.state.best_step
        patience = self.state.patience

        if start_step > 0:
            LOGGER.info(
                f"Continuing phase from step {start_step} "
                f"(best val {best_val_loss:.6f} at step {best_step})"
            )
        else:
            LOGGER.info(
                f"Starting phase: {total_steps} optimizer steps, "
                f"validate_every={validate_every}, "
                f"log_every_frac_steps={self._log_every_frac_steps}, "
                f"es_patience={es_patience}"
            )

        accum_steps = self._grad_accum_steps
        if accum_steps > 1:
            LOGGER.info(
                f"Gradient accumulation: {accum_steps} micro-batches per optimizer step"
            )

        # Cache the per-epoch resample flag once at phase entry, and seed
        # the train sampler with the epoch index implied by ``start_step``
        # (so warm-resumes pick up the right RNG state instead of starting
        # over at epoch 0). Default False reproduces the original sampler
        # bug bit-exactly; see
        # the dynamic-subsample known issue.
        self._per_epoch_resample = bool(
            self.train_cfg.get("per_epoch_resample", False)
        )
        self._train_epoch_idx = start_step // max(1, steps_per_epoch)
        if self._per_epoch_resample:
            sampler = self.train_loader.batch_sampler
            set_epoch_fn = getattr(sampler, "set_epoch", None)
            if not callable(set_epoch_fn):
                raise ValueError(
                    "training.per_epoch_resample=True requires "
                    "train_loader.batch_sampler to define a callable "
                    f"set_epoch(epoch). Got {type(sampler).__name__} "
                    "with no set_epoch hook."
                )
            set_epoch_fn(self._train_epoch_idx)
            LOGGER.info(
                f"[per_epoch_resample] enabled; seeded train sampler "
                f"with epoch={self._train_epoch_idx} at phase start "
                f"(start_step={start_step}, steps_per_epoch={steps_per_epoch})"
            )

        self._loader_iter = iter(self.train_loader)

        raw_model = unwrap_model(self.model)
        if hasattr(raw_model, "config") and hasattr(raw_model.config, "_attn_implementation"):
            LOGGER.info(f"Attention implementation: {raw_model.config._attn_implementation}")

        # Prefetch the first batch
        next_batches, self._loader_iter = self._prefetch_batch(self._loader_iter)
        early_stopped = False
        step = start_step

        # Optional torch.profiler trace, env-gated. JETLLM_PROFILE_DIR=/path
        # to enable; profiles steps [wait+warmup .. wait+warmup+active-1] of
        # the first phase that runs and dumps to that dir. Wait/warmup/active
        # are tunable via JETLLM_PROFILE_{WAIT,WARMUP,ACTIVE}. After the
        # active window the loop continues in eager (profiler is __exit__-ed
        # via the schedule action) so the run still progresses normally.
        _profile_dir = os.environ.get("JETLLM_PROFILE_DIR")
        if _profile_dir and is_main_process():
            from torch.profiler import (
                profile, schedule, tensorboard_trace_handler,
                ProfilerActivity,
            )
            _w = int(os.environ.get("JETLLM_PROFILE_WAIT", "2"))
            _wm = int(os.environ.get("JETLLM_PROFILE_WARMUP", "3"))
            _ac = int(os.environ.get("JETLLM_PROFILE_ACTIVE", "5"))
            Path(_profile_dir).mkdir(parents=True, exist_ok=True)
            LOGGER.info(
                f"[profiler] enabled: wait={_w} warmup={_wm} active={_ac} "
                f"dir={_profile_dir}"
            )
            _prof_ctx = profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                schedule=schedule(wait=_w, warmup=_wm, active=_ac, repeat=1),
                on_trace_ready=tensorboard_trace_handler(_profile_dir),
                record_shapes=False,
                with_stack=False,
                profile_memory=False,
            )
        else:
            _prof_ctx = None

        try:
            # tqdm writes to ``sys.stderr`` (its default) — console only,
            # no longer redirected into the main log file.
            progress_bar = tqdm(
                range(start_step, int(total_steps)),
                initial=start_step,
                total=int(total_steps),
                disable=not is_main_process(),
            )

            if _prof_ctx is not None:
                _prof_ctx.__enter__()

            # nsys integration: env-gated cudaProfilerApi start/stop so
            # nsys ``--capture-range=cudaProfilerApi`` captures exactly
            # the requested steady-state training window. Read JETLLM_NSYS_*
            # env vars (defaults: start=50, stop=60). No effect when nsys
            # isn't attached.
            _nsys_start_at = int(os.environ.get("JETLLM_NSYS_START", "0"))
            _nsys_stop_at = int(os.environ.get("JETLLM_NSYS_STOP", "0"))
            _nsys_active = False

            for step_idx in progress_bar:
                step = step_idx + 1
                self.model.train()

                # nsys start/stop markers.
                if _nsys_start_at and step == _nsys_start_at and not _nsys_active:
                    torch.cuda.profiler.start()
                    _nsys_active = True
                if _nsys_stop_at and step == _nsys_stop_at and _nsys_active:
                    torch.cuda.profiler.stop()
                    _nsys_active = False

                # When ``backend.torch_compile_mode=max-autotune`` (CUDA
                # graphs enabled), tell the graph machinery this is a
                # new iteration so any tensor outputs from the previous
                # step's graphs can be safely overwritten. Required
                # because our prefix-cache fast path returns flash_attn
                # outputs that reside in graph-managed buffers; without
                # this marker the next step's reuse triggers a
                # ``cudagraph_trees`` overwrite error. Cheap no-op when
                # cudagraphs aren't in use.
                try:
                    import torch.compiler as _tc
                    _tc.cudagraph_mark_step_begin()
                except (ImportError, AttributeError):
                    pass

                # Wait for the prefetched batch to be ready
                self._wait_prefetch()
                batches = next_batches

                self._step(batches=batches, step=step)

                if _prof_ctx is not None:
                    _prof_ctx.step()

                # Start prefetching the next batch in parallel with backward
                next_batches, self._loader_iter = self._prefetch_batch(self._loader_iter)

                if step == 1 or step % validate_every == 0:
                    # Drain any pending per-step metrics before
                    # validation so progress_bar.set_postfix(...) below
                    # reads a fresh ``self.train_loss[-1]`` /
                    # ``train_grad_norm[-1]``.
                    self._drain_metrics()
                    val_loss = self._validate(step=step)

                    # Anchor stays at the last *significant* improvement: an
                    # improvement under ``min_delta`` does not reset patience
                    # and does not become the new best (Keras / PyTorch
                    # ``EarlyStopping(min_delta=...)`` convention). With the
                    # default ``min_delta=0.0`` this collapses to the
                    # original strict ``val_loss < best_val_loss`` check.
                    is_best = (best_val_loss - val_loss) > min_delta
                    if is_best:
                        best_val_loss = val_loss
                        best_step = step
                        patience = 0
                        if self._on_new_best is not None:
                            self._on_new_best(int(step), float(val_loss))
                    else:
                        patience += 1
                    self.state.update(step, best_val_loss, best_step, patience)

                    if self.save and is_main_process():
                        if is_best:
                            self.save_best(step=best_step)
                        self.save_latest(step=int(step))

                    if dist.is_initialized():
                        dist.barrier()

                    if es_patience is not None and patience > int(es_patience):
                        LOGGER.info(
                            f"Early stopping at step {step:,} "
                            f"(best val {best_val_loss:.10f} at step {best_step})"
                        )
                        early_stopped = True
                        break

                    if (
                        self._scheduler_name in self._PLATEAU_SCHEDULERS
                        and self.scheduler is not None
                    ):
                        self.scheduler.step(val_loss)

                    if hasattr(progress_bar, "set_description"):
                        progress_bar.set_description(f"P{self._phase_idx}/Step {step}")
                        postfix = {
                            "tr_loss": f"{self.train_loss[-1]:.6f}",
                            "val_loss": f"{self.val_loss[-1]:.6f}",
                            "lr": f"{self.train_lr[-1]:.2e}",
                            "grad_norm": f"{self.train_grad_norm[-1]:.2f}",
                        }
                        if is_best:
                            postfix["best"] = "yes"
                        progress_bar.set_postfix(postfix)
        finally:
            if hasattr(progress_bar, "close"):
                progress_bar.close()
            if _prof_ctx is not None:
                try:
                    _prof_ctx.__exit__(None, None, None)
                except Exception as exc:
                    LOGGER.warning(f"[profiler] __exit__ raised: {exc}")

        return step, best_val_loss, best_step, early_stopped

    # ------------------------------------------------------------------
    # Per-step helpers (preserved from previous trainer; tweaked to use
    # phase-local clip_grad_norm and scheduler-step flag).
    # ------------------------------------------------------------------

    def _prepare_forward_kwargs(self, batches: Any) -> dict:
        """Identity pass-through.

        With the CPU-pinned + packed-varlen prefix-KV path the suffix-only
        collate already places every needed tensor (``prefix_k_stacked``,
        ``prefix_v_stacked``, ``suffix_slots``, asymmetric
        ``cu_seqlens_q`` / ``cu_seqlens_k``) in the batch dict. Those
        kwargs flow into the attention layer via HF's standard
        ``**kwargs`` threading, and the packed-flash-attention dispatcher
        routes to the prefix-cache branch on ``prefix_k_stacked`` alone —
        no cache-object lookup is needed at forward time.

        This hook is kept for symmetry with the existing pipeline plumbing
        (and so future per-batch adjustments have a single place to land).
        """
        return batches

    def _install_replacement_routing(self, kwargs: dict) -> dict:
        """Install per-step replacement routing on the model.

        Called immediately before the model forward from
        :meth:`_batch_losses` / :meth:`_validate`. Pops
        ``physics_position_mask`` (and the derived ``physics_indices`` /
        ``prefix_indices``) from ``kwargs`` and broadcasts the indices to
        every :class:`ReplacementWrapper`. Keeping the walk outside the
        model forward keeps ``torch.compile`` happy (no Python-level
        mutation inside the traced graph).

        Works transparently for both the normal and prefix-KV-cached
        paths: the suffix-only collate emits a ``(B, S)`` mask sized to
        the suffix (all ones), and the matching indices are flat
        ``arange(ΣS)`` for physics / empty for prefix. Returns the
        cleaned kwargs dict.
        """
        # Drop replacement-routing keys whenever the backbone is not
        # being run (cached head training: only post-backbone tensors)
        # so they never leak into the head forward.
        _ROUTING_KEYS = ("physics_position_mask", "physics_indices", "prefix_indices")

        if "input_ids" not in kwargs:
            return {k: v for k, v in kwargs.items() if k not in _ROUTING_KEYS}

        raw_model = unwrap_model(self.model)
        mode = resolve_replacement_mask_mode(raw_model)
        repl_active = getattr(self, "_repl_active_cached", False)
        if mode != "physics_only" or not repl_active:
            return {k: v for k, v in kwargs.items() if k not in _ROUTING_KEYS}

        precomputed = kwargs.get("physics_position_mask", None)
        if precomputed is None:
            raise RuntimeError(
                "replacement_mask_mode='physics_only' requires a precomputed "
                "physics_position_mask in the batch (from gen_static_inputs / collate)."
            )

        # Pull replacement indices early so the kwargs cleanup below is
        # one pass. They're mandatory whenever replacement is active.
        physics_indices = kwargs.get("physics_indices", None)
        prefix_indices = kwargs.get("prefix_indices", None)
        kwargs = {k: v for k, v in kwargs.items() if k not in _ROUTING_KEYS}

        device = kwargs["input_ids"].device

        # One ``.item()`` sync per batch (cheap) computes the
        # structurally-uniform-mask bool. In suffix-only training
        # (``prefix_kv_cache: true``) the dataloader emits batches where
        # every input token is a physics token, so this is always True.
        all_physics = bool(precomputed.all().item())

        # ``all_physics=True`` → wrapper short-circuits to
        # ``self.trained(x)`` (no routing). Otherwise install the
        # precomputed per-token indices and the wrapper does
        # gather-scatter routing.
        set_replacement_all_physics(raw_model, all_physics)
        if all_physics:
            # No routing needed; clear any stale indices.
            set_replacement_indices(raw_model, None, None)
        else:
            if physics_indices is None or prefix_indices is None:
                raise RuntimeError(
                    "mixed-mask training requires precomputed physics_indices "
                    "and prefix_indices in the batch (collate-side derivation "
                    "from physics_position_mask). Got "
                    f"physics_indices={'set' if physics_indices is not None else 'None'}, "
                    f"prefix_indices={'set' if prefix_indices is not None else 'None'}."
                )
            phys = physics_indices.to(device=device, dtype=torch.long)
            pref = prefix_indices.to(device=device, dtype=torch.long)
            set_replacement_indices(raw_model, phys, pref)

        return kwargs

    def _clear_replacement_routing(self) -> None:
        """Clear any per-step position routing previously installed.

        No-op when replacement is not active or the model is not in
        ``physics_only`` masking mode.
        """
        raw_model = unwrap_model(self.model)
        mode = resolve_replacement_mask_mode(raw_model)
        if mode != "physics_only":
            return
        if getattr(self, "_repl_active_cached", False):
            set_replacement_all_physics(raw_model, False)
            set_replacement_indices(raw_model, None, None)
            

    def _batch_losses(self, batches: Any) -> torch.Tensor:
        """Compute the mean loss for a batch of events.

        Prefix-cache fast path: when the suffix-only collate is active,
        the batch already carries ``prefix_k_stacked`` etc. and the
        packed flash-attention dispatcher routes through the prefix
        branch. No trainer-side fan-out is needed.
        """
        kwargs = self._prepare_forward_kwargs(batches)
        kwargs = self._install_replacement_routing(kwargs)
        outputs = self.model(**kwargs)
        self._clear_replacement_routing()
        loss_by_particle = outputs["loss"]  # (N,) -- one loss per particle token
        return loss_by_particle.mean()

    def _advance_train_sampler_epoch(self) -> None:
        """Increment ``self._train_epoch_idx`` and reseed the train sampler.

        Called immediately before every re-``iter(self.train_loader)`` that
        crosses an epoch boundary (the StopIteration paths in
        ``_prefetch_batch`` and in the gradient-accumulation inner loop).
        No-op when ``self._per_epoch_resample`` is False, which preserves
        the original ``MultiDatasetBatchSampler`` bug bit-exactly. See
        the dynamic-subsample known issue.
        """
        self._train_epoch_idx += 1
        if self._per_epoch_resample:
            self.train_loader.batch_sampler.set_epoch(self._train_epoch_idx)

    def _prefetch_batch(self, loader_iter):
        """Fetch the next batch and start async GPU transfer on a side stream."""
        try:
            batches = next(loader_iter)
        except StopIteration:
            self._advance_train_sampler_epoch()
            loader_iter = iter(self.train_loader)
            batches = next(loader_iter)

        # The cached iterator already produces GPU tensors; only the regular
        # DataLoader path needs the H2D copy stream.
        first = next(iter(batches.values())) if isinstance(batches, dict) else None
        already_on_device = (
            torch.is_tensor(first)
            and first.device.type == self.device.type
            and (first.device.index == self.device.index if first.device.type == "cuda" else True)
        )
        if already_on_device:
            return batches, loader_iter

        # Adaptive micro-batching slices the CPU worker batch (before
        # attach_prefix_kv_to_batch). Skip the prefetch H2D so _step can
        # slice and run attach+H2D per micro.
        if getattr(self, "_adaptive_micro_enabled", False):
            return batches, loader_iter

        if self._prefetch_stream is None and self.device.type == "cuda":
            self._prefetch_stream = torch.cuda.Stream(device=self.device)
        if self._prefetch_stream is not None:
            with torch.cuda.stream(self._prefetch_stream):
                batches = self._to_device_batch(batches)
        else:
            batches = self._to_device_batch(batches)
        return batches, loader_iter

    def _wait_prefetch(self):
        """Synchronize the prefetch stream so the batch is ready on the default stream."""
        if self._prefetch_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._prefetch_stream)

    def _adaptive_micro_eligible(self, batch: Mapping[str, Any]) -> bool:
        """Whether this batch should be sliced by adaptive micro-batching.

        Returns False (silent fall-back to static behaviour) when any of:
            * Adaptive disabled by config.
            * No prefix-KV cache (e.g. head-only or pre-cache phases).
            * Batch lacks the prefix markers (non-PKV pipeline).
            * `single_process_for_prefix` is False (mixed-proc batch).
            * Batch is already on device (cached-iterator path).
            * Fewer than 2 events (nothing to split).
        """
        if not self._adaptive_micro_enabled:
            return False
        if self.prefix_kv_cache is None:
            return False
        proc_t = batch.get("proc_idx_per_event_for_prefix") if isinstance(batch, Mapping) else None
        if not torch.is_tensor(proc_t):
            return False
        single_t = batch.get("single_process_for_prefix")
        if not (torch.is_tensor(single_t) and bool(single_t.item())):
            return False
        # If the batch is already on GPU, slicing on CPU is moot; the
        # prefetch path also already skips H2D when adaptive is on, so
        # this only fires in unusual pipelines (cached iterator etc.).
        if proc_t.device.type != "cpu":
            return False
        if int(proc_t.numel()) <= 1:
            return False
        return True

    def _compute_micros(
        self, batch: Mapping[str, Any]
    ) -> tuple[int, list[Mapping[str, Any]]]:
        """Decide how many micros and slice the CPU batch accordingly.

        Returns ``(1, [batch])`` when adaptive is disabled or ineligible.
        Otherwise ``n_micro`` is the smallest split that keeps
        ``micro_B * (P + max_S) <= token_budget`` per micro.
        """
        if not self._adaptive_micro_eligible(batch):
            return 1, [batch]
        proc_t = batch["proc_idx_per_event_for_prefix"]
        suffix_t = batch["suffix_lens_per_event_for_prefix"]
        p0 = int(proc_t[0].item())
        prefix_len_map = self.prefix_kv_cache.prefix_lens
        if p0 not in prefix_len_map:
            return 1, [batch]
        P = int(prefix_len_map[p0])
        S_max = int(suffix_t.max().item())
        B = int(proc_t.numel())
        token_budget = max(1, int(self._adaptive_micro_token_budget))
        tokens = B * (P + S_max)
        n_micro = max(1, -(-tokens // token_budget))
        if n_micro <= 1:
            return 1, [batch]
        n_micro = min(n_micro, B)
        slices = slice_suffix_batch(batch, n_micro)
        return len(slices), slices

    @staticmethod
    def _is_already_on_device(batch: Mapping[str, Any], device: torch.device) -> bool:
        """Detect cached-iterator batches that are already GPU-resident."""
        if not isinstance(batch, Mapping) or len(batch) == 0:
            return False
        first = next(iter(batch.values()))
        if not torch.is_tensor(first):
            return False
        if first.device.type != device.type:
            return False
        if device.type == "cuda" and first.device.index != device.index:
            return False
        return True

    def _step(self, *, batches: Any, step: int) -> None:
        """Execute a single training step with gradient accumulation.

        Composes two accumulation axes:
            * Outer: ``G = self._grad_accum_steps`` loader-pulls per
              optimizer step (today's static accumulation).
            * Inner: when adaptive micro-batching is enabled and the
              pulled batch is eligible, the batch is sliced into
              ``n_micro`` event-slices that each fit the token budget.
              Per-micro loss is weighted by ``ev_count / (G*B)`` so the
              accumulated gradient is the per-event mean over ``G*B``
              events regardless of how chunks were sized. When adaptive
              is disabled or the batch is ineligible (e.g. cached
              iterator, no prefix cache), inner runs as one micro and
              the weighting reduces to ``1/G``, matching the static
              baseline.
        """
        G = self._grad_accum_steps

        # TensorBoard cadence — scalars are buffered in the SummaryWriter's
        # async queue, ``flush()`` is what touches disk.
        tb_write = (step % self._tb_every_n_steps == 0)
        tb_flush = (step % self._tb_flush_every_n_steps == 0)
        # Main-log progress cadence — every fraction-of-epoch, plus the
        # very first step and the last step of every epoch.
        end_of_epoch = (step % self._steps_per_epoch == 0)
        log_progress = (
            (step % self._log_every_frac_steps == 0) or (step == 1) or end_of_epoch
        )

        self.optimizer.zero_grad(set_to_none=True)

        # Accumulate the loss on-device as a detached scalar tensor. Calling
        # ``.item()`` here would force a ``cudaStreamSynchronize`` every
        # micro-step, blocking optimizer.step() scheduling. The Python value
        # is materialised once inside _log_training (fused with grad_norm).
        total_loss: torch.Tensor | None = None
        for g in range(G):
            if g > 0:
                try:
                    batches = next(self._loader_iter)
                except StopIteration:
                    self._advance_train_sampler_epoch()
                    self._loader_iter = iter(self.train_loader)
                    batches = next(self._loader_iter)

            n_micro, micros = self._compute_micros(batches)

            if n_micro > 1:
                B_g = int(batches["proc_idx_per_event_for_prefix"].numel())
            else:
                # Static path (or ineligible adaptive batch) — there's only
                # one "micro" and its weight is 1/G. B_g cancels out.
                B_g = 1

            for j, micro in enumerate(micros):
                is_last_micro = (g == G - 1) and (j == n_micro - 1)

                if n_micro > 1:
                    # Adaptive path: slice is a CPU dict; attach + H2D now.
                    ev_count = int(micro["proc_idx_per_event_for_prefix"].numel())
                    weight = ev_count / (G * B_g)
                    micro_dev = self._to_device_batch(micro)
                else:
                    # Static path: micro is the original batch. It might be
                    # CPU (if adaptive was eligible-then-skipped) or already
                    # on device (prefetch H2D path or cached iterator).
                    if not self._is_already_on_device(micro, self.device):
                        micro_dev = self._to_device_batch(micro)
                    else:
                        micro_dev = micro
                    weight = 1.0 / G

                ctx = self.model.no_sync() if (
                    hasattr(self.model, 'no_sync') and not is_last_micro
                ) else _nullcontext()

                with ctx:
                    loss = self._batch_losses(batches=micro_dev)
                    (loss * weight).backward()

                # Track total loss as a (per-event-mean over G*B events)
                # equivalent: each adaptive micro contributes
                # `ev_count/B_g * loss_micro_mean` to the per-batch mean,
                # which is then divided by G to average over the G pulled
                # batches.
                if n_micro > 1:
                    contribution = loss.detach() * (ev_count / B_g)
                else:
                    contribution = loss.detach()
                total_loss = (
                    contribution if total_loss is None else total_loss + contribution
                )

        avg_loss = total_loss / G  # 0-D GPU tensor, no autograd

        if self._clip_grad_norm:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                float(self._clip_grad_norm),
                error_if_nonfinite=False,
            )
        else:
            grad_norm = torch.nn.utils.get_total_norm(self.model.parameters())

        self.optimizer.step()

        if self._step_scheduler and self.scheduler is not None:
            self.scheduler.step()

        self._log_training(
            step=step,
            loss=avg_loss,
            grad_norm=grad_norm,
            tb_write=tb_write,
            tb_flush=tb_flush,
            log_progress=log_progress,
            end_of_epoch=end_of_epoch,
        )

    @torch.inference_mode()
    def _validate(self, *, step: int) -> float:
        """Run a full validation pass and return the aggregate loss.

        Validation runs the head with the same ``_full_noise_repeats`` as
        the current training phase. The val collate already emits the
        ``(xt_stack, t_stack, cfm_labels_stack)`` triple during full / replacement
        phases (per-phase loader rebuild lives in
        ``Experiment._setup_phase_loaders``), so the wiring is already in place.
        Since the head is well under 1% of backbone FLOPs, k>1 tightens
        the val-MSE estimate at negligible per-batch cost (~3% wall time
        at k=10) — strictly better than k=1 for early-stopping and
        best-checkpoint selection. Head phases force k=1 upstream at the
        experiment level (``desired_full_k = 1 if ptype == 'head' else …``).
        """
        self.model.eval()

        # Per-process validation aggregation, keyed by the canonical
        # global ``proc_id`` carried on every batch as
        # ``batch["proc_idx"]`` (see ``gen_static_data.py``). The
        # aggregator is sized to ``max(active_proc_id) + 1`` so we can
        # index it directly; slots whose proc_id no batch hits stay
        # zero and produce NaN on divide. ``active`` is the list of
        # proc_ids the val loader actually iterates — hold-outs
        # filtered out of ``_get_concat_val_dataset`` are absent, so
        # they cannot contribute a value or a key.
        active = list(getattr(self.val_loader, "active_proc_ids", []) or [])
        # ``per_proc`` is False when we cannot attribute losses to a
        # specific proc_id (e.g. a cached-iterator val loader, or a
        # config with ``use_vector_embedding=False`` so batches do not
        # carry the ``proc_idx`` field). In that case all losses go to
        # bucket 0 and the per-proc metric loop below is a no-op; the
        # aggregate val_loss is still correct.
        per_proc = bool(active)
        agg_size = int(max(active)) + 1 if per_proc else 1
        total_sums = torch.zeros(agg_size, device=self.device)
        total_counts = torch.zeros(agg_size, device=self.device)

        for batch_idx, batches in enumerate(self.val_loader):
            batches = self._to_device_batch(batches)
            kwargs = self._prepare_forward_kwargs(batches)
            kwargs = self._install_replacement_routing(kwargs)
            outputs = self.model(**kwargs)
            self._clear_replacement_routing()
            loss_by_particle = outputs["loss"]
            if per_proc and "proc_idx" in batches:
                proc_ids_t = batches["proc_idx"].view(-1)
                proc_id = int(proc_ids_t[0].item())
                # Single-process invariant: every position in this batch
                # must carry the same proc_id. Cheap O(B*S) check.
                assert (proc_ids_t == proc_ids_t[0]).all(), (
                    f"_validate received a mixed-process batch "
                    f"(proc_idx values differ within one batch). "
                    f"Per-process validation requires "
                    f"one_process_per_batch=True in the val loader."
                )
                # Hold-out leak guard: a hold-out proc must never reach
                # this loop; if it does, the val loader's filter has
                # regressed.
                assert proc_id in self._active_proc_id_set, (
                    f"_validate received proc_id={proc_id} which is not "
                    f"in the val loader's active_proc_ids="
                    f"{sorted(self._active_proc_id_set)}; a hold-out "
                    f"process leaked through the val loader filter."
                )
            else:
                proc_id = 0
            total_sums[proc_id] += loss_by_particle.sum()
            total_counts[proc_id] += loss_by_particle.numel()

        if dist.is_initialized():
            dist.all_reduce(total_sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_counts, op=dist.ReduceOp.SUM)

        if per_proc:
            for pid in active:
                name = self.proc_id_to_name.get(int(pid), str(int(pid)))
                metric = (
                    (total_sums[pid] / total_counts[pid]).item()
                    if total_counts[pid] > 0
                    else float("nan")
                )
                self.val_metrics[f"{name}.mse"].append(metric)

        val_loss = (
            (total_sums.sum() / total_counts.sum()).item()
            if total_counts.sum() > 0
            else float("nan")
        )
        self.val_loss.append(val_loss)
        self._log_eval(step=step)
        return float(val_loss)

    @torch.inference_mode()
    def _log_training(
        self,
        *,
        step: int,
        loss: torch.Tensor,
        grad_norm: Any,
        tb_write: bool,
        tb_flush: bool,
        log_progress: bool,
        end_of_epoch: bool,
    ) -> None:
        """Queue per-step metrics; drain conditionally.

        ``loss`` and (when a tensor) ``grad_norm`` arrive as 0-D GPU
        scalars. Stack them into a length-2 tensor and **defer**
        ``.tolist()`` (the CPU↔GPU sync) to ``_drain_metrics``. The CPU
        thread keeps queueing kernels while the GPU is still working
        on prior steps, instead of blocking on a per-step
        ``cudaStreamSynchronize``.

        Drain triggers (any of):
          - the queue has reached ``self._metrics_sync_every_n_steps``
          - ``log_progress=True`` (progress line needs Python floats)
          - ``end_of_epoch=True`` (epoch summary)
          - ``tb_flush=True`` (we're about to write to disk; ensure
            buffered scalars include this step)
        Outside those triggers the queue grows; each entry is 8 bytes.
        """
        if torch.is_tensor(grad_norm):
            fused = torch.stack(
                [loss.detach().reshape(()), grad_norm.detach().reshape(())]
            )
        else:
            # Scalar grad_norm path (unclipped, post-PyTorch-2.5
            # ``get_total_norm`` returns a tensor too — but keep the
            # branch for older paths and Python-float test stubs).
            loss_t = (
                loss.detach().reshape(())
                if torch.is_tensor(loss)
                else torch.tensor(float(loss))
            )
            grad_t = torch.tensor(float(grad_norm))
            fused = torch.stack([loss_t.to(loss_t.device), grad_t.to(loss_t.device)])

        lr_now = float(self.optimizer.param_groups[0]["lr"])
        self._pending_metrics.append((step, fused, tb_write, tb_flush, lr_now))

        should_drain = (
            log_progress
            or end_of_epoch
            or tb_flush
            or len(self._pending_metrics) >= self._metrics_sync_every_n_steps
        )
        if should_drain:
            self._drain_metrics()

        if log_progress:
            self._log_progress_line(step=step, end_of_epoch=end_of_epoch)

    def _drain_metrics(self) -> None:
        """Flush ``self._pending_metrics``: one CPU↔GPU sync, then
        populate history + TensorBoard for every queued step.

        No-op when the queue is empty. Safe to call from anywhere
        (validation entry, phase end, end-of-epoch).
        """
        if not self._pending_metrics:
            return

        pending = self._pending_metrics
        self._pending_metrics = []

        # Single ``.tolist()`` over the full pending stack — one
        # cudaStreamSynchronize regardless of how many steps were
        # queued.
        stacked = torch.stack([fused for (_, fused, *_rest) in pending])
        values = stacked.tolist()  # shape (N, 2)

        for (entry, vals) in zip(pending, values):
            step, _fused, tb_write, tb_flush, lr_now = entry
            loss_val, grad_val = vals

            self.train_loss.append(loss_val)
            self.train_lr.append(lr_now)
            self.train_grad_norm.append(grad_val)

            # Per-phase progress-line EMA — must be updated in step
            # order (the loop already iterates pending in order).
            a = self._progress_ema_alpha
            if self._progress_loss_ema is None:
                self._progress_loss_ema = loss_val
            else:
                self._progress_loss_ema = (1 - a) * self._progress_loss_ema + a * loss_val

            if tb_write and self.tb_writer is not None:
                global_step = step + self._phase_step_offset
                prefix = f"phase{self._phase_idx}_{self._phase_type}"
                self.tb_writer.add_scalar(f"{prefix}/train/loss", loss_val, step)
                self.tb_writer.add_scalar(f"{prefix}/train/lr", lr_now, step)
                self.tb_writer.add_scalar(f"{prefix}/train/grad_norm", grad_val, step)
                # Continuous global axis (sum of all phase steps so far)
                self.tb_writer.add_scalar("global/train/loss", loss_val, global_step)
                self.tb_writer.add_scalar("global/train/lr", lr_now, global_step)
                self.tb_writer.add_scalar("global/train/grad_norm", grad_val, global_step)

        # Flush once at the end of the drain if any of the queued
        # entries requested it. ``tb_flush`` is a cadence flag set in
        # ``_step``; it doesn't matter which queued step set it.
        if any(tb_flush for (_, _, _, tb_flush, _) in pending):
            if self.tb_writer is not None:
                self.tb_writer.flush()

    def _log_progress_line(self, *, step: int, end_of_epoch: bool) -> None:
        """Emit one training-progress line to the main log (rank 0 only)."""
        if not is_main_process():
            return
        epoch = step // max(1, self._steps_per_epoch)
        frac_in_epoch = (step % self._steps_per_epoch) / max(1, self._steps_per_epoch)
        if end_of_epoch:
            epoch -= 1  # the just-completed epoch
            frac_in_epoch = 1.0
        loss_ema = self._progress_loss_ema if self._progress_loss_ema is not None else float("nan")
        LOGGER.info(
            f"[P{self._phase_idx} {self._phase_type}] "
            f"epoch={epoch} frac={frac_in_epoch:.2f} step={step} "
            f"loss_ema={loss_ema:.4e} "
            f"lr={self.train_lr[-1]:.2e} "
            f"grad_norm={self.train_grad_norm[-1]:.2f}"
        )

    @torch.inference_mode()
    def _log_eval(self, *, step: int) -> None:
        if self.tb_writer is None:
            return
        global_step = step + self._phase_step_offset
        prefix = f"phase{self._phase_idx}_{self._phase_type}"
        self.tb_writer.add_scalar(f"{prefix}/val/loss", self.val_loss[-1], step)
        self.tb_writer.add_scalar("global/val/loss", self.val_loss[-1], global_step)
        for key, values in self.val_metrics.items():
            self.tb_writer.add_scalar(f"{prefix}/val/{key}", values[-1], step)
            self.tb_writer.add_scalar(f"global/val/{key}", values[-1], global_step)
        # Validation always flushes — visible in TB without waiting for the
        # next training-cadence flush window.
        self.tb_writer.flush()

    def _to_device_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        # non_blocking=True is safe here: _prefetch_batch wraps this in
        # self._prefetch_stream and _wait_prefetch issues a stream-ordered
        # wait before the default stream consumes the batch. The other
        # callers (micro-batch in _step, _validate) run on the default
        # stream, where subsequent ops are still
        # correctly ordered after the H2D copy via stream semantics.
        #
        # Prefix-KV-cache fast path: the suffix-only collate emits
        # lightweight markers instead of the heavy prefix K/V tensors
        # (see :meth:`BaseData._get_collate_fct_suffix_only`). Resolve
        # them here against the already-pinned cache before the H2D
        # loop, so the per-batch prefix tensors never enter worker→main
        # IPC. No-op when markers absent or cache None.
        attach_prefix_kv_to_batch(
            batch,
            self.prefix_kv_cache,
            attention_mode=self.prefix_attention_mode,
        )
        return {
            k: (v.to(self.device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()
        }

    # ------------------------------------------------------------------
    # Backbone caching for cached head-only training
    # ------------------------------------------------------------------

    def build_backbone_cache(
        self,
        *,
        train_loader=None,
        val_loader=None,
        prefix_kv_cache=None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Run the (frozen) backbone over train+val once and cache outputs.

        Returns two dicts of CPU-pinned tensors with keys
        ``("momentum_states", "cfm_target")``. The cache is consumed by
        :class:`CachedTensorDataset` / :class:`CachedBatchIterator` plus a
        ``postprocess_fn`` (installed by :meth:`BaseData.build_cached_loader`)
        that draws fresh ``(t, noise)`` per batch on GPU and optionally
        replicates the cached entries k-fold for multi-noise variance
        reduction — so cached head training is fully stochastic in the
        flow-matching draws and in the per-batch ordering.

        When ``prefix_kv_cache`` is supplied, the loaders must have been
        swapped to the suffix-only variant (see
        :meth:`BaseData._get_collate_fct_suffix_only`). Each forward then
        threads the per-process prefix KV through the backbone, cutting
        the backbone compute roughly in half for prompted configs.

        Caller is responsible for freezing the backbone before calling this
        and for ensuring the model is in eval mode (we set both as a
        safety net).
        """
        train_loader = train_loader or self.train_loader
        val_loader = val_loader or self.val_loader

        if prefix_kv_cache is not None:
            LOGGER.info(
                "[Backbone cache] Building CPU cache from train/val suffix-only loaders "
                "with per-process prefix KV cache (one backbone forward per process + "
                "suffix-only per-event forwards)…"
            )
        else:
            LOGGER.info("[Backbone cache] Building CPU cache from train/val loaders …")
        train_cache = self._cache_backbone_states(train_loader, prefix_kv_cache=prefix_kv_cache)
        val_cache = self._cache_backbone_states(val_loader, prefix_kv_cache=prefix_kv_cache)
        return train_cache, val_cache

    # Keys captured into the head-training cache. Only backbone-dependent
    # tensors are cached; ``(t, noise, xt, cfm_labels)`` are drawn fresh
    # every batch from ``cfm_target`` by the postprocess closure — see
    # :meth:`BaseData.build_cached_loader`.
    _CACHE_KEYS = ("momentum_states", "cfm_target")

    @torch.inference_mode()
    def _cache_backbone_states(self, loader, *, prefix_kv_cache=None) -> dict[str, torch.Tensor]:
        raw_model = unwrap_model(self.model)
        raw_model.eval()

        total_batches = len(loader)
        log_every = max(1, total_batches // 10)

        # Accumulate per-batch chunks and concat at the end. The earlier
        # ``total_n = total_batches * n_first`` pre-allocation strategy
        # silently assumed every batch has the same number of particles,
        # which breaks whenever the loader mixes processes with different
        # final-state multiplicities (e.g. 2-particle vs 3-particle
        # events). List-then-concat has the same peak CPU footprint for
        # the final tensor and a ~2× transient peak during ``torch.cat``,
        # which is acceptable for cache builds.
        chunks: dict[str, list[torch.Tensor]] = {k: [] for k in self._CACHE_KEYS}

        for batch_idx, raw_batches in enumerate(loader, start=1):
            batches = self._to_device_batch(raw_batches)
            # The suffix-only collate already carries ``prefix_k_stacked``
            # etc. in the batch dict when ``prefix_kv_cache`` is active,
            # so the packed-flash-attention dispatcher routes to the
            # prefix-cache branch automatically. Nothing extra to thread
            # in here.
            fwd_kwargs = batches
            momentum_states = raw_model(**fwd_kwargs, return_backbone_only=True, use_cache=False)
            chunks["momentum_states"].append(momentum_states.detach().to("cpu"))

            for k in self._CACHE_KEYS[1:]:
                if k not in raw_batches:
                    raise KeyError(
                        f"Backbone cache requires '{k}' in the batch but it was not present. "
                        "Caching is only supported for collate functions that emit the full "
                        f"{self._CACHE_KEYS} set."
                    )
                v = raw_batches[k]
                v_cpu = v.detach().to("cpu") if v.device.type != "cpu" else v.detach()
                chunks[k].append(v_cpu)

            if batch_idx == 1 or batch_idx % log_every == 0 or batch_idx == total_batches:
                LOGGER.info(
                    f"[Backbone cache] {batch_idx}/{total_batches} "
                    f"({100.0 * batch_idx / total_batches:.1f}%)"
                )

            del batches, momentum_states

        if not chunks["momentum_states"]:
            raise RuntimeError("Cannot build backbone cache from empty loader")

        cache: dict[str, torch.Tensor] = {}
        for k, pieces in chunks.items():
            concatenated = torch.cat(pieces, dim=0)
            # Pin the final cache tensor for fast async H2D in the
            # downstream cached head loader.
            cache[k] = concatenated.pin_memory() if not concatenated.is_pinned() else concatenated
            pieces.clear()
        offset = cache["momentum_states"].size(0)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        mem_mb = sum(v.nelement() * v.element_size() for v in cache.values()) / (1 << 20)
        LOGGER.info(f"[Backbone cache] {offset:,} samples on CPU pinned ({mem_mb:.0f} MB)")
        return cache

    # ==================== Checkpointing ====================

    # Background save thread: only one save can be in-flight at a time.
    _save_thread: threading.Thread | None = None

    def _wait_for_save(self) -> None:
        if self._save_thread is not None and self._save_thread.is_alive():
            self._save_thread.join()
            self._save_thread = None

    def _models_dir(self, target_dir: str | None = None) -> str:
        base = target_dir if target_dir is not None else self.run_dir
        path = os.path.join(str(base), "models")
        os.makedirs(path, exist_ok=True)
        return path

    def _ckpt_name(self, tag: str) -> str:
        """Per-phase checkpoint filename, e.g. ``model_run0_phase1_full_best.pt``."""
        return f"model_run{self.run_idx}_phase{self._phase_idx}_{self._phase_type}_{tag}.pt"

    @staticmethod
    def _torch_save(payload: Any, path: str, *, atomic: bool = False, backup_path: str | None = None) -> None:
        """Save a payload via ``torch.save`` (atomic option for crash safety)."""
        if backup_path and os.path.exists(path):
            os.replace(path, backup_path)

        if not atomic:
            torch.save(payload, path)
            return

        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)

        dir_fd = os.open(os.path.dirname(path), os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)

    def _snapshot_state_dicts_to_cpu(self, *, full: bool) -> dict[str, Any]:
        raw_model = unwrap_model(self.model)
        model_sd = {k: v.cpu() for k, v in raw_model.state_dict().items()}
        payload: dict[str, Any] = {"model": model_sd}

        # Record the position-mask mode used during this phase. Eval /
        # resume read it to reproduce the trained regime: ``"physics_only"``
        # means the replacement copies fired only at physics positions, so
        # a forward must install the same routing rather than running the
        # trained copy at every position. Stored at the top level. Omitted
        # when no replacement modules are installed (the helper returns
        # ``None``); when replacement IS installed the helper raises if the
        # mode was never set, so no silent default ever reaches disk.
        mode = resolve_replacement_mask_mode(raw_model)
        if mode is not None:
            payload["replacement_mask_mode"] = mode

        # Capture replacement-wrapper structure so the load path can
        # call ``apply_replacement`` before ``load_state_dict`` (the
        # state-dict keys go ``...frozen.weight`` / ``...trained.weight``,
        # which a vanilla module cannot accept).
        replacement_meta = collect_replacement_meta(raw_model)
        if replacement_meta is not None:
            payload["replacement_meta"] = replacement_meta

        if full and self.optimizer is not None:
            opt_sd = self.optimizer.state_dict()
            cpu_opt_sd = {
                "state": {
                    k: {
                        sk: sv.cpu() if torch.is_tensor(sv) else sv
                        for sk, sv in v.items()
                    }
                    for k, v in opt_sd["state"].items()
                },
                "param_groups": opt_sd["param_groups"],
            }
            payload["optimizer"] = cpu_opt_sd
            payload["scheduler"] = (
                self.scheduler.state_dict() if self.scheduler else None
            )

        return payload

    def save_checkpoint(
        self,
        step: int | None = None,
        *,
        filename: str | None = None,
        target_dir: str | None = None,
        full: bool = True,
        atomic: bool = True,
        backup: bool = True,
        log: bool = False,
        async_save: bool = True,
    ) -> str:
        """Save a checkpoint without blocking GPU training.

        Phase tracking fields (``phase_idx``, ``phase_step_offset``,
        ``global_step``) are stored in ``training_state`` so multi-phase
        runs can resume in the right phase.
        """
        self._wait_for_save()

        models_dir = self._models_dir(target_dir)
        filename = filename or f"model_run{self.run_idx}.pt"
        path = os.path.join(models_dir, filename)
        backup_path = (
            os.path.join(models_dir, filename.replace(".pt", "_prev.pt"))
            if (backup and atomic) else None
        )

        payload = self._snapshot_state_dicts_to_cpu(full=full)
        payload["step"] = int(step) if step is not None else None
        payload["training_state"] = {
            "step": int(step) if step is not None else None,
            "phase_idx": int(self._phase_idx),
            "phase_type": str(self._phase_type),
            "phase_step_offset": int(self._phase_step_offset),
            "global_step": (
                int(step) + int(self._phase_step_offset) if step is not None else None
            ),
            "best_val_loss": float(self.state.best_val_loss),
            "best_val_loss_step": int(self.state.best_step),
            "patience": int(self.state.patience),
        }

        LOGGER.info(f"Saving checkpoint {filename} at step {step} to {path} (async={async_save})")

        if async_save:
            def _bg_save():
                try:
                    self._torch_save(payload, path, atomic=atomic, backup_path=backup_path)
                    if log:
                        LOGGER.info(f"Saved {'checkpoint' if full else 'model'} to {path}")
                except Exception as e:
                    LOGGER.error(f"Background checkpoint save failed: {e}")

            self._save_thread = threading.Thread(target=_bg_save, daemon=True)
            self._save_thread.start()
        else:
            self._torch_save(payload, path, atomic=atomic, backup_path=backup_path)
            if log:
                LOGGER.info(f"Saved {'checkpoint' if full else 'model'} to {path}")

        return path

    def save_model(self, target_dir: str | None = None) -> str:
        """Save model state dict (no optimizer/scheduler). Synchronous."""
        self._wait_for_save()
        return self.save_checkpoint(
            target_dir=target_dir, full=False, atomic=False, backup=False,
            log=True, async_save=False,
        )

    def save_latest(self, step: int) -> str:
        return self.save_checkpoint(step, filename=f"model_run{self.run_idx}_latest.pt")

    def save_best(self, step: int) -> str:
        return self.save_checkpoint(
            step, filename=self._ckpt_name("best"),
            full=False, backup=False,
        )

    # ------------------------------------------------------------------
    # Global-best promotion across phases
    # ------------------------------------------------------------------

    def _promote_global_best(self) -> None:
        """Find the best phase checkpoint across all phases and load it.

        Called from :meth:`train` after the last phase finishes. Picks the
        phase with the lowest ``best_val_loss`` and loads its
        ``..._best.pt`` checkpoint into the in-memory model so subsequent
        evaluation runs on the best weights produced anywhere in the run.
        """
        if not self.phase_results:
            return
        finite = [
            r for r in self.phase_results
            if r.get("best_val_loss") is not None
            and float(r["best_val_loss"]) < float("inf")
        ]
        if not finite:
            return
        global_best = min(finite, key=lambda r: r["best_val_loss"])
        best_filename = (
            f"model_run{self.run_idx}_phase{global_best['phase_idx']}_"
            f"{global_best['type']}_best.pt"
        )
        src_path = os.path.join(self._models_dir(), best_filename)
        if not os.path.exists(src_path):
            LOGGER.warning(f"Global-best phase checkpoint missing: {src_path}")
            return
        try:
            ckpt = torch.load(src_path, map_location=self.device, weights_only=False)
            state_dict = ckpt["model"]
            if any(k.startswith("_orig_mod.") for k in state_dict):
                state_dict = {k.removeprefix("_orig_mod."): v for k, v in state_dict.items()}
            # drop duplicate compiled-head keys (see _load_checkpoint_into_model)
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith("_compiled_cfm_head.")}
            unwrap_model(self.model).load_state_dict(state_dict)
            LOGGER.info(
                f"Promoted global-best from phase {global_best['phase_idx']} "
                f"({global_best['type']}, val={global_best['best_val_loss']:.6f}): {src_path}"
            )
        except Exception as e:
            LOGGER.warning(f"Failed to load global-best checkpoint {src_path}: {e}")
