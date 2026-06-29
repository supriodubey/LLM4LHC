"""
Base experiment class for the JetLLM framework.

This module defines ``BaseExperiment``, the abstract base class that every
concrete experiment (e.g. parton-level, Drell-Yan) inherits from.  It
orchestrates the full experiment lifecycle:

    1. Setup  -- resolve run identity, seed, directories, logging, backend.
    2. Initialization -- physics, coordinate system, data, model.
    3. Training -- delegate to :class:`Trainer`.
    4. (Optional) Fine-tuning -- hook for subclass-specific post-training steps.
    5. Evaluation -- delegate to :class:`Evaluation` (sampling, classifier, plots).
    6. Teardown -- close TensorBoard writer, report timings.

The module also provides the ``register_experiment`` decorator and the global
``EXPERIMENTS`` registry dict so that new experiment types can be looked up by
name at runtime (used by Hydra config resolution).
"""

import numpy as np
import torch

import gc
import os, time, sys
from datetime import datetime
import random

from src.experiments.evaluation import Evaluation
from src.utils.logger import (
    LOGGER,
    MEMORY_HANDLER,
    FORMATTER,
    init_logger,
    log_uncaught_exceptions,
)
import src.utils.logger
import src.utils.coordinates as c

import zipfile
import logging
from pathlib import Path
from omegaconf import OmegaConf, open_dict

from src.utils.misc import get_device, DTYPE_MAP, get_rank, get_local_rank, get_world_size, is_main_process
from src.utils.helpers import get_eval_dir, resolve_phases

from src.experiments.data import BaseData
from src.experiments.trainer import Trainer

from src.utils.coordinates import BaseCoordinates
from torch.utils.tensorboard import SummaryWriter
import torch.distributed as dist

# Disable autograd anomaly detection for performance (enable during debugging)
torch.autograd.set_detect_anomaly(False)
# Prevent tokenizer parallelism warnings from HuggingFace
os.environ["TOKENIZERS_PARALLELISM"] = "False"


class BaseExperiment:
    """Abstract base class for all JetLLM experiments.

    Subclasses must implement:
        - ``init_physics``   -- set up process-specific physics (particle counts, etc.)
        - ``init_model``     -- build and load the neural network
        - ``init_data``      -- load and preprocess training / validation data
        - ``init_static_data`` -- prepare any static (non-trainable) tensors needed by the model
        - ``sample_process`` -- generate events for a given physics process during evaluation

    The main entry point is ``__call__``, which runs the full lifecycle:
    ``init_physics -> init_coordinates -> init_data -> init_model ->
    init_static_data -> train -> evaluate``.
    """

    def __init__(self, cfg):
        """
        Args:
            cfg: Hydra/OmegaConf configuration object containing all experiment,
                 model, data, training, and evaluation parameters.
        """
        self.cfg = cfg

        self.model = None       # The neural network (set by init_model)
        self.processor = None   # Optional tokenizer / processor for the model

        self.modelname: str = None
        self.coordinates: BaseCoordinates = None  # Coordinate transform (e.g. pT/eta/phi)

        self.warm_start: bool = None   # Whether this run warm-starts from a previous checkpoint
        self.resume: bool = False      # Whether we are resuming a partially completed run

        # Training history -- populated after training completes
        self.train_lr: list[float] = None
        self.train_loss: list[float] = None
        self.val_loss: list[float] = None
        self.train_grad_norm: list[float] = None
        self.val_metrics: dict[str, list[float]] = None

        self.tb_writer = None           # TensorBoard SummaryWriter (or None if save=False)
        self.training_state = None
        self.resume_checkpoint = None   # Loaded checkpoint dict when resuming

        self.trainer: Trainer = None
        self.optimizer = None
        self.scheduler = None

        self.data: BaseData | None = None  # Holds all datasets and dataloaders

    def __call__(self):
        """Run the full experiment lifecycle.

        Execution order:
            1. Initialize DDP process group (so rank/world_size are available below)
            2. Resolve run identity (name, directory, resume vs. new vs. warm-start)
            3. Set random seeds for reproducibility
            4. Create output directories
            5. Initialize logging (console + file + TensorBoard)
            6. Initialize compute backend (device, dtype, CUDA flags)
            7. Execute ``full_run`` (init -> train -> evaluate -> plot)
        """
        self._init_ddp_process_group()
        self._resolve_run_identity()
        self._set_seed()
        self._init_directory()
        self._init_logger()
        self._init_backend()

        git_hash = os.popen("git rev-parse HEAD").read().strip()
        LOGGER.info(
            f"### Starting experiment {self.cfg.exp_name}/{self.cfg.run_name} "
            f"(jobid={self.cfg.jobid}) (git_hash={git_hash}) ###"
        )
        self.full_run()

        # flush buffered log messages if logger was never fully initialized
        # (e.g. if save=False and no file handler was attached)
        if not src.utils.logger.LOGGING_INITIALIZED:
            stream_handler = logging.StreamHandler()
            stream_handler.setLevel(logging.DEBUG)
            MEMORY_HANDLER.setTarget(stream_handler)
            MEMORY_HANDLER.close()

    def full_run(self):
        """Core experiment pipeline: init -> train -> finetune -> evaluate -> report.

        This method is called by ``__call__`` after all infrastructure (logging,
        directories, backend) is ready.  It persists the config and git state for
        reproducibility, then proceeds through the four main stages.
        """
        t0 = time.time()

        # save config (both a generic copy and a run-index-specific copy).
        # Rank-0 only — non-master ranks would race on the same files.
        LOGGER.debug(OmegaConf.to_yaml(self.cfg))
        if is_main_process():
            self._save_config("config.yaml")
            self._save_config(f"config_{self.cfg.run_idx}.yaml")
            self._save_git_info()

        # --- Initialization stage ---
        self.init_physics()        # Define physics process (particle content, etc.)
        self.init_coordinates()    # Set up coordinate system (pT/eta/phi, etc.)
        self.init_data()           # Load and preprocess data

        # Skip model construction when only re-plotting (no training, no sampling).
        # The model is expensive to build (loads pretrained weights, reserves GPU memory)
        # and is not needed if samples already exist on disk.
        _needs_model = self.cfg.train or (
            self.cfg.evaluate and getattr(self.cfg.evaluation, "sample", True)
        )
        if _needs_model:
            self.init_model()          # Build / load the neural network
            self.init_static_data()    # Prepare static tensors (e.g. image tokens, masks)
        else:
            LOGGER.info("Skipping model construction (train=false, sample=false)")

        # --- Training stage ---
        if self.cfg.train:
            self.train()
            # Free training resources (dataloaders, trainer) before evaluation
            # to reduce peak GPU memory
            self.data.del_data_loaders()
            del self.trainer
            self.trainer = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # --- Fine-tuning hook (no-op by default) ---
        self.finetune()

        # --- Evaluation stage (sampling + classifier + plots) ---
        # All ranks enter so multi-GPU sampling can split work across ranks;
        # ``Evaluation.run`` keeps test-MSE / classifier / plotting rank-0-only
        # via internal ``is_main_process()`` gates and barriers.
        if self.cfg.evaluate:
            Evaluation(self).run()

        # Log peak GPU memory usage
        if self.device.type == "cuda" and torch.cuda.is_available():
            max_used = torch.cuda.max_memory_allocated()
            max_total = torch.cuda.mem_get_info()[1]
            LOGGER.info(
                f"GPU RAM information: max_used = {max_used/1e9:.3} GB, max_total = {max_total/1e9:.3} GB"
            )

        if self.tb_writer is not None:
            self.tb_writer.close()

        # DDP cleanup
        if self.cfg.backend.ddp:
            if dist.is_initialized():
                dist.destroy_process_group()

        dt = time.time() - t0
        LOGGER.info(
            f"Finished experiment {self.cfg.exp_name}/{self.cfg.run_name} after {dt/60:.2f}min = {dt/60**2:.2f}h"
        )

    def finetune(self):
        """Hook called after training and before evaluation. Override in subclasses."""
        pass

    def train(self):
        """Run multi-phase training (or a single full phase if no phases configured).

        For each phase:
            1. Build the appropriate train / val loaders. ``head`` phases first
               run the regular loaders through the (now-frozen) backbone via
               :meth:`Trainer.build_backbone_cache`, then swap to the cached
               iterator before the loop starts.
            2. Hand the loaders to the trainer via :meth:`Trainer.set_loaders`.
            3. Call :meth:`Trainer.run_phase` for that phase.

        Single-phase configs (``cfg.training.phases is None``) hit the
        synthesised one-element fallback inside :func:`resolve_phases`, so
        the legacy behaviour is preserved.

        After all phases finish, the global best across phases is loaded
        into the in-memory model so evaluation runs on it.
        """
        # Default loaders are created once and reused by full phases. Head
        # phases will override them inside the loop and restore on cleanup.
        self.data.create_dataloaders()

        # Compute legacy iteration counts so any code reading them keeps
        # working (these only reflect the *first* loader; phase configs
        # override loop length internally via per-phase epochs).
        with open_dict(self.cfg):
            self.cfg.training.iterations_per_epoch = len(self.data.train_loader)
            self.cfg.training.iterations = (
                self.cfg.training.iterations_per_epoch * self.cfg.training.epochs
            )

        self.trainer = Trainer(
            train_cfg=self.cfg.training,
            model=self.model,
            train_loader=self.data.train_loader,
            val_loader=self.data.val_loader,
            run_dir=str(self.cfg.run_dir),
            run_idx=int(self.cfg.run_idx),
            proc_id_to_name=self.data.get_proc_id_to_name(),
            eval_dir=str(self.cfg.eval_dir),
            optimizer=None,
            scheduler=None,
            tb_writer=self.tb_writer,
            # Both ``save`` and ``save_latest_ckpt`` are now policy-fixed
            # to True — checkpoints are mandatory, never config-controlled.
            save=True,
            save_latest_ckpt=True,
            device=self.device,
            resume_checkpoint=self.resume_checkpoint,
        )

        # Resolve phases (single full phase by default). DDP-specific
        # safety overrides happened earlier in ``_resolve_run_identity``
        # so the wrapper built by ``init_model`` already uses the right
        # ``static_graph`` / ``find_unused_parameters`` settings.
        phases = resolve_phases(self)

        # Resume metadata: which phase to restart in, and how many global
        # steps were already completed before that phase started.
        resume_ts = (self.resume_checkpoint or {}).get("training_state") or {}
        start_phase_idx = int(resume_ts.get("phase_idx", 0))
        step_offset = int(resume_ts.get("phase_step_offset", 0))
        phase_resume = self.resume_checkpoint if self.resume_checkpoint else None

        for idx, phase_cfg in enumerate(phases):
            if idx < start_phase_idx:
                LOGGER.info(f"Skipping completed phase {idx} ({phase_cfg['type']})")
                continue
            resume_ckpt = phase_resume if idx == start_phase_idx else None
            phase_resume = None

            self._setup_phase_loaders(phase_cfg)
            _, _, final_step = self.trainer.run_phase(
                phase_cfg=phase_cfg,
                phase_idx=idx,
                step_offset=step_offset,
                resume_checkpoint=resume_ckpt,
            )
            step_offset += int(final_step)
            self._teardown_phase_loaders(phase_cfg)

        # Promote global best model across phases (loads into in-memory model)
        self.trainer._promote_global_best()

        # Save final model snapshot for evaluation
        if self.cfg.save and is_main_process():
            self.trainer.save_model()
            if self.cfg.eval_dir is not None and Path(self.cfg.eval_dir).resolve() != Path(self.cfg.run_dir).resolve():
                self.trainer.save_model(target_dir=str(self.cfg.eval_dir))

        # Copy training history from the Trainer for later plotting / logging
        self.train_lr = self.trainer.train_lr
        self.train_loss = self.trainer.train_loss
        self.val_loss = self.trainer.val_loss
        self.train_grad_norm = self.trainer.train_grad_norm
        self.val_metrics = self.trainer.val_metrics

        self.data.del_data_loaders()

    # ------------------------------------------------------------------
    # Phase loader management
    # ------------------------------------------------------------------

    def _setup_phase_loaders(self, phase_cfg: dict) -> None:
        """Build the train / val loaders for the upcoming phase.

        Three modes are supported:

        * **head** — backbone (and any replacement copies) frozen, ``momentum_states`` cache
          built once via the standard loader, then a
          :class:`CachedBatchIterator` is installed on the trainer.
          When ``use_prefix_kv_cache=True`` the per-process prefix KV is
          precomputed first, the suffix-only collate is installed for
          the duration of the cache build, and the cache is discarded
          plus loaders rebuilt once the build returns — the head
          training pass itself uses only the post-backbone cached
          tensors and never touches the prefix again.
        * **replacement + use_prefix_kv_cache=True** — replacement modules
          are injected inside ``Trainer.run_phase``; we first build a
          per-process prefix-KV cache, install it on the trainer, and
          swap the loaders to a suffix-only collate variant.
        * everything else — regular loaders are passed through unchanged.
        """
        ptype = phase_cfg["type"]
        # Always start by clearing any previously installed prefix cache.
        if hasattr(self.trainer, "set_prefix_kv_cache"):
            self.trainer.set_prefix_kv_cache(None)

        # Rebuild the raw train/val loaders whenever the multi-noise CFM
        # draw count for the upcoming phase differs from what the data
        # object is currently carrying. The collate captures
        # ``self.full_noise_repeats`` at worker-spawn time, so we have to
        # respawn workers to propagate the new value. Head phases run the
        # cache-build over the raw loaders *once* before switching to a
        # cached iterator, so they care too — for a head phase following
        # a k>1 full phase we reset the collate to k=1 to avoid pointless
        # k-fold ``(xt_stack, t_stack, cfm_labels_stack)`` emissions
        # during the single backbone-cache pass.
        desired_full_k = 1 if ptype == "head" else int(phase_cfg.get("full_noise_repeats", 1))
        current_full_k = int(getattr(self.data, "full_noise_repeats", 1))
        if desired_full_k != current_full_k:
            self.data.full_noise_repeats = desired_full_k
            self.data.del_data_loaders()
            self.data.create_dataloaders()

        if ptype == "replacement" and bool(phase_cfg.get("use_prefix_kv_cache", False)):
            # Pre-freeze the backbone before the cache-build pass, mirroring
            # the head branch below. The trainability check inside
            # ``get_prefix_lengths_per_process`` reads the current
            # ``requires_grad`` state, so without this call layers /
            # visual / embed_tokens still carry ``requires_grad=True``
            # and the check refuses with ``force_zero=['layers', ...]``.
            # Replacement modules are injected later in
            # ``Trainer.run_phase``, so none exist yet here.
            # ``keep_custom_embeddings_trainable=True`` matches what
            # ``run_phase`` re-applies immediately after injection, so the
            # trainability graph the check sees is the graph the training
            # loop will run under.
            from src.utils.misc import unwrap_model
            raw = unwrap_model(self.model)
            if hasattr(raw, "freeze_backbone"):
                raw.freeze_backbone(
                    keep_custom_embeddings_trainable=True,
                )
            self._setup_prefix_kv_cache_phase(phase_cfg)
            return

        if ptype != "head":
            # A non-head phase reaching here did not set up the prefix cache
            # above (only "replacement" does). Fail loud rather than silently
            # ignore a requested cache (per the fail-loud config rule).
            if bool(phase_cfg.get("use_prefix_kv_cache", False)):
                raise ValueError(
                    f"use_prefix_kv_cache=true is only supported for 'head' and "
                    f"'replacement' phases, not {ptype!r}."
                )
            self.trainer.set_loaders(
                train_loader=self.data.train_loader,
                val_loader=self.data.val_loader,
            )
            return

        # Head phase: freeze the backbone first, then run it once over the
        # regular train+val loaders to populate the cache.
        from src.utils.misc import unwrap_model
        raw = unwrap_model(self.model)
        if hasattr(raw, "freeze_backbone"):
            raw.freeze_backbone()

        use_pkv = bool(phase_cfg.get("use_prefix_kv_cache", False))
        if use_pkv:
            # Build a per-process prefix-KV cache and install suffix-only
            # loaders ONLY for the duration of the cache build. The
            # frozen backbone + physics_only-like zero prefix delta for
            # head phases makes the cache numerically exact. After the
            # build we discard the PKV cache and the suffix-only loaders
            # — head training consumes only post-backbone tensors so
            # neither is needed during the training loop.
            pkv_cache = self._build_prefix_kv_cache_for_head(phase_cfg)
        else:
            pkv_cache = None
            self.trainer.set_loaders(
                train_loader=self.data.train_loader,
                val_loader=self.data.val_loader,
            )

        train_cache, val_cache = self.trainer.build_backbone_cache(
            prefix_kv_cache=pkv_cache,
        )

        if use_pkv:
            # Tear down the PKV-only machinery before installing the
            # cached head loaders. Restoring Full static data MUST
            # precede create_dataloaders — the rebuilt wrappers bind
            # to whatever ds.static_data points at, and create_dataloaders
            # asserts that no SuffixStaticData survives into a non-PKV
            # path.
            if hasattr(self.trainer, "set_prefix_kv_cache"):
                self.trainer.set_prefix_kv_cache(None)
            self.data.del_data_loaders()
            self.data.restore_full_static_data()
            self.data.create_dataloaders()

        if "cached_batch_size" in phase_cfg:
            raise ValueError(
                "training.phases[*].cached_batch_size has been renamed to "
                "head_batch_size. Update your config to use "
                "`head_batch_size: <N>` instead."
            )
        # Per-phase batch size for the head training loop (cached backbone
        # hidden states + optional CFM noise repeats). Falls back to
        # training.batch_size when unset.
        head_bs = int(
            phase_cfg.get(
                "head_batch_size",
                getattr(self.cfg.training, "batch_size", 64),
            )
        )
        loader_mode = str(phase_cfg.get("cached_loader", "iterator"))
        head_k = int(phase_cfg.get("head_noise_repeats", 1))
        self.data.build_cached_loader(
            train_cache=train_cache,
            val_cache=val_cache,
            batch_size=head_bs,
            device=str(self.device),
            loader_mode=loader_mode,
            head_noise_repeats=head_k,
        )
        # Hand the cached loaders to the trainer for the head loop
        self.trainer.set_loaders(
            train_loader=self.data.train_loader,
            val_loader=self.data.val_loader,
        )

    def _build_prefix_kv_cache_for_head(self, phase_cfg: dict):
        """Precompute per-process prefix KV and install suffix-only
        loaders — shared with :meth:`_setup_prefix_kv_cache_phase` but
        scoped to the head-phase cache build only.

        Returns the built :class:`PrefixKVCache` or ``None`` when the
        static data doesn't expose prefix positions (in which case we
        fall back to the standard cache-build path).
        """
        from src.networks.prefix_kv_cache import build_prefix_kv_cache
        from src.utils.misc import unwrap_model

        special_token = str(phase_cfg.get("prefix_cache_special_token", "event_start"))
        drift_threshold = float(phase_cfg.get("prefix_cache_drift_threshold", 1e-2))
        run_drift_check = bool(phase_cfg.get("prefix_cache_drift_check", True))

        raw = unwrap_model(self.model)
        # Pass the unwrapped model so the prefix length reflects the
        # current trainability graph (any upstream-trainable module that
        # injects inside the default prefix will shorten the safe cut
        # or — if it spans the full sequence — raise).
        prefix_lens = self.data.get_prefix_lengths_per_process(
            special_token=special_token, model=raw,
        )
        if not prefix_lens:
            LOGGER.warning(
                "[PrefixKVCache/head] No prefix lengths derivable from static data — "
                "falling back to standard backbone cache build."
            )
            self.trainer.set_loaders(
                train_loader=self.data.train_loader,
                val_loader=self.data.val_loader,
            )
            return None

        process_prefixes = self.data.get_prefix_kwargs_per_process(raw, prefix_lens)
        cache = build_prefix_kv_cache(
            raw,
            process_prefixes=process_prefixes,
            device=self.device,
            drift_threshold=drift_threshold,
            run_drift_check=run_drift_check,
            process_names=self.data.get_proc_id_to_name(),
        )

        # Install the suffix-only loaders for the duration of the build.
        # Unlike the replacement phase we do NOT register the cache on the
        # trainer (``set_prefix_kv_cache``) — only the cache-build path
        # needs it, and it receives ``prefix_kv_cache=…`` directly.
        self._install_suffix_only_loaders(phase_cfg, cache)
        return cache

    def _setup_prefix_kv_cache_phase(self, phase_cfg: dict) -> None:
        """Build the prefix-KV cache for a replacement phase and install the
        suffix-only loaders. This is the "fast path" for replacement training
        with ``physics_only`` position masking — see
        ``src/networks/prefix_kv_cache.py``.

        The phase order matters: replacement modules are injected later in
        ``Trainer.run_phase`` (after this function returns), so the cache
        here is built **before** injection. That's actually what we want —
        with ``physics_only`` masking the replacement copies fire only at
        physics positions, so the prefix forward output (text-prefix
        positions only) is identical whether replacement is present or not,
        and building the cache pre-injection is correct.
        """
        from src.networks.prefix_kv_cache import build_prefix_kv_cache
        from src.utils.misc import unwrap_model

        # ---- The cache is only valid if the trained adaptation never
        # changes the model's output at the text-prefix positions, i.e. the
        # replacement copies fire only at physics positions. That holds by
        # construction (``apply_phase_replacement`` installs ``physics_only``
        # masking), and ``get_prefix_lengths_per_process`` below raises if any
        # trainable upstream module reaches into the prefix. The legacy
        # ``physics_position_mask`` key is rejected by ``resolve_phases``, so this
        # read is just a defensive default and the warning never fires here.
        mask_mode = str(phase_cfg.get("physics_position_mask", "physics_only")).strip().lower()
        if mask_mode != "physics_only":
            LOGGER.warning(
                "[PrefixKVCache] use_prefix_kv_cache=True but "
                f"physics_position_mask='{mask_mode}' (expected 'physics_only'). "
                "The cached prefix KV is computed once at phase entry and never "
                "refreshed; with non-physics-only masking the replacement copies can "
                "modify the prefix output every step, so the cache will become "
                "stale immediately and training will operate on an out-of-date "
                "prefix. Forward outputs stay numerically consistent (the cached "
                "values are used as past_key_values), but they no longer reflect "
                "the current model. Set physics_position_mask='physics_only' or "
                "use_prefix_kv_cache=false."
            )

        special_token = str(phase_cfg.get("prefix_cache_special_token", "event_start"))
        drift_threshold = float(phase_cfg.get("prefix_cache_drift_threshold", 1e-2))
        run_drift_check = bool(phase_cfg.get("prefix_cache_drift_check", True))

        raw = unwrap_model(self.model)
        # Compute per-process prefix lengths from the static data. The
        # unwrapped model is passed so the cut reflects the current
        # trainability graph — any upstream-trainable module injecting
        # inside the default prefix shortens the safe cut (or raises
        # when it spans the full sequence). Generalizes the existing
        # `physics_only` replacement guard above for non-replacement upstream
        # modules (mass_adapter, process_embedding, …).
        prefix_lens = self.data.get_prefix_lengths_per_process(
            special_token=special_token, model=raw,
        )
        if not prefix_lens:
            LOGGER.warning(
                "[PrefixKVCache] No prefix lengths derivable from static data — "
                "falling back to the standard (non-cached) path for this phase."
            )
            self.trainer.set_loaders(
                train_loader=self.data.train_loader,
                val_loader=self.data.val_loader,
            )
            return

        # Build the cache. Each entry runs the backbone once on the
        # process's prefix kwargs (input_ids + whatever position/image
        # tensors this backbone injects into the prefix) and stores the
        # per-layer KV.
        process_prefixes = self.data.get_prefix_kwargs_per_process(raw, prefix_lens)
        cache = build_prefix_kv_cache(
            raw,
            process_prefixes=process_prefixes,
            device=self.device,
            drift_threshold=drift_threshold,
            run_drift_check=run_drift_check,
            process_names=self.data.get_proc_id_to_name(),
        )
        self.trainer.set_prefix_kv_cache(cache)
        # Forward the configured attention mode to the trainer's per-batch
        # ``attach_prefix_kv_to_batch`` hook. ``stacked`` keeps the legacy
        # K_full path; ``hydragen_dq_triton`` selects the split prefix
        # kernel. Per-phase override falls back to the global
        # ``cfg.training.prefix_attention_mode``.
        self.trainer.prefix_attention_mode = str(
            phase_cfg.get(
                "prefix_attention_mode",
                getattr(self.cfg.training, "prefix_attention_mode", "stacked"),
            )
        )

        # Now swap to suffix-only loaders. The collate strips the prefix
        # from each per-sample input and emits packed-varlen suffix
        # tensors plus the per-layer prefix K,V tensors pre-placed in
        # the final packed positions — see
        # :meth:`BaseData._get_collate_fct_suffix_only` and
        # :func:`pack_prefix_into_batch`.
        self._install_suffix_only_loaders(phase_cfg, cache)

    def _install_suffix_only_loaders(self, phase_cfg: dict, prefix_kv_cache) -> None:
        """Replace the data loaders with suffix-only variants.

        The packed-varlen prefix path supports mixed-proc batches, so the
        sampler's ``one_process_per_batch`` is taken from ``cfg.training``
        — no prefix-cache-specific override needed. The new order /
        grouping knobs (``batch_process_order``,
        ``same_process_grad_accum``) are read from ``phase_cfg`` first
        (so per-phase ``gradient_accumulation_steps`` overrides are
        honored) and fall back to ``cfg.training``.
        """
        from torch.utils.data import DataLoader

        # Drop the existing loaders first, then swap each dataset's
        # static_data from Full → Suffix. The Suffix variant drops
        # image / image_grid / image_mask and pre-slices every
        # prefix-side field so the DataLoader worker no longer pickles
        # prefix-only tensors per sample. The original StaticData is
        # stashed on the dataset for restoration at phase teardown.
        self.data.del_data_loaders()
        self.data.swap_in_suffix_static_data(
            prefix_kv_cache=prefix_kv_cache,
            special_tokens_id=self.data.special_tokens_id,
        )
        # Free the per-process prefix-only static data (e.g.
        # ``pixel_values`` for Qwen3-VL — ~30–50 GB at ~1500 procs).
        # The suffix-only collate / loader never reads these during
        # the prefix-cached phase; their information is baked into
        # the prefix KV cache. Restored by
        # :meth:`BaseData.rehydrate_prefix_only_static` at phase
        # teardown before :meth:`restore_full_static_data` runs.
        self.data.evict_prefix_only_static()

        # Re-derive the same samplers / datasets as create_dataloaders, but
        # with the suffix-only collate.
        from src.utils.sampler import MultiDatasetBatchSampler, resolve_sampler_order_and_group
        from src.utils.misc import get_rank, get_world_size

        pad_token_id = self.data.processor.tokenizer.pad_token_id
        train_ds = self.data._get_concat_train_dataset()
        val_ds = self.data._get_concat_val_dataset()

        ddp = self.cfg.backend.ddp
        rank = get_rank() if ddp else 0
        world_size = get_world_size() if ddp else 1

        one_process_per_batch = bool(getattr(self.cfg.training, "one_process_per_batch", False))
        phase_accum = int(phase_cfg.get(
            "gradient_accumulation_steps",
            getattr(self.cfg.training, "gradient_accumulation_steps", 1),
        ))
        phase_order = str(phase_cfg.get(
            "batch_process_order",
            getattr(self.cfg.training, "batch_process_order", "interleaved"),
        ))
        phase_same_accum = phase_cfg.get(
            "same_process_grad_accum",
            getattr(self.cfg.training, "same_process_grad_accum", 1),
        )
        train_order, train_group_size = resolve_sampler_order_and_group(
            one_process_per_batch=one_process_per_batch,
            batch_process_order=phase_order,
            same_process_grad_accum=phase_same_accum,
            gradient_accumulation_steps=phase_accum,
        )

        # Mirror ``data.create_dataloaders``: honor ``dynamic_subsample``
        # in the suffix-only train sampler. The per-epoch cap is the
        # train fraction of ``dynamic_subsample`` (see the matching
        # multiplication and rationale in ``partonlevel/data.py`` and
        # the partition logic in ``partonlevel/dataset.py``).
        dyn_sub = self.cfg.data.get("dynamic_subsample", None)
        max_train_per_proc = (
            int(dyn_sub * self.cfg.data.train_test_val[0]) if dyn_sub is not None else None
        )
        train_sampler = MultiDatasetBatchSampler(
            dataset_lengths=[len(ds) for ds in train_ds.datasets],
            shuffle=True,
            batch_size=self.cfg.training.batch_size,
            drop_last=True,
            one_process_per_batch=one_process_per_batch,
            batch_process_order=train_order,
            group_size=train_group_size,
            rank=rank,
            world_size=world_size,
            max_per_dataset_per_epoch=max_train_per_proc,
        )
        val_sampler = MultiDatasetBatchSampler(
            dataset_lengths=[len(ds) for ds in val_ds.datasets],
            shuffle=False,
            batch_size=self.cfg.training.val_batch_size,
            drop_last=True,
            one_process_per_batch=one_process_per_batch,
            batch_process_order="sequential",
            rank=rank,
            world_size=world_size,
        )

        collate_kwargs = dict(
            pad_token_id=pad_token_id,
            special_tokens_id=self.data.special_tokens_id,
            vector_embd_config=self.data.vector_embd_config,
            pad_sequence=False,                    # padding breaks per-event suffix lengths
            prefix_kv_cache=prefix_kv_cache,
        )
        train_collate = self.data._get_collate_fct_suffix_only(rotation_augmentation=True, **collate_kwargs)
        val_collate = self.data._get_collate_fct_suffix_only(rotation_augmentation=False, **collate_kwargs)

        self.data.train_loader = self.data._make_dataloader(train_ds, train_sampler, train_collate)
        self.data.val_loader = self.data._make_dataloader(val_ds, val_sampler, val_collate)

        # Mirror the active_proc_ids attachment from
        # ``data.create_dataloaders`` (lines 996-997). Without it, the
        # trainer's ``_rebuild_val_metric_keys`` sees an empty active
        # list and never re-appends to the pre-existing val_metrics
        # keys → IndexError in ``_log_eval`` at the first val pass.
        self.data.train_loader.active_proc_ids = [
            int(d._proc_id_cached) for d in train_ds.datasets
        ]
        self.data.val_loader.active_proc_ids = [
            int(d._proc_id_cached) for d in val_ds.datasets
        ]

        self.trainer.set_loaders(
            train_loader=self.data.train_loader,
            val_loader=self.data.val_loader,
        )
        LOGGER.info(
            f"[PrefixKVCache] Installed suffix-only loaders "
            f"(train batches={len(self.data.train_loader)}, "
            f"val batches={len(self.data.val_loader)})"
        )

    def _teardown_phase_loaders(self, phase_cfg: dict) -> None:
        """Tear down any phase-specific loaders. After a head phase or a
        prefix-cached replacement phase, recreate the regular DataLoaders so
        the next phase has fresh state."""
        ptype = phase_cfg["type"]
        if ptype not in ("head", "replacement"):
            return
        # Clear prefix cache state on the trainer
        if hasattr(self.trainer, "set_prefix_kv_cache"):
            self.trainer.set_prefix_kv_cache(None)
        # Drop the suffix-only / cached iterator loader first. The
        # dataset-level static_data restore has to happen *before*
        # create_dataloaders so the rebuilt loaders bind to the full
        # (non-stripped) static data again. Missing this swap would
        # let SuffixStaticData leak into the next non-PKV phase — the
        # collate would then see pre-sliced input_ids and emit
        # malformed batches.
        self.data.del_data_loaders()
        # Repopulate prefix-only static fields evicted at phase enter
        # before restoring the Full stash (otherwise ``restore_full_static_data``
        # would put back a Full whose images were dropped, breaking
        # any subsequent non-PKV pass that needs them).
        self.data.rehydrate_prefix_only_static()
        self.data.restore_full_static_data()
        self.data.create_dataloaders()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- Setup helpers ----

    def _init_ddp_process_group(self):
        """Initialize the DDP process group early — before run identity resolution.

        The default-branched main path was: init the process group inside
        ``_init_backend``, which runs *after* ``_resolve_run_identity``. That
        meant ``_resolve_run_identity`` couldn't use collectives to agree on
        a shared run_name, so each rank generated its own ``datetime.now()``
        timestamp and ended up with a *different* run_dir → silent file-races
        and FileNotFoundError on non-master ranks during ``_save_config``.

        Initializing here makes ``dist.broadcast_object_list`` available to
        ``_resolve_run_identity``. ``_init_backend`` becomes a no-op for the
        process-group path (guarded by ``dist.is_initialized()``) but still
        sets the device, configures dtypes, and applies CUDA backend flags.
        """
        backend_cfg = self.cfg.backend
        if not backend_cfg.ddp:
            return
        local_rank = get_local_rank()
        torch.cuda.set_device(local_rank)
        if not dist.is_initialized():
            dist.init_process_group(backend=backend_cfg.ddp_backend)

    def _resolve_run_identity(self):
        """Determine run name, directory, and index based on resume/warm-start/new mode.

        Three modes are supported:
            - **Resume**: continue a partially completed run from its latest checkpoint.
            - **Warm-start**: start a new run_idx using the model weights from a
              previous run_idx (e.g. for hyperparameter sweeps or fine-tuning).
            - **New run**: create a fresh run directory with run_idx=0.

        Auto-resume is triggered when a ``model_run{idx}_latest.pt`` checkpoint
        already exists in the run directory (e.g. after SLURM preemption).
        """
        self.warm_start = self.cfg.warm_start_idx is not None
        self.resume = self.cfg.get("resume", False)

        if self.resume:
            run_name = self.cfg.run_name
            run_dir = self.cfg.run_dir
            run_idx = self.cfg.run_idx
            warm_start_idx = self.cfg.warm_start_idx
            LOGGER.info(f"Resuming experiment {self.cfg.exp_name}/{run_name} (run_idx={run_idx})")

        elif self.warm_start:
            run_name = self.cfg.run_name
            run_idx = self.cfg.run_idx + 1
            run_dir = self.cfg.run_dir
            warm_start_idx = self.cfg.warm_start_idx
            LOGGER.info(f"Warm-starting {self.cfg.exp_name}/{run_name} for NEW run {run_idx}")

        else:
            if self.cfg.run_name is None:
                # Rank-0 generates the timestamp and broadcasts so every rank
                # agrees on the same run_dir. Without this, ranks generate
                # ``datetime.now()`` independently and drift, producing N
                # different run_dirs on N GPUs.
                if is_main_process():
                    target_name = getattr(self.cfg.model, "_target_", "")
                    modelname = target_name.rsplit(".", 1)[-1]
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    run_name = f"{modelname}_{timestamp}"
                else:
                    run_name = None
                if self.cfg.backend.ddp and dist.is_initialized():
                    # NCCL requires CUDA tensors. broadcast_object_list
                    # defaults to CPU when device is not passed and silently
                    # corrupts the size header → "OOM tried to allocate >1EB"
                    # on the non-source rank. Pass device explicitly.
                    name_box = [run_name]
                    dist.broadcast_object_list(
                        name_box,
                        src=0,
                        device=torch.device(f"cuda:{get_local_rank()}"),
                    )
                    run_name = name_box[0]
            else:
                run_name = self.cfg.run_name

            run_dir = os.path.join(self.cfg.run_dir, run_name)
            run_idx = 0
            warm_start_idx = 0

            # Auto-resume if a checkpoint exists from a previous attempt (e.g. SLURM preemption)
            ckpt_path = os.path.join(run_dir, "models", f"model_run{run_idx}_latest.pt")
            if os.path.isfile(ckpt_path):
                self.resume = True
                LOGGER.info(f"Auto-resuming {self.cfg.exp_name}/{run_name} from {ckpt_path}")
            else:
                LOGGER.info(f"Creating new experiment {self.cfg.exp_name}/{run_name}")

        with open_dict(self.cfg):
            self.cfg.run_idx = run_idx
            self.cfg.warm_start_idx = warm_start_idx
            self.cfg.run_name = run_name
            self.cfg.run_dir = run_dir
            self.cfg.eval_dir = get_eval_dir(self.cfg)
            self.cfg.resume = True

            if self.cfg.training.es_patience is None:
                self.cfg.training.es_patience = (
                    self.cfg.training.epochs * self.cfg.training.validate_times_per_epoch
                )

            # ---- DDP + multi-phase training compatibility ----
            # ``static_graph=True`` is incompatible with toggling
            # ``requires_grad`` on the backbone between phases, and
            # ``find_unused_parameters=False`` would crash on the head
            # phase (frozen backbone params produce no grads). Force both
            # to safe values when phases are configured, *before*
            # init_model wraps the model with DDP.
            phases_cfg = getattr(self.cfg.training, "phases", None)
            has_phases = bool(phases_cfg) and len(phases_cfg) > 0
            if self.cfg.backend.ddp and has_phases:
                if getattr(self.cfg.backend, "ddp_static_graph", True):
                    LOGGER.warning(
                        "Phase training detected with DDP: forcing "
                        "ddp_static_graph=False (incompatible with "
                        "freeze/unfreeze across phases)."
                    )
                    self.cfg.backend.ddp_static_graph = False
                if not getattr(self.cfg.backend, "ddp_find_unused_parameters", True):
                    LOGGER.warning(
                        "Phase training detected with DDP: forcing "
                        "ddp_find_unused_parameters=True (head phases "
                        "freeze the backbone, so frozen params produce "
                        "no grads each step)."
                    )
                    self.cfg.backend.ddp_find_unused_parameters = True

    def _set_seed(self):
        """Set random seeds across Python, NumPy, and PyTorch for reproducibility.

        In DDP mode, the data-sampling seeds are offset by rank so each process
        sees different data, while the model initialization seed is shared so
        all ranks start with identical weights.
        """
        if self.cfg.seed is not None:
            LOGGER.info(f"Using seed {self.cfg.seed}")
            # Model init seed is the same across all ranks
            torch.random.manual_seed(self.cfg.seed)
            # Data sampling seeds are offset by rank for diversity
            data_seed = self.cfg.seed + get_rank()
            random.seed(data_seed)
            np.random.seed(data_seed)

    def _init_directory(self):
        """Create output directories for model checkpoints, logs, and plots.

        Also optionally archives the source code into a zip file for
        full reproducibility of the experiment.

        In DDP mode, only rank 0 creates directories and archives source;
        a barrier ensures other ranks wait until directories exist.
        """
        if not self.cfg.save:
            LOGGER.info(f"Running with save=False, i.e. no outputs will be saved")
            return

        # In DDP, only rank 0 creates directories and saves source
        if is_main_process():
            # create experiment directory
            run_dir = Path(self.cfg.run_dir).resolve()
            os.makedirs(run_dir, exist_ok=True)
            os.makedirs(os.path.join(run_dir, "models"), exist_ok=True)

            # create evaluation directory (if different)
            eval_dir = Path(self.cfg.eval_dir).resolve()
            if eval_dir != run_dir:
                os.makedirs(eval_dir, exist_ok=True)
                os.makedirs(os.path.join(eval_dir, "models"), exist_ok=True)

            # save source
            if self.cfg.save_source:
                zip_name = os.path.join(self.cfg.run_dir, "source.zip")
                LOGGER.debug(f"Saving source to {zip_name}")
                zipf = zipfile.ZipFile(zip_name, "w", zipfile.ZIP_DEFLATED)
                path_src = os.path.join(self.cfg.base_dir, "src")
                for root, dirs, files in os.walk(path_src):
                    for file in files:
                        file_path = os.path.join(root, file)
                        zipf.write(file_path, os.path.relpath(file_path, path_src))
                zipf.close()

        # DDP barrier: ensure directories exist before other ranks proceed
        if self.cfg.backend.ddp:
            if dist.is_initialized():
                dist.barrier()

    def _init_logger(self):
        """Configure logging: console stream, optional file handler, and TensorBoard.

        A MemoryHandler buffers early log messages before this method runs;
        those are flushed to the stream handler here and the buffer is removed.

        In DDP mode, only rank 0 writes to file and TensorBoard.
        Non-rank-0 processes log at WARNING level to console only.
        """
        if src.utils.logger.LOGGING_INITIALIZED:
            return

        level = logging.DEBUG if self.cfg.debug else logging.INFO
        LOGGER.setLevel(level)

        # Silence non-JetLLM loggers
        for name in logging.root.manager.loggerDict:
            if "JetLLM" not in name:
                logging.getLogger(name).setLevel(logging.WARNING)

        # Stream handler (always)
        stream_handler = logging.StreamHandler()
        # In DDP, non-rank-0 processes only show warnings to avoid console spam
        if is_main_process():
            stream_handler.setLevel(level)
        else:
            stream_handler.setLevel(logging.WARNING)
        stream_handler.setFormatter(FORMATTER)
        LOGGER.addHandler(stream_handler)

        # File handler + TensorBoard (only on rank 0 when saving).
        # ``init_logger`` also caches run_dir/rank for child loggers
        # (logs/processes/*, logs/classifiers/*, logs/model.log,
        # logs/optimizer.log) — see src/utils/logger.py.
        init_logger(
            run_dir=self.cfg.run_dir,
            run_idx=self.cfg.run_idx,
            is_rank0=is_main_process(),
            save=self.cfg.save,
        )
        if self.cfg.save and is_main_process():
            self.tb_writer = SummaryWriter(
                log_dir=os.path.join(self.cfg.run_dir, "tensorboard")
            )

        # Flush early log messages buffered before init, then remove the buffer
        MEMORY_HANDLER.setTarget(stream_handler)
        MEMORY_HANDLER.close()
        LOGGER.removeHandler(MEMORY_HANDLER)

        LOGGER.propagate = False
        src.utils.logger.LOGGING_INITIALIZED = True
        sys.excepthook = log_uncaught_exceptions

    def _init_backend(self):
        """Select compute device (CPU/CUDA), dtype, and configure CUDA backend flags.

        Handles TF32 precision, Flash/Math/MemEfficient SDP (scaled dot product
        attention) kernel selection based on the backend config.

        In DDP mode, initializes the process group and assigns each process
        to its local GPU via LOCAL_RANK.
        """
        backend_cfg = self.cfg.backend

        # DDP: initialize process group and bind to local GPU
        if backend_cfg.ddp:
            from datetime import timedelta

            local_rank = get_local_rank()
            torch.cuda.set_device(local_rank)
            if not dist.is_initialized():
                dist.init_process_group(
                    backend=backend_cfg.ddp_backend,
                    timeout=timedelta(minutes=int(backend_cfg.ddp_init_timeout_minutes)),
                )
            LOGGER.info(
                f"DDP initialized: rank={get_rank()}, world_size={get_world_size()}, "
                f"local_rank={local_rank}, "
                f"timeout={int(backend_cfg.ddp_init_timeout_minutes)}min"
            )

        # Apply dynamo cache-size limit early so it's in force before any
        # ``torch.compile`` call. PyTorch's default of 8 is too tight for
        # the variable-length parton path with ``dynamic=True``: dynamo
        # can specialise on more than 8 shapes across a long run and then
        # fall back to eager. Bumping to 64 (default) gives headroom.
        torch._dynamo.config.cache_size_limit = int(
            backend_cfg.torch_compile_cache_size_limit
        )

        # Treat integer attributes of nn.Module as dynamic, not static.
        # Without this, every transformer layer's ``self.layer_idx`` value
        # (0..23) triggers a separate dynamo guard / recompile for
        # ``_prefix_packed_flash_attention_forward`` — that alone consumes
        # 24 slots of ``cache_size_limit``, and at
        # ``batch_process_order=random`` the per-process shape variation
        # multiplies it further until dynamo hits the limit and falls
        # back to eager mid-training. Setting this flag lets dynamo
        # specialize once across all layers and avoids the recompile
        # storm. See PyTorch hint message in the recompile log.
        try:
            torch._dynamo.config.allow_unspec_int_on_nn_module = True
        except AttributeError:
            # Older torch versions don't expose this flag; ignore.
            pass

        self.device = get_device()
        LOGGER.info(f"Using device {self.device}")

        self.dtype = DTYPE_MAP.get(backend_cfg.dtype, torch.float32)
        LOGGER.info(f"Using dtype {self.dtype}")

        # Model-parameter dtype split (distinct from ``backend.dtype``,
        # which is the dataset tensor dtype). Resolved here so that
        # ``init_model`` can hand the dtypes to ``model.set_multi_dtype``
        # without re-parsing. Fail loud on unknown values, per
        # the fail-loud config rule.
        md = backend_cfg.model_dtype
        for label, value in (("backbone", md.backbone), ("rest", md.rest)):
            if value not in DTYPE_MAP:
                raise ValueError(
                    f"backend.model_dtype.{label}={value!r} is not a recognised "
                    f"dtype. Accepted values: {sorted(DTYPE_MAP)}."
                )
        self.backbone_dtype = DTYPE_MAP[md.backbone]
        self.rest_dtype = DTYPE_MAP[md.rest]
        LOGGER.info(
            f"Model dtype split: backbone={self.backbone_dtype}, "
            f"rest={self.rest_dtype}"
        )

        if self.device.type == "cuda":
            torch.backends.cuda.enable_flash_sdp(backend_cfg.enable_flash_sdp)
            torch.backends.cuda.enable_math_sdp(backend_cfg.enable_math_sdp)
            torch.backends.cuda.enable_mem_efficient_sdp(backend_cfg.enable_mem_efficient_sdp)

            if backend_cfg.tf32:
                torch.set_float32_matmul_precision("high")
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                LOGGER.info("Enabled TF32 for matmul and cudnn")
            else:
                torch.set_float32_matmul_precision("highest")
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False

    # ---- Evaluation interface ----

    def prepare_evaluation(self) -> None:
        """Called once before evaluation begins. Override for model-specific setup."""
        pass

    def sample_process(
        self,
        proc_id: int,
        n_samples: int,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        **kwargs,
    ) -> torch.Tensor:
        """Generate n_samples events for the process with the given
        global ``proc_id`` (registry-assigned, ``processes.json``).

        Returns shape (n_samples, n_particles, state_dim).
        """
        raise NotImplementedError

    # ---- Subclass interface ----

    def init_physics(self):
        """Define the physics processes, particle content, and observables.
        Must be implemented by subclasses."""
        raise NotImplementedError()

    def init_coordinates(self):
        """Instantiate the coordinate system used to represent four-momenta.

        The coordinate label (e.g. 'LogPtPhiEtaLogM2') is looked up in the
        global ``COORDINATES`` registry defined in ``src.utils.coordinates``.
        Every key in ``cfg.coordinate_options`` must be an accepted keyword
        argument of the chosen class; unknown keys raise a ``ValueError``.
        (See the fail-loud config rule: silent config drops
        produce runs that look plausible but use unintended settings.)
        """
        import inspect

        coordinates_label = self.cfg.coordinates

        if coordinates_label not in c.COORDINATES:
            raise ValueError(
                f"coordinates='{coordinates_label}' not registered. "
                f"Available: {sorted(c.COORDINATES.keys())}."
            )

        coord_cls = c.COORDINATES[coordinates_label]
        coord_kwargs = self.cfg.get("coordinate_options", None)
        coord_kwargs = dict(OmegaConf.to_container(coord_kwargs, resolve=True)) if coord_kwargs is not None else {}

        params = inspect.signature(coord_cls.__init__).parameters
        # Accepted = explicit named parameters only (exclude self and **kwargs)
        accepted = {
            name for name, p in params.items()
            if name != "self" and p.kind != inspect.Parameter.VAR_KEYWORD
        }
        unknown = set(coord_kwargs) - accepted
        if unknown:
            raise ValueError(
                f"coordinate_options contains keys {sorted(unknown)} not accepted "
                f"by coordinates='{coordinates_label}'. Accepted keys: {sorted(accepted)}. "
                f"Either remove the offending keys or switch to a coordinate system that consumes them."
            )

        self.coordinates = coord_cls(**coord_kwargs)

    def init_model(self):
        """Build the neural network and optionally load pre-trained weights.
        Must be implemented by subclasses."""
        raise NotImplementedError()

    @torch.no_grad()
    def init_data(self):
        """Load, preprocess, and split the physics event data.
        Must be implemented by subclasses."""
        raise NotImplementedError()

    def init_static_data(self):
        """Prepare static (non-trainable) data tensors needed by the model
        (e.g. image tokens, attention masks).  Must be implemented by subclasses."""
        raise NotImplementedError()

    # ---- Persistence helpers ----

    def _save_config(self, filename):
        if not self.cfg.save:
            return

        config_filename = Path(self.cfg.run_dir) / filename
        LOGGER.debug(f"Saving config at {config_filename}")
        with open(config_filename, "w", encoding="utf-8") as file:
            file.write(OmegaConf.to_yaml(self.cfg))

    def _save_git_info(self):
        """Save git hash and diff for reproducibility."""
        if not self.cfg.save:
            return

        import subprocess

        git_info = {}

        try:
            git_info["hash"] = subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            git_info["hash"] = "unknown"

        try:
            diff_unstaged = subprocess.check_output(
                ["git", "diff", "--", "src"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            diff_staged = subprocess.check_output(
                ["git", "diff", "--cached", "--", "src"],
                stderr=subprocess.DEVNULL,
                text=True,
            )
            git_info["diff"] = diff_staged + diff_unstaged
        except (subprocess.CalledProcessError, FileNotFoundError):
            git_info["diff"] = ""

        diff_path = Path(self.cfg.run_dir) / f"git_diff_{self.cfg.run_idx}.patch"
        if git_info.get("diff"):
            with open(diff_path, "w") as f:
                f.write(git_info["diff"])
            LOGGER.info(
                f"Saved git diff ({len(git_info['diff'].splitlines())} lines) to {diff_path}"
            )

        return git_info


# ---------------------------------------------------------------------------
# Experiment registry
# ---------------------------------------------------------------------------

# Global dict mapping experiment name -> experiment class.  Populated by the
# ``register_experiment`` decorator when subclass modules are imported.
EXPERIMENTS: dict[str, type["BaseExperiment"]] = {}


def register_experiment(name: str):
    """Class decorator that registers an experiment under *name* in the global
    ``EXPERIMENTS`` dict.

    Usage::

        @register_experiment("parton")
        class PartonExperiment(BaseExperiment):
            ...

    Raises:
        ValueError: If *name* is already registered.
        TypeError: If the decorated class does not inherit from ``BaseExperiment``.
    """
    def decorator(cls):
        if name in EXPERIMENTS:
            raise ValueError(f"Experiment {name} already registered")
        if not issubclass(cls, BaseExperiment):
            raise TypeError(
                f"Registered experiment {cls.__name__} must inherit from BaseExperiment"
            )
        EXPERIMENTS[name] = cls
        return cls

    return decorator
