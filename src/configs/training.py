"""Training hyperparameters for the JetLLM trainer.

Consumed by ``Trainer`` and ``BaseExperiment.train()``.  All values have
sensible defaults so that a minimal YAML override is sufficient.
"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class TrainingConfig:
    """All fields used by Trainer + BaseExperiment.train().

    The config is split into four logical groups:

    * **Core** -- epoch count, batch sizes, dataset batching strategy.
    * **Optimizer** -- algorithm choice and its keyword arguments.
    * **Scheduler** -- learning-rate schedule and related knobs.
    * **Training loop control** -- gradient clipping, validation frequency,
      early stopping, and logging.

    Two additional fields (``iterations_per_epoch`` and ``iterations``)
    are computed at runtime and should not be set in YAML.
    """

    # ── Core ──────────────────────────────────────────────────────────
    epochs: int = 100                    # Total number of training epochs
    batch_size: int = 64                 # Training batch size
    val_batch_size: int = 64             # Validation batch size (can differ from training)
    one_process_per_batch: bool = True   # If True, each batch contains events from a single
                                         # physics process. If False, events from all processes
                                         # are mixed into every batch.
    # Order of process-batches within an epoch. Only meaningful when
    # one_process_per_batch=True.
    #   - "interleaved": round-robin across processes, batch by batch (default,
    #     preserves historical behavior).
    #   - "sequential":  all batches of process 0, then process 1, then ...
    #   - "random":      uniform permutation; same-process back-to-back is allowed.
    # Validated at the loader boundary — must stay "interleaved" when
    # one_process_per_batch=False.
    batch_process_order: str = "interleaved"
    # Same-process gradient-accumulation group size. When >1, the train
    # sampler emits group_size consecutive same-process micro-batches so
    # the existing accumulation loop sums them into a single optimizer
    # step — equivalent to running at batch_size * group_size events per
    # step on a larger GPU. Must divide gradient_accumulation_steps.
    # "auto" resolves to gradient_accumulation_steps when
    # one_process_per_batch=True, else 1. Only non-default under
    # one_process_per_batch=True.
    same_process_grad_accum: int | str = 1

    # ── Optimizer ─────────────────────────────────────────────────────
    optimizer: str = "AdamW"             # Name of the torch optimizer class
    lr: float = 1e-4                     # Peak / base learning rate
    weight_decay: float = 0.05           # L2 regularisation coefficient
    betas: list[float] = field(default_factory=lambda: [0.9, 0.999])  # Adam beta coefficients
    eps: float = 1e-8                    # Adam epsilon for numerical stability

    # Per-component LR / WD overrides (multiplicative on top of ``lr``).
    # ``None`` weight-decay overrides fall back to the global ``weight_decay``.
    head_lr_mult: float = 1.0            # LR multiplier for CFM head + cond_proj
    embedding_lr_mult: float = 1.0       # LR multiplier for custom (non-pretrained) embeddings
    head_weight_decay: Optional[float] = None       # Weight decay for head group
    embedding_weight_decay: Optional[float] = None  # Weight decay for embedding group

    # Parameter name-substrings whose matching params are routed to the
    # no-decay sub-group regardless of which component (backbone / head /
    # embedding / replacement) they land in.  Default exempts the three
    # categorical embeddings (process / type / special-token) whose rows
    # act as learned class identities — decaying them toward zero
    # penalises that identity.  Setting this to an empty list restores
    # the classic "decay everything except bias/norm" convention.
    no_decay_name_tags: list[str] = field(default_factory=lambda: [
        "process_embedding.",
        "type_embedding.",
        "special_token_embds.",
    ])

    # ── Scheduler ─────────────────────────────────────────────────────
    scheduler: str | None = "WarmupStableDecay"  # LR scheduler name (None to disable)
    warmup_frac: float = 0.1             # Fraction of total steps used for linear warmup (fallback; shipped configs set this explicitly)
    decay_frac: float = 0.1              # Fraction of total steps used for final decay phase (fallback; shipped configs set this explicitly)

    # OneCycleLR-specific
    onecycle_pct_start: float = 0.3      # Fraction of cycle spent increasing LR

    # CosineAnnealingLR-specific
    cosanneal_eta_min: float = 0.0       # Minimum LR at the end of cosine annealing

    # ReduceLROnPlateau-specific
    reduceplateau_factor: float = 0.5    # Factor by which LR is reduced on plateau
    reduceplateau_patience: int = 10     # Number of plateau steps before reducing LR

    # ── Training loop control ─────────────────────────────────────────
    clip_grad_norm: float = 1.0          # Max gradient norm for clipping (0 to disable)
    gradient_accumulation_steps: int = 1 # Accumulate gradients over N micro-batches before optimizer step.
                                         # Effective batch = batch_size * gradient_accumulation_steps * world_size.
                                         # Reduces DDP allreduce frequency for better GPU utilization.

    # ── Adaptive micro-batch (prefix-KV-aware splitting) ─────────────
    # When the prefix-KV cache is active and ``one_process_per_batch=True``
    # every loader-emitted batch is from a single process whose prefix
    # length P varies across processes (image-prompt prefixes can differ
    # 6-10x). Memory peaks at the longest-prefix proc; short-prefix procs
    # leave the GPU's headroom unused. With adaptive enabled, the trainer
    # splits each pulled batch into n_micro = ceil(B*(P+max_S) / token_budget)
    # smaller micros at the event axis, calling attach_prefix_kv_to_batch +
    # forward+backward per micro. Composes orthogonally with
    # gradient_accumulation_steps and same_process_grad_accum.
    # token_budget is in (B*(P+S)) tokens — calibrate empirically against
    # nvidia-smi peak; default is calibrated for Qwen3-VL-2B + custom packed-FA2.
    adaptive_micro_batch_enabled: bool = False
    adaptive_micro_batch_token_budget: int = 100_000
    validate_times_per_epoch: int = 1    # How many times to run validation per epoch (legacy)
    validate_every_n_epochs: int = 1     # Validate after this many full epochs (preferred)
    # Main-log progress cadence: emit one progress line per
    # ``log_epoch_fraction`` of an epoch (plus at step==1, end of every
    # epoch, and at every validation).  Independent of TensorBoard cadence.
    log_epoch_fraction: float = 0.1
    # TensorBoard cadence: ``add_scalar`` every ``tb_every_n_steps`` steps;
    # ``flush()`` every ``tb_flush_every_n_steps`` steps (and unconditionally
    # at every validation).  Defaults log every step and batch the disk
    # write so the per-step add_scalar stays effectively free.
    tb_every_n_steps: int = 1
    tb_flush_every_n_steps: int = 200
    # Cadence for the per-step CPU↔GPU sync that materialises ``loss`` and
    # ``grad_norm`` as Python floats for TB / history / progress logging.
    # ``1`` (default) preserves today's behaviour: one
    # ``cudaStreamSynchronize`` per optimizer step, which at large batch
    # (B≳20k) blocks the CPU thread for tens to hundreds of milliseconds
    # while the GPU drains queued work. Setting this to ``N>1`` queues the
    # 0-D loss/grad_norm tensors and drains them with one ``.tolist()``
    # every ``N`` steps (also at every progress-line cadence, end of
    # epoch, before validation, and at phase end), so the CPU can keep
    # dispatching kernels while the GPU is still working. TensorBoard
    # scrapes lag by up to ``N × per_step_wall`` seconds; pick ``N`` such
    # that this lag stays acceptable for live monitoring.
    metrics_sync_every_n_steps: int = 1
    es_patience: int | None = None       # Early-stopping patience in validations (None = off)
    es_load_best_model: bool = True      # Whether to restore the best checkpoint on early stop
    min_delta: float = 0.0               # Absolute val-loss improvement required to count as a new best (0 = off)

    # ── Multi-noise variance reduction (CFM head) ─────────────────────
    # Head phases: replicate each cached (momentum_states, cfm_target)
    #   k-fold along the particle axis and draw k independent (t, noise)
    #   per event. Zero backbone cost; head sees k× more samples per
    #   step. See BaseData.build_cached_loader.
    head_noise_repeats: int = 1
    # Full phases: run backbone + cond_proj once per batch, then run the
    #   CFM head k times with k independent (t, noise) draws sharing a
    #   single cond_states. Gradients aggregate into cond_states and
    #   flow through the backbone exactly once. See
    #   src/networks/multi_noise_cfm.py. Validation always uses k=1.
    full_noise_repeats: int = 1
    # Number of (t, noise) draws processed per batched head call inside
    #   ``multi_noise_cfm_loss``. Caps peak head activation at
    #   ``chunk * N * style_dim``; pure memory/perf knob (results are
    #   identical for any value). Lower it if a larger
    #   full_noise_repeats / batch / cond_dim OOMs; raise it (toward
    #   full_noise_repeats) for fewer kernel launches when memory allows.
    full_noise_repeats_chunk: int = 8
    # Compile the CFM head with torch.compile for the full-phase
    #   multi-noise training path (the chunked head replay in
    #   ``multi_noise_cfm_loss``). At large ``full_noise_repeats`` the head
    #   is a meaningful fraction of step time and its eager kernels are
    #   unfused; compiling fuses them. Precision-neutral (TF32 governed by
    #   ``backend.tf32`` either way). Sampling keeps the eager head.
    #   Default False preserves the eager path.
    compile_cfm_head: bool = False

    # ── Multi-phase training (None = single full phase, legacy path) ─
    # Each phase is a dict with at least ``type`` ("head", "full", or
    # "replacement") and ``epochs``. Any field from this TrainingConfig may be
    # overridden per phase. Resolved by ``src.utils.helpers.resolve_phases``.
    phases: Optional[list[Any]] = None

    # ── Replacement modules (the adaptation path; used by 'replacement'
    # phases). At physics positions, listed leaves get a fully trainable
    # parallel copy that runs *instead of* the frozen original; at every
    # other position the frozen original runs. Works for nn.Linear AND norm
    # modules (LayerNorm / RMSNorm). Resolved per-backbone via
    # ``REPLACEMENT_TARGET_PRESETS`` (preset names: ``all``, ``linear_only``,
    # ``norm_only``, ``none``) or an explicit list of leaf names. Typed
    # ``Any`` because OmegaConf 2.3 rejects ``list[str] | str``.
    replacement_modules_targets: Any = field(default_factory=lambda: "none")
    # How the parallel copy is initialized:
    #   - "fresh"      : reinitialize via the backbone's ``_init_weights`` hook
    #   - "pretrained" : deep-copy the original weights at apply time
    replacement_modules_init: str = "fresh"

    # Prefix-KV cache for replacement phases. When True (and the physics
    # position mask is ``physics_only``), the trainer precomputes the per-process
    # prefix KV cache once at the start of each replacement phase and feeds the
    # backbone only the (very short) physics suffix during training. The
    # cache is dropped at phase exit.
    use_prefix_kv_cache: bool = False
    prefix_cache_special_token: str = "event_start"  # cut prefix before this token
    prefix_cache_drift_threshold: float = 1.0e-2     # warn if drift exceeds this

    # Split-attention kernel used when ``use_prefix_kv_cache=True`` and the
    # batch is single-process (a shared prefix across all events). The
    # public build ships one kernel, ``"hydragen_dq_triton"``: a
    # Hydragen-style decomposition (Snell et al., NeurIPS 2024) — flash_attn
    # for the frozen prefix with a Triton dQ-only backward (dK_p / dV_p are
    # skipped) + a compiled suffix einsum + online-softmax merge. ``K_full``
    # is never materialised, so saved per-layer activation is O(B*S) rather
    # than O(B*(P+S)).
    #
    # ``"stacked"`` selects the legacy non-split path: build one
    # ``K_full = [prefix | suffix]`` per layer and call
    # ``flash_attn_varlen_func`` once. Mixed-process batches
    # (``one_process_per_batch=False``) always use this path regardless of
    # the knob.
    prefix_attention_mode: str = "hydragen_dq_triton"

    # ── Runtime (set by BaseExperiment.train(), do not set in YAML) ──
    iterations_per_epoch: int | None = None  # Computed: number of optimizer steps per epoch
    iterations: int | None = None            # Computed: total number of optimizer steps
