"""Backend / hardware configuration for the JetLLM framework.

These settings control low-level PyTorch behaviour such as floating-point
precision, ``torch.compile`` usage, and which scaled-dot-product attention
(SDP) kernels are enabled.  They are applied once at startup by
``BaseExperiment._init_backend()``.
"""

from dataclasses import dataclass, field


@dataclass
class ModelDtypeConfig:
    """Per-component dtype split applied to model parameters via
    ``set_multi_dtype``. ``backbone`` covers the transformer body and the
    embedding tables that feed it; ``rest`` covers the momentum embedding,
    the conditioning projection, and the CFM head — kept in float32 by
    default for numerical stability of the ODE integration and the
    small-magnitude continuous inputs.
    """

    backbone: str = "bfloat16"
    rest: str = "float32"


@dataclass
class BackendConfig:
    """Low-level PyTorch backend knobs applied by ``BaseExperiment._init_backend()``.

    The three ``enable_*_sdp`` flags correspond to the backends recognised
    by ``torch.backends.cuda.sdp_kernel``.  Disabling one forces PyTorch
    to fall back to the remaining implementations.
    """

    dtype: str = "float32"                    # Default tensor dtype ("float32", "bfloat16", etc.)
    # Per-component model-parameter dtype split. Distinct from ``dtype``
    # above (which sets the dataset / data-tensor dtype). Defaults
    # preserve the previously hardcoded mixed-precision recipe:
    # transformer body in bfloat16, momentum embedding + CFM head in
    # float32.
    model_dtype: ModelDtypeConfig = field(default_factory=ModelDtypeConfig)
    enable_flash_sdp: bool = True             # Allow Flash Attention SDP kernel
    enable_math_sdp: bool = True              # Allow the generic math SDP kernel (slower fallback)
    enable_mem_efficient_sdp: bool = True     # Allow the memory-efficient SDP kernel
    use_torch_compile: bool = True            # JIT-compile the model with torch.compile for speed
    torch_compile_dynamic: bool = True        # Pass dynamic=True to torch.compile (handles variable shapes)
    # ``torch.compile`` mode. Default ``"default"`` keeps per-shape compile
    # cost in the single-digit-second range — the right choice for the
    # variable-length parton path and for DDP (where per-rank shape divergence
    # turns long autotunes into NCCL-watchdog timeouts). For static-shape
    # workloads (e.g. ``pad_sequence=true`` + fixed batch) override to
    # ``"max-autotune-no-cudagraphs"`` for ~5-15% steady-state throughput
    # at the cost of much longer first-epoch wall clock.
    torch_compile_mode: str = "default"
    # ``torch._dynamo.config.cache_size_limit``. PyTorch defaults to 8;
    # bumping to 64 prevents fall-back-to-eager when many shapes are
    # specialised across a long run with dynamic shapes.
    torch_compile_cache_size_limit: int = 64
    # ``torch.compile(fullgraph=...)``. Off by default to allow soft graph
    # breaks (HF transformer code occasionally has intentional ones). Flip
    # to ``true`` as a regression guard against silent graph breaks once
    # the codebase is known clean.
    torch_compile_fullgraph: bool = False
    tf32: bool = True                         # Enable TF32 on Ampere+ GPUs (faster matmul at ~FP16 precision)

    # DistributedDataParallel (DDP) settings for multi-GPU same-node training.
    # Launch with: torchrun --nproc_per_node=N run.py ...
    ddp: bool = False                         # Enable DDP (requires torchrun launch)
    ddp_backend: str = "nccl"                 # Communication backend ("nccl" for GPU, "gloo" for CPU)
    ddp_find_unused_parameters: bool = True   # Needed because not all process/type embeddings are used in every batch
    # ``static_graph=True`` enables DDP optimisations that assume the set of
    # parameters receiving grads is identical every iteration. Phase training
    # toggles ``requires_grad`` on the backbone between head and full phases,
    # which violates that assumption — ``BaseExperiment.train`` automatically
    # forces this to ``False`` when phases are configured.
    ddp_static_graph: bool = True             # Enable DDP static graph optimisation
    # NCCL ``init_process_group`` timeout. Backstop for compile-induced
    # rank-desync; the real fix for that is the rank-aligned sampler
    # (``training.one_process_per_batch``) plus ``torch_compile_mode="default"``.
    ddp_init_timeout_minutes: int = 30
