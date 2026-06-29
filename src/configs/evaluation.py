"""Evaluation / sampling configuration for the JetLLM framework.

Controls how many events are generated after training, whether they are
persisted to disk, and whether a classifier-based metric is computed.
"""

from dataclasses import dataclass, field


@dataclass
class EvaluationConfig:
    """Settings consumed by the ``Evaluation`` pipeline.

    After training, the model generates synthetic particle-physics events
    and (optionally) trains a classifier to distinguish them from real
    data as a quality metric.
    """

    batchsize: int = 512        # Batch size used during sample generation
    nsamples: int = 10000       # Total number of events to generate
    sample: bool = True         # Whether to run sampling at all (False = skip generation)
    save_samples: bool = False  # Persist generated samples to disk for later analysis
    force_resample: bool = False  # Force regeneration even when cached samples exist; requires sample=True. Run aborts at the boundary if force_resample=True with sample=False.
    classifier: bool = True     # Train a classifier to evaluate sample quality (AUC metric)

    # Diagnostics: when True, ``prepare_sampling`` runs the prefix forward
    # twice and reports the max relative drift between the two layer-0
    # key tensors. This measures GPU non-determinism on the cached prefix
    # KV (atomic-add ordering, kernel selection, BF16 rounding) and warns
    # if drift > ``sampling_drift_threshold``. Off by default — the check
    # roughly doubles the per-process prefix forward cost.
    sampling_drift_check: bool = False
    sampling_drift_threshold: float = 1.0e-2

    # Skip ``prepare_evaluation``'s set_attn_implementation switch so
    # test-MSE runs through the same attention kernel that training-time
    # validation used (avoids the bf16 packed_flash_attn vs
    # custom_flash_attn drift between val and Test MSE).
    keep_train_attn_kernel: bool = False

    # Run the Test-MSE forward through the EAGER module (``unwrap_model``)
    # instead of the compiled ``exp.model``. Sampling is already eager
    # (``self._model``), so this is the only eval forward that hits
    # torch.compile. Under ``max-autotune`` + ``dynamic=True`` the eval
    # split's many new shapes re-trigger autotuning, whose working set is
    # large host-anon RAM (~340 GB for qwen3-VL). Eager eval avoids it; the
    # AUC is unchanged (it depends on the eager samples) — only the Test-MSE
    # metric shifts by float noise. Off by default (compiled eval, byte-for-
    # byte legacy); set true for big backbones (qwen3) to make eval fit
    # smaller-RAM nodes. Eval has no backward, so dropping the DDP wrapper
    # here cannot deadlock (the loss is summed via an explicit all_reduce).
    eval_eager: bool = False

    # Route autoregressive sampling's per-particle conditioning forward
    # through the TRAINING prefix-KV attention kernel
    # (``training.prefix_attention_mode``, e.g. the fp32 hydragen path)
    # instead of the default batched ``flash_attn_func`` decode. The
    # batched decode runs bf16 attention over [prefix | suffix], which the
    # kernel-drift check found differs from the fp32 hydragen training
    # path by ~0.2 in CFM loss on the same weights — so by default the
    # sampled velocity field is not the one the model was optimised
    # against. With this flag on, ``prepare_sampling``/``sample`` rebuild
    # the per-particle conditioning via the same suffix-only hydragen
    # forward used in training (and ``sample_process`` forces the model
    # onto ``packed_flash_attn`` for the sampling window so the fp32 path
    # is actually reached — ``custom_flash_attn`` would silently stay
    # bf16). Requires ``training.prefix_attention_mode`` to be a split
    # mode (not ``"stacked"``); ``sample_process`` raises otherwise.
    # Default off: preserves the sampling behaviour of all existing runs.
    sample_with_train_attn: bool = False

    # Per-process sample caps (override ``nsamples`` per process when set).
    nsamples_holdout: int | None = None   # events per held-out process
    nsamples_trained: int | None = None   # events per in-training process

    # Processes dropped from every evaluation step (the held-out single-
    # resonance processes that no encoding can sample zero-shot).
    exclude_processes: list = field(default_factory=list)

    # Shared prefix-KV cache for the per-process prefix forward during eval.
    # Nested keys: enabled, drift_check, drift_threshold, special_token.
    prefix_cache: dict = field(default_factory=dict)

    # Developer-only cross-kernel drift diagnostic (off by default; not used
    # for any paper result). See src/experiments/evaluation.py.
    kernel_drift_check: bool = False
