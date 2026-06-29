"""
Evaluation pipeline for the JetLLM framework.

This module implements the ``Evaluation`` class, which orchestrates the full
post-training evaluation workflow:

    1. **Test MSE** -- compute the model's loss on the held-out test split.
    2. **Sampling** -- generate events from the trained model (or load previously
       saved samples from disk if they exist and are large enough).
    3. **Classifier evaluation** -- train a binary classifier to distinguish
       generated events from truth, yielding an AUC metric that measures
       distribution-level agreement.
    4. **Plotting** -- produce four-momentum histograms, observable comparisons,
       classifier ROC curves, delta distributions, and virtual-particle mass
       plots.  Plots are generated both globally and per-process.

Classifier results can be cached to disk and reloaded via ``_CachedClassifier``
to skip re-training when re-running evaluation with the same samples.
"""

import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

import src.utils.plotter as plotter
from src.utils.logger import LOGGER, get_component_logger
from src.utils.helpers import get_eval_dir
from src.utils.misc import (
    get_rank,
    get_world_size,
    is_main_process,
    unwrap_model,
)
from src.networks.prefix_kv_cache import (
    attach_prefix_kv_to_batch,
    build_prefix_kv_cache,
)


def _eval_barrier(exp) -> None:
    """Sync all ranks at evaluation step boundaries."""
    if exp.cfg.backend.ddp and dist.is_initialized():
        dist.barrier()


def _render_table(headers: list[str], rows: list[list[str]]) -> str:
    """Render a fixed-width plain-text table for inclusion in log lines."""
    cols = len(headers)
    widths = [len(h) for h in headers]
    for r in rows:
        for i in range(cols):
            widths[i] = max(widths[i], len(r[i]))
    sep = "  ".join("-" * w for w in widths)

    def line(parts: list[str]) -> str:
        return "  ".join(parts[i].ljust(widths[i]) for i in range(cols))

    out = [line(headers), sep]
    out.extend(line(r) for r in rows)
    return "\n".join(out)


class _CachedClassifier:
    """Lightweight classifier stand-in loaded from disk.

    When classifier results were previously saved, this class provides the same
    interface as a freshly trained classifier (``results``, ``tracker``,
    ``weights_fake``, ``train_test_val_split``) without requiring the full
    classifier training infrastructure.
    """

    def __init__(self, state: dict) -> None:
        self.results = state["results"]           # AUC, weights, etc.
        self.tracker = state["tracker"]            # Training history tracker
        self.weights_fake = state["weights_fake"]  # Per-event classifier weights for generated data
        self._train_test_val = state["train_test_val"]  # Split fractions

    def train_test_val_split(self, data: torch.Tensor) -> dict:
        """Reproduce the same train/test/val split used during classifier training."""
        splits = np.round(np.cumsum(self._train_test_val) * data.shape[0]).astype("int")
        return {"trn": data[:splits[0]], "tst": data[splits[0]:splits[1]], "val": data[splits[1]:]}


class Evaluation:
    """Orchestrates post-training evaluation: test MSE, sampling, classifier, plots."""

    def __init__(self, exp: Any) -> None:
        self.exp = exp
        self.cfg = exp.cfg
        self.device = exp.device
        self.dtype = exp.dtype

        # ``cfg.evaluation.exclude_processes`` — optional list of proc_keys
        # (folder names like ``gg_h``, ``bb_h``) that should be skipped
        # by EVERY evaluation step: test_mse, sampling, classifier,
        # plots, and embed-finetuning. Use this for processes that are
        # held out from training (so they don't bias the trained
        # embedding) but are not meant to participate in the evaluation
        # report — e.g. the handful of 2→1 processes when running a
        # 1H-only experiment.
        excl = self.cfg.evaluation.get("exclude_processes", None) if hasattr(
            self.cfg.evaluation, "get"
        ) else None
        self._eval_excluded_keys: set[str] = set(excl or [])
        # Map to proc_ids once for the loops that iterate ``active_proc_ids``.
        # ``cfg.data.procs.items()`` ↔ ``exp.data.datasets`` are positionally
        # aligned (see ``data.create_dataloaders``); use the dataset's
        # ``proc_id`` for each excluded key.
        self._eval_excluded_pids: set[int] = set()
        for (proc_k, _), ds in zip(
            self.cfg.data.procs.items(), self.exp.data.datasets
        ):
            if proc_k in self._eval_excluded_keys and getattr(ds, "proc_id", None) is not None:
                self._eval_excluded_pids.add(int(ds.proc_id))
        if self._eval_excluded_keys and is_main_process():
            LOGGER.info(
                f"Evaluation will skip {len(self._eval_excluded_keys)} processes "
                f"(from ``evaluation.exclude_processes``): "
                f"{sorted(self._eval_excluded_keys)}"
            )

    def _skip_proc_k(self, proc_k: str) -> bool:
        """``True`` iff *proc_k* is in ``cfg.evaluation.exclude_processes``."""
        return proc_k in self._eval_excluded_keys

    def _skip_pid(self, proc_id: int) -> bool:
        """``True`` iff *proc_id* corresponds to an eval-excluded proc_key."""
        return int(proc_id) in self._eval_excluded_pids

    @torch.no_grad()
    def run(self) -> None:
        """Execute the full evaluation pipeline.

        Steps:
            1. Call ``prepare_evaluation`` (model-specific setup hook).
            2. Compute test MSE (must happen before data is converted to numpy).
            3. Recover raw four-momenta from preprocessed data.
            4. Sample events (or load from disk if already generated).
            5. Train a classifier per process to measure truth/generated agreement.
            6. Create evaluation plots.

        DDP layout: only ``sample_events`` distributes work across ranks
        (every rank generates its share of events, results are gathered to
        rank 0). Test-MSE / data recovery / classifier / plotting all run
        on rank 0 only; non-master ranks barrier-wait at the boundaries
        so they don't drift forward and tear down the process group while
        rank 0 is still working.
        """
        exp = self.exp
        if exp.cfg.evaluation.force_resample and not exp.cfg.evaluation.sample:
            raise ValueError(
                "evaluation.force_resample=true requires evaluation.sample=true. "
                "force_resample only takes effect inside the sampling pass; with "
                "sample=false the run would silently fall back to loading cached "
                "samples from disk, contradicting the intent of force_resample. "
                "Either set sample=true (to regenerate) or force_resample=false "
                "(to load saved samples)."
            )
        if hasattr(exp, '_model') and exp._model is not None:
            exp.prepare_evaluation()

        # Compute test MSE before recover_raw_data converts events to numpy arrays.
        # Skip if sampling is disabled (re-plot run) to avoid the expensive forward pass.
        # All-rank: every rank iterates a 1/world_size shard of the test
        # split and the per-process MSE is dist.all_reduce'd inside
        # ``_compute_test_mse`` — every rank ends up with the same dict.
        # Mirrors :meth:`Trainer._validate`. Only rank 0 logs the result
        # to avoid duplicate lines under DDP.
        # Single-flag kernel choice for the eval pipeline:
        # ``keep_train_attn_kernel=true``  → training kernel (packed_flash_attn)
        # ``keep_train_attn_kernel=false`` → sampling kernel (custom_flash_attn / sdpa)
        # ``custom_flash_attn`` consumes ``prefix_k_shared`` / ``prefix_v_shared``
        # the same way ``packed_flash_attn`` does, so the suffix-only prefix-KV
        # cache fast path stays active either way.
        keep_train = bool(exp.cfg.evaluation.get("keep_train_attn_kernel", False))

        if exp.cfg.evaluation.sample:
            if is_main_process():
                LOGGER.info("Computing test MSE (forward pass over all test data) ...")
            exp.test_mse = self._compute_test_mse()
            if is_main_process():
                LOGGER.info(f"Test MSE: {exp.test_mse}")
                # Fan out per-proc test_mse to each proc's child logger so
                # debugging one held-out proc means opening one file instead
                # of grepping the global log. The global single-line dump
                # above stays for at-a-glance scanning.
                for proc_k, val in exp.test_mse.items():
                    get_component_logger("process", proc_k).info(
                        f"test_mse={val:.6f}"
                    )

            # Optional kernel-drift diagnostic (developer-only; off by default
            # and not used for any paper result), opt-in via
            # ``evaluation.kernel_drift_check``. Only meaningful when
            # ``keep_train_attn_kernel`` was used for the baseline pass
            # — re-runs test MSE under the sampling kernel
            # (custom_flash_attn) with both prefix_cache=on and off
            # so you can quantify the cross-kernel and cross-loader
            # drift relative to T1 (the training-kernel baseline).
            drift_check = bool(exp.cfg.evaluation.get("kernel_drift_check", False))
            if drift_check and keep_train:
                backbone_dtype = getattr(exp, "backbone_dtype", torch.bfloat16)
                sampling_kernel = (
                    "custom_flash_attn"
                    if backbone_dtype in (torch.bfloat16, torch.float16)
                    else "sdpa"
                )
                train_kernel = exp._model.config._attn_implementation

                def _swap_eval_state(*, attn_impl: str, prefix_cache_enabled: bool):
                    saved_attn = exp._model.config._attn_implementation
                    if "prefix_cache" not in exp.cfg.evaluation:
                        exp.cfg.evaluation.prefix_cache = {}
                    saved_pc = bool(exp.cfg.evaluation.prefix_cache.get("enabled", True))
                    exp._model.set_attn_implementation(attn_impl)
                    exp.cfg.evaluation.prefix_cache["enabled"] = prefix_cache_enabled

                    def restore():
                        exp._model.set_attn_implementation(saved_attn)
                        exp.cfg.evaluation.prefix_cache["enabled"] = saved_pc

                    return restore

                results = {"T1_varlen_pc_on": exp.test_mse}
                if is_main_process():
                    LOGGER.info(f"[Kernel drift diag] T1_varlen_pc_on: {exp.test_mse}")

                if sampling_kernel != train_kernel:
                    if is_main_process():
                        LOGGER.info(
                            f"[Kernel drift diag] T2: kernel='{sampling_kernel}', prefix_cache=ON"
                        )
                    restore = _swap_eval_state(
                        attn_impl=sampling_kernel, prefix_cache_enabled=True,
                    )
                    try:
                        t2 = self._compute_test_mse()
                        results["T2_batched_pc_on"] = t2
                    finally:
                        restore()
                    if is_main_process():
                        LOGGER.info(f"[Kernel drift diag] T2_batched_pc_on: {t2}")

                    if is_main_process():
                        LOGGER.info(
                            f"[Kernel drift diag] T4: kernel='{sampling_kernel}', prefix_cache=OFF"
                        )
                    restore = _swap_eval_state(
                        attn_impl=sampling_kernel, prefix_cache_enabled=False,
                    )
                    try:
                        t4 = self._compute_test_mse()
                        results["T4_batched_pc_off"] = t4
                    finally:
                        restore()
                    if is_main_process():
                        LOGGER.info(f"[Kernel drift diag] T4_batched_pc_off: {t4}")

                exp.test_mse_kernel_drift = results
                if is_main_process():
                    for label, mse in results.items():
                        LOGGER.info(f"[Kernel drift diag] {label}: {mse}")
        else:
            if is_main_process():
                LOGGER.info("Skipping test MSE (evaluation.sample=false)")
            exp.test_mse = {}

        # Revert preprocessing: convert all data splits back to four-momenta numpy arrays.
        # Only rank 0 needs the recovered fourmomenta (classifier/plot are rank-0-only).
        if is_main_process():
            exp.data.recover_raw_data()

        # --- Sampling ---
        # All ranks call sample_events; the per-process loop inside
        # distributes work and gathers to rank 0 before non-master ranks
        # return early. Disk-load fallback is rank-0-only.
        if exp.cfg.evaluation.sample:
            with torch.no_grad():
                self.sample_events()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        elif is_main_process():
            sample_status = self._check_saved_samples()
            if sample_status == "sufficient":
                self._load_samples_from_disk()
                self._samples_from_disk = True
                LOGGER.info("Loaded saved samples from disk (sample=false)")
            else:
                LOGGER.info("Skip sampling (no saved samples found)")

        # Classifier and plotting are rank-0-only. Wrap them in a single
        # ``is_main_process()`` block so every rank reaches the SAME barrier
        # collective afterwards — having two separate _eval_barrier() calls
        # (one in a non-master early-return, one at the rank-0 tail) issues
        # at different points in the NCCL stream and deadlocks because
        # NCCL matches collectives by issue order, not by source location.
        if is_main_process():
            # --- Classifier evaluation (one per physics process) ---
            if exp.cfg.evaluation.classifier:
                exp.classifiers = []
                cls_summary_rows: list[list[str]] = []
                for (proc_k, proc_v), ds in zip(exp.cfg.data.procs.items(), exp.data.datasets):
                    if self._skip_proc_k(proc_k):
                        continue
                    proc_id = int(ds.proc_id)
                    # Per-process virtual particle metadata lives on
                    # ds.plotting_config — evaluate_classifier_metric and the
                    # classifier itself look it up via the dataset.
                    # Per-proc cache is existence-based and independent of how
                    # samples were obtained: if classifier_<proc_k>.pt exists
                    # (and loads), reuse it; else train + save. This lets
                    # pre-staged procs (e.g. copied in-training results) skip, and
                    # makes the classifier phase resumable.
                    classifier = self._load_cached_classifier(proc_k)
                    source = "cached" if classifier is not None else "fresh"
                    if classifier is None:
                        # Train a new classifier to distinguish truth from generated events
                        classifier = self.evaluate_classifier_metric(proc_id, proc_k, proc_v)
                        classifier.cleanup()  # Keep only what the plotter needs, free the rest
                        self._save_cached_classifier(classifier, proc_k)
                    exp.classifiers.append(classifier)
                    results = getattr(classifier, "results", {}) or {}
                    cls_summary_rows.append([
                        proc_k,
                        f"{float(results.get('auc', float('nan'))):.4f}",
                        f"{float(results.get('accuracy', float('nan'))):.4f}",
                        source,
                    ])
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                if cls_summary_rows:
                    table = _render_table(
                        ["process", "AUC", "accuracy", "source"], cls_summary_rows
                    )
                    LOGGER.info("Classifier summary:\n" + table)

            # plotting
            if exp.cfg.plot and exp.cfg.save:
                self.plot()

        # Single closing barrier — every rank reaches this exact line, so the
        # NCCL collective IDs align across ranks. Without this rendezvous
        # point, rank 0 races ahead to ``destroy_process_group`` while rank 1
        # is still waiting on a separate barrier and the run hangs ~10 min
        # until NCCL's watchdog fires.
        _eval_barrier(exp)

    def plot(self) -> None:
        """Generate all evaluation plots (training curves, classifier ROC, four-momenta,
        observables, virtual particles, delta distributions, etc.).

        Plots are saved as PDF files in ``{eval_dir}/plots_{run_idx}/``, with
        per-process sub-directories for process-specific plots.
        """
        exp = self.exp
        eval_dir = get_eval_dir(exp.cfg)
        path = os.path.join(eval_dir, f"plots_{exp.cfg.run_idx}")
        os.makedirs(os.path.join(path), exist_ok=True)
        LOGGER.info(f"Creating plots in {path}")

        # Plot titles only for processes we actually evaluated on.
        exp.plot_titles = [
            rf"${exp.plot_title}$ {proc}"
            for proc in exp.cfg.data.procs.keys()
            if not self._skip_proc_k(proc)
        ]
        kwargs = {
            "exp": exp,
            "model_label": exp.modelname,
            "unsorting": exp.cfg.data.unsorting,
        }

        filename = os.path.join(path, "training.pdf")
        try:
            plotter.plot_losses(filename=filename, **kwargs)
        except Exception as exc:
            LOGGER.warning(f"Skipping training plots due to error: {exc}")

        if not exp.cfg.evaluate:
            return

        # If specified, collect weights from classifier. Keyed by global
        # ``proc_id`` (not positional ``iproc``) so the plotter can look
        # up by the canonical id read off the dataset. Skip processes
        # excluded from evaluation — they have no classifier entry.
        active_proc_ids = [
            int(ds.proc_id)
            for ds in exp.data.datasets
            if not self._skip_pid(int(ds.proc_id))
        ]
        if exp.cfg.evaluation.classifier and exp.cfg.plotting.reweighted:
            weights = {
                int(ds.proc_id): exp.classifiers[i]
                .weights_fake.squeeze()
                .to(device="cpu", dtype=torch.float64)
                for i, ds in enumerate(exp.data.datasets)
                if not self._skip_pid(int(ds.proc_id))
            }
        else:
            weights = {pid: None for pid in active_proc_ids}

        # can manually create a mask
        if exp.cfg.plotting.create_mask:
            mask_dict = {}
            for pid in active_proc_ids:
                assert weights[pid] is not None
                mask_dict[pid] = {
                    "condition": "w<0.5",
                    "mask": weights[pid].to(device="cpu") < 0.5,
                }
                weights[pid] = None
        else:
            mask_dict = {pid: None for pid in active_proc_ids}

        if exp.cfg.evaluation.classifier:
            filename = os.path.join(path, "classifier.pdf")
            plotter.plot_classifier(filename=filename, **kwargs)

        # Plot per-process distributions if samples are available (either
        # just generated or loaded from a previous run on disk).
        _has_samples = "gen" in getattr(exp.data, "raw", {}) and len(exp.data.raw["gen"]) > 0
        if _has_samples:
            if exp.cfg.data.unsorting:
                LOGGER.info("Using unsorting augmentation for plotting")
            global_obs_names_index = exp.obs_names_index
            for i, proc in enumerate(exp.cfg.data.procs):
                if self._skip_proc_k(proc):
                    continue
                ds = exp.data.datasets[i]
                proc_id = int(ds.proc_id)
                proc_path = os.path.join(path, proc)
                os.makedirs(proc_path, exist_ok=True)
                proc_ids = [proc_id]

                # Use actual particle names and virtual components for per-process plots
                if ds.plotting_config is not None and ds.plotting_config.obs_names_index:
                    exp.obs_names_index = ds.plotting_config.obs_names_index
                else:
                    exp.obs_names_index = global_obs_names_index
                # Per-process classifier plots + metrics JSON
                if exp.cfg.evaluation.classifier:
                    plotter.plot_classifier(
                        filename=os.path.join(proc_path, "classifier.pdf"),
                        **kwargs, proc_ids=proc_ids,
                    )
                    metrics = {}
                    val_mse = (exp.val_metrics or {}).get(f"{proc}.mse", []) if hasattr(exp, "val_metrics") else []
                    if val_mse:
                        metrics["val_mse_best"] = float(min(val_mse))
                    if hasattr(exp, "test_mse"):
                        metrics["test_mse"] = exp.test_mse.get(proc, float("nan"))
                    metrics["auc"] = float(exp.classifiers[i].results["auc"])
                    with open(os.path.join(proc_path, "metrics.json"), "w") as f:
                        json.dump(metrics, f, indent=2)

                if exp.cfg.plotting.fourmomenta:
                    plotter.plot_fourmomenta(
                        filename=os.path.join(proc_path, "fourmomenta.pdf"),
                        **kwargs, weights=weights, mask_dict=mask_dict, proc_ids=proc_ids,
                    )
                if exp.cfg.plotting.observables:
                    plotter.plot_observables(
                        filename=os.path.join(proc_path, "observables.pdf"),
                        **kwargs,
                        weights=weights,
                        mask_dict=mask_dict,
                        proc_ids=proc_ids,
                    )
                if exp.cfg.plotting.preprocessed:
                    plotter.plot_preprocessed(
                        filename=os.path.join(proc_path, "preprocessed.pdf"),
                        **kwargs, weights=weights, mask_dict=mask_dict, proc_ids=proc_ids,
                    )
                ds_vc = (
                    ds.plotting_config.virtual_components
                    if ds.plotting_config is not None
                    else []
                )
                if len(ds_vc) > 0:
                    if exp.cfg.plotting.virtual_fourmomenta:
                        plotter.plot_virtual_fourmomenta(
                            filename=os.path.join(proc_path, "virtual_fourmomenta.pdf"),
                            **kwargs, weights=weights, mask_dict=mask_dict, proc_ids=proc_ids,
                        )
                    if exp.cfg.plotting.virtual_observables:
                        plotter.plot_virtual_observables(
                            filename=os.path.join(proc_path, "virtual_observables.pdf"),
                            **kwargs, weights=weights, mask_dict=mask_dict,
                            zoom_mass=exp.cfg.plotting.zoom_mass,
                            zoom_range=exp.cfg.plotting.zoom_range,
                            proc_ids=proc_ids,
                        )
                    if exp.cfg.plotting.virtual_preprocessed:
                        plotter.plot_virtual_preprocessed(
                            filename=os.path.join(proc_path, "virtual_preprocessed.pdf"),
                            **kwargs, weights=weights, mask_dict=mask_dict, proc_ids=proc_ids,
                        )
                if len(ds_vc) >= 2:
                    if exp.cfg.plotting.virtual_delta:
                        plotter.plot_virtual_delta(
                            filename=os.path.join(proc_path, "virtual_delta.pdf"),
                            **kwargs, weights=weights, mask_dict=mask_dict, proc_ids=proc_ids,
                        )
                    if exp.cfg.plotting.virtual_deta_dphi:
                        plotter.plot_virtual_deta_dphi(
                            filename=os.path.join(proc_path, "virtual_deta_dphi.pdf"),
                            **kwargs, proc_ids=proc_ids,
                        )
                if exp.cfg.plotting.delta:
                    plotter.plot_delta(
                        filename=os.path.join(proc_path, "delta.pdf"),
                        **kwargs, weights=weights, mask_dict=mask_dict, proc_ids=proc_ids,
                    )
                if exp.cfg.plotting.deta_dphi:
                    plotter.plot_deta_dphi(
                        filename=os.path.join(proc_path, "deta_dphi.pdf"),
                        **kwargs, proc_ids=proc_ids,
                    )

            exp.obs_names_index = global_obs_names_index  # restore for global plots

    def _nsamples_for_proc_k(self, proc_k: str) -> int:
        """Per-process sample-count cap for sampling / loading / status checks.

        Priority:
          1. ``evaluation.nsamples_holdout`` for held-out procs (proc_k in
             ``data.exclude_from_training``) when the key is set.
          2. ``evaluation.nsamples_trained`` for in-training procs when set.
          3. ``evaluation.nsamples`` as the legacy single-value fallback.

        Existing configs that only set ``evaluation.nsamples`` keep
        bit-identical behavior — the helper returns the same value for
        every proc.
        """
        ev = self.exp.cfg.evaluation
        excluded = list(self.exp.cfg.data.get("exclude_from_training", []))
        is_holdout = proc_k in excluded
        if is_holdout:
            n = ev.get("nsamples_holdout", None)
            if n is not None:
                return int(n)
        else:
            n = ev.get("nsamples_trained", None)
            if n is not None:
                return int(n)
        return int(ev.nsamples)

    def _check_saved_samples(self) -> str:
        """Check if previously saved samples exist and are large enough.

        Returns:
            'sufficient' if all processes have enough saved samples,
            'too_small' if files exist but have fewer than the per-proc
            target events, 'missing' if any process lacks a saved file.
        """
        exp = self.exp
        eval_dir = get_eval_dir(exp.cfg)
        for proc_k in exp.cfg.data.procs:
            if self._skip_proc_k(proc_k):
                continue
            path = os.path.join(eval_dir, "samples", f"samples_{exp.cfg.run_idx}_{proc_k}.npy.npz")
            if not os.path.isfile(path):
                return "missing"
            n = np.load(path)["samples_raw"].shape[0]
            if n < self._nsamples_for_proc_k(proc_k):
                return "too_small"
        return "sufficient"

    def _saved_sample_ok(self, proc_k: str) -> bool:
        """True iff this proc has a saved sample file with >= the per-proc target.

        Per-proc analogue of ``_check_saved_samples``. A missing or
        unreadable/corrupt ``.npz`` (e.g. half-written by a killed job) returns
        False so the proc is regenerated — this is what makes per-proc resume
        self-healing.
        """
        eval_dir = get_eval_dir(self.exp.cfg)
        path = os.path.join(
            eval_dir, "samples", f"samples_{self.exp.cfg.run_idx}_{proc_k}.npy.npz"
        )
        if not os.path.isfile(path):
            return False
        try:
            n = np.load(path)["samples_raw"].shape[0]
        except Exception as e:
            get_component_logger("process", proc_k).warning(
                f"Saved samples for {proc_k} unreadable ({e}); will regenerate"
            )
            return False
        return n >= self._nsamples_for_proc_k(proc_k)

    def _load_samples_from_disk(self) -> None:
        """Load ALL procs' saved samples into ``prepd/raw["gen"]`` (sample=false path).

        Keeps lockstep with ``exp.data.datasets`` — None placeholder for excluded
        procs so iproc-indexed access in classifier / plotting still hits the right
        entry. Consumers gate on ``_skip_proc_k``.
        """
        exp = self.exp
        LOGGER.info("Loading saved samples from disk (per-proc truncation)")
        exp.data.prepd["gen"] = [None] * len(exp.data.datasets)
        exp.data.raw["gen"] = [None] * len(exp.data.datasets)
        n_loaded = 0
        for iproc, proc_k in enumerate(exp.cfg.data.procs):
            if self._skip_proc_k(proc_k):
                continue
            self._load_one_sample_from_disk(iproc, proc_k)
            n_loaded += 1
        LOGGER.info(f"Loaded samples for {n_loaded} processes")

    def _load_one_sample_from_disk(self, iproc: int, proc_k: str) -> None:
        """Load one process's saved samples into ``prepd/raw["gen"][iproc]``.

        The gen lists must already be allocated full-length (None placeholders).
        Shared by ``_load_samples_from_disk`` and the per-proc resume path in
        ``sample_events``.
        """
        exp = self.exp
        eval_dir = get_eval_dir(exp.cfg)
        path = os.path.join(
            eval_dir, "samples", f"samples_{exp.cfg.run_idx}_{proc_k}.npy.npz"
        )
        data = np.load(path)
        truncate = self._nsamples_for_proc_k(proc_k)
        exp.data.prepd["gen"][iproc] = torch.from_numpy(data["samples_prepd"][:truncate])
        exp.data.raw["gen"][iproc] = torch.from_numpy(data["samples_raw"][:truncate])

    def _log_m2_fraction(self, proc_id: int, proc_k: str, data_raw: torch.Tensor) -> float | None:
        """Log fraction of events with m²<0; return the fraction (or None)."""
        ds = self.exp.data.dataset_by_proc_id(proc_id)
        masses = ds.on_shell_masses or [None] * ds.n_momenta
        off_shell_idx = [i for i, m in enumerate(masses) if m is None or m < 0]
        if not off_shell_idx:
            return None
        raw_off = data_raw[:, off_shell_idx, :]
        m2 = raw_off[..., 0] ** 2 - (raw_off[..., 1:] ** 2).sum(dim=-1)
        frac = (m2 < 0).float().mean().item()
        get_component_logger("process", proc_k).info(
            f"fraction of events with m2<0 in off-shell particles: {frac:.4f}"
        )
        return frac

    def _classifier_cache_path(self, proc_k: str) -> str:
        eval_dir = get_eval_dir(self.exp.cfg)
        return os.path.join(eval_dir, "classifier_results", f"classifier_{proc_k}.pt")

    def _save_cached_classifier(self, classifier, proc_k: str) -> None:
        if not self.exp.cfg.save:
            return
        path = self._classifier_cache_path(proc_k)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        state = {
            "results": classifier.results,
            "tracker": classifier.tracker,
            "weights_fake": classifier.weights_fake,
            "train_test_val": list(classifier.cfg_training.train_test_val),
        }
        torch.save(state, path)

    def _load_cached_classifier(self, proc_k: str):
        path = self._classifier_cache_path(proc_k)
        if not os.path.isfile(path):
            return None
        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
            return _CachedClassifier(state)
        except Exception as e:
            get_component_logger("classifier", proc_k).warning(
                f"Failed to load cached classifier for {proc_k}: {e}"
            )
            return None

    def sample_events(self) -> None:
        """Generate events from the trained model for all physics processes.

        Multi-GPU layout: every rank participates in sampling. The total
        ``nsamples`` per process is split across ``world_size`` ranks; each
        rank generates ``ceil(nsamples / world_size)`` events (rounded up
        to a whole multiple of ``batch_size``) and the per-rank tensors are
        gathered on rank 0. All post-sampling work (denormalization, save,
        m² logging) stays rank-0-only — the gathered tensor lives only there.

        If sufficient samples were previously saved to disk, they are loaded
        instead of regenerating (rank-0 only; non-master ranks return early
        and barrier in ``run``).
        """
        exp = self.exp
        rank = get_rank()
        world_size = get_world_size()
        is_master = rank == 0
        ddp = exp.cfg.backend.ddp and dist.is_initialized()

        # Per-proc resume: the old all-or-nothing disk load is gone. Each proc is
        # decided independently in the loop below — load it if its .npz exists and
        # is large enough, else generate it and save immediately. The decision is a
        # pure function of shared on-disk files + config, so every rank agrees (no
        # collective) and the DDP gather stays matched. _check_saved_samples /
        # _load_samples_from_disk remain for the sample=false replot path in run().
        if is_master and exp.cfg.evaluation.force_resample:
            LOGGER.info(
                "force_resample=true: regenerating all samples (cached .npz overwritten)"
            )
        self._samples_from_disk = False

        exp.model.eval()
        sampling_cfg = exp.cfg.model.head.get("sampling", {})
        # Models that expose sampling diagnostics (NaN/Inf counters) get
        # their per-batch warnings routed to the per-process child logger;
        # the aggregate counts feed the end-of-phase summary table below.
        has_sample_stats = hasattr(exp.model, "set_sample_logger") and hasattr(
            exp.model, "reset_sample_stats"
        ) and hasattr(exp.model, "sample_stats")

        # Rank 0 owns the full-length gen lists; build them incrementally (None
        # for excluded procs) so a crash leaves finished procs both saved on disk
        # AND consistent in memory for the classifier/plot steps that follow.
        if is_master:
            exp.data.prepd["gen"] = [None] * len(exp.data.datasets)
            exp.data.raw["gen"] = [None] * len(exp.data.datasets)
        summary_rows: list[list[str]] = []

        # Per-rank work split is computed per-proc inside the loop —
        # ``_nsamples_for_proc_k`` can return different values for
        # in-training vs held-out processes. Per-proc shape uniformity
        # across ranks (the actual gather requirement) is preserved because
        # every rank sees the same ``nsamples_k`` for the same proc.
        batchsize = exp.cfg.evaluation.batchsize

        for iproc, ((proc_k, proc_v), ds) in enumerate(
            zip(exp.cfg.data.procs.items(), exp.data.datasets)
        ):
            if self._skip_proc_k(proc_k):
                # prepd/raw["gen"][iproc] already hold the None placeholder
                # (pre-filled above); every consumer gates on _skip_proc_k.
                continue

            # Per-proc resume: skip generation if this proc's samples already
            # exist and are big enough (unless force_resample). All ranks compute
            # the same decision from shared on-disk state, so a skipped proc
            # issues NO collective on any rank and the DDP gather stays matched.
            regen_k = exp.cfg.evaluation.force_resample or not self._saved_sample_ok(proc_k)
            if not regen_k:
                if is_master:
                    self._load_one_sample_from_disk(iproc, proc_k)
                    self._log_m2_fraction(
                        int(ds.proc_id), proc_k, exp.data.raw["gen"][iproc]
                    )
                continue

            nsamples_k = self._nsamples_for_proc_k(proc_k)
            n_batches_total_k = math.ceil(nsamples_k / batchsize)
            n_batches_per_rank_k = math.ceil(n_batches_total_k / world_size)
            n_per_rank_k = n_batches_per_rank_k * batchsize
            total_events_global_k = n_per_rank_k * world_size  # >= nsamples_k
            proc_id = int(ds.proc_id)
            proc_log = get_component_logger("process", proc_k)
            if has_sample_stats:
                exp.model.set_sample_logger(proc_log)
                exp.model.reset_sample_stats()
            with torch.inference_mode():
                if is_master:
                    proc_log.info(
                        f"Starting to generate {total_events_global_k:,} {proc_k} events "
                        f"({n_per_rank_k:,} per rank × {world_size} ranks; target nsamples={nsamples_k:,})"
                    )

                t0 = time.time()

                local_samples = exp.sample_process(
                    proc_id=proc_id,
                    n_samples=n_per_rank_k,
                    batch_size=batchsize,
                    device=exp.device,
                    dtype=exp.dtype,
                    **dict(sampling_cfg),
                )

                t1 = time.time()

                # Gather all ranks' samples to rank 0. NCCL requires CUDA
                # tensors, so the gather happens on-device; only rank 0
                # then copies the concatenated result to CPU.
                if ddp and world_size > 1:
                    if is_master:
                        gathered = [
                            torch.empty_like(local_samples) for _ in range(world_size)
                        ]
                    else:
                        gathered = None
                    dist.gather(local_samples, gathered, dst=0)
                    if is_master:
                        samples = torch.cat(gathered, dim=0).cpu()[:nsamples_k]
                        del gathered
                    else:
                        samples = None
                else:
                    samples = local_samples.cpu()[:nsamples_k]
                del local_samples

            gc.collect()

            elapsed = t1 - t0
            stats = exp.model.sample_stats() if has_sample_stats else {}
            if is_master:
                proc_log.info(
                    f"Finished generating {samples.shape[0]:,} {proc_k} events "
                    f"after {elapsed:.2f}s = {elapsed / 60:.2f}min"
                )
                if has_sample_stats:
                    proc_log.info(
                        f"Sample stats (rank 0): total_batches={stats.get('total_batches', 0)} "
                        f"nan_batches={stats.get('nan_batches', 0)} "
                        f"inf_batches={stats.get('inf_batches', 0)} "
                        f"error_batches={stats.get('error_batches', 0)}"
                    )
                summary_rows.append([
                    proc_k,
                    f"{samples.shape[0]:,}",
                    f"{elapsed:.2f}s",
                    str(stats.get("nan_batches", 0)),
                    str(stats.get("inf_batches", 0)),
                    str(stats.get("error_batches", 0)),
                ])
                assert torch.isfinite(samples).all()
                # Denormalize + assign + save THIS proc immediately (crash-safe:
                # a kill mid-loop keeps every finished proc's .npz on disk).
                exp.data.prepd["gen"][iproc] = samples.clone()
                exp.data.raw["gen"][iproc] = exp.data.denorm_one_gen(iproc, samples)
                if exp.cfg.evaluation.save_samples and exp.cfg.save:
                    eval_dir = get_eval_dir(exp.cfg)
                    os.makedirs(os.path.join(eval_dir, "samples"), exist_ok=True)
                    filename = os.path.join(
                        eval_dir, "samples",
                        f"samples_{exp.cfg.run_idx}_{proc_k}.npy",
                    )
                    np.savez(
                        filename,
                        samples_prepd=exp.data.prepd["gen"][iproc].cpu().numpy(),
                        samples_raw=exp.data.raw["gen"][iproc].cpu().numpy(),
                    )
                self._log_m2_fraction(int(ds.proc_id), proc_k, exp.data.raw["gen"][iproc])

        if has_sample_stats:
            exp.model.set_sample_logger(None)

        if not is_master:
            # Non-master ranks have no work past sampling — return so the
            # caller can hit the post-sampling barrier in ``run``.
            return

        if summary_rows:
            table = _render_table(
                ["process", "n_events", "elapsed", "nan", "inf", "err"],
                summary_rows,
            )
            LOGGER.info("Sampling summary:\n" + table)

        # Denormalization, per-proc save, and m2 logging now happen inside the
        # loop above (per-proc, crash-safe). prepd/raw["gen"] are fully populated
        # for every non-skipped proc — whether freshly generated or loaded.
        gc.collect()

    def evaluate_classifier_metric(self, proc_id: int, proc_k: str, proc_v: dict):
        """Train and evaluate a binary classifier for one physics process.

        A neural-network classifier is trained to distinguish truth events from
        generated events.  The resulting AUC score measures how well the model
        reproduces the true distribution -- AUC close to 0.5 means the
        distributions are nearly indistinguishable.

        The classifier input dimensionality is computed dynamically based on
        the number of particles, whether angles are expanded to trigonometric
        form, and whether delta-R and virtual-particle features are appended.

        Args:
            proc_id: Global ``proc_id`` of the process being evaluated.
                Translated once at the top to ``iproc`` for indexing into
                legacy lockstep lists (``raw``, ``prepd``, ``classifiers``).
            proc_k: Process name string (e.g. 'ttbar').
            proc_v: Process config dict from the Hydra config.

        Returns:
            The trained classifier object (with ``results``, ``weights_fake``, etc.).
        """
        exp = self.exp
        # Translate once for the legacy positional list indexing below.
        # Do not propagate ``iproc`` outside this function.
        iproc = exp.data.proc_id_to_iproc(proc_id)
        ds = exp.data.dataset_by_proc_id(proc_id)
        # Need generated samples available — either freshly generated (sample=true)
        # or loaded from disk (sample=false + saved samples found).
        _has_samples = "gen" in getattr(exp.data, "raw", {}) and len(exp.data.raw["gen"]) > 0
        assert _has_samples, "need samples for classifier evaluation"

        # Instantiate the classifier via Hydra
        from omegaconf import open_dict
        from hydra.utils import instantiate

        # Dynamically compute the classifier's input dimensionality
        with open_dict(exp.cfg):
            exp.cfg.classifier.angles_to_trigonometry = exp.cfg.angles_to_trigonometry

            # Only the NN classifier needs the ``net.in_shape`` / ``out_shape``
            # wiring — BDT-based classifiers infer feature count at fit time.
            if "net" in exp.cfg.classifier:
                from src.utils.coordinates import COORDINATES

                num_particles = ds.n_momenta
                cfg_pp = exp.cfg.classifier.cfg_preprocessing
                a2t = exp.cfg.classifier.angles_to_trigonometry

                # Per-particle features: 4 four-momentum components, plus
                # one extra column per angular component when expanded to
                # (cos, sin) pairs.
                feat_per_particle = 4 + (
                    exp.coordinates.num_angles if a2t else 0
                )
                in_shape = num_particles * feat_per_particle

                # Drop the log m² column for on-shell-particle slots.
                if cfg_pp.use_3_momentum:
                    on_shell = ds.on_shell_masses or [None] * num_particles
                    in_shape -= sum(
                        1 for m in on_shell if m is not None and m >= 0
                    )

                # Optionally add pairwise delta-R features
                if cfg_pp.add_delta_r:
                    in_shape += num_particles * (num_particles - 1) // 2

                # Optionally add virtual (intermediate) particle features.
                # Virtuals use their own coord (plotting_config.virtual_coords),
                # so the trig expansion uses that coord's num_angles.
                if cfg_pp.add_virtual:
                    pc = ds.plotting_config
                    vc = pc.virtual_components if pc is not None else []
                    if len(vc) > 0:
                        v_coord = COORDINATES[pc.virtual_coords]()
                        feat_per_virtual = 4 + (
                            v_coord.num_angles if a2t else 0
                        )
                        in_shape += len(vc) * feat_per_virtual

                exp.cfg.classifier.net.in_shape = in_shape
                exp.cfg.classifier.net.out_shape = 1

                LOGGER.info(
                    f"Classifier network input shape set to: {exp.cfg.classifier.net.in_shape}"
                )

        classifier_factory = instantiate(exp.cfg.classifier, _partial_=True)
        classifier = classifier_factory(
            experiment=exp, device=exp.device, proc_name=proc_k, proc_idx=iproc
        )
        # ``proc_idx=iproc`` is intentional — the classifier base class uses
        # this name to index its own per-process bookkeeping (lockstep with
        # ``exp.classifiers``); see ``src/networks/classifier.py``.

        data_true_prepd = exp.data.prepd["tst"][iproc]
        data_fake_prepd = exp.data.prepd["gen"][iproc]

        data_true = exp.data.raw["tst"][iproc]
        data_fake = exp.data.raw["gen"][iproc]
        assert torch.isfinite(data_true).all()
        assert torch.isfinite(data_fake).all()

        # Match truth/fake counts before splitting — otherwise the BDT
        # trains on imbalanced 1:N (compensated only by sample_weight)
        # and the per-process AUC depends on whichever side happens to
        # be larger. Cap at min(n_truth, n_fake) so the train/val/test
        # splits emit equal-sized true/fake batches. Truth is the test
        # partition (typically 20k for standard procs, less for small
        # ones); fake is ``evaluation.nsamples``.
        n_match = min(data_true.shape[0], data_fake.shape[0])
        data_true = data_true[:n_match]
        data_fake = data_fake[:n_match]
        data_true_prepd = data_true_prepd[:n_match]
        data_fake_prepd = data_fake_prepd[:n_match]

        LOGGER.info(
            f"Classifier generated data true/fake has shape {tuple(data_true_prepd.shape)}/{tuple(data_fake_prepd.shape)}"
        )
        LOGGER.info(
            f"Classifier generated data true/fake {data_true.shape[0]:,}/{data_fake.shape[0]:,} entries (matched at min)"
        )

        with torch.no_grad():
            # Split both truth and generated data into train/test/val for the classifier
            data_true = classifier.train_test_val_split(data_true)
            data_fake = classifier.train_test_val_split(data_fake)

            data_true_prepd = classifier.train_test_val_split(data_true_prepd)
            data_fake_prepd = classifier.train_test_val_split(data_fake_prepd)

            # Classifier-specific preprocessing: compute additional features
            # (delta-R, virtual particles) and standardize.  Normalization
            # params are computed on truth training data and applied to all splits.
            cls_params = {
                "mean_dr": None,
                "std_dr": None,
                "mean_virtual": None,
                "std_virtual": None,
            }

            for set_type in ["trn", "tst", "val"]:
                data_true[set_type], cls_params = classifier.get_data(
                    data_true[set_type],
                    data_true_prepd[set_type],
                    iproc,
                    cls_params,
                    dtype=exp.dtype,
                )
                data_fake[set_type] = classifier.get_data(
                    data_fake[set_type],
                    data_fake_prepd[set_type],
                    iproc,
                    cls_params,
                    dtype=exp.dtype,
                )[0]
            classifier.init_dataloader(data_true, data_fake)

        # Train the classifier and compute evaluation metrics (AUC, weights)
        classifier.train()
        classifier.evaluate()

        # Save classifier-weighted events for downstream analysis (e.g. reweighting)
        if exp.cfg.evaluation.save_samples and exp.cfg.save:
            # Re-apply the same min-cap used above so the split that
            # determines ``weights_true``/``weights_fake`` matches what
            # the BDT actually saw.
            events_true = classifier.train_test_val_split(
                exp.data.raw["tst"][iproc][:n_match]
            )["tst"]
            events_fake = classifier.train_test_val_split(
                exp.data.raw["gen"][iproc][:n_match]
            )["tst"]
            weights_true = classifier.results["weights"]["true"]
            weights_fake = classifier.results["weights"]["fake"]
            eval_dir = get_eval_dir(exp.cfg)
            os.makedirs(os.path.join(eval_dir, "samples"), exist_ok=True)
            filename = os.path.join(
                eval_dir,
                "samples",
                f"samples_weighted_{exp.cfg.run_idx}_{proc_k}",
            )
            np.savez(
                filename,
                events_true=events_true.cpu().numpy(),
                events_fake=events_fake.cpu().numpy(),
                weights_true=weights_true.cpu().numpy(),
                weights_fake=weights_fake.cpu().numpy(),
            )

        return classifier

    @torch.inference_mode()
    def _compute_test_mse(self) -> dict[str, float]:
        """Eval-mode wrapper around :meth:`_compute_test_mse_impl`.

        Test MSE is an inference metric, so the whole pass — the prefix-KV
        cache build *and* every per-batch forward — must run with the model in
        ``eval`` mode (dropout off, BN frozen). Without this the model stays in
        ``train`` mode throughout ``evaluate()`` (``model.eval()`` only fires
        just before the sampling pass, see the sampling-loop setup), which is
        incorrect for a metric forward. The numerical effect is negligible
        here (dropout is effectively inert: eval-mode vs train-mode test MSE
        agree to <5e-4), but the correct mode must not depend on that. The
        prior mode is saved and restored so this wrapper has no side effect on
        whatever runs after (e.g. the sampling pass sets its own eval).
        """
        fwd = self.exp.model
        saved_mode = fwd.training
        fwd.eval()
        try:
            return self._compute_test_mse_impl()
        finally:
            fwd.train(saved_mode)

    def _compute_test_mse_impl(self) -> dict[str, float]:
        """Compute per-process test MSE by running the model on the test split.

        Fast path: when ``evaluation.prefix_cache.enabled`` is set and the data
        class supports the suffix-only collate, build a per-process prefix KV
        cache once and run suffix-only forwards per batch. Avoids recomputing
        the ViT and the full text prefix every batch — same mechanism the
        replacement/head training phases use (see
        :meth:`src.experiments.experiment.BaseExperiment._setup_prefix_kv_cache_phase`).

        Slow path (fallback): the original full-forward loop. Triggered when the
        config opts out, the data class has no ``_get_collate_fct_suffix_only``,
        the model lacks ``build_prefix_kwargs``, or the static
        data doesn't cover every process in the test split.
        """
        exp = self.exp

        pcfg = exp.cfg.evaluation.get("prefix_cache", {}) or {}
        fast_enabled = bool(pcfg.get("enabled", True))

        prefix_cache = self._maybe_build_test_prefix_cache(pcfg) if fast_enabled else None

        if prefix_cache is not None:
            test_loader = exp.data.create_test_loader_suffix_only(prefix_cache)
            # Free the per-process prefix-only static data (e.g.
            # ``pixel_values``) for the duration of the suffix-only
            # test loop. Rehydrated below before
            # :meth:`restore_full_static_data` runs.
            exp.data.evict_prefix_only_static()
        else:
            test_loader = exp.data.create_test_loader()

        # Per-process attribution reads the canonical ``proc_id`` off
        # each batch (``batch["proc_idx"][0]``) — same mechanism as
        # ``Trainer._validate``. The test loader exposes
        # ``active_proc_ids`` (the filtered dataset list it iterates),
        # which we use to size the aggregator and cap the result dict
        # keys. Procs filtered out of ``_get_concat_test_dataset`` are
        # absent from ``active_proc_ids`` and therefore from the output.
        active = list(getattr(test_loader, "active_proc_ids", []) or [])
        active_set = {int(pid) for pid in active}
        agg_size = int(max(active)) + 1 if active else 1

        # All-rank aggregation: each rank gets a 1/world_size shard from
        # the DDP-aware test sampler. Per-rank running sums on the
        # device, then dist.all_reduce(SUM) before the per-process mean.
        # Mirrors :meth:`Trainer._validate` (trainer.py:_validate).
        total_sums = torch.zeros(agg_size, device=exp.device)
        total_counts = torch.zeros(agg_size, device=exp.device)
        total_batches = len(test_loader)

        from src.networks.replacement import (
            install_position_routing_from_mask,
            clear_position_routing,
            resolve_replacement_mask_mode,
        )
        # ``raw`` is used only for position-mask install/clear, which walk
        # the module tree directly. The forward goes through ``exp.model``
        # (compiled + DDP-wrapped) so DDP collectives fire on every rank
        # — no NCCL deadlock can occur because every rank now participates.
        raw = unwrap_model(exp.model)
        mask_mode = resolve_replacement_mask_mode(raw)
        # Eval mirrors the training-time prefix-attention mode so the
        # forward path is bit-equivalent to whatever the training run
        # produced gradients against. ``stacked`` keeps the legacy
        # K_full path; ``split`` opts into the two-pass + LSE-merge
        # path. Read from cfg.training so a single global knob covers
        # both.
        eval_attention_mode = str(
            getattr(exp.cfg.training, "prefix_attention_mode", "stacked")
        )
        # ``eval_eager``: run the Test-MSE forward through the eager module
        # (no torch.compile) so max-autotune does not re-autotune the eval
        # shapes (a ~340 GB host-anon balloon for qwen3-VL). Safe: eval has
        # no backward, so the stripped DDP wrapper cannot deadlock (loss is
        # summed via the explicit all_reduce below); the AUC is unchanged
        # (sampling is already eager). ``raw`` is the unwrapped model.
        fwd_model = raw if bool(getattr(exp.cfg.evaluation, "eval_eager", False)) else exp.model
        for batch_idx, batches in enumerate(test_loader):
            # Resolve worker-emitted prefix markers against the pinned
            # cache before H2D so the heavy prefix K/V tensors never
            # enter worker→main IPC. No-op when prefix_cache is None.
            attach_prefix_kv_to_batch(
                batches, prefix_cache, attention_mode=eval_attention_mode,
            )
            batches = {k: v.to(exp.device) if isinstance(v, torch.Tensor) else v for k, v in batches.items()}
            proc_ids_t = batches["proc_idx"].view(-1)
            proc_id = int(proc_ids_t[0].item())
            assert (proc_ids_t == proc_ids_t[0]).all(), (
                "_compute_test_mse received a mixed-process batch "
                "(proc_idx values differ within one batch). The test "
                "loader is built with one_process_per_batch=True; "
                "check the loader factory."
            )
            # Skip processes listed in ``cfg.evaluation.exclude_processes``.
            # We still iterate the batches (the loader emits them) but
            # don't accumulate their contribution to the MSE; total_counts
            # for these proc_ids stays 0 so they don't appear in the
            # output dict.
            if self._skip_pid(proc_id):
                continue
            assert proc_id in active_set, (
                f"_compute_test_mse received proc_id={proc_id} which is "
                f"not in the test loader's active_proc_ids="
                f"{sorted(active_set)}; a process leaked through the "
                f"test loader filter."
            )
            # Route the process-embedding lookup through the overlay if a
            # finetuned row exists on disk for this proc; otherwise fall
            # back to the standard ``nn.Embedding`` lookup. Cheap data
            # copy + flag toggle, no graph rebuild.
            ds = exp.data.dataset_by_proc_id(proc_id)
            proc_key = os.path.basename(os.path.dirname(ds.data_path)) if ds.data_path else None
            if proc_key is not None:
                finetune_dir = (
                    Path(exp.cfg.run_dir) / "models" / "finetune_embeddings"
                )
                unwrap_model(exp._model).process_embedding.activate_proc(
                    proc_id, proc_key, finetune_dir
                )
            kwargs = {
                k: v for k, v in batches.items()
                if k not in ("physics_position_mask", "physics_indices", "prefix_indices")
            }
            mask_tensor = batches.get("physics_position_mask")
            installed = False
            if mask_tensor is not None and mask_mode == "physics_only":
                # Same routing as training: forward at every position
                # follows the per-batch physics_position_mask. Without this
                # the test-MSE path silently used a different replacement
                # regime than training.
                install_position_routing_from_mask(raw, mask_tensor)
                installed = True
            try:
                outputs = fwd_model(**kwargs)
            finally:
                if installed:
                    clear_position_routing(raw)
            loss_by_particle = outputs["loss"]
            total_sums[proc_id] += loss_by_particle.sum()
            total_counts[proc_id] += loss_by_particle.numel()
            if (batch_idx + 1) % max(1, total_batches // 10) == 0 and is_main_process():
                LOGGER.info(f"[Test MSE] {batch_idx + 1}/{total_batches} batches ({100*(batch_idx+1)/total_batches:.0f}%)")

        if dist.is_initialized():
            dist.all_reduce(total_sums, op=dist.ReduceOp.SUM)
            dist.all_reduce(total_counts, op=dist.ReduceOp.SUM)

        if prefix_cache is not None:
            prefix_cache.clear()
            del prefix_cache
            # Repopulate prefix-only static fields evicted before the
            # test loop, then restore Full static data on every dataset.
            # The test loader's create_test_loader_suffix_only swapped
            # in SuffixStaticData per-dataset; without the restore call
            # the Suffix binding leaks into any subsequent non-PKV op.
            rehydrate = getattr(exp.data, "rehydrate_prefix_only_static", None)
            if rehydrate is not None:
                rehydrate()
            restore = getattr(exp.data, "restore_full_static_data", None)
            if restore is not None:
                restore()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        proc_id_to_name = exp.data.get_proc_id_to_name()
        return {
            proc_id_to_name.get(int(pid), str(int(pid))): (
                (total_sums[pid] / total_counts[pid]).item()
                if total_counts[pid] > 0
                else float("nan")
            )
            for pid in active
        }

    def _maybe_build_test_prefix_cache(self, pcfg):
        """Build the per-process prefix-KV cache for the test-MSE fast path,
        or return ``None`` to signal slow-path fallback.

        Fallback is taken (loudly) when:
        - the data class doesn't implement ``_get_collate_fct_suffix_only``;
        - the model doesn't implement ``build_prefix_kwargs``;
        - ``get_prefix_lengths_per_process`` doesn't cover every process in
          the test split.
        """
        exp = self.exp
        if not hasattr(exp.data, "_get_collate_fct_suffix_only"):
            LOGGER.info(
                "[test-MSE prefix-cache] data class has no suffix-only collate; "
                "using slow path."
            )
            return None

        raw = unwrap_model(exp.model)
        if not hasattr(raw, "build_prefix_kwargs"):
            LOGGER.info(
                "[test-MSE prefix-cache] model has no build_prefix_kwargs; "
                "using slow path."
            )
            return None

        # Mask-mode consistency: the cache is populated by a forward under
        # the model's current replacement-mask mode and consumed at every test
        # batch. With ``physics_only``, both the cache build and the
        # per-batch forwards install the same mask (so cached prefix
        # positions run the trained copy at any True positions
        # there, identical to a training-time forward). With ``all``, no
        # mask is installed in either path. ``None`` means no replacement
        # is installed (helper short-circuit) — also no
        # install needed. Anything else means the mode was set to a
        # value we don't recognise — refuse loudly.
        from src.networks.replacement import resolve_replacement_mask_mode
        mask_mode = resolve_replacement_mask_mode(raw)
        if mask_mode not in (None, "all", "physics_only"):
            raise RuntimeError(
                "prefix cache in test-MSE requires _replacement_mask_mode "
                f"in {{None, 'all', 'physics_only'}}; got {mask_mode!r}."
            )

        # Eval-time cache build: no optimizer runs between build and
        # consumption, so staleness-from-trainability is not a concern.
        # Stick with the always-on cut; don't pass ``model=raw`` which
        # would raise on any requires_grad=True upstream module (a
        # false positive in eval mode).
        prefix_lens = exp.data.get_prefix_lengths_per_process(
            special_token=str(pcfg.get("special_token", "event_start"))
        )
        proc_ids_needed = {
            int(exp.data.datasets[i].proc_id) for i in range(len(exp.cfg.data.procs))
        }
        if not prefix_lens or not proc_ids_needed.issubset(prefix_lens.keys()):
            LOGGER.warning(
                f"[test-MSE prefix-cache] incomplete prefix_lens coverage "
                f"(have {sorted(prefix_lens)}, need {sorted(proc_ids_needed)}); "
                "falling back to slow path."
            )
            return None

        for pid, plen in prefix_lens.items():
            if plen <= 0:
                LOGGER.warning(
                    f"[test-MSE prefix-cache] non-positive prefix_len for "
                    f"proc_id={pid} ({plen}); falling back to slow path."
                )
                return None

        process_prefixes = exp.data.get_prefix_kwargs_per_process(raw, prefix_lens)
        return build_prefix_kv_cache(
            raw,
            process_prefixes=process_prefixes,
            device=exp.device,
            drift_threshold=float(pcfg.get("drift_threshold", 1e-2)),
            run_drift_check=bool(pcfg.get("drift_check", False)),
            process_names=exp.data.get_proc_id_to_name(),
        )
