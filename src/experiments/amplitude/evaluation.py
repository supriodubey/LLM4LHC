"""
Evaluation of the amplitude surrogate: predictions for the test split of
every process, per-process metrics, and summaries per group.

Main classes: AmplitudeEvaluation (the test after training) and HeldOutMonitor
(the held-out error after every validation pass during training).

Forward pass as the parton experiment's test MSE (Evaluation._compute_test_mse_impl):
the same test loaders (one process per batch, sequential, drop_last -- each
process contributes its first floor(min_len / val_batch_size) * val_batch_size
test events), the same optional prefix-KV fast path, the same replacement
routing. Instead of the CFM loss it keeps each event's predicted and true
standardised log|M|^2 and maps both back to nats with the process's mu_n, sigma.

Per process (d = log A_NN - log A_true, A = |M|^2):
  rmse           sqrt(mean d^2), nats
  median_abs_delta   median |A_NN / A_true - 1|
  log_rate       log R, R = mean(A_NN / A_true) = sigma_NN / sigma_true (exact
                 for unweighted events on the running-alpha_s file); bootstrap
                 std over events (N_BOOTSTRAP resamples)
  shape          std(d), the spread with the level removed
  level          mean(d)

Summaries (median over processes) for: in-distribution (test slices of the
training processes), held out, each named group of the split file, and the
2->1 processes. With embed_finetuning (one-hot, the cfm_head protocol) the held-out
processes are predicted twice from the same batches: zero-shot (untrained
embedding row) and with the fitted row (summaries "<group> [finetuned]").

Writes to run_dir: amplitude_predictions.npz (keys "<split>|<folder>|true" /
"|pred", nats) and amplitude_metrics.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from src.experiments.evaluation import Evaluation
from src.networks.prefix_kv_cache import attach_prefix_kv_to_batch
from src.utils.logger import LOGGER
from src.utils.misc import is_main_process, unwrap_model

N_BOOTSTRAP = 200


def process_metrics(true: np.ndarray, pred: np.ndarray, rng: np.random.Generator) -> dict:
    d = pred.astype(np.float64) - true.astype(np.float64)
    w = np.exp(d)
    boot = np.log(w[rng.integers(0, len(w), (N_BOOTSTRAP, len(w)))].mean(axis=1))
    return {"n_events": int(len(d)), "rmse": float(np.sqrt(np.mean(d ** 2))),
            "median_abs_delta": float(np.median(np.abs(w - 1.0))),
            "log_rate": float(np.log(w.mean())), "log_rate_std": float(boot.std()),
            "shape": float(d.std()), "level": float(d.mean())}


def summarise(per_proc: dict[str, dict], folders: list[str]) -> dict:
    rows = [per_proc[f] for f in folders if f in per_proc]
    if not rows:
        return {"n_processes": 0}
    col = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    log_r = col("log_rate")
    # pooled RMSE over events (every process weighted by its evaluated events)
    pooled = np.sqrt(np.sum(col("rmse") ** 2 * col("n_events")) / np.sum(col("n_events")))
    return {"n_processes": len(rows), "pooled_rmse": float(pooled),
            "median_rmse": float(np.median(col("rmse"))),
            "median_abs_log_rate": float(np.median(np.abs(log_r))),
            "rate_within_10pct": float(np.mean(np.abs(np.expm1(log_r)) < 0.1)),
            "rate_within_x2": float(np.mean(np.abs(log_r) < np.log(2))),
            "median_shape": float(np.median(col("shape"))),
            "median_abs_delta": float(np.median(col("median_abs_delta")))}


class AmplitudeEvaluation(Evaluation):
    """Replaces sampling + classifier by amplitude metrics."""

    @torch.no_grad()
    def run(self) -> None:
        exp = self.exp
        fwd = exp.model
        saved_mode = fwd.training
        fwd.eval()
        try:
            true, pred, pred_ft = self._predict()
        finally:
            fwd.train(saved_mode)
        if not is_main_process():
            return
        held = set(exp.cfg.data.exclude_from_training)
        rng = np.random.default_rng(0)
        per_proc = {f: process_metrics(true[f], pred[f], rng) for f in true}
        folders = list(true)
        groups = {"in_distribution": [f for f in folders if f not in held],
                  "held_out": [f for f in folders if f in held],
                  "held_out_2to1": [f for f in folders if f in held
                                    and exp.processes_meta[f]["n_incoming"]
                                    + len(exp.processes_meta[f]["outgoing_names"]) == 3]}
        split_file = exp.cfg.data.get("exclude_from_training_file", None)
        if split_file is not None:
            with open(split_file) as f:
                split = json.load(f)
            for kind in ("interpolation", "extrapolation"):
                members = []
                for g in split.get(kind, []):
                    fs = [x for x in g.get("folders", []) if x in true]
                    groups[f"{kind}: {g['group']}"] = fs
                    members += fs
                groups[kind] = members
        summary = {name: summarise(per_proc, fs) for name, fs in groups.items()}
        per_proc_ft = {f: process_metrics(true[f], pred_ft[f], np.random.default_rng(0)) for f in pred_ft}
        if per_proc_ft:
            for name, fs in groups.items():
                if name == "in_distribution":
                    continue
                paired = [f for f in fs if f in pred_ft]
                summary[f"{name} [finetuned]"] = summarise(per_proc_ft, paired)
                # zero-shot on exactly the same processes, for a paired comparison
                summary[f"{name} [zero-shot, finetuned subset]"] = summarise(per_proc, paired)
        out = Path(exp.cfg.run_dir)
        np.savez_compressed(out / "amplitude_predictions.npz", **{
            f"{'held_out' if f in held else 'in_distribution'}|{f}|{k}": v
            for f in true for k, v in (("true", true[f]), ("pred", pred[f]))},
            **{f"held_out_finetuned|{f}|pred": v for f, v in pred_ft.items()})
        with open(out / "amplitude_metrics.json", "w") as fh:
            json.dump({"summary": summary, "per_process": per_proc,
                       "per_process_finetuned": per_proc_ft,
                       "standardisation": exp.data.target_standardisation}, fh, indent=1)
        for name in ("in_distribution", "held_out", "held_out_2to1", "held_out [finetuned]"):
            s = summary.get(name, {"n_processes": 0})
            if s["n_processes"]:
                LOGGER.info(f"[amplitude eval] {name:<16} {s['n_processes']:>4} processes: "
                            f"pooled RMSE {s['pooled_rmse']:.3f} nats, median |log R| "
                            f"{s['median_abs_log_rate']:.2f}, R within 10% "
                            f"{100 * s['rate_within_10pct']:.0f}%, within x2 "
                            f"{100 * s['rate_within_x2']:.0f}%, median shape {s['median_shape']:.2f}")
        LOGGER.info(f"[amplitude eval] wrote {out}/amplitude_predictions.npz, amplitude_metrics.json")

    def _predict(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
        """True, predicted and (held-out processes with a finetuned embedding row)
        finetuned-predicted log|M|^2 (nats) per process folder."""
        exp = self.exp
        pcfg = exp.cfg.evaluation.get("prefix_cache", {}) or {}
        prefix_cache = self._maybe_build_test_prefix_cache(pcfg) if bool(pcfg.get("enabled", True)) else None
        if prefix_cache is not None:
            loader = exp.data.create_test_loader_suffix_only(prefix_cache)
            exp.data.evict_prefix_only_static()
        else:
            loader = exp.data.create_test_loader()
        from src.networks.replacement import (clear_position_routing,
                                              install_position_routing_from_mask,
                                              resolve_replacement_mask_mode)
        raw = unwrap_model(exp.model)
        mask_mode = resolve_replacement_mask_mode(raw)
        attention_mode = str(getattr(exp.cfg.training, "prefix_attention_mode", "stacked"))
        name = {int(ds.proc_id): os.path.basename(os.path.dirname(ds.data_path))
                for ds in exp.data.datasets}
        held = set(exp.cfg.data.exclude_from_training)
        emb = getattr(raw, "process_embedding", None)
        ft_dir = Path(exp.cfg.run_dir) / "models" / "finetune_embeddings"
        by_proc: dict[str, list] = {}
        by_proc_ft: dict[str, list] = {}

        def forward(kwargs, mask):
            installed = mask is not None and mask_mode == "physics_only"
            if installed:
                install_position_routing_from_mask(raw, mask)
            try:
                return exp.model(**kwargs)["prediction"].float().cpu().numpy()
            finally:
                if installed:
                    clear_position_routing(raw)
        try:
            for batch in loader:
                attach_prefix_kv_to_batch(batch, prefix_cache, attention_mode=attention_mode)
                batch = {k: v.to(exp.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                pids = batch["proc_idx"].view(-1)
                if not bool((pids == pids[0]).all()):
                    raise RuntimeError("amplitude evaluation received a mixed-process test batch")
                pid = int(pids[0])
                if self._skip_pid(pid):
                    continue
                kwargs = {k: v for k, v in batch.items()
                          if k not in ("physics_position_mask", "physics_indices", "prefix_indices")}
                mask = batch.get("physics_position_mask")
                if emb is not None:
                    emb.deactivate()                       # zero-shot: the embedding row as trained
                target = batch["amp_target"].float().cpu().numpy()
                by_proc.setdefault(name[pid], []).append((target, forward(kwargs, mask)))
                if emb is not None and name[pid] in held and emb.has_finetuned(ft_dir, name[pid]):
                    emb.activate_proc(pid, name[pid], ft_dir)
                    try:
                        by_proc_ft.setdefault(name[pid], []).append(forward(kwargs, mask))
                    finally:
                        emb.deactivate()
        finally:
            # always release the cache and restore Full static data
            if prefix_cache is not None:
                prefix_cache.clear()
                exp.data.rehydrate_prefix_only_static()
                exp.data.restore_full_static_data()
        true, pred, pred_ft = {}, {}, {}
        ds_by_name = {os.path.basename(os.path.dirname(ds.data_path)): ds for ds in exp.data.datasets}
        for f, chunks in by_proc.items():
            ds = ds_by_name[f]
            t = np.concatenate([c[0] for c in chunks]).astype(np.float64)
            p = np.concatenate([c[1] for c in chunks]).astype(np.float64)
            true[f] = t * ds.sigma + ds.mu_n                       # back to log|M|^2, nats
            pred[f] = p * ds.sigma + ds.mu_n
            if f in by_proc_ft:
                pred_ft[f] = np.concatenate(by_proc_ft[f]).astype(np.float64) * ds.sigma + ds.mu_n
        return true, pred, pred_ft


class HeldOutMonitor:
    """Held-out amplitude error during training, after every validation pass.

    Monitoring only: the trainer selects checkpoints on the validation events
    of the training processes; this curve never enters that choice (held-out
    processes are evaluation-only). It shows a held-out error that rises while
    the validation error still falls, which a validation-selected checkpoint
    cannot see.

    Runs the first ``evaluation.held_out_monitor_events`` test events of every
    held-out process through the trainer's own forward path (prefix-KV
    attachment, replacement routing), in whatever static-data state the
    current phase installed (suffix-only under the prefix cache). Logs the
    held-out and validation RMSE in nats (TensorBoard ``amplitude/*`` and
    ``held_out_curve.json`` in run_dir).
    """

    def __init__(self, exp, n_events: int):
        if n_events <= 0:
            raise ValueError(f"evaluation.held_out_monitor_events={n_events}; must be > 0")
        self.exp, self.n_events = exp, int(n_events)
        held = set(exp.cfg.data.exclude_from_training)
        # the processes the evaluation drops (evaluation.exclude_processes, the cfm_head 2->1 list)
        # are dropped from the curve too
        skip = set(exp.cfg.evaluation.get("exclude_processes", []) or [])
        folders = list(exp.cfg.data.procs.keys())
        self.datasets = [ds for f, ds in zip(folders, exp.data.datasets) if f in held and f not in skip]
        if not self.datasets:
            raise ValueError("held-out monitor: no held-out processes")
        self.sigma = self.datasets[0].sigma                # one global sigma
        self.curve: list[dict] = []

    def _collate(self, trainer):
        data = self.exp.data
        kw = dict(pad_token_id=data.processor.tokenizer.pad_token_id,
                  special_tokens_id=data.special_tokens_id,
                  vector_embd_config=data.vector_embd_config, rotation_augmentation=False)
        if trainer.prefix_kv_cache is not None:
            return data._get_collate_fct_suffix_only(pad_sequence=False,
                                                     prefix_kv_cache=trainer.prefix_kv_cache, **kw)
        return data._get_collate_fct(pad_sequence=self.exp.cfg.pad_sequence, **kw)

    @torch.no_grad()
    def __call__(self, step: int) -> None:
        exp, trainer = self.exp, self.exp.trainer
        if trainer.prefix_kv_cache is not None:
            missing = [ds.proc_id for ds in self.datasets
                       if int(ds.proc_id) not in trainer.prefix_kv_cache.prefix_lens]
            if missing:
                raise RuntimeError(f"held-out processes {missing} are not in the prefix-KV cache")
        collate = self._collate(trainer)
        batch_size = int(exp.cfg.training.val_batch_size)
        was_training = trainer.model.training
        trainer.model.eval()
        total, count = 0.0, 0
        try:
            for ds in self.datasets:
                w = ds.get_test_dataset()
                n = min(self.n_events, len(w))
                for i in range(0, n, batch_size):
                    batch = trainer._to_device_batch(collate(w.__getitems__(list(range(i, min(i + batch_size, n))))))
                    kwargs = trainer._install_replacement_routing(trainer._prepare_forward_kwargs(batch))
                    try:
                        loss = trainer.model(**kwargs)["loss"]
                    finally:
                        trainer._clear_replacement_routing()
                    total += float(loss.sum())
                    count += int(loss.numel())
        finally:
            trainer.model.train(was_training)
        held_out = float(np.sqrt(total / count) * self.sigma)
        validation = float(np.sqrt(trainer.val_loss[-1]) * self.sigma) if trainer.val_loss else float("nan")
        self.curve.append({"step": step, "held_out_rmse": held_out, "validation_rmse": validation})
        if exp.tb_writer is not None:
            exp.tb_writer.add_scalar("amplitude/held_out_rmse_nats", held_out, step)
            exp.tb_writer.add_scalar("amplitude/validation_rmse_nats", validation, step)
        LOGGER.info(f"[amplitude] step {step}: validation RMSE {validation:.3f}, held-out RMSE "
                    f"{held_out:.3f} nats ({len(self.datasets)} processes x <= {self.n_events} events)")
        if is_main_process() and exp.cfg.get("save", True):
            with open(Path(exp.cfg.run_dir) / "held_out_curve.json", "w") as fh:
                json.dump(self.curve, fh, indent=1)
