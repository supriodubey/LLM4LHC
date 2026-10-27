"""
CPU checks of the amplitude experiment that need no GPU:

1. Pipeline smoke: the amplitude configs compose through Hydra and the experiment runs
   init_physics -> init_coordinates -> init_data on a few processes; checks metadata,
   the split, the target standardisation and the per-epoch draw.
2. Loaders + collate (in-out config, 4 training / 2 held-out processes): one epoch of
   single-process batches, no CFM keys, the target rides with its events, the
   validation collate passes the stored events, the particle-adapter inputs.
3. Event-count guard: a batch size that does not divide the per-epoch draw raises.

The CFM path and collate against the cfm_head commit: tests/test_amplitude_cfm_unchanged.py.

    python tests/test_amplitude_pipeline_cpu.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from amplitude_paths import AMPLITUDE_DIR, MODELS, ROOT

FAILS: list[str] = []


def check(ok: bool, label: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {label}")
    if not ok:
        FAILS.append(label)


def test_pipeline_smoke() -> None:
    print("== 1. amplitude pipeline smoke (Hydra configs, init_physics / init_data)")
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from src.experiments.registry import EXPERIMENTS
    from src.utils.coordinates import COORDINATES
    folders = ["uux_ttxh", "gg_ttx", "ddx_uux", "gg_ttxh", "bbx_h"]
    held = ["gg_ttxh", "bbx_h"]
    for name in ("amplitude_qwen2_in_out", "amplitude_qwen2_edge_list", "amplitude_qwen2_onehot"):
        with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
            cfg = compose(config_name=name)
        with open_dict(cfg):
            cfg.data.amplitude_dir = str(AMPLITUDE_DIR)
            cfg.base_dir = str(ROOT)
            cfg.run_dir = tempfile.mkdtemp()   # fresh: setup_normalization saves / reloads here
            cfg.save = False
            cfg.data.processes = folders
            cfg.data.exclude_from_training_file = None
            cfg.data.exclude_from_training = held
        exp = EXPERIMENTS[cfg.exp_type](cfg)
        exp.dtype = torch.float32
        exp.init_physics()
        exp.coordinates = COORDINATES[cfg.coordinates]()
        exp.init_data()
        ds = {Path(d.data_path).parent.name: d for d in exp.data.datasets}
        st = exp.data.target_standardisation
        check(ds["uux_ttxh"].type_idx[:2] != ds["gg_ttx"].type_idx[:2] and ds["gg_ttx"].n_momenta == 4,
              f"{name}: incoming partons are slots (g g > t t~: 4 slots)")
        check(len(ds["uux_ttxh"].val_events) == 16384 and len(ds["uux_ttxh"].test_events) == 16384,
              f"{name}: training process val / test slices capped at 16384 / 16384")
        h = ds["gg_ttxh"]
        if cfg.embed_finetuning.enabled:
            check(len(h.test_events) == 16384 and h.is_finetune_excluded and len(h.train_events) > 0,
                  f"{name}: held-out process carries a fine-tune pool ({len(h.train_events)} events) "
                  "next to its 16384 test events")
        else:
            check(len(h.test_events) == 16384 and len(h.train_events) == 0,
                  f"{name}: held-out process test only, capped at 16384")
        train_lm = np.concatenate([ds[f].train_log_me2 for f in folders if f not in held])
        check(np.isfinite([st["a"], st["b"], st["sigma"]]).all() and st["sigma"] > 0,
              f"{name}: mu_n = {st['a']:.2f} + {st['b']:.2f} n, sigma {st['sigma']:.2f} "
              f"(train log|M|^2 mean {train_lm.mean():.2f})")
        mu1 = ds["bbx_h"].mu_n
        check(abs(mu1 - (st["a"] + st["b"])) < 1e-9, f"{name}: 2->1 process uses extrapolated mu_1 = {mu1:.2f}")
        check(exp.data.train_events_per_process_per_epoch() == 55296,
              f"{name}: 55296 training events per process per epoch")


def make_experiment(name: str, overrides: dict):
    """Compose a config, run init_physics / init_data and build the static data
    (prompt templates) with the real tokenizer -- no model needed."""
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from transformers import AutoTokenizer
    from src.experiments.registry import EXPERIMENTS
    from src.models.base_config import VectorEmbeddingConfig
    from src.models.LLM.Qwen2.processing import EventProcessor
    from src.utils.coordinates import COORDINATES
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        cfg = compose(config_name=name)
    with open_dict(cfg):
        cfg.data.amplitude_dir = str(AMPLITUDE_DIR)
        cfg.base_dir = str(ROOT)
        cfg.run_dir = tempfile.mkdtemp()
        cfg.save = False
        cfg.dataloader.num_workers = 0
        for key, value in overrides.items():
            node = cfg
            *path, leaf = key.split(".")
            for k in path:
                node = node[k]
            node[leaf] = value
    exp = EXPERIMENTS[cfg.exp_type](cfg)
    exp.dtype = torch.float32
    exp.init_physics()
    exp.coordinates = COORDINATES[cfg.coordinates]()
    exp.init_data()
    tok = AutoTokenizer.from_pretrained(str(MODELS / "qwen2.5-0.5b"))
    tok.add_special_tokens({"additional_special_tokens": ["<|event_start|>"]})
    exp.data.init_static_data(processor=EventProcessor(tok),
                              special_tokens_id={"event_start": tok.convert_tokens_to_ids("<|event_start|>")},
                              vector_embd_config=VectorEmbeddingConfig())
    return exp


SMALL = {"data.processes": ["uux_ttxh", "gg_ttx", "ddx_uux", "ssx_ttx", "gg_ttxh", "bbx_h"],
         "data.exclude_from_training_file": None, "data.exclude_from_training": ["gg_ttxh", "bbx_h"]}


def test_loaders_and_collate() -> None:
    print("== 2. loaders + collate (in-out config, 4 training / 2 held-out processes)")
    # a short epoch: 6144 events per process in batches of 1536
    exp = make_experiment("amplitude_qwen2_in_out", {**SMALL, "data.train_events_per_epoch": 6144,
                                                     "training.batch_size": 1536})
    exp.data.create_dataloaders()
    n_train_procs, per_epoch = 4, exp.data.train_events_per_process_per_epoch()
    seen, n_batches, cfm_keys, single = 0, 0, set(), True
    for batch in exp.data.train_loader:
        n_batches += 1
        B = batch["amp_target"].numel()
        seen += B
        cfm_keys |= {"cfm_labels", "xt", "t", "cfm_target"} & set(batch)
        single &= len(set(batch["proc_idx"].tolist())) == 1
        slots = batch["momenta_pos_1"].numel()
        counts = torch.bincount(batch["momenta_event_idx"], minlength=B)
        ok_align = (batch["momenta_event_idx"].numel() == slots and int(counts.min()) >= 3
                    and torch.equal(batch["momenta"].view(-1, 5).shape[0] * torch.ones(1, dtype=torch.long),
                                    torch.tensor([slots])))
        if n_batches == 1:
            check(ok_align, f"first batch: {B} events, {slots} slots, slots per event "
                            f"{sorted(set(counts.tolist()))} (4 or 5 incl. incoming)")
    check(single, "training batches are single-process (training.one_process_per_batch)")
    check(seen == n_train_procs * per_epoch,
          f"one epoch = {seen} events = {n_train_procs} processes x {per_epoch} (configured)")
    check(not cfm_keys, "no CFM keys in amplitude batches")
    val_single = all(len(set(b["proc_idx"].tolist())) == 1 for b in exp.data.val_loader)
    check(val_single, "validation batches are single-process (per-process validation loss)")
    # the target rides with the right events: undo the standardisation for one process
    ds = next(d for d in exp.data.datasets if Path(d.data_path).parent.name == "uux_ttxh")
    w = ds.get_val_dataset()
    back = w.target.double().numpy() * ds.sigma + ds.mu_n
    check(np.allclose(back, ds.val_log_me2, atol=1e-4), "standardised target maps back to log|M|^2")
    # the validation / test collate (rotation_augmentation=False) passes the stored events
    collate = exp.data._get_collate_fct(
        pad_token_id=0, special_tokens_id=exp.data.special_tokens_id,
        vector_embd_config=exp.data.vector_embd_config, rotation_augmentation=False, pad_sequence=False)
    samples = w.__getitems__([0, 1, 2])
    batch = collate(samples)
    check(torch.equal(batch["momenta"][0], torch.cat([s["event"] for s in samples])),
          "validation collate: momenta in the batch = the stored (normalised) events")
    # particle adapter on: per-slot incoming flags and log alpha_s per event
    from omegaconf import open_dict
    with open_dict(exp.cfg):
        exp.cfg.amplitude.particle_adapter = True
        exp.cfg.amplitude.log_alpha_s_into_adapter = True
    collate = exp.data._get_collate_fct(
        pad_token_id=0, special_tokens_id=exp.data.special_tokens_id,
        vector_embd_config=exp.data.vector_embd_config, rotation_augmentation=False, pad_sequence=False)
    mixed = w.__getitems__([0, 1]) + next(d for d in exp.data.datasets
                                          if d.n_momenta == 4 and len(d.val_events)).get_val_dataset().__getitems__([0])
    batch = collate(mixed)
    inc = batch["momenta_is_incoming"].tolist()
    check(inc == [True, True, False, False, False] * 2 + [True, True, False, False]
          and batch["log_alpha_s"].shape == (3,) and batch["type_idx"].numel() == len(inc),
          "adapter on: incoming flags [in,in,out..] per event (5 + 5 + 4 slots), log alpha_s per event")


def test_event_count_guard() -> None:
    print("== 3. event-count guard")
    try:
        make_experiment("amplitude_qwen2_in_out", {**SMALL, "training.batch_size": 1000})
        check(False, "batch 1000 with 55296 events per epoch should raise")
    except ValueError as exc:
        check("not a multiple of the batch size" in str(exc), f"raises: {str(exc)[:80]}...")


if __name__ == "__main__":
    test_pipeline_smoke()
    test_loaders_and_collate()
    test_event_count_guard()
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)
