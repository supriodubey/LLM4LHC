"""
Prefix-cache path == full path (GPU, production code).

One model, one set of test events, predicted twice by AmplitudeEvaluation._predict:
with evaluation.prefix_cache.enabled (prompt K/V cached once per process,
suffix-only batches with the prompt attached in the attention -- the path every
training and evaluation run uses) and without (full packed sequences). The
per-event predictions must agree to bf16 precision. The check catches suffix tokens
at a wrong RoPE position on the cached path (at their packed offsets, as Qwen3-VL's
default position count would place them, instead of after their own prompt); it
runs for any config, Qwen2 or Qwen3-VL, with or without images. The model is not
trained: the check is about the forward paths.
With the alpha_s token (amplitude.alpha_s_input=event_token) the check uses the
start of w (uniform in [-1, 1]) and refuses w = 0, which would hide a misplaced
log alpha_s. With amplitude.type_vectors=true the untrained
type rows (N(0, 0.02^2)) are scaled to unit size, and a third pass with the rows zeroed
measures their effect on the cached path. The untrained head moves predictions little
for any input (their spread is printed), so the effect is judged against the path
difference: a type vector dropped in either path would make the cache-vs-full
difference as large as the zeroing effect; it must be at least 10 x smaller (an
absolute bar, e.g. 0.5 nats, is out of reach for an untrained head).

    python tests/test_amplitude_prefix_cache_gpu.py <config_name> [hydra overrides...]
e.g.
    python tests/test_amplitude_prefix_cache_gpu.py amplitude_qwen2_in_out \\
        'data.processes=[uux_ttxh,gg_ttx,ddx_uux,ssx_ttx,gg_ttxh,bbx_h]' \\
        data.exclude_from_training_file=null '+data.exclude_from_training=[gg_ttxh,bbx_h]'
    python tests/test_amplitude_prefix_cache_gpu.py amplitude_qwen3_image \\
        'data.processes=[uux_ttxh,gg_ttx,ddx_uux,ssx_ttx,gg_ttxh,bbx_h]' \\
        data.exclude_from_training_file=null '+data.exclude_from_training=[gg_ttxh,bbx_h]' \\
        training.val_batch_size=256 backend.use_torch_compile=false
The data and the pretrained models come from this machine's server (tests/amplitude_paths.py).
Every pass prints its progress (batches done, seconds since the pass started) and its time. Optional environment:
PREFIX_CACHE_EVENTS = test events per process (default 8192, a multiple of training.val_batch_size) for a short run.
The image configuration runs without compilation (backend.use_torch_compile=false): compiled, the first image batch
of the full path stays for hours in torch.compile's symbolic-shape reasoning (SymPy), while the cached path, the
one training and evaluation use, compiles in about a minute.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import open_dict

from amplitude_paths import AMPLITUDE_DIR, MODELS, ROOT

from src.experiments.amplitude.evaluation import AmplitudeEvaluation  # noqa: E402
from src.experiments.amplitude.experiment import AmplitudeExperiment  # noqa: E402
from src.utils.misc import unwrap_model  # noqa: E402

TOL_MAX_NATS = 0.05       # bf16 attention paths differ by rounding; a wrong RoPE position moves predictions by O(1)
EVAL_EVENTS = 8192      # divisible by the evaluation batch (training.val_batch_size): the event-count guard
CLOCK = {"label": "", "start": 0.0}     # the running pass, for the progress lines of _Progress


def _env_int(name: str) -> int | None:
    """The positive integer in the environment variable `name`; None when it is unset."""
    raw = os.environ.get(name)
    if raw is None:
        return None
    if not raw.isdigit() or int(raw) == 0:
        raise ValueError(f"{name} must be a positive integer, got {raw!r}")
    return int(raw)


class _Progress:
    """A test loader that reports, with flush, when its pass first asks for a batch and when a batch is done (the first
    three, every tenth, the last), in seconds since the pass started: the time before the first batch is the
    prefix-cache build; a long first batch points to the compile."""

    def __init__(self, loader) -> None:
        self.loader = loader

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self):
        n, label, start = len(self.loader), CLOCK["label"], CLOCK["start"]
        print(f"    {label}: {n} batches; first batch requested at {time.perf_counter() - start:.1f} s", flush=True)
        for i, batch in enumerate(self.loader, 1):
            yield batch
            if i <= 3 or i % 10 == 0 or i == n:
                print(f"    {label}: batch {i}/{n} done at {time.perf_counter() - start:.1f} s", flush=True)


def _predict(ev: AmplitudeEvaluation, label: str):
    """One pass of AmplitudeEvaluation._predict without gradients (as AmplitudeEvaluation.run), timed."""
    CLOCK.update(label=label, start=time.perf_counter())
    with torch.no_grad():
        result = ev._predict()
    n = sum(len(p) for p in result[1].values())
    print(f"  {label} pass: {n} events in {time.perf_counter() - CLOCK['start']:.1f} s", flush=True)
    return result


def main() -> None:
    name, overrides = sys.argv[1], sys.argv[2:]
    t_start = time.perf_counter()
    events = _env_int("PREFIX_CACHE_EVENTS") or EVAL_EVENTS
    print(f"{events} test events per process", flush=True)
    with initialize_config_dir(config_dir=str(ROOT / "config"), version_base=None):
        cfg = compose(config_name=name, overrides=overrides + [
            f"data.max_test_events_per_process={events}", "train=false"])
    with open_dict(cfg):
        cfg.base_dir = str(ROOT)
        cfg.data.amplitude_dir = str(AMPLITUDE_DIR)
        cfg.model.LLM_DIR = str(MODELS / Path(cfg.model.LLM_DIR).name)
        cfg.run_dir = cfg.eval_dir = tempfile.mkdtemp(prefix="prefix_cache_check_")
        cfg.run_name = "prefix_cache_check"
    exp = AmplitudeExperiment(cfg)
    exp._init_ddp_process_group()
    exp._resolve_run_identity()
    exp._set_seed()
    exp._init_directory()
    exp._init_logger()
    exp._init_backend()
    exp.init_physics()
    exp.init_coordinates()
    exp.init_data()
    exp.init_model()
    exp.init_static_data()
    print(f"set-up done at {time.perf_counter() - t_start:.1f} s", flush=True)
    alpha_s = unwrap_model(exp.model).alpha_s_embedding
    if alpha_s is not None:
        if not bool(alpha_s.weight.ne(0).any()):
            raise ValueError("alpha_s token with w = 0: a misplaced log alpha_s would not change any prediction")
        print(f"alpha_s token: |w| = {float(alpha_s.weight.norm()):.1f}")
    model = unwrap_model(exp.model)
    T = model.type_embedding.embedding.weight if model.exp_config.type_vectors else None
    if T is not None:
        # type vectors for text encodings (amplitude.type_vectors): unit-size rows
        with torch.no_grad():
            T.mul_(1.0 / float(T.float().std()))
        print(f"type vectors on: rows scaled to std {float(T.float().std()):.2f}")
    ev = AmplitudeEvaluation(exp)
    for factory in ("create_test_loader", "create_test_loader_suffix_only"):    # progress lines (_Progress)
        make = getattr(exp.data, factory)
        setattr(exp.data, factory, lambda *a, _make=make, **k: _Progress(_make(*a, **k)))
    preds = {}
    for enabled in (True, False):
        with open_dict(exp.cfg):
            exp.cfg.evaluation.prefix_cache.enabled = enabled
        exp.model.eval()
        true, pred, _ = _predict(ev, "cached" if enabled else "full")
        preds[enabled] = (true, pred)
    (t1, p1), (t0, p0) = preds[True], preds[False]
    fails = []
    print(f"== prefix-cache path vs full path ({name} {' '.join(overrides)})")
    for f in sorted(p1):
        same_events = np.array_equal(t1[f], t0[f])
        d = np.abs(p1[f] - p0[f])
        ok = same_events and d.max() < TOL_MAX_NATS
        print(f"  {'ok  ' if ok else 'FAIL'} {f:12s} {len(d):5d} events  same targets {same_events}  "
              f"max |diff| {d.max():.4f} nats  median {np.median(d):.5f}", flush=True)
        if not ok:
            fails.append(f)
    if T is not None:
        # type vectors for text encodings (amplitude.type_vectors): the check sees them
        saved = T.detach().clone()
        with torch.no_grad():
            T.zero_()
            with open_dict(exp.cfg):
                exp.cfg.evaluation.prefix_cache.enabled = True
            _, p_zero, _ = _predict(ev, "cached, type rows zeroed")
            T.copy_(saved)
        d = np.concatenate([np.abs(p1[f] - p_zero[f]) for f in sorted(p1)])
        path = max(float(np.median(np.abs(p1[f] - p0[f]))) for f in sorted(p1))
        spread = float(np.std(np.concatenate([p1[f] for f in sorted(p1)])))
        ok = float(np.median(d)) > 10 * path
        print(f"  {'ok  ' if ok else 'FAIL'} sensitivity: type rows zeroed (cached path) -> median |diff| "
              f"{np.median(d):.4f} nats, max {d.max():.4f}; largest per-process median cache-vs-full difference "
              f"{path:.5f} (must be < 1/10 of the effect: ratio {np.median(d) / max(path, 1e-12):.0f}); "
              f"prediction spread (std, untrained head) {spread:.4f} nats", flush=True)
        if not ok:
            fails.append("sensitivity")
    print("ALL OK" if not fails else f"{len(fails)} FAILED: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
