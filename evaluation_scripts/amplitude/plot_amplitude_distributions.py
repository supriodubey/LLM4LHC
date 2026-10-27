#!/usr/bin/env python3
"""Distributions over processes of the per-process test errors of the amplitude regression, as grids: rows =
encodings (the pID-embedding baseline, one-hot, in-out, in-interm-out, edge-list), columns = process sets; per panel
the histogram without the pID embedding (grey) and with it (colour), dashed lines at the medians, the medians written at
the top. Runs with seeds 1 and 2 (the three text encodings without the pID embedding, one-hot with it) show the mean
histogram over the seeds with a +-1 std band and "median = mean +- std" of the per-seed medians; every other run seed 0.
PDF + PNG:

    <output-base>/distributions/mse_grid             MSE of log|M|^2 per process; seen / held-out processes
    <output-base>/distributions/mse_grid_by_type     the same; held-out interpolation / extrapolation
    <output-base>/distributions/delta_grid           median |Delta| per process over its test events; seen / held-out
    <output-base>/distributions/delta_grid_by_type   the same; held-out interpolation / extrapolation

Reads amplitude_metrics.json of the runs under --runs (default $JETLLM_RUNS), named as in amplitude_plotting.run_name;
one-hot from its evaluation-only zero-shot runs (the held-out events of the text encodings). Main functions:
per_seed_values (the per-process values of every run and seed) and grid (one figure).

    python evaluation_scripts/amplitude/plot_amplitude_distributions.py [--runs DIR] [--output-base DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from amplitude_plotting import (ENCODINGS, GREY, LOG_M2, fig5_finish, fig5_grid, fig5_panel, held_out_kinds,
                                load_per_process, run_name, runs_root, save_full, seeds, use_style)

BUCKETS = ("seen", "held_out", "interpolation", "extrapolation")
SEEN_HELD = [("seen", "seen processes"), ("held_out", "held-out processes")]
BY_TYPE = [("interpolation", "held-out: interpolation"), ("extrapolation", "held-out: extrapolation")]
# figure -> per-process value, x label, x range, ticks, columns [(bucket, title, bin width in decades)]
FIGURES = {
    "mse_grid": dict(key="mse", xlabel=rf"MSE$({LOG_M2})$", xlim=(2e-4, 150.0), ticks=[0.001, 0.01, 0.1, 1, 10, 100],
                     columns=[(b, t, w) for (b, t), w in zip(SEEN_HELD, (0.10, 0.20))]),
    "delta_grid": dict(key="median_abs_delta", xlabel=r"median $|\Delta|$ per process", xlim=(0.005, 2500.0),
                       ticks=[0.01, 0.1, 1, 10, 100, 1000],
                       columns=[(b, t, w) for (b, t), w in zip(SEEN_HELD, (0.10, 0.20))]),
}
FIGURES["mse_grid_by_type"] = dict(FIGURES["mse_grid"], columns=[(b, t, 0.20) for b, t in BY_TYPE])
FIGURES["delta_grid_by_type"] = dict(FIGURES["delta_grid"], columns=[(b, t, 0.20) for b, t in BY_TYPE])


def per_seed_values(runs: Path) -> dict:
    """(metric, encoding, with pID emb.) -> per seed {bucket: per-process values}; metric "mse" = rmse^2."""
    held, kind, _ = held_out_kinds()
    out, processes = {}, None
    for enc, _, _ in ENCODINGS:
        for pid in ((True,) if enc == "species" else (False, True)):
            for s in seeds(enc, pid):
                pp = load_per_process(runs, run_name(enc, pid, s))
                if processes is None:
                    processes = set(pp)
                if set(pp) != processes:
                    raise ValueError(f"{run_name(enc, pid, s)}: other processes than the other runs")
                for k in ("rmse", "median_abs_delta"):
                    out.setdefault((k, enc, pid), []).append({
                        "seen": np.array([v[k] for p, v in pp.items() if p not in held]),
                        "held_out": np.array([v[k] for p, v in pp.items() if p in held]),
                        **{b: np.array([v[k] for p, v in pp.items() if kind.get(p) == b])
                           for b in ("interpolation", "extrapolation")}})
                out.setdefault(("mse", enc, pid), []).append({b: v ** 2 for b, v in out["rmse", enc, pid][-1].items()})
    n = {b: len(out["rmse", "species", True][0][b]) for b in BUCKETS}
    print(f"  processes: {n['seen']} seen, {n['held_out']} held-out ({n['interpolation']} interpolation, "
          f"{n['extrapolation']} extrapolation)")
    return out


def grid(values: dict, cfg: dict):
    xlim = (np.log10(cfg["xlim"][0]), np.log10(cfg["xlim"][1]))
    ticks, labels = np.log10(cfg["ticks"]), [f"${t:g}$" for t in cfg["ticks"]]
    minor = [np.log10(m * 10.0 ** e) for e in range(-3, 4) for m in range(2, 10)
             if xlim[0] < np.log10(m * 10.0 ** e) < xlim[1]]
    fig, axes = fig5_grid([label.replace(" (", "\n(") for _, label, _ in ENCODINGS],
                          [title for _, title, _ in cfg["columns"]], cfg["xlabel"])
    fig5_finish(fig, axes)                                     # the final geometry first: the numbers are placed in it
    for i, (enc, label, color) in enumerate(ENCODINGS):
        for j, (bucket, title, width) in enumerate(cfg["columns"]):
            edges = np.arange(xlim[0], xlim[1] + width / 2, width)
            hists, pooled = [], []
            for pid, col, fill, lw in ((False, GREY, 0.18, 1.1), (True, color, 0.30, 1.3)):
                if enc == "species" and not pid:
                    continue
                dens, meds = [], []
                for sv in values[cfg["key"], enc, pid]:
                    v = sv[bucket]
                    x = np.clip(np.log10(v), edges[0], edges[-1] - 1e-9)     # outside the axis: first / last bin
                    dens.append(np.histogram(x, bins=edges)[0] / (v.size * width))
                    meds.append(float(np.median(v)))
                    pooled.append(np.log10(v))
                hists.append((dens, meds, col, fill, lw))
            fig5_panel(axes[i, j], edges, hists, xlim, ticks, labels, minor, T=np.log10,
                       values_axis=np.concatenate(pooled))
            print(f"  {label} / {bucket}: median " + ", ".join(
                f"{'with' if h[2] != GREY else 'without'} "
                + (f"{np.mean(h[1]):.4g} +- {np.std(h[1], ddof=1):.2g} ({len(h[1])} seeds)" if len(h[1]) > 1
                   else f"{h[1][0]:.4g}") for h in hists))
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", default=None, help="folder of the runs, <experiment>/<run> (default: $JETLLM_RUNS)")
    p.add_argument("--output-base", default="plots/amplitude", help="output folder (default: plots/amplitude)")
    args = p.parse_args()
    runs, out = runs_root(args.runs), Path(args.output_base)
    use_style()
    values = per_seed_values(runs)
    for name, cfg in FIGURES.items():
        print(f"== {name}")
        save_full(grid(values, cfg), out, f"distributions/{name}")


if __name__ == "__main__":
    main()
