#!/usr/bin/env python3
"""Predicted vs true log|M|^2 of the test events (16384 per process) of three processes: u u~ -> t t~ H (seen),
g s -> s t t~ (held out, interpolation) and g g -> t t~ H (held out, extrapolation); one plot per run and process, seed
0: the pID-embedding baseline, one-hot + pID emb. (zero-shot), and in-out, in-interm-out and edge-list without and with
the pID embedding. Events per bin as a 2d histogram on one logarithmic colour scale for every plot, the diagonal
dashed; the label names the process set, the run and R^2 = 1 - sum (pred - true)^2 / sum (true - mean true)^2 of the
process. PNG + PDF:

    <output-base>/scatter/<run>_<process>   <run>: pid-emb-only, one-hot-pid-emb, in-out, in-out-pid-emb, ...

Reads amplitude_predictions.npz of the runs under --runs (default $JETLLM_RUNS), named as in
amplitude_plotting.run_name; one-hot from its evaluation-only zero-shot run. Main function: plot (the 2d histogram of
one run and process).

    python evaluation_scripts/amplitude/plot_amplitude_scatter.py [--runs DIR] [--output-base DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LogNorm
from matplotlib.ticker import MultipleLocator

from amplitude_plotting import (LOG_M2, SINGLE_FS, SLUG, box_in, check_layout, fig5_ticks, run_label, run_name,
                                runs_root, save, use_style)

# (prediction key, process, its LaTeX, process set)
PROCESSES = [("in_distribution|uux_ttxh", "uux_ttxh", r"$u\bar u\to t\bar tH$", "seen process"),
             ("held_out|gs_sttx", "gs_sttx", r"$gs\to st\bar t$", "held-out: interpolation"),
             ("held_out|gg_ttxh", "gg_ttxh", r"$gg\to t\bar tH$", "held-out: extrapolation")]
RUNS = [("species", True), ("onehot", True), ("inout", False), ("inout", True), ("iio", False), ("iio", True),
        ("edge", False), ("edge", True)]
BINS = 60
SIZE = (3.34, 2.568)                                           # [in]; the square plot, the colour bar right of it
LEFT, BOTTOM, SIDE, CB_GAP, CB_W = 0.66, 0.55, 1.90, 0.08, 0.10
BOX = box_in(SIZE, left=LEFT, bottom=BOTTOM, right=SIZE[0] - LEFT - SIDE, top=SIZE[1] - BOTTOM - SIDE)
OUTLINE = [patheffects.withStroke(linewidth=2.2, foreground="white")]


def r2(t: np.ndarray, p: np.ndarray) -> float:
    return float(1 - np.sum((p - t) ** 2) / np.sum((t - t.mean()) ** 2))


def tick_step(lim) -> int:
    """The tick spacing that gives at most three ticks."""
    for step in (1, 2, 3, 5, 10):
        if np.floor(lim[1] / step) - np.ceil(lim[0] / step) + 1 <= 3:
            return step
    return 20


def run_slug(enc: str, pid: bool) -> str:
    return SLUG[enc] + ("-pid-emb" if pid and enc != "species" else "")


def plot(t, p, hist, edges, lim, vmax, label, proc_tex, process_set):
    fig = plt.figure(figsize=SIZE)
    cax = fig.add_axes([(LEFT + SIDE + CB_GAP) / SIZE[0], BOTTOM / SIZE[1], CB_W / SIZE[0], SIDE / SIZE[1]])
    ax = fig.add_axes(BOX)
    mesh = ax.pcolormesh(edges, edges, np.ma.masked_equal(hist, 0).T, cmap="viridis",
                         norm=LogNorm(vmin=1, vmax=vmax), rasterized=True)
    ax.plot(lim, lim, color="k", lw=0.8, ls="--")
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.xaxis.set_major_locator(MultipleLocator(tick_step(lim)))
    ax.yaxis.set_major_locator(MultipleLocator(tick_step(lim)))
    r2v = r2(t, p)
    # process set / run, R^2 on two lines; a label too wide for the plot takes R^2 onto a third line
    txt = ax.text(0.04, 0.96, process_set + "\n" + label + rf", $R^2\!=\!{r2v:.2f}$", transform=ax.transAxes,
                  ha="left", va="top", path_effects=OUTLINE, fontsize=SINGLE_FS)
    fig.canvas.draw()
    if txt.get_window_extent().x1 >= ax.get_window_extent().x1:
        txt.set_text(process_set + "\n" + label + "\n" + rf"$R^2\!=\!{r2v:.2f}$")
    ax.text(0.96, 0.04, proc_tex, transform=ax.transAxes, ha="right", va="bottom", path_effects=OUTLINE,
            fontsize=SINGLE_FS)
    ax.set_ylabel(rf"predicted ${LOG_M2}$", fontsize=SINGLE_FS)
    ax.set_xlabel(rf"true ${LOG_M2}$", fontsize=SINGLE_FS)
    fig5_ticks(ax, SINGLE_FS)
    fig.canvas.draw()
    if txt.get_window_extent().x1 >= ax.get_window_extent().x1:
        raise RuntimeError(f"label wider than the plot: {label}")
    cb = fig.colorbar(mesh, cax=cax)
    cb.set_label("events per bin", fontsize=SINGLE_FS)
    cax.tick_params(direction="in", labelsize=SINGLE_FS, which="both")
    return fig, ax, cax, r2v


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", default=None, help="folder of the runs, <experiment>/<run> (default: $JETLLM_RUNS)")
    p.add_argument("--output-base", default="plots/amplitude", help="output folder (default: plots/amplitude)")
    args = p.parse_args()
    runs, out = runs_root(args.runs), Path(args.output_base)
    use_style()
    events = {}                                                # (run, prediction key) -> (true, predicted)
    for enc, pid in RUNS:
        z = np.load(runs / run_name(enc, pid) / "amplitude_predictions.npz")
        for key, *_ in PROCESSES:
            events[(enc, pid), key] = (z[f"{key}|true"], z[f"{key}|pred"])
    # per process one range for every run (from the true values), one colour scale for every plot
    lims, hists = {}, {}
    for key, *_ in PROCESSES:
        t_all = np.concatenate([events[r, key][0] for r in RUNS])
        lo, hi = np.percentile(t_all, 0.2), np.percentile(t_all, 99.8)
        lims[key] = (lo - 0.3 * (hi - lo), hi + 0.6 * (hi - lo))
        edges = np.linspace(*lims[key], BINS + 1)
        for r in RUNS:
            hists[r, key] = np.histogram2d(*events[r, key], bins=[edges, edges])[0]
    vmax = max(h.max() for h in hists.values())
    for key, proc, proc_tex, process_set in PROCESSES:
        lim = lims[key]
        edges = np.linspace(*lim, BINS + 1)
        for enc, pid in RUNS:
            t, pr = events[(enc, pid), key]
            fig, ax, cax, r2v = plot(t, pr, hists[(enc, pid), key], edges, lim, vmax, run_label(enc, pid),
                                     proc_tex, process_set)
            print(f"  {run_label(enc, pid):26s} {proc:9s} R2 {r2v:+.3f}, mean bias {np.mean(pr - t):+.2f}")
            check_layout(fig, [ax, cax], f"scatter/{run_slug(enc, pid)}_{proc}")
            save(fig, out, f"scatter/{run_slug(enc, pid)}_{proc}")


if __name__ == "__main__":
    main()
