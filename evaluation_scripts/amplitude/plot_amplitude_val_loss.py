#!/usr/bin/env python3
"""Validation loss of the amplitude regression: the MSE of log|M|^2 at every epoch end, on the seen processes
(validation split) and on the held-out processes (zero-shot, the first 2000 test events of each), one plot per process
set, PNG + PDF:

    <output-base>/curves/mse/{seen,held-out}         every encoding with (solid) and without (dashed) the pID
                                                     embedding, and the pID-embedding baseline; seed 0
    <output-base>/curves/mse_seeds/{seen,held-out}   in-out, in-interm-out and edge-list without the pID embedding over
                                                     seeds 0-2: the mean over the seeds and the band from the lowest to
                                                     the highest seed

Reads held_out_curve.json of the runs under --runs (default $JETLLM_RUNS), named as in amplitude_plotting.run_name.
The legend sits in the first spot where no curve or band runs; with no free spot the top of the axis goes up.
Main functions: runs_plot (curves/mse) and seeds_plot (curves/mse_seeds).

    python evaluation_scripts/amplitude/plot_amplitude_val_loss.py [--runs DIR] [--output-base DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter, NullFormatter

from amplitude_plotting import (COLOR, EPOCHS, LABEL, LOG_M2, PANEL_MARGINS, PANEL_SIZE, SINGLE_FS, STEPS_PER_EPOCH,
                                box_in, check_layout, fig5_ticks, load_curve, run_label, run_name, runs_root, save,
                                use_style)

LOG_TICKS = (0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10)
BAND_ALPHA = 0.2
# process set -> curve key, legend title, y range, y ticks, legend spots in the order tried
PANELS = {"seen": ("validation_rmse", "seen processes (validation)", (0.05, 1.5), [0.05, 0.1, 0.2, 0.5, 1],
                   ("upper right", "lower left", "center right")),
          "held-out": ("held_out_rmse", "held-out processes, zero-shot", (0.3, 3.0), [0.3, 0.5, 1, 2],
                       ("upper right", "lower left", "lower right", "upper left"))}
# the runs of curves/mse in legend order; the label-only one-hot control lies above these axes
RUNS = [("species", True), ("onehot", True), ("inout", False), ("inout", True), ("iio", False), ("iio", True),
        ("edge", False), ("edge", True)]
SEED_ENCODINGS = ("inout", "iio", "edge")                      # curves/mse_seeds: without pID emb., seeds 0-2


def line_style(pid: bool) -> dict:
    return dict(ls="-" if pid else (0, (4, 2)), lw=1.4 if pid else 1.1)


def mse(curve: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    return np.array([x["step"] for x in curve]) / STEPS_PER_EPOCH, np.array([x[key] for x in curve]) ** 2


def axes_look(ax, ylim, yticks) -> None:
    ax.set_yscale("log")
    ax.set_xlim(1, EPOCHS); ax.set_ylim(*ylim); ax.set_xticks([1, 5, 10, 15, 20]); ax.set_yticks(yticks)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
    ax.set_xlabel("epoch", fontsize=SINGLE_FS)
    ax.set_ylabel(rf"MSE$({LOG_M2})$", fontsize=SINGLE_FS)


def place_legend(ax, title, spots, hits, **kw):
    """The legend at the first spot of spots with hits(legend box in data units) == 0; with no free spot the top of
    the axis goes up by x1.6 and the spots are tried again."""
    for _ in range(12):
        for spot in spots:
            leg = ax.legend(ncol=1, loc=spot, fontsize=SINGLE_FS, borderaxespad=0.4, labelspacing=0.3,
                            handlelength=2.4, title=title, title_fontsize=SINGLE_FS, frameon=False, **kw)
            leg._legend_box.align = "left"
            ax.figure.canvas.draw()
            n = hits(leg.get_window_extent().transformed(ax.transData.inverted()))
            if not n:
                return leg
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * 1.6)
        ax.set_yticks([t for t in LOG_TICKS if lo <= t <= hi * 1.6])
    raise RuntimeError(f"{title}: no free place for the legend")


def runs_plot(curves: dict, panel: str):
    """curves/mse: one curve per run, colour per encoding, solid with the pID embedding, dashed without."""
    key, title, ylim, yticks, spots = PANELS[panel]
    fig = plt.figure(figsize=PANEL_SIZE)
    ax = fig.add_axes(box_in(PANEL_SIZE, **PANEL_MARGINS))
    for (enc, pid), c in curves.items():
        ax.plot(*mse(c, key), color=COLOR[enc], **line_style(pid))
    axes_look(ax, ylim, yticks)
    ax.yaxis.set_minor_formatter(FormatStrFormatter(""))
    fig5_ticks(ax, SINGLE_FS)
    handles = [Line2D([], [], color=COLOR[enc], label=run_label(enc, pid), **line_style(pid)) for enc, pid in curves]

    def hits(bb):                                              # curve points inside the legend box, densified
        n = 0
        for c in curves.values():
            ep, y = mse(c, key)
            x = np.linspace(ep[0], ep[-1], 400)
            v = np.interp(x, ep, y)
            n += int(np.sum((x >= bb.x0) & (x <= bb.x1) & (v >= bb.y0) & (v <= bb.y1)))
        return n
    place_legend(ax, title, spots, hits, handles=handles)
    check_layout(fig, [ax], f"curves/mse/{panel}")
    return fig


def seeds_plot(curves: dict, panel: str):
    """curves/mse_seeds: per encoding the mean over the seeds as a line and the band from the lowest to the highest
    seed (log-interpolated between the epochs, as drawn)."""
    key, title, ylim, yticks, spots = PANELS[panel]
    title = f"{title}\nseeds 0-2: mean and range"
    fig = plt.figure(figsize=PANEL_SIZE)
    ax = fig.add_axes(box_in(PANEL_SIZE, **PANEL_MARGINS))
    handles, labels, bands = [], [], []
    style = line_style(False)
    for enc, runs in curves.items():
        ys = np.array([mse(c, key)[1] for c in runs])
        x = mse(runs[0], key)[0]
        lo, hi = ys.min(axis=0), ys.max(axis=0)
        ax.fill_between(x, lo, hi, color=COLOR[enc], alpha=BAND_ALPHA, lw=0)
        ax.plot(x, ys.mean(axis=0), color=COLOR[enc], **style)
        handles.append((Patch(facecolor=COLOR[enc], alpha=BAND_ALPHA, lw=0), Line2D([], [], color=COLOR[enc], **style)))
        labels.append(LABEL[enc])
        bands.append((x, lo, hi))
    axes_look(ax, ylim, yticks)
    ax.yaxis.set_minor_formatter(NullFormatter())
    fig5_ticks(ax, SINGLE_FS)

    def hits(bb):
        n = 0
        for x, lo, hi in bands:
            xd = np.linspace(x[0], x[-1], 400)
            lod, hid = (10 ** np.interp(xd, x, np.log10(v)) for v in (lo, hi))
            n += int(np.sum((xd >= bb.x0) & (xd <= bb.x1) & (lod <= bb.y1) & (hid >= bb.y0)))
        return n
    place_legend(ax, title, spots, hits, handles=handles, labels=labels)
    check_layout(fig, [ax], f"curves/mse_seeds/{panel}")
    return fig


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", default=None, help="folder of the runs, <experiment>/<run> (default: $JETLLM_RUNS)")
    p.add_argument("--output-base", default="plots/amplitude", help="output folder (default: plots/amplitude)")
    args = p.parse_args()
    runs, out = runs_root(args.runs), Path(args.output_base)
    use_style()
    curves = {(enc, pid): load_curve(runs, run_name(enc, pid, training=True)) for enc, pid in RUNS}
    for (enc, pid), c in curves.items():
        print(f"  {run_label(enc, pid)}: MSE at epoch {len(c)}, seen {c[-1]['validation_rmse'] ** 2:.4f}, "
              f"held-out {c[-1]['held_out_rmse'] ** 2:.4f}")
    seeded = {enc: [load_curve(runs, run_name(enc, False, s)) for s in (0, 1, 2)] for enc in SEED_ENCODINGS}
    for panel in PANELS:
        save(runs_plot(curves, panel), out, f"curves/mse/{panel}")
        save(seeds_plot(seeded, panel), out, f"curves/mse_seeds/{panel}")


if __name__ == "__main__":
    main()
