#!/usr/bin/env python3
"""A held-out process next to its nearest training process (one boson exchanged): over the test events of edge-list
without the pID embedding, seed 0, the true log|M|^2 of the held-out process, the network's prediction for it and the
true log|M|^2 of the training process, each with a dashed line at its mean, the means in the legend. PNG + PDF:

    <output-base>/nearest_relative/zhh   held-out d d~ -> Z H H, training d d~ -> Z Z H
    <output-base>/nearest_relative/www   held-out u d~ -> W+ W+ W-, training u d~ -> W+ Z Z

One x range per plot, from the lowest 0.1% and the highest 99.9% quantile of the three, widened by 3% of the span on
each side; values outside go into the first or last bin, so each series puts at most its 0.1% tail there. Density per
unit of log|M|^2.

Reads amplitude_predictions.npz of the run under --runs (default $JETLLM_RUNS), named as in amplitude_plotting.run_name.
Main function: overlaid (the three histograms of one pair).

    python evaluation_scripts/amplitude/plot_amplitude_nearest_relative.py [--runs DIR] [--output-base DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from amplitude_plotting import (COLOR, LOG_M2, PANEL_MARGINS, PANEL_SIZE, SINGLE_FS, TEST_EVENTS, box_in, catalog,
                                check_layout, fig5_ticks, hist_handle, latex_process, legend_top, run_name, runs_root,
                                save, use_style)

# (file name, held-out process, its training relative)
PAIRS = [("zhh", "ddx_zhh", "ddx_zzh"), ("www", "udx_wpwpwm", "udx_wpzz")]
# the series in legend order: label, colour (the prediction in edge-list's), fill alpha or None (a fill lies under
# every outline)
SERIES = [("held-out, true", "k", None), ("held-out, predicted", COLOR["edge"], 0.25), ("training, true", "#E69F00", None)]
BINS, QUANTILES, PAD = 60, (0.001, 0.999), 0.03


def overlaid(values: list[np.ndarray], title: str):
    """The three series of SERIES as step histograms on common bins, a dashed line at each mean up to the top of its
    histogram; the legend inside, where no bar and no mean line reaches. Returns (figure, [mean per series])."""
    fig = plt.figure(figsize=PANEL_SIZE)
    ax = fig.add_axes(box_in(PANEL_SIZE, **PANEL_MARGINS))
    lo = min(np.quantile(v, QUANTILES[0]) for v in values)
    hi = max(np.quantile(v, QUANTILES[1]) for v in values)
    lo, hi = lo - PAD * (hi - lo), hi + PAD * (hi - lo)
    edges = np.linspace(lo, hi, BINS + 1)
    width = edges[1] - edges[0]
    handles, labels, bars, lines, means = [], [], [], [], []
    for k, (v, (label, color, fill)) in enumerate(zip(values, SERIES)):
        h = np.histogram(np.clip(v, edges[0], edges[-1] - 1e-9 * width), bins=edges)[0] / (v.size * width)
        if fill:
            ax.stairs(h, edges, color=color, alpha=fill, fill=True, lw=0, zorder=1)
        ax.stairs(h, edges, color=color, lw=1.3, zorder=3 + k)
        m = float(v.mean())
        ax.plot([m, m], [0, h.max()], color=color, ls=(0, (4, 2)), lw=1.1, zorder=3 + k)
        handles.append(hist_handle(color, fill) if fill else Patch(facecolor="none", edgecolor=color, lw=1.2))
        labels.append(f"{label}: ${m:.2f}$")
        bars.append((edges, h))
        lines.append(([m, m], [0, h.max()]))
        means.append(m)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1.1 * max(h.max() for _, h in bars))
    ax.set_xlabel(rf"${LOG_M2}$", fontsize=SINGLE_FS)
    ax.set_ylabel("density", fontsize=SINGLE_FS)
    fig5_ticks(ax, SINGLE_FS)
    legend_top(ax, handles, labels, title, bars=bars, lines=lines, fontsize=SINGLE_FS,
               spots=("upper left", "upper right"), labelspacing=0.3, handlelength=1.6)
    return fig, means


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", default=None, help="folder of the runs, <experiment>/<run> (default: $JETLLM_RUNS)")
    p.add_argument("--output-base", default="plots/amplitude", help="output folder (default: plots/amplitude)")
    args = p.parse_args()
    runs, out = runs_root(args.runs), Path(args.output_base)
    use_style()
    cat = catalog()
    z = np.load(runs / run_name("edge", False) / "amplitude_predictions.npz")
    for name, held, rel in PAIRS:
        values = [np.asarray(z[key], dtype=float) for key in (f"held_out|{held}|true", f"held_out|{held}|pred",
                                                              f"in_distribution|{rel}|true")]
        if {v.size for v in values} != {TEST_EVENTS}:
            raise ValueError(f"{name}: not {TEST_EVENTS} test events per series: {[v.size for v in values]}")
        fig, means = overlaid(values, f"edge-list, seed 0; dashed: means\nheld-out: {latex_process(cat[held])}"
                                      f"\ntraining: {latex_process(cat[rel])}")
        check_layout(fig, fig.axes, f"nearest_relative/{name}")
        print(f"  {name}: mean log|M|^2 of held-out {held} true {means[0]:.3f}, predicted {means[1]:.3f} "
              f"({means[1] - means[0]:+.3f}); of training {rel} true {means[2]:.3f} ({means[2] - means[0]:+.3f})")
        save(fig, out, f"nearest_relative/{name}")


if __name__ == "__main__":
    main()
