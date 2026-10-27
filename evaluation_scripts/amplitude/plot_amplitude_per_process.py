#!/usr/bin/env python3
"""Per-process test errors of the amplitude regression on every held-out process, seed 0, for the paper's text width:
the interpolation groups on top, the extrapolation groups below, the same lower limit and scale in both rows; colour and
marker per encoding, filled = with the pID embedding, open = without, the runs of a process side by side in its slot;
within a group the 2 -> 2 processes first (shaded), then the 2 -> 3 ones, each part best first (mean of log10 median
|Delta| over every run, the label-only one-hot control included). The legend is a table across the top row (encodings
as columns, without / with the pID embedding as rows); the headroom above the largest value grows in half decades until
the table covers no point. PDF + PNG:

    <output-base>/per_process/delta/all-runs_two_rows   median |Delta| per process over its test events
    <output-base>/per_process/mse/all-runs_two_rows     MSE of log|M|^2 per process (the bottom row ends 0.3 decades
                                                        above the largest value; the top row is taller by the headroom
                                                        its table needs); the process order of the |Delta| figure

Reads amplitude_metrics.json of the runs under --runs (default $JETLLM_RUNS), named as in amplitude_plotting.run_name;
one-hot from its evaluation-only zero-shot run. The label-only one-hot control orders the processes but is not drawn.
Main functions: layout (the process order, the groups and the values of every run) and figure (the two-row figure of
one metric).

    python evaluation_scripts/amplitude/plot_amplitude_per_process.py [--runs DIR] [--output-base DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FixedLocator, NullFormatter

from amplitude_plotting import (CB_GROUP, COLOR, ENCODINGS, LOG_M2, arms, catalog, check_layout, held_out_kinds,
                                latex_process, load_per_process, log_tick_label, overview_ticks, run_name, runs_root,
                                save, use_style)

# the held-out groups of test_split.json in plot order: (group, short label); the first N_INTERP are interpolation
GROUPS = [
    ("ss~ annihilation processes (flavor-degenerate with dd~ and uu~)", r"$s\bar s$ annihilation"),
    ("Muon final states from bb~ annihilation", r"$b\bar b\to\mu$, $\nu_\mu$"),
    ("g+s processes from gluon + light-quark families", r"$gs$"),
    ("b+s(~) scattering from b+light-quark families", r"$b\bar s$, $sb$"),
    ("c+u~ scattering from c+light-quark families", r"$c\bar u$"),
    ("ds and s~s~ from same-sign light quark families", r"$ds$, $\bar s\bar s$"),
    (CB_GROUP, r"$cb$, $\bar c\bar b$"),                       # interpolation: see amplitude_plotting.held_out_kinds
    ("Multi-Higgs production (hh, hhh, Xhh)", r"multi-$H$"),
    ("Higgs + tau lepton processes", r"$H+\tau$"),
    ("Triple-W production (W+W+W-, W+W-W-)", r"$WWW$"),
    ("Triple-Z production (ZZZ)", r"$ZZZ$"),
    ("gg -> W + qq' (W production from gluon fusion)", r"$gg\to Wq\bar q'$"),
    ("gg -> tt~ + boson (ttX via gluon fusion)", r"$gg\to t\bar tX$"),
]
N_INTERP = 7
METRICS = {"delta": (lambda v: v["median_abs_delta"], r"median $|\Delta|$ per process"),
           "mse": (lambda v: v["rmse"] ** 2, rf"MSE$({LOG_M2})$")}
MARKER = {"species": ("*", 5.2), "onehot": ("o", 3.6), "inout": ("s", 3.2), "iio": ("^", 4.0), "edge": ("D", 3.0)}
SHADE = "0.88"                                                 # the 2 -> 2 processes
FS, PFS = 9.0, 4.8                                             # text; process names (up to 72 per row)
W, LEFT, RIGHT, HEAD, AXH, FOOT = 5.906, 0.62, 0.06, 0.60, 1.40, 0.62   # [in]
SCALE = 0.8                                                    # marker scale


def layout(runs: Path) -> dict:
    """The held-out processes in plot order, the group and 2 -> 2 spans, and per metric the values of every run."""
    held, _, group_of = held_out_kinds()
    cat = catalog()
    rows = {(enc, pid): {p: v for p, v in load_per_process(runs, run_name(enc, pid)).items() if p in held}
            for enc, pid in arms()}
    delta = {k: {p: v["median_abs_delta"] for p, v in r.items()} for k, r in rows.items()}
    procs = sorted(next(iter(delta.values())))
    if not all(sorted(v) == procs for v in delta.values()):
        raise ValueError("runs differ in their held-out processes")
    order, bounds, two_body = [], [], []
    for group, _ in GROUPS:
        g = [f for f in procs if group_of[f] == group]
        g.sort(key=lambda f: (len(cat[f]["outgoing"]), np.mean([np.log10(v[f]) for v in delta.values()])))
        n22 = sum(len(cat[f]["outgoing"]) == 2 for f in g)
        if n22:
            two_body.append((len(order), len(order) + n22))
        bounds.append((len(order), len(order) + len(g)))
        order += g
    if len(order) != len(procs):
        raise ValueError(f"{len(procs) - len(order)} held-out processes in no group")
    if {len(cat[f]["outgoing"]) for f in order} != {2, 3}:
        raise ValueError("the shading assumes 2 -> 2 and 2 -> 3 processes only")
    vals = {m: {k: np.array([value(r[f]) for f in order]) for k, r in rows.items()} for m, (value, _) in METRICS.items()}
    return dict(order=order, bounds=bounds, two_body=two_body, split_at=bounds[N_INTERP][0], vals=vals, catalog=cat)


def draw_runs(ax, runs_shown, vals, sl):
    """The markers of every run for the processes in the slice sl, side by side in each process's slot."""
    x = np.arange(len(next(iter(vals.values()))))
    dodge = min(0.13, 0.9 / len(runs_shown))
    pts = []
    for k, (enc, pid) in enumerate(runs_shown):
        m, size = MARKER[enc]
        xs = x[sl] + (k - (len(runs_shown) - 1) / 2) * dodge
        if pid:
            ax.plot(xs, vals[enc, pid][sl], m, ms=size * SCALE, color=COLOR[enc], mec="white", mew=0.25 * SCALE,
                    zorder=4)
        else:
            ax.plot(xs, vals[enc, pid][sl], m, ms=size * SCALE, mfc="none", mec=COLOR[enc], mew=0.7 * SCALE, zorder=3)
        pts.append((xs, vals[enc, pid][sl]))
    return pts


def log_yaxis(ax, lo, hi, label):
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    ticks = [10.0 ** k for k in range(int(np.ceil(np.log10(lo))), int(np.floor(np.log10(hi))) + 1)]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.set_yticklabels([log_tick_label(t) for t in ticks])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(label, fontsize=FS)


def table_legend(ax, runs_shown, L):
    """The legend as a table across the top of ax: the encodings as columns, without / with the pID embedding as
    rows, each cell the run's marker (none where the run does not exist); the title "seed 0" and the grey 2 -> 2 key on
    the first line; a light rounded frame around it (transparent, the group lines and grey bands run through it).
    Returns its box in axes fractions (x0, y0, x1, y1) and the key's x span in data units."""
    fig = ax.figure
    cols = [(e, label.replace(" (", "\n(")) for e, label, _ in ENCODINGS]
    rows = [(False, "without pID emb."), (True, "with pID emb.")]
    shown = set(runs_shown)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ab = ax.get_window_extent()
    pt = fig.dpi / 72.0                                        # pixels per point
    inset, line, mw = 4 * pt, 1.45 * FS * pt, 7 * pt           # [px]; mw: a marker's slot
    frac = lambda x, y: (x / ab.width, y / ab.height)          # noqa: E731  pixels from the axes' corner -> fractions
    mk = lambda s, **kw: ax.text(0, 0, s, transform=ax.transAxes, fontsize=FS, zorder=7, **kw)   # noqa: E731
    wid = lambda a: a.get_window_extent(r).width               # noqa: E731
    title = mk("seed 0", ha="left", va="center")
    key = mk(r"$2\to 2$ processes (others $2\to 3$)", ha="right", va="center")
    heads = [mk(h, ha="center", va="bottom", multialignment="center") for _, h in cols]
    labels = [mk(s, ha="left", va="center") for _, s in rows]
    present = {(i, j) for j, (enc, _) in enumerate(cols) for i, (pid, _) in enumerate(rows) if (enc, pid) in shown}
    marks = []
    fig.canvas.draw()
    w0 = max(wid(a) for a in labels)
    wc = [max([wid(heads[j])] + [mw for i in range(2) if (i, j) in present]) for j in range(len(cols))]
    spare = ab.width - 2 * inset - w0 - sum(wc)
    if spare <= 4 * pt * len(cols):
        raise RuntimeError(f"legend table wider than the axes: {spare / pt:.0f} pt spare")
    step = spare / len(cols)                                   # the spare width, spread between the columns
    y = ab.height - inset - 0.5 * line                         # the title line's centre
    title.set_position(frac(inset, y))
    fig.canvas.draw()
    # the key at the right end of the title line, moved left in 2-pt steps until its grey patch lies off every band
    xd = lambda px: ax.transData.inverted().transform((ab.x0 + px, ab.y0))[0]   # noqa: E731
    bands = [(a - 0.5, b - 0.5) for a, b in L["two_body"] if a < L["split_at"]]
    right = ab.width - inset
    while True:
        kx1 = right - wid(key) - 3 * pt
        kx0 = kx1 - 11 * pt
        if kx0 <= inset + wid(title) + 10 * pt:
            raise RuntimeError("no place for the 2 -> 2 key off the grey bands")
        if not any(xd(kx0 - pt) < b1 and xd(kx1 + pt) > b0 for b0, b1 in bands):
            break
        right -= 2 * pt
    key.set_position(frac(right, y))
    keybox = ax.add_patch(Rectangle(frac(kx0, y - 3.5 * pt), 11 * pt / ab.width, 7 * pt / ab.height,
                                    transform=ax.transAxes, facecolor=SHADE, edgecolor="none", zorder=7, clip_on=False))
    head_bottom = y - 0.5 * line - max(h.get_window_extent(r).height for h in heads) - 1 * pt
    for j, h in enumerate(heads):
        cx = inset + w0 + step / 2 + sum(wc[:j]) + j * step + wc[j] / 2
        h.set_position(frac(cx, head_bottom))
        for i, (pid, _) in enumerate(rows):
            yi = head_bottom - (i + 0.55) * line
            labels[i].set_position(frac(inset, yi))
            if (i, j) not in present:
                continue
            enc = cols[j][0]
            m, size = MARKER[enc]
            style = (dict(color=COLOR[enc], mec="white", mew=0.25 * SCALE) if pid else
                     dict(mfc="none", mec=COLOR[enc], mew=0.7 * SCALE))
            marks += ax.plot(*frac(cx, yi), m, ms=size * SCALE, transform=ax.transAxes, clip_on=False, zorder=7,
                             **style)
    # the frame: the legend frame's colours, line width, corner radius (0.2 x font size) and padding, in axes fractions
    fig.canvas.draw()
    bbs = [a.get_window_extent(r) for a in [title, key, keybox, *heads, *labels, *marks]]
    pad = plt.rcParams["legend.borderpad"] * FS * pt
    fx0, fx1 = min(b.x0 for b in bbs) - ab.x0 - pad, max(b.x1 for b in bbs) - ab.x0 + pad
    fy0, fy1 = min(b.y0 for b in bbs) - ab.y0 - pad, max(b.y1 for b in bbs) - ab.y0 + pad
    rc = lambda k, base: plt.rcParams[base] if plt.rcParams[k] == "inherit" else plt.rcParams[k]   # noqa: E731
    ax.add_patch(FancyBboxPatch(frac(fx0, fy0), (fx1 - fx0) / ab.width, (fy1 - fy0) / ab.height,
                                boxstyle="round,pad=0,rounding_size=1", mutation_scale=0.2 * FS * pt / ab.width,
                                mutation_aspect=ab.width / ab.height, transform=ax.transAxes,
                                facecolor=rc("legend.facecolor", "axes.facecolor"),
                                edgecolor=rc("legend.edgecolor", "axes.edgecolor"), alpha=0.1,
                                lw=plt.rcParams["patch.linewidth"], zorder=6, clip_on=False))
    y0 = min(head_bottom - 2 * line, fy0)                      # the point-free box covers the frame too
    return (0.0, y0 / ab.height, 1.0, 1.0), (xd(kx0), xd(kx1))


def two_rows(L, metric, runs_shown, lo, hi, hi_bottom=None):
    """The figure for one y range: lo .. hi in both rows, or (hi_bottom) the bottom row up to hi_bottom and both rows at
    one scale (inches per decade of a 1.40-in row over lo .. hi_bottom). Returns (figure, points under the table)."""
    order, bounds, two_body, cat, split_at = (L[k] for k in ("order", "bounds", "two_body", "catalog", "split_at"))
    vals, ylabel = L["vals"][metric], METRICS[metric][1]
    if hi_bottom is None:
        axh, yhi = [AXH, AXH], [hi, hi]                        # [top row, bottom row]
    else:
        per_decade = AXH / np.log10(hi_bottom / lo)
        axh, yhi = [per_decade * np.log10(hi / lo), AXH], [hi, hi_bottom]
    H = sum(HEAD + a + FOOT for a in axh)
    fig = plt.figure(figsize=(W, H))
    rows = [(0, split_at, "held-out: interpolation", range(N_INTERP)),
            (split_at, len(order), "held-out: extrapolation", range(N_INTERP, len(GROUPS)))]
    axes, pts_top, tops = [], None, []
    for r, (a0, a1, header, groups) in enumerate(rows):
        ax = fig.add_axes([LEFT / W, (H - sum(HEAD + a + FOOT for a in axh[:r + 1]) + FOOT) / H,
                           (W - LEFT - RIGHT) / W, axh[r] / H])
        axes.append(ax)
        for a, b in two_body:
            if a0 <= a < a1:
                ax.axvspan(a - 0.5, b - 0.5, color=SHADE, lw=0, zorder=0)
        pts = draw_runs(ax, runs_shown, vals, slice(a0, a1))
        pts_top = pts if r == 0 else pts_top
        ax.set_xlim(a0 - 0.7, a1 - 0.3)
        log_yaxis(ax, lo, yhi[r], ylabel)
        ax.set_xticks(np.arange(a0, a1))
        # names as large as their slots allow: 4.8 pt for up to 72 processes in a row, smaller for a fuller row
        span = (a1 - 0.3) - (a0 - 0.7)
        pfs = PFS if span <= 72.4 + 1e-9 else PFS * 72.4 / span
        ax.set_xticklabels([latex_process(cat[f]) for f in order[a0:a1]], rotation=90, fontsize=pfs)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        overview_ticks(ax, fs=FS)
        fig.canvas.draw()
        axbb = ax.get_window_extent()
        dx = (a1 - 0.3 - (a0 - 0.7)) / axbb.width              # data units per pixel
        gap = 4 / 72 * fig.dpi                                 # 4 pt between neighbouring names
        placed, level_max = {}, 0
        for k in groups:                                       # a group name that would touch its left neighbour
            a, b = bounds[k]                                   # goes one line up
            if k != groups[0]:
                ax.axvline(a - 0.5, color="0.55", lw=0.6, zorder=1)
            for level in range(3):
                t = ax.text((a + b - 1) / 2, 1 + (0.05 + 0.17 * level) / axh[r], GROUPS[k][1], ha="center",
                            va="bottom", fontsize=FS, transform=ax.get_xaxis_transform())
                fig.canvas.draw()
                bb = t.get_window_extent()
                shift = max(0.0, bb.x1 - axbb.x1) - max(0.0, axbb.x0 - bb.x0)   # a name past the axes' end moves in
                if shift:
                    t.set_x((a + b - 1) / 2 - shift * dx)
                    fig.canvas.draw()
                    bb = t.get_window_extent()
                if all(bb.x0 > o.x1 + gap or bb.x1 < o.x0 - gap for o in placed.get(level, [])):
                    placed.setdefault(level, []).append(bb)
                    level_max = max(level_max, level)
                    break
                t.remove()
            else:
                raise RuntimeError(f"no free line above the axes for {GROUPS[k][1]}")
        tops.append(ax.text((a0 + a1 - 1) / 2, 1 + (0.09 + 0.17 * (level_max + 1)) / axh[r], header, ha="center",
                            va="bottom", fontsize=FS, transform=ax.get_xaxis_transform()))
    box, key = table_legend(axes[0], runs_shown, L)
    ax0 = axes[0]
    tf = lambda xs, v: ax0.transAxes.inverted().transform(ax0.transData.transform(np.column_stack([xs, v])))  # noqa: E731
    clear = 5 / (axh[0] * 72)                                  # 5 pt of free space under the table
    covered = sum(int(np.sum((q[:, 0] > box[0]) & (q[:, 0] < box[2]) & (q[:, 1] > box[1] - clear)
                             & (q[:, 1] < box[3]))) for q in (tf(px, v) for px, v in pts_top))
    if any(a < split_at and key[0] < b - 0.5 and key[1] > a - 0.5 for a, b in two_body):
        raise RuntimeError("the grey 2 -> 2 key lies on a grey band")
    fig.canvas.draw()                                          # the top row's names end above the bottom row's groups
    low = min(t.get_window_extent().y0 for t in axes[0].get_xticklabels())
    high = max([t.get_window_extent().y1 for t in axes[1].texts] + [tops[1].get_window_extent().y1])
    if low <= high + 2:
        raise RuntimeError(f"two rows: the top row's process names reach the bottom row's group names ({low:.0f} px)")
    check_layout(fig, axes, f"per_process/{metric}/all-runs_two_rows")
    return fig, covered


def figure(L, metric):
    """The two-row figure of a metric: the headroom above the largest value grows in half decades from one decade until
    the table covers no point."""
    runs_shown = [(enc, pid) for enc, pid in arms() if not (enc == "onehot" and not pid)]   # no label-only control
    vals = L["vals"][metric]
    lo = 10 ** (np.log10(min(vals[k].min() for k in runs_shown)) - 0.2)
    top = max(vals[k].max() for k in runs_shown)
    hi_bottom = 10 ** (np.log10(top) + 0.3) if metric == "mse" else None
    for headroom in np.arange(1.0, 6.01, 0.5):
        hi = 10 ** (np.log10(top) + headroom)
        fig, covered = two_rows(L, metric, runs_shown, lo, hi, hi_bottom)
        print(f"  {metric}: headroom {headroom:.1f} decades (y {lo:.3g} .. {hi:.3g}"
              + (f", bottom row .. {hi_bottom:.3g}" if hi_bottom else "") + f"); points under the table: {covered}")
        if not covered:
            return fig
        plt.close(fig)
    raise RuntimeError(f"{metric}: the table covers points at every headroom")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", default=None, help="folder of the runs, <experiment>/<run> (default: $JETLLM_RUNS)")
    p.add_argument("--output-base", default="plots/amplitude", help="output folder (default: plots/amplitude)")
    args = p.parse_args()
    runs, out = runs_root(args.runs), Path(args.output_base)
    use_style()
    L = layout(runs)
    print(f"  {len(L['order'])} held-out processes: {L['split_at']} interpolation, "
          f"{len(L['order']) - L['split_at']} extrapolation")
    for metric in METRICS:
        save(figure(L, metric), out, f"per_process/{metric}/all-runs_two_rows")


if __name__ == "__main__":
    main()
