"""Shared pieces of the amplitude-regression figures: which run is which, where the runs are, the held-out process
groups, and the paper look (paper.mplstyle with LaTeX; every text prints at 9 pt in the paper, ticks inward). The plot
scripts next to this file import it (evaluation_scripts/amplitude/README.md).

Main functions: run_name (the run of an encoding, with or without the pID embedding, and a seed), held_out_kinds (the
held-out processes, their type and group), use_style and save / save_full (the paper look, PNG + PDF), and fig5_grid
with fig5_panel (the histogram grids). The fig5_* functions follow the grid of Fig. 5 of arXiv:2606.23791 (drawn by
plot_auc_grid in evaluation_scripts/plot_encoding_comparison.py)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, TextArea, VPacker
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FormatStrFormatter, MaxNLocator, NullFormatter

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
STYLE = HERE / "paper.mplstyle"
SPLIT = REPO / "data/parton/test_split.json"                   # held-out groups: interpolation / extrapolation
CATALOG = REPO / "data/parton/process_catalog_sm.json"         # particles of every process
LOG_M2 = r"\log|\mathcal{M}|^2"
GREY = "0.55"                                                  # runs without the pID embedding
STEPS_PER_EPOCH, EPOCHS = 3042, 20                             # optimizer steps per epoch of the draft's runs
TEST_EVENTS = 16384                                            # test events per process

# the encodings in figure order: key, label, colour; "species" is the pID-embedding baseline (no prompt, no process
# vector), which has the pID embedding by construction, as one-hot has
ENCODINGS = [("species", "pID emb. only (baseline)", "#000000"), ("onehot", "one-hot", "#0072B2"),
             ("inout", "in-out", "#CC79A7"), ("iio", "in-interm-out", "#D55E00"), ("edge", "edge-list", "#009E73")]
LABEL = {e: label for e, label, _ in ENCODINGS}
COLOR = {e: color for e, _, color in ENCODINGS}
SLUG = {"species": "pid-emb-only", "onehot": "one-hot", "inout": "in-out", "iio": "in-interm-out", "edge": "edge-list"}
EXP = {"inout": "amplitude_qwen2_in_out", "iio": "amplitude_qwen2_in_interm_out", "edge": "amplitude_qwen2_edge_list",
       "onehot": "amplitude_qwen2_onehot"}
# (encoding, with pID emb.) -> the seeds that were run; every other run has seed 0 only
SEEDS = {("inout", False): (0, 1, 2), ("iio", False): (0, 1, 2), ("edge", False): (0, 1, 2), ("onehot", True): (0, 1, 2)}
CB_GROUP = "Same-sign charm-bottom scattering (cb, c~b~)"


def runs_root(arg: str | None) -> Path:
    """The folder that holds the runs as <experiment>/<run>: the --runs argument, else $JETLLM_RUNS."""
    root = arg or os.environ.get("JETLLM_RUNS")
    if not root:
        raise SystemExit("give the runs folder with --runs or set JETLLM_RUNS")
    if not Path(root).is_dir():
        raise SystemExit(f"runs folder {root} does not exist")
    return Path(root)


def seeds(enc: str, pid: bool) -> tuple[int, ...]:
    return SEEDS.get((enc, pid), (0,))


def run_name(enc: str, pid: bool, seed: int = 0, training: bool = False) -> str:
    """The run of an encoding with (pid) or without the pID embedding, as <experiment>/<run> under the runs folder.
    One-hot with the pID embedding is the one-hot run: its held-out test without the fit of the held-out process
    vectors is an evaluation-only run (<run>_zeroshot), the training curve is the trained run's (training=True).
    One-hot without the pID embedding is the label-only control."""
    if seed not in seeds(enc, pid):
        raise ValueError(f"no run {enc}, pID emb. {pid}, seed {seed}; seeds: {seeds(enc, pid)}")
    if enc == "species":
        if not pid:
            raise ValueError("the baseline has the pID embedding by construction")
        return f"{EXP['onehot']}/onehot_pf_last_as_rot_species_seed0"
    if enc == "onehot":
        if not pid:
            return f"{EXP['onehot']}/onehot_pf_last_as_rot_notv_noft_seed0"
        return f"{EXP['onehot']}/onehot_pf_last_as_rot_seed{seed}" + ("" if training else "_zeroshot")
    return f"{EXP[enc]}/{enc}_pf_last_as_rot{'_tv' if pid else ''}_seed{seed}"


def arms() -> list[tuple[str, bool]]:
    """Every run of the figures as (encoding, with pID emb.): without first, then with; the baseline with only."""
    return [(e, pid) for e, _, _ in ENCODINGS for pid in ((True,) if e == "species" else (False, True))]


def run_label(enc: str, pid: bool) -> str:
    return LABEL[enc] if enc == "species" or not pid else LABEL[enc] + " + pID emb."


def load_curve(runs: Path, run: str) -> list[dict]:
    """held_out_curve.json of a run: one entry per epoch end (step 1, before training, left out)."""
    curve = [x for x in json.load(open(runs / run / "held_out_curve.json")) if x["step"] > 1]
    epochs = np.array([x["step"] for x in curve]) / STEPS_PER_EPOCH
    if not np.allclose(epochs, np.arange(1, len(curve) + 1)):
        raise ValueError(f"{run}: held_out_curve.json is not one point per epoch end")
    return curve


def load_per_process(runs: Path, run: str) -> dict:
    """amplitude_metrics.json of a run: per process its test metrics (rmse, median_abs_delta, ...)."""
    pp = json.load(open(runs / run / "amplitude_metrics.json"))["per_process"]
    if {v["n_events"] for v in pp.values()} != {TEST_EVENTS}:
        raise ValueError(f"{run}: not {TEST_EVENTS} test events per process")
    return pp


def held_out_kinds() -> tuple[set, dict, dict]:
    """The held-out processes, their type (interpolation / extrapolation) and their group, from test_split.json. The
    same-sign charm-bottom processes count as interpolation: with m_c = 0 in the data each is a relabeling (c -> u,
    s -> d) of a training process; the split file lists them as extrapolation."""
    split = json.load(open(SPLIT))
    held = {f for kind in ("interpolation", "extrapolation") for g in split[kind] for f in g["folders"]}
    kind = {f: "interpolation" if g["group"] == CB_GROUP else k for k in ("interpolation", "extrapolation")
            for g in split[k] for f in g["folders"]}
    group = {f: g["group"] for k in ("interpolation", "extrapolation") for g in split[k] for f in g["folders"]}
    return held, kind, group


def catalog() -> dict:
    return {c["folder"]: c for c in json.load(open(CATALOG))}


PARTICLE = {"a": r"\gamma", "h": "H", "z": "Z", "w+": "W^+", "w-": "W^-", "e+": "e^+", "e-": "e^-",
            "mu+": r"\mu^+", "mu-": r"\mu^-", "ta+": r"\tau^+", "ta-": r"\tau^-",
            "ve": r"\nu_e", "ve~": r"\bar\nu_e", "vm": r"\nu_\mu", "vm~": r"\bar\nu_\mu",
            "vt": r"\nu_\tau", "vt~": r"\bar\nu_\tau"}


def latex_process(entry: dict) -> str:
    """A catalog entry as "$a\\,b\\to c\\,d$"."""
    def particle(name):
        return PARTICLE.get(name, r"\bar " + name[:-1] if name.endswith("~") else name)
    return ("$" + r"\,".join(particle(n) for n in entry["incoming"]) + r"\to "
            + r"\,".join(particle(n) for n in entry["outgoing"]) + "$")


# ---- the paper look
LINEWIDTH_IN, PAGE_PT = 5.906, 9.0                             # the paper's text width [in], printed font size [pt]
GRID_W, GRID_ROW_H = 7.4, 1.45                                 # grids: width, height per row [in]


def font_for(fig_width_in: float, frac: float) -> float:
    """Source font size [pt] that prints at PAGE_PT for a figure of this width included at frac \\linewidth."""
    return round(PAGE_PT * fig_width_in / (frac * LINEWIDTH_IN), 2)


GRID_FS = font_for(GRID_W, 0.99)                               # grids at full width
SINGLE_FS = font_for(2.953, 0.49)                              # single plots, two side by side
OVERVIEW_FS = 10.0                                             # per-process plots
PANEL_SIZE = (2.913, 3.14)                                     # single plots [in]; axes 2.213 x 2.48 in
PANEL_MARGINS = dict(left=0.58, bottom=0.56, right=0.12, top=0.10)


def use_style() -> None:
    """The paper look on matplotlib's defaults; figures are saved at their full size, so the font prints as designed."""
    matplotlib.rc_file_defaults()
    plt.style.use(str(STYLE))
    matplotlib.rcParams["savefig.bbox"] = "standard"
    matplotlib.use("Agg")


def box_in(size: tuple[float, float], left: float, bottom: float, right: float, top: float) -> tuple:
    """The axes box (figure fractions) for margins given in inches."""
    w, h = size
    return (left / w, bottom / h, (w - left - right) / w, (h - bottom - top) / h)


def check_layout(fig, axes: list, name: str, slack: float = 0.25) -> dict:
    """Print what is cut off (drawn beyond the figure edge) and margins wider than slack [in]."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bbs = [a.get_tightbbox(r) for a in axes]
    x0, y0 = min(b.x0 for b in bbs), min(b.y0 for b in bbs)
    x1, y1 = max(b.x1 for b in bbs), max(b.y1 for b in bbs)
    dpi = fig.dpi
    m = {"left": x0 / dpi, "right": (fig.bbox.width - x1) / dpi, "bottom": y0 / dpi, "top": (fig.bbox.height - y1) / dpi}
    cut = {k: v for k, v in m.items() if v < 0.02}
    wide = {k: v for k, v in m.items() if v > slack}
    if cut or wide:
        print(f"  layout {name}: " + ("CUT OFF / AT THE EDGE " + ", ".join(f"{k} {v:+.2f} in" for k, v in cut.items())
                                      if cut else "")
              + ("; " if cut and wide else "") + ("wide margin " + ", ".join(f"{k} {v:.2f} in" for k, v in wide.items())
                                                 if wide else ""))
    return m


def save(fig, out: Path, rel: str, dpi: int = 200) -> None:
    """PNG + PDF at the full figure size, as out/rel.png and .pdf."""
    path = Path(out) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=dpi)
    plt.close(fig)
    print("saved", f"{path}.png / .pdf")


def save_full(fig, out: Path, rel: str, dpi: int = 200) -> None:
    """PDF + PNG at the full figure size, as out/rel.pdf and .png (the grids)."""
    path = Path(out) / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{path}.{ext}", dpi=dpi, bbox_inches=fig.bbox_inches)
    plt.close(fig)
    print("saved", f"{path}.pdf / .png")


def legend_top(ax, handles, labels, title, bars=(), lines=(), fontsize=8.5, spots=("upper right", "upper left"),
               max_raise=25, **kw):
    """The legend inside the axes, at the first spot where no histogram bar (bars: (edges, heights), data units) and
    no curve (lines: (x, y)) reaches into it; if no spot is free, the top of the y axis goes up by 10% and the spots
    are tried again. Transparent, no box: a line under it stays visible. Returns (legend, raises, hits)."""
    for attempt in range(max_raise):
        for loc in spots:
            leg = ax.legend(handles, labels, title=title, loc=loc, ncol=1, fontsize=fontsize, title_fontsize=fontsize,
                            frameon=False, borderaxespad=0.3, **kw)
            leg.set_zorder(10)
            leg._legend_box.align = "left"
            ax.figure.canvas.draw()
            bb = leg.get_window_extent().transformed(ax.transData.inverted())
            hit = 0
            for edges, h in bars:
                edges, h = np.asarray(edges), np.asarray(h)
                hit += int(np.sum((edges[1:] > bb.x0) & (edges[:-1] < bb.x1) & (h > bb.y0)))
            for x, y in lines:
                x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
                xs = np.linspace(x[0], x[-1], 50 * len(x))
                ys = np.interp(xs, x, y)
                hit += int(np.sum((xs > bb.x0) & (xs < bb.x1) & (ys > bb.y0) & (ys < bb.y1)))
            if not hit:
                return leg, attempt, 0
        if attempt < max_raise - 1:
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, lo + 1.1 * (hi - lo))
    return leg, attempt, hit


def hist_handle(color, alpha):
    """Legend key of a filled histogram: its fill colour and its outline."""
    return Patch(facecolor=to_rgba(color, alpha), edgecolor=color, lw=1.2)


def fmt_med(v: float) -> str:
    return f"{v:.3f}"


def log_tick_label(t: float) -> str:
    """A decade tick label: a plain number from 0.01 to 1000, a power of ten outside."""
    return f"${t:g}$" if 1e-2 <= t <= 1e3 else rf"$10^{{{int(round(np.log10(t)))}}}$"


def fig5_ticks(ax, fs: float, right_labels: bool = False) -> None:
    """Ticks inward on all four sides, thin frame."""
    ax.tick_params(direction="in", length=4, width=0.7, top=True, right=True, which="major", labelsize=fs)
    ax.tick_params(direction="in", length=2.5, width=0.6, top=True, right=True, which="minor")
    for s in ax.spines.values():
        s.set_linewidth(0.8)
    if right_labels:
        ax.tick_params(labelleft=False, labelright=True)


def overview_ticks(ax, fs: float = OVERVIEW_FS) -> None:
    """Per-process plots: ticks inward (x: the process ticks top and bottom, no minor; y: all four sides), y tick
    labels at fs, thin frame."""
    ax.tick_params(axis="x", which="major", direction="in", top=True, bottom=True, length=2, width=0.6)
    ax.tick_params(axis="y", which="major", direction="in", left=True, right=True, length=4, width=0.7, labelsize=fs)
    ax.tick_params(axis="y", which="minor", direction="in", left=True, right=True, length=2.5, width=0.6)
    for s in ax.spines.values():
        s.set_linewidth(0.8)


def fig5_grid(row_labels: list[str], col_titles: list[str], xlabel: str, ylabel: str = "density",
              extra_top: float = 0.0):
    """Rows x columns of histogram panels, 7.4 in wide and 1.45 in per row: shared x per column, own y per panel
    (labels on the right), row labels left, column titles on top, the x label under each column, the y label at the
    right edge. extra_top [in]: a taller figure with the panels unchanged, room for headers over the column titles
    (then fig5_finish with top_in=0.42 + extra_top)."""
    n, m = len(row_labels), len(col_titles)
    H = max(2.6, n * GRID_ROW_H) + extra_top
    fig, axes = plt.subplots(n, m, figsize=(GRID_W, H), sharex="col", sharey=False, squeeze=False,
                             gridspec_kw={"wspace": 0.32, "hspace": 0.18})
    for i, lab in enumerate(row_labels):
        axes[i, 0].set_ylabel(lab, rotation=0, ha="right", va="center", labelpad=4, fontsize=GRID_FS)
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=GRID_FS, pad=7)
        axes[-1, j].set_xlabel(xlabel, fontsize=GRID_FS)
    for ax in axes.flat:
        fig5_ticks(ax, GRID_FS, right_labels=True)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, prune="upper"))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.text(0.965, 0.51, ylabel, rotation=-90, va="center", ha="center", fontsize=GRID_FS)
    return fig, axes


def fig5_finish(fig, axes, top_in: float = 0.42) -> None:
    """Margins: left from the longest row label (at least 0.205), right 0.875, absolute top and bottom."""
    n = axes.shape[0]
    w, H = fig.get_size_inches()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    lbl = max(axes[i, 0].yaxis.label.get_window_extent(r).width for i in range(n)) / fig.dpi
    fig.subplots_adjust(left=max(0.205, (lbl + 0.12) / w), right=0.875, top=1 - top_in / H, bottom=0.62 / H)


def fig5_headers(fig, axes, headers: list[tuple[str, int, int]]) -> None:
    """A second title level: per (text, first column, last column) the text centred over these columns, above their
    titles, with a thin rule under it from the first panel's left edge to the last one's right edge. Call after
    fig5_finish."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    to_fig = fig.transFigure.inverted()
    H = fig.get_size_inches()[1]
    for text, j0, j1 in headers:
        top = max(to_fig.transform(axes[0, j].title.get_window_extent(r))[1, 1] for j in range(j0, j1 + 1))
        x0, x1 = axes[0, j0].get_position().x0, axes[0, j1].get_position().x1
        y = top + 3.0 / 72 / H                                 # 3 pt over the highest title
        fig.add_artist(Line2D([x0, x1], [y, y], transform=fig.transFigure, color="k", linewidth=0.6))
        fig.text((x0 + x1) / 2, y + 2.5 / 72 / H, text, ha="center", va="bottom", fontsize=GRID_FS)


def fig5_hist(ax, edges, densities, color, medians, T=None, fill_alpha=0.30, lw=1.3, z=0):
    """One configuration in a panel: the mean density over the seeds (stairs + light fill), the seed spread as a
    stepped band (std), a bold dashed line at the mean of the per-seed medians and thin dashed lines at +-1 std.
    densities: (n_seeds, n_bins) on the axis; medians in physical units, drawn at T(median). Returns (median, std or
    None, top)."""
    D = np.atleast_2d(np.asarray(densities, dtype=float))
    mean = D.mean(axis=0)
    std = D.std(axis=0, ddof=1) if D.shape[0] > 1 else None
    ax.stairs(mean, edges, color=color, linewidth=lw, baseline=0, fill=False, zorder=4 + z)
    ax.stairs(mean, edges, color=color, alpha=fill_alpha, baseline=0, fill=True, edgecolor="none", zorder=2 + z)
    if std is not None:
        xs = np.repeat(edges, 2)[1:-1]
        ax.fill_between(xs, np.repeat(mean - std, 2), np.repeat(mean + std, 2), color=color, alpha=0.18,
                        linewidth=0, zorder=3 + z)
    T = T or (lambda x: x)
    med = float(np.mean(medians))
    mstd = float(np.std(medians, ddof=1)) if len(medians) > 1 else None
    ax.axvline(float(T(med)), color=color, linestyle="--", linewidth=1.4, alpha=0.95, zorder=5 + z)
    if mstd:
        for b in (med - mstd, med + mstd):
            with np.errstate(divide="ignore", invalid="ignore"):
                xb = float(T(b))
            if np.isfinite(xb):
                ax.axvline(xb, color=color, linestyle="--", linewidth=0.7, alpha=0.35, zorder=4 + z)
    return med, mstd, float((mean if std is None else mean + std).max())


def fig5_box(ax, lines, fs, side, bars=(), max_raise=20):
    """The panel's numbers (transparent: no fill, no frame) at the top of the given side; lines = [(text, colour)].
    The y axis goes up by 10% until no bar reaches into them."""
    x, loc = (0.03, "upper left") if side == "left" else (0.97, "upper right")
    pack = VPacker(children=[TextArea(t, textprops=dict(color=c, fontsize=fs)) for t, c in lines],
                   align="left" if side == "left" else "right", pad=0, sep=2)
    box = AnchoredOffsetbox(loc=loc, child=pack, pad=0.25, borderpad=0, frameon=False,
                            bbox_to_anchor=(x, 0.93), bbox_transform=ax.transAxes)
    box.set_zorder(6)
    ax.add_artist(box)
    for attempt in range(max_raise):
        ax.figure.canvas.draw()
        bb = box.get_window_extent().transformed(ax.transData.inverted())
        hit = sum(int(np.sum((np.asarray(e)[1:] > bb.x0) & (np.asarray(e)[:-1] < bb.x1) & (np.asarray(h) > bb.y0)))
                  for e, h in bars)
        if not hit:
            return box, attempt
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, lo + 1.1 * (hi - lo))
    return box, max_raise


def fig5_side(values_axis_units, xlim) -> str:
    """The numbers go left when more than 15% of the values lie in the right quarter of the axis."""
    v = np.asarray(values_axis_units, dtype=float)
    return "left" if np.mean(v > xlim[0] + 0.75 * (xlim[1] - xlim[0])) > 0.15 else "right"


def fig5_panel(ax, edges, hists, xlim, ticks, tick_labels, minor, T=None, values_axis=None, fs=None,
               name="median", digits=3) -> int:
    """One grid panel with one or more histograms. hists: [(densities (n_seeds, n_bins) on the axis, per-seed medians
    in physical units, colour, fill alpha, line width)], drawn in this order (the last on top). The numbers give each
    histogram's median (+- std over the seeds), the last-drawn first, in black for one histogram and in each
    histogram's colour for several. T: physical -> axis units. Returns how often the y axis went up for the numbers."""
    fs = fs or GRID_FS
    tops, bars, lines = [], [], []
    for k, (dens, meds, color, fa, lw) in enumerate(hists):
        med, mstd, top = fig5_hist(ax, edges, dens, color, meds, T=T, fill_alpha=fa, lw=lw, z=k)
        D = np.atleast_2d(np.asarray(dens, dtype=float))
        bars.append((edges, D.mean(axis=0) + (D.std(axis=0, ddof=1) if D.shape[0] > 1 else 0)))
        tops.append(top)
        text = rf"{name} $= {med:.{digits}f}" + (rf" \pm {mstd:.{digits}f}$" if mstd else "$")
        lines.append((text, "k" if len(hists) == 1 else ("0.35" if color in ("0.55", "grey") else color)))
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.set_xticklabels(tick_labels)
    ax.xaxis.set_minor_locator(FixedLocator(minor))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 1.15 * max(tops))
    side = fig5_side(values_axis, xlim) if values_axis is not None else "right"
    _, raised = fig5_box(ax, lines[::-1], fs, side, bars=bars)
    return raised
