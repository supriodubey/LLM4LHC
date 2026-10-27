#!/usr/bin/env python3
"""The 2 -> 2 processes of the amplitude regression by the channels of their Feynman diagrams: the MSE of log|M|^2 per
process for the processes whose target has s-channel diagrams only and for those with t- or u-channel diagrams only.
PDF + PNG:

    <output-base>/channels/mse_grid_channels_s    s-channel only, the layout of distributions/mse_grid: rows =
                                                  encodings, columns = seen / held-out processes, the class as a header
    <output-base>/channels/mse_grid_channels_tu   the same for t/u-channel only
    <output-base>/channels/per_process_mse        every process of both classes and every run of the per-process
                                                  figures, seed 0; one row per class: the seen processes in groups by
                                                  their initial state, then the held-out ones behind a dark line;
                                                  within a group best first (mean of log10 MSE over the runs)
    <output-base>/channels/per_process_mse_edge   the rows and y axes of per_process_mse with three runs: the baseline
                                                  (seed 0), edge-list without the pID embedding (geometric mean of
                                                  seeds 0-2, a bar from the lowest to the highest seed) and edge-list
                                                  with it (seed 0), a thin line joining the two edge-list markers

A process is 2 -> 2 when its metadata give amplitude_data.n_part = 4. Each diagram's edge list
(<amplitudes>/processes/<process>/diagrams/edgelists/diagram_<k>.txt, e.g. "u(1)-u~(2)-V0~g~d(3)-d~(4)-V1") gives its
channel: without a second vertex a contact diagram, otherwise the two legs at V0 (legs 1, 2 incoming, 3, 4 outgoing),
{1,2} or {3,4} = s, {1,3} or {2,4} = t, {1,4} or {2,3} = u. The class of a process comes from the diagrams of its
target, the ones of the smallest QCD + 2 QED order (MadGraph's default coupling orders, which made the |M|^2): all s =
s-channel only, all t or u = t/u-channel only. The mixed class (s + t/u) and g g > g g (a contact diagram) are left out.
The prompt shows every diagram: an asterisk marks the processes whose diagrams together fall in another class than the
target's (a channel in the prompt that the target lacks); "(extrap.)" marks a held-out extrapolation process.

Reads amplitude_metrics.json of the runs under --runs (default $JETLLM_RUNS), named as in amplitude_plotting.run_name
(one-hot from its evaluation-only zero-shot runs), and the process folders under --amplitudes (default
$JETLLM_AMPLITUDES). Main functions: classify (the classes of every 2 -> 2 process), grid (one grid figure) and
draw_rows (the per-process rows).

    python evaluation_scripts/amplitude/plot_amplitude_channels.py [--runs DIR] [--amplitudes DIR] [--output-base DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, NullFormatter

from amplitude_plotting import (COLOR, ENCODINGS, GREY, LOG_M2, arms, catalog, check_layout, fig5_finish, fig5_grid,
                                fig5_headers, fig5_panel, held_out_kinds, latex_process, load_per_process,
                                log_tick_label, overview_ticks, run_label, run_name, runs_root, save, save_full, seeds,
                                use_style)
from plot_amplitude_distributions import FIGURES as DISTRIBUTIONS
from plot_amplitude_per_process import MARKER

# the classes drawn: class, title, file suffix
CLASSES = [("s only", "s-channel only", "s"), ("t/u only", "t/u-channel only", "tu")]
LEG_PAIR = {frozenset({1, 2}): "s", frozenset({3, 4}): "s", frozenset({1, 3}): "t", frozenset({2, 4}): "t",
            frozenset({1, 4}): "u", frozenset({2, 3}): "u"}
# the particle names of the edge lists, longest first (a name is read as the first one that matches)
PARTICLES = sorted(["mu-", "mu+", "ta-", "ta+", "ve~", "vm~", "vt~", "e-", "e+", "w+", "w-", "d~", "u~", "s~", "c~",
                    "b~", "t~", "ve", "vm", "vt", "d", "u", "s", "c", "b", "t", "g", "a", "z", "h"],
                   key=len, reverse=True)
_NAME = "(?:" + "|".join(re.escape(n) for n in PARTICLES) + ")"
TOKEN = re.compile(rf"(?P<leg>(?P<lname>{_NAME})\(\d+\))|(?P<vtx>V(?P<vid>\d+))|(?P<prop>~(?P<pname>{_NAME})~)|-|(?P<sp> +)")
QUARKS = {"d", "u", "s", "c", "b", "t"}
# the groups of the seen processes: their initial state (key, name)
INITIAL_STATES = [("qqbar", r"$q\bar q$"), ("qqbar'", r"$q\bar q'$"), ("qq", r"$qq$, $\bar q\bar q$"),
                  ("qg", r"$qg$, $\bar qg$"), ("gg", r"$gg$")]
WIDTH = 0.20                                                   # grids: bin width [decades] in both columns
EXTRA_TOP = 0.26                                               # grids: room for the class header [in]
FS, PFS = 9.0, 4.8                                             # rows: text; process names (up to 72 per row) [pt]
W, LEFT, RIGHT, HEAD, FOOT = 5.906, 0.62, 0.06, 0.55, 0.45     # rows [in]
DECADE = 0.28                                                  # rows: height of a decade [in]
MARKER_SCALE = 0.8
HALF_HEIGHT = {"D": 0.5 * np.sqrt(2)}                          # marker half height / marker size (D: a rotated square)
BAR_LW, BAR_ALPHA = 1.6, 0.4                                   # seed-range bars


@dataclass(frozen=True)
class Arm:
    """A run as the rows draw it: legend label, colour, with the pID embedding (filled marker, else open), marker and
    its size at full scale."""
    label: str
    color: str
    pid: bool
    marker: tuple[str, float]


def amplitudes_root(arg: str | None) -> Path:
    """The amplitude data folder (holds processes/<process>/): the --amplitudes argument, else $JETLLM_AMPLITUDES."""
    root = arg or os.environ.get("JETLLM_AMPLITUDES")
    if not root:
        raise SystemExit("give the amplitude data folder with --amplitudes or set JETLLM_AMPLITUDES")
    if not (Path(root) / "processes").is_dir():
        raise SystemExit(f"{root}/processes does not exist")
    return Path(root)


def vertices(edge_list: str) -> dict[int, list[str]]:
    """The particles at each vertex of a diagram: its external legs and the propagators that join it. An edge list is
    chains separated by spaces; a chain is groups joined by propagators "~<name>~", each group one vertex "V<k>" with
    its external legs "<name>(<leg>)"; a propagator joins the vertices of the groups on its two sides (an edge that two
    chains list counts once)."""
    s = edge_list.strip()
    chains, pos = [[[]]], 0                                    # chains -> groups -> tokens
    while pos < len(s):
        m = TOKEN.match(s, pos)
        if not m:
            raise ValueError(f"cannot read the edge list at {pos}: {s!r}")
        pos = m.end()
        if m["sp"]:
            chains.append([[]])
        elif m["prop"]:
            chains[-1][-1].append(("prop", m["pname"]))
            chains[-1].append([])
        elif m["leg"]:
            chains[-1][-1].append(("leg", m["lname"]))
        elif m["vtx"]:
            chains[-1][-1].append(("vtx", int(m["vid"])))
    parts, edges = {}, set()
    for groups in chains:
        prev, pending = None, None
        for g in groups:
            vids = [x for kind, x in g if kind == "vtx"]
            if len(vids) != 1:
                raise ValueError(f"a group with {len(vids)} vertices: {s!r}")
            v = vids[0]
            parts.setdefault(v, []).extend(x for kind, x in g if kind == "leg")
            if pending is not None:
                edge = (min(prev, v), max(prev, v), pending)
                if edge not in edges:
                    edges.add(edge)
                    parts[prev].append(pending)
                    parts[v].append(pending)
                pending = None
            props = [x for kind, x in g if kind == "prop"]
            if props:
                pending = props[-1]
            prev = v
    return parts


def coupling_orders(parts: dict[int, list[str]]) -> tuple[int, int]:
    """(QCD, QED) order of a diagram: a vertex with a gluon counts one g_s (two for the four-gluon vertex), every other
    vertex one e (two for a four-particle vertex)."""
    qcd = qed = 0
    for p in parts.values():
        if "g" in p:
            qcd += 2 if len(p) == 4 and set(p) == {"g"} else 1
        else:
            qed += 2 if len(p) == 4 else 1
    return qcd, qed


def channel(edge_list: str) -> str:
    """The channel of a 2 -> 2 diagram: "s", "t" or "u" from the two legs at V0, "contact" without a second vertex."""
    if "V1" not in edge_list:
        return "contact"
    legs = [int(i) for i in re.findall(r"\((\d+)\)", edge_list)]
    return LEG_PAIR[frozenset(legs[:2])]


def process_class(channels) -> str:
    c = set(channels)
    if not c:
        raise ValueError("no diagrams")
    if "contact" in c:
        return "with contact"
    if c == {"s"}:
        return "s only"
    if c <= {"t", "u"}:
        return "t/u only"
    return "s + t/u"


def classify(amplitudes: Path) -> dict[str, tuple[str, str]]:
    """{process: (class of the target's diagrams, class of all diagrams)} for every 2 -> 2 process."""
    out = {}
    for d in sorted(p for p in (amplitudes / "processes").iterdir() if p.is_dir()):
        if json.load(open(d / "metadata.json"))["amplitude_data"]["n_part"] != 4:
            continue
        lists = [f.read_text().strip() for f in sorted((d / "diagrams/edgelists").glob("diagram_*.txt"))]
        if not lists:
            raise ValueError(f"{d.name}: no diagram edge lists")
        weight = [qcd + 2 * qed for qcd, qed in (coupling_orders(vertices(e)) for e in lists)]
        kept = [channel(e) for e, w in zip(lists, weight) if w == min(weight)]
        out[d.name] = (process_class(kept), process_class(channel(e) for e in lists))
    return out


def initial_state(incoming: list[str]) -> str:
    a, b = incoming
    if not {a.rstrip("~"), b.rstrip("~")} <= QUARKS | {"g"}:
        raise ValueError(f"incoming {a} {b}: not quarks or gluons")
    if a == "g" and b == "g":
        return "gg"
    if "g" in (a, b):
        return "qg"
    if a.endswith("~") == b.endswith("~"):
        return "qq"
    return "qqbar" if a.rstrip("~") == b.rstrip("~") else "qqbar'"


# ---- the grids
def grid_values(metrics: dict, classes: dict, held: set) -> dict:
    """(encoding, with pID emb.) -> per seed {"<class>|seen" / "<class>|held": MSE per process}."""
    out = {}
    for (enc, pid, _), pp in metrics.items():
        out.setdefault((enc, pid), []).append({
            f"{c}|{part}": np.array([pp[f]["rmse"] for f in classes if classes[f] == c
                                     and (f in held) == (part == "held")]) ** 2
            for c, _, _ in CLASSES for part in ("seen", "held")})
    return out


def grid(values: dict, cls: str, title: str):
    """The processes of one class in the layout of distributions/mse_grid (its x range): seen / held-out columns under
    the class as a header; the numbers with 4 decimals."""
    cfg = DISTRIBUTIONS["mse_grid"]
    xlim = (np.log10(cfg["xlim"][0]), np.log10(cfg["xlim"][1]))
    ticks, labels = np.log10(cfg["ticks"]), [f"${t:g}$" for t in cfg["ticks"]]
    minor = [np.log10(m * 10.0 ** e) for e in range(-3, 4) for m in range(2, 10)
             if xlim[0] < np.log10(m * 10.0 ** e) < xlim[1]]
    n = {part: values["species", True][0][f"{cls}|{part}"].size for part in ("seen", "held")}
    if not all(n.values()):
        raise ValueError(f"{cls}: no processes in a column {n}")
    columns = [(f"{cls}|seen", f"seen ({n['seen']})"), (f"{cls}|held", f"held-out ({n['held']})")]
    fig, axes = fig5_grid([label.replace(" (", "\n(") for _, label, _ in ENCODINGS], [t for _, t in columns],
                          cfg["xlabel"], extra_top=EXTRA_TOP)
    fig5_finish(fig, axes, top_in=0.42 + EXTRA_TOP)            # the final geometry first: the numbers are placed in it
    fig5_headers(fig, axes, [(title, 0, 1)])
    edges = np.arange(xlim[0], xlim[1] + WIDTH / 2, WIDTH)
    for i, (enc, label, color) in enumerate(ENCODINGS):
        for j, (bucket, _) in enumerate(columns):
            hists, pooled = [], []
            for pid, col, fill, lw in ((False, GREY, 0.18, 1.1), (True, color, 0.30, 1.3)):
                if enc == "species" and not pid:
                    continue
                dens, meds = [], []
                for sv in values[enc, pid]:
                    v = sv[bucket]
                    x = np.clip(np.log10(v), edges[0], edges[-1] - 1e-9)     # outside the axis: first / last bin
                    dens.append(np.histogram(x, bins=edges)[0] / (v.size * WIDTH))
                    meds.append(float(np.median(v)))
                    pooled.append(np.log10(v))
                hists.append((dens, meds, col, fill, lw))
            fig5_panel(axes[i, j], edges, hists, xlim, ticks, labels, minor, T=np.log10,
                       values_axis=np.concatenate(pooled), digits=4)
            print(f"  {title}, {label} / {bucket.split('|')[1]}: median " + ", ".join(
                f"{'with' if h[2] != GREY else 'without'} "
                + (f"{np.mean(h[1]):.4g} +- {np.std(h[1], ddof=1):.2g} ({len(h[1])} seeds)" if len(h[1]) > 1
                   else f"{h[1][0]:.4g}") for h in hists))
    return fig


# ---- the rows
def marker_style(arm: Arm) -> tuple[str, float, dict]:
    m, size = arm.marker
    return m, size * MARKER_SCALE, (dict(color=arm.color, mec="white", mew=0.25 * MARKER_SCALE) if arm.pid else
                                    dict(mfc="none", mec=arm.color, mew=0.7 * MARKER_SCALE))


def table_legend(ax, columns: list) -> tuple:
    """The legend as a table across the top of ax: columns = [(header, arm without pID emb. or None, arm with or
    None)], each cell the arm's marker under its header; the row labels on the left, the title "seed 0" above them; a
    light rounded frame around it. Returns the frame's box in axes fractions (x0, y0, x1, y1)."""
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ab = ax.get_window_extent()
    pt = fig.dpi / 72.0                                        # pixels per point
    inset, line, mw = 4 * pt, 1.45 * FS * pt, 7 * pt           # [px]; mw: a marker's slot
    frac = lambda x, y: (x / ab.width, y / ab.height)          # noqa: E731  pixels from the axes' corner -> fractions
    mk = lambda s, **kw: ax.text(0, 0, s, transform=ax.transAxes, fontsize=FS, zorder=7, **kw)   # noqa: E731
    wid = lambda a: a.get_window_extent(r).width               # noqa: E731
    title = mk("seed 0", ha="left", va="center")
    heads = [mk(h, ha="center", va="bottom", multialignment="center") for h, _, _ in columns]
    labels = [mk(s, ha="left", va="center") for s in ("without pID emb.", "with pID emb.")]
    fig.canvas.draw()
    w0 = max(wid(a) for a in labels)
    wc = [max(wid(h), mw) for h in heads]
    step = (ab.width - 2 * inset - w0 - sum(wc)) / len(columns)   # the spare width, spread between the columns
    if step <= 4 * pt:
        raise RuntimeError("legend table wider than the axes")
    y = ab.height - inset - 0.5 * line                         # the title line's centre
    title.set_position(frac(inset, y))
    head_bottom = y - 0.5 * line - max(h.get_window_extent(r).height for h in heads) - 1 * pt
    marks = []
    for j, (h, (_, without, with_)) in enumerate(zip(heads, columns)):
        cx = inset + w0 + step / 2 + sum(wc[:j]) + j * step + wc[j] / 2
        h.set_position(frac(cx, head_bottom))
        for i, arm in enumerate((without, with_)):
            yi = head_bottom - (i + 0.55) * line
            labels[i].set_position(frac(inset, yi))
            if arm is not None:
                m, size, style = marker_style(arm)
                marks += ax.plot(*frac(cx, yi), m, ms=size, transform=ax.transAxes, clip_on=False, zorder=7, **style)
    # the frame: the legend frame's colours, line width, corner radius (0.2 x font size) and padding, in axes fractions
    fig.canvas.draw()
    bbs = [a.get_window_extent(r) for a in [title, *heads, *labels, *marks]]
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
    return fx0 / ab.width, fy0 / ab.height, fx1 / ab.width, fy1 / ab.height


def arm_legend(ax, arms_drawn: list, bars: dict) -> tuple:
    """The legend of a figure with few arms: one entry per arm (its marker; an arm with bars: the marker on a vertical
    bar), one column, top left, in a light rounded frame. Returns its box in axes fractions."""
    handles = []
    for arm in arms_drawn:
        m, size, style = marker_style(arm)
        mark = Line2D([], [], marker=m, ms=size, ls="none", **style)
        handles.append((Line2D([], [], marker="|", ms=2.2 * size, mew=BAR_LW, ls="none", color=arm.color,
                               alpha=BAR_ALPHA), mark) if arm in bars else mark)
    leg = ax.legend(handles, [a.label for a in arms_drawn], loc="upper left", ncol=1, fontsize=FS, title_fontsize=FS,
                    frameon=True, fancybox=True, framealpha=0.1, borderaxespad=0.4,
                    handler_map={tuple: HandlerTuple(ndivide=None)})
    leg._legend_box.align = "left"
    leg.set_zorder(7)
    ax.figure.canvas.draw()
    bb = leg.get_window_extent().transformed(ax.transAxes.inverted())
    return bb.x0, bb.y0, bb.x1, bb.y1


def draw_rows(rows: list, arms_drawn: list, vals: dict, marks: set, notes: dict, lo: float, tops: list,
              table: list | None = None, offsets: dict | None = None, links: tuple = (), bars: dict | None = None):
    """rows: [(header, [(group name, [process, ...], dark line before it), ...])], top to bottom; every row from lo to
    its top, DECADE inches per decade; per process the arms side by side in its slot (offsets: fixed places); links:
    [(arm a, arm b)] joined per process by a thin line in a's colour, marker edge to marker edge (none where the two
    touch); bars: {arm: {process: (low, high)}} a light vertical bar behind the arm's marker. The legend: the table
    (table: its columns) or one entry per arm. Returns (figure, points of the top row in the legend or within 5 pt
    under it)."""
    bars = bars or {}
    cat = catalog()
    axh = [DECADE * np.log10(t / lo) for t in tops]
    H = sum(HEAD + a + FOOT for a in axh)
    fig = plt.figure(figsize=(W, H))
    dodge = min(0.13, 0.9 / len(arms_drawn))
    axes, pts_top = [], []
    for r, ((header, groups), top) in enumerate(zip(rows, tops)):
        order = [f for _, fs, _ in groups for f in fs]
        x = np.arange(len(order))
        ax = fig.add_axes([LEFT / W, (H - sum(HEAD + a + FOOT for a in axh[:r + 1]) + FOOT) / H, (W - LEFT - RIGHT) / W,
                           axh[r] / H])
        axes.append(ax)
        for k, arm in enumerate(arms_drawn):
            m, size, style = marker_style(arm)
            xs = x + (offsets[arm] if offsets else (k - (len(arms_drawn) - 1) / 2) * dodge)
            ys = np.array([vals[arm][f] for f in order])
            ax.plot(xs, ys, m, ms=size, zorder=4 if arm.pid else 3, **style)
            if r == 0:
                pts_top.append((xs, ys))
        for arm, rng in bars.items():                          # behind the links and the markers
            b0, b1 = np.array([rng[f][0] for f in order]), np.array([rng[f][1] for f in order])
            if b0.min() < lo or b1.max() > top:
                raise ValueError(f"{arm.label}: a bar leaves row {r} ({b0.min():.3g} .. {b1.max():.3g} outside "
                                 f"{lo:.3g} .. {top:.3g})")
            xb = x + (offsets[arm] if offsets else 0.0)
            ax.vlines(xb, b0, b1, color=arm.color, lw=BAR_LW, alpha=BAR_ALPHA, zorder=1.5)
            if r == 0:
                pts_top += [(xb, b0), (xb, b1)]
        for a, b in links:
            m, size, style = marker_style(a)
            r_dec = (HALF_HEIGHT[m] * size + style.get("mew", 0) / 2) / (72 * DECADE)   # marker half height [decades]
            ya, yb = np.array([vals[a][f] for f in order]), np.array([vals[b][f] for f in order])
            y0, y1 = np.minimum(ya, yb), np.maximum(ya, yb)
            gap = np.log10(y1 / y0) > 2 * r_dec
            ax.vlines((x + offsets[a])[gap], y0[gap] * 10 ** r_dec, y1[gap] / 10 ** r_dec, color=a.color, lw=0.6,
                      zorder=2)
        ax.set_xlim(-0.7, len(order) - 0.3)
        ax.set_yscale("log")
        ax.set_ylim(lo, top)
        ticks = [10.0 ** k for k in range(int(np.ceil(np.log10(lo))), int(np.floor(np.log10(top))) + 1)]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.set_yticklabels([log_tick_label(t) for t in ticks])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylabel(rf"MSE$({LOG_M2})$", fontsize=FS)
        # names as large as their slots allow: 4.8 pt for up to 72 processes in a row, smaller for a fuller row
        span = len(order) + 0.4
        pfs = PFS if span <= 72.4 + 1e-9 else PFS * 72.4 / span
        ax.set_xticks(x)
        ax.set_xticklabels([latex_process(cat[f]) + ("*" if f in marks else "") + notes.get(f, "") for f in order],
                           rotation=90, fontsize=pfs)
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        overview_ticks(ax, fs=FS)
        fig.canvas.draw()
        axbb = ax.get_window_extent()
        dx = span / axbb.width                                 # data units per pixel
        gap = 4 / 72 * fig.dpi                                 # 4 pt between neighbouring names
        placed, level_max, a = {}, 0, 0
        for g, (name, fs, dark) in enumerate(groups):          # a group name that would touch its left neighbour
            b = a + len(fs)                                    # goes one line up
            if g:
                ax.axvline(a - 0.5, color="0.2" if dark else "0.55", lw=1.2 if dark else 0.6, zorder=1)
            for level in range(3):
                t = ax.text((a + b - 1) / 2, 1 + (0.05 + 0.17 * level) / axh[r], name, ha="center", va="bottom",
                            fontsize=FS, transform=ax.get_xaxis_transform())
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
                raise RuntimeError(f"no free line above the axes for {name}")
            a = b
        ax.text((len(order) - 1) / 2, 1 + (0.09 + 0.17 * (level_max + 1)) / axh[r], header, ha="center", va="bottom",
                fontsize=FS, transform=ax.get_xaxis_transform())
    box = table_legend(axes[0], table) if table else arm_legend(axes[0], arms_drawn, bars)
    ax0 = axes[0]
    tf = lambda xs, v: ax0.transAxes.inverted().transform(ax0.transData.transform(np.column_stack([xs, v])))  # noqa: E731
    clear = 5 / (axh[0] * 72)                                  # 5 pt of free space under the legend
    covered = sum(int(np.sum((q[:, 0] > box[0]) & (q[:, 0] < box[2]) & (q[:, 1] > box[1] - clear)
                             & (q[:, 1] < box[3]))) for q in (tf(px, v) for px, v in pts_top))
    fig.canvas.draw()
    for upper, lower in zip(axes[:-1], axes[1:]):              # a row's process names end above the next row's texts
        low = min(t.get_window_extent().y0 for t in upper.get_xticklabels())
        high = max(t.get_window_extent().y1 for t in lower.texts)
        if low <= high + 2:
            raise RuntimeError(f"process names of a row reach the next row's group names ({low:.0f} vs {high:.0f} px)")
    check_layout(fig, axes, "channels")
    return fig, covered


def per_process_mse(rows: list, arms_drawn: list, vals: dict, marks: set, notes: dict, table: list):
    """Every row from 0.2 decades under the smallest value to 0.3 decades over the largest; the top row's headroom
    grows in half decades from one decade until the table covers no point. Returns (figure, lo, tops)."""
    flat = [vals[arm][f] for arm in arms_drawn for _, groups in rows for _, fs, _ in groups for f in fs]
    lo = 10 ** (np.log10(min(flat)) - 0.2)
    top = 10 ** (np.log10(max(flat)) + 0.3)
    for headroom in np.arange(1.0, 6.01, 0.5):
        tops = [top * (10 ** headroom if r == 0 else 1) for r in range(len(rows))]
        fig, covered = draw_rows(rows, arms_drawn, vals, marks, notes, lo, tops, table=table)
        print(f"  per_process_mse: top-row headroom {headroom:.1f} decades (y {lo:.3g} .. {tops[0]:.3g}; rows end at "
              + ", ".join(f"{t:.3g}" for t in tops[1:]) + f"); points under the table: {covered}")
        if not covered:
            return fig, lo, tops
        plt.close(fig)
    raise RuntimeError("the legend table covers points at every headroom")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--runs", default=None, help="folder of the runs, <experiment>/<run> (default: $JETLLM_RUNS)")
    p.add_argument("--amplitudes", default=None,
                   help="amplitude data folder, holds processes/<process>/ (default: $JETLLM_AMPLITUDES)")
    p.add_argument("--output-base", default="plots/amplitude", help="output folder (default: plots/amplitude)")
    args = p.parse_args()
    runs, amplitudes, out = runs_root(args.runs), amplitudes_root(args.amplitudes), Path(args.output_base)
    use_style()
    both = classify(amplitudes)
    classes = {f: kept for f, (kept, _) in both.items() if kept in {c for c, _, _ in CLASSES}}
    marks = {f for f in classes if both[f][0] != both[f][1]}
    held, kind, _ = held_out_kinds()
    metrics = {(enc, pid, s): load_per_process(runs, run_name(enc, pid, s)) for enc, pid in arms()
               for s in seeds(enc, pid)}
    for (enc, pid, s), pp in metrics.items():
        if not set(classes) <= set(pp):
            raise ValueError(f"{run_name(enc, pid, s)}: no test results for 2 -> 2 processes "
                             f"{sorted(set(classes) - set(pp))[:3]} ...")
    print(f"  2 -> 2 processes: {len(both)}; drawn: " + ", ".join(
        f"{title} {sum(c == cls and f not in held for f, c in classes.items())} seen, "
        f"{sum(c == cls and f in held for f, c in classes.items())} held-out" for cls, title, _ in CLASSES)
        + f"; asterisk: {', '.join(sorted(marks))}")

    values = grid_values(metrics, classes, held)
    for cls, title, suffix in CLASSES:
        save_full(grid(values, cls, title), out, f"channels/mse_grid_channels_{suffix}")

    # per_process_mse: every run of the per-process figures but the label-only one-hot control, seed 0
    arm_of = {(enc, pid): Arm(run_label(enc, pid), COLOR[enc], pid, MARKER[enc]) for enc, pid in arms()
              if not (enc == "onehot" and not pid)}
    vals = {arm: {f: metrics[enc, pid, 0][f]["rmse"] ** 2 for f in classes} for (enc, pid), arm in arm_of.items()}
    drawn = list(arm_of.values())
    best_first = lambda f: np.mean([np.log10(vals[arm][f]) for arm in drawn])      # noqa: E731
    cat = catalog()
    rows = []
    for cls, title, _ in CLASSES:
        seen = [f for f, c in classes.items() if c == cls and f not in held]
        held_out = sorted([f for f, c in classes.items() if c == cls and f in held], key=best_first)
        groups = [(name, sorted([f for f in seen if initial_state(cat[f]["incoming"]) == key], key=best_first), False)
                  for key, name in INITIAL_STATES] + [("held-out", held_out, True)]
        rows.append((f"{title}: {len(seen)} seen, {len(held_out)} held-out", [g for g in groups if g[1]]))
    notes = {f: " (extrap.)" for f in classes if kind.get(f) == "extrapolation"}
    table = [(label.replace(" (", "\n("), arm_of.get((enc, False)), arm_of.get((enc, True)))
             for enc, label, _ in ENCODINGS]
    fig, lo, tops = per_process_mse(rows, drawn, vals, marks, notes, table)
    save(fig, out, "channels/per_process_mse")

    # per_process_mse_edge: the baseline and edge-list without / with the pID embedding on the axes of per_process_mse;
    # edge-list without it as the geometric mean of its seeds (the axis is logarithmic) with the seed range as a bar
    base = Arm("pID emb. only (baseline, seed 0)", COLOR["species"], True, MARKER["species"])
    edge = Arm("edge-list (geometric mean of seeds 0-2, bar = range)", COLOR["edge"], False, MARKER["edge"])
    edge_pid = Arm("edge-list + pID emb. (seed 0)", COLOR["edge"], True, MARKER["edge"])
    logs = {f: np.log10([metrics["edge", False, s][f]["rmse"] ** 2 for s in seeds("edge", False)]) for f in classes}
    vals_edge = {base: vals[arm_of["species", True]], edge: {f: 10 ** logs[f].mean() for f in classes},
                 edge_pid: vals[arm_of["edge", True]]}
    bars = {edge: {f: (10 ** logs[f].min(), 10 ** logs[f].max()) for f in classes}}
    fig, covered = draw_rows(rows, [base, edge, edge_pid], vals_edge, marks, notes, lo, tops,
                             offsets={base: -0.15, edge: 0.15, edge_pid: 0.15}, links=((edge, edge_pid),), bars=bars)
    if covered:
        raise RuntimeError(f"per_process_mse_edge: the legend covers {covered} points at the axes of per_process_mse")
    for (header, groups), (cls, _, _) in zip(rows, CLASSES):
        fs = [f for _, g, _ in groups for f in g]
        d = np.log10([vals_edge[edge_pid][f] / vals_edge[edge][f] for f in fs])
        inside = sum(bars[edge][f][0] <= vals_edge[edge_pid][f] <= bars[edge][f][1] for f in fs)
        print(f"  per_process_mse_edge {cls}: edge-list + pID emb. (seed 0) below the geometric mean of edge-list "
              f"seeds 0-2 for {np.sum(d < 0)} of {len(fs)} processes (median log10 ratio {np.median(d):+.3f}), inside "
              f"the seed range for {inside}")
    save(fig, out, "channels/per_process_mse_edge")


if __name__ == "__main__":
    main()
