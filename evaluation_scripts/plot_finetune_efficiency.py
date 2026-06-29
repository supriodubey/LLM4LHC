#!/usr/bin/env python
"""Assemble data-efficiency curves (classifier AUC vs #training events) from the
finetune / baseline runs.

Each grid point is a SEPARATE run (no internal grid loop): launch one run per
(variant, process, n_train) from the finetune configs, naming each run dir
``finetune_<variant>_<proc>`` (variant matches the shipped finetune config:
qwen2_onehot / qwen2_in_out / qwen2_in_interm_out / qwen2_edge_list / qwen3_image).
This script globs those run dirs, reads each run's saved config + classifier AUC
+ actual train size, groups by (variant, process, arm), aggregates runs (mean ±
std, ddof=1), and plots one line per arm.

Per-run inputs (all already written by a normal eval):
  * ``config_0.yaml``                         — arm / variant / process / n_train
  * ``classifier_results/classifier_<proc>.pt`` — ``d["results"]["auc"]``
  * ``logs/processes/<proc>.log``             — the actual train size (handles
                                                ``n_train=-1`` = full pool)

Usage:
  python evaluation_scripts/plot_finetune_efficiency.py \
      --runs-root "$JETLLM_RUNS" \
      --campaign 'finetune_*' \
      --out ./plots/finetune_efficiency.pdf
"""
from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np
import torch
import yaml
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch, Rectangle
from matplotlib.legend_handler import HandlerTuple

# Paper style (kept in sync with evaluation_scripts/plot_encoding_comparison.py).
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",   # Computer Modern math, matching Fig 6 (the process label is all-math)
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})
# Plot standard: one uniform on-page font (~9 pt, slightly below the 10.5 pt
# caption). Inserted at 0.5*\linewidth (L = 5.906 in) from a 7.4 in canvas, so
# the source size is T*W/(f*L) = 9*7.4/(0.5*5.906) ~ 22.55 pt.
FT_FONT = round(9.0 * 7.4 / (0.5 * 5.906), 2)   # ~22.55

# Arm resolution + display order / labels (legend entries identify the series).
ARM_ORDER = ["finetune", "scratch_llm", "scratch_rand"]
ARM_LABEL = {
    "finetune": "finetune",
    "scratch_llm": "scratch (llm-init)",
    "scratch_rand": "scratch (random)",
}
_TRAIN_RE = re.compile(r"train=([\d,]+),\s+val=([\d,]+)")  # "...train=10,000, val=3,333"; x-axis = train+val
# Pretrained process-encoding runs (for zero-shot AUC); run-output root from the environment.
RUNS_ROOT = os.environ.get(
    "JETLLM_RUNS", os.path.join(os.environ.get("JETLLM_ROOT", "."), "runs")
)

# Paper figure style for the encoding variants — Okabe-Ito palette + Sec.4
# lowercase labels, kept in sync with evaluation_scripts/plot_encoding_comparison.py.
# Keys match the shipped finetune config names (qwen2_<encoding> / qwen3_image).
VARIANT_STYLE = {
    "qwen2_onehot":        ("#0072B2", "one-hot"),        # blue
    "qwen2_in_out":        ("#CC79A7", "in-out"),         # pink
    "qwen2_in_interm_out": ("#D55E00", "in-interm-out"),  # orange
    "qwen2_edge_list":     ("#009E73", "edge-list"),      # green
    "qwen3_image":         ("#6A3D9A", "image"),          # deep violet
    # Long-training variants — edge-list / in-interm-out finetuned from a
    # longer-pretrained checkpoint (the long-training-limit study); same labels
    # and colours as the base encodings. The long figure shows ONLY these.
    "qwen2_in_interm_out_long": ("#D55E00", "in-interm-out"),  # orange
    "qwen2_edge_list_long":     ("#009E73", "edge-list"),      # green
}
VARIANT_ORDER = ["qwen2_onehot", "qwen2_in_out", "qwen2_in_interm_out", "qwen2_edge_list", "qwen3_image"]
# Variant set for the analogous long-training figure: the long-pretrained runs ONLY.
LONG_ORDER = ["qwen2_in_interm_out_long", "qwen2_edge_list_long"]
BASELINE_COLOR = "0.5"          # grey — the single from-scratch reference
BASELINE_LABEL = "scratch"      # paper prose: "trained from scratch" / "from-scratch baseline"
PROC_ORDER = ["gg_ttxh", "gg_btxwp"]
# Process label drawn on each (separate, per-process) plot.
PROC_LABEL = {
    "gg_ttxh":  r"$gg \to t\bar{t}H$",
    "gg_btxwp": r"$gg \to b\bar{t}W^+$",
    # Multi-particle decay chains (physical process, not the folder name).
    "uux_wpwm_emu":   r"$u\bar{u} \to W^+W^- \to e^+\nu_e\,\mu^-\bar{\nu}_\mu$",
    "gg_ttx_semilep": r"$gg \to t\bar{t} \to b\,e^+\nu_e\,\bar{b}\,d\bar{u}$",
}
# Per-process legend placement + process-label position overrides (default
# unlisted = matplotlib "best" legend, bottom-left label). gg_ttx_semilep: the
# grey "scratch" curve stays high across the whole top, so we SWAP the two —
# legend into the empty bottom-left (curves are high there), process label into
# the top-right corner the grey curve vacates after its plunge.
LEGEND_LOC = {
    "gg_ttx_semilep": "lower left",
}
# Optional bbox_to_anchor (axes fraction) for the loc above. ttx: nudge the
# lower-left legend down a touch so the flattened colored curves clear its top.
LEGEND_BBOX = {
    "gg_ttx_semilep": (0.0, -0.06),
}
PROC_LABEL_POS = {   # (x, y, ha, va) in axes fraction; default = bottom-left
    "gg_ttx_semilep": (0.97, 0.97, "right", "top"),
}
# Borrow another process's y-axis span (floor/limits/ticks) so two panels share an
# identical y-axis. ttx matches WW so the side-by-side panels line up.
Y_MATCH = {
    "gg_ttx_semilep": "uux_wpwm_emu",
}


def _yspan(series, zs_series):
    """(gmax, gmin, means_min) over the finetune curves (mean ± std) AND the
    zero-shot points — the raw AUC span the y-axis must cover."""
    means_min = min(float(m.min()) for *_, m, _, _ in series)
    his = [float(m.max()) for *_, m, _, _ in series] + [zm + zs for _, zm, zs, _ in zs_series]
    los = [float((m - s).min()) for *_, m, s, _ in series] + [zm - zs for _, zm, zs, _ in zs_series]
    return max(his), min(los), means_min


def _nice_yticks(lo, hi, fwd, target=6):
    """Round AUC tick values within [lo, hi], thinned to ~`target` ticks by their
    spacing on the (nonlinear) transformed axis `fwd`, so they read cleanly
    (0.50, 0.55, 0.60, ...) without crowding near the magnified 0.5 floor."""
    cands = [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.58, 0.60, 0.62, 0.65,
             0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]
    cands = [c for c in cands if lo - 1e-9 <= c <= hi + 0.02]
    if len(cands) < 2:
        return cands
    min_gap = (fwd(cands[-1]) - fwd(cands[0])) / target
    kept = [cands[0]]
    for c in cands[1:]:
        if fwd(c) - fwd(kept[-1]) >= min_gap:
            kept.append(c)
    return kept


def _draw_shortlong_legend(ax, scratch, pretrain, *, top, x0, dy, gap, ln, pad,
                           fontsize):
    """Manual legend for the short/long figure, analogous to the resonance plot:
    a 'scratch' row, a small gap, a 'pretraining:' sub-header at the line column,
    then the short/long rows. Each entry is ``(color, label, has_band)``;
    ``has_band`` overlays a faint thick line (the ±std band) under the line+marker
    to match the curve, so multi-run arms (scratch, short) show their uncertainty
    while the single-run long does not. ``scratch`` = one entry, ``pretrain`` = list."""
    tx = x0 + ln + pad

    bh = dy * 0.62                       # band swatch height (axes frac), ~ the row height
    def row(y, color, label, has_band):
        if has_band:                     # ±std band: filled swatch like the Fig-9 legend
            ax.add_patch(Rectangle((x0, y - bh / 2), ln, bh, transform=ax.transAxes,
                                    facecolor=color, alpha=0.22, edgecolor="none",
                                    clip_on=False, zorder=2))
        ax.plot([x0, x0 + ln], [y, y], color=color, lw=1.8, zorder=3,
                transform=ax.transAxes, clip_on=False, solid_capstyle="round")
        ax.plot([x0 + ln / 2], [y], color=color, marker="o", markersize=5, zorder=3,
                transform=ax.transAxes, clip_on=False)
        ax.text(tx, y, label, transform=ax.transAxes, va="center", ha="left",
                fontsize=fontsize)

    row(top, *scratch)
    ax.text(x0, top - dy - gap, "pretraining:", transform=ax.transAxes,
            va="center", ha="left", fontsize=fontsize)
    for i, entry in enumerate(pretrain):
        row(top - (i + 2) * dy - gap, *entry)


def _get(d, *path, default=None):
    for k in path:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            return default
        d = d[k]
    return d


def arm_of(cfg) -> str:
    if _get(cfg, "finetune", "pretrained_ckpt"):
        return "finetune"
    return "scratch_rand" if _get(cfg, "model", "model_config", "from_scratch",
                                  default=False) else "scratch_llm"


def variant_of(run_dir: str) -> str:
    """Variant from the experiment dir name ``finetune_<variant>_<proc>``.

    Authoritative — distinguishes ``in_out`` from ``in_interm_out`` and isolates
    the ``*_long`` (long-pretrained) runs, which the saved config cannot: in-out
    and in-interm-out share ``use_usr_prompt``/``use_image_input``/
    ``use_diagram_text``, and a long-pretrained finetune is config-identical to its
    base variant. Returns ``baseline`` for the from-scratch baseline dirs
    (``finetune_baseline_<proc>``)."""
    exp = os.path.basename(os.path.dirname(run_dir))
    # proc group matches the held-out procs (gg_* and the multi-particle decay
    # chains uux_wpwm_emu, gg_ttx_semilep) — anchored on the known proc prefixes.
    m = re.match(r"finetune_(.+?)_((?:gg|uux)_\w+)$", exp)
    return m.group(1) if m else exp.replace("finetune_", "")


def actual_train_size(run_dir: str, proc: str, requested) -> int | None:
    """Parse the real train size from the per-process log (authoritative; resolves
    n_train=-1 'full' to the real pool size). Falls back to ``requested``."""
    log = os.path.join(run_dir, "logs", "processes", f"{proc}.log")
    if os.path.isfile(log):
        with open(log) as f:
            for line in f:
                m = _TRAIN_RE.search(line)
                if m:   # dataset size = train + val (what we plot on x)
                    return (int(m.group(1).replace(",", ""))
                            + int(m.group(2).replace(",", "")))
    if isinstance(requested, int) and requested > 0:
        return int(round(requested * 4 / 3))   # +val (val/train = 0.2/0.6)
    return None


def _encoding_run_dir(variant):
    """Pretrained process-encoding run dir for a finetune variant (its zero-shot
    AUC). The variant matches the shipped finetune config (e.g. ``qwen2_edge_list``),
    so the encoding run is ``encoding_<variant>`` (long variants use their base)."""
    base = variant[:-5] if variant.endswith("_long") else variant
    return f"encoding_{base}"


def zeroshot_auc(variant, proc, zeroshot_root=None):
    """(mean, std) zero-shot AUC of the pretrained process-encoding run on a
    held-out process, over its runs — i.e. the no-finetune starting point. None if
    not evaluated.

    ``zeroshot_root`` set => read the dedicated ``zeroshot_<variant>_<proc>/r*/``
    eval dirs (the pretrained runs predate processes added later, so they carry no
    classifier for them); otherwise read the pretrained runs' own
    ``classifier_results``."""
    aucs = []
    if zeroshot_root:
        pattern = os.path.join(zeroshot_root, f"zeroshot_{variant}_{proc}", "r*")
    else:
        pattern = os.path.join(RUNS_ROOT, _encoding_run_dir(variant), "LLM_*")
    for d in glob.glob(pattern):
        f = os.path.join(d, "classifier_results", f"classifier_{proc}.pt")
        if os.path.isfile(f):
            try:
                aucs.append(float(torch.load(f, map_location="cpu",
                                             weights_only=False)["results"]["auc"]))
            except Exception:
                pass
    if not aucs:
        return None
    return float(np.mean(aucs)), float(np.std(aucs, ddof=1) if len(aucs) > 1 else 0.0)


def read_run(run_dir: str):
    cfg_path = os.path.join(run_dir, "config_0.yaml")
    if not os.path.isfile(cfg_path):
        return None
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    procs = _get(cfg, "data", "processes", default=[]) or []
    if not procs:
        return None
    proc = procs[0]
    auc_path = os.path.join(run_dir, "classifier_results", f"classifier_{proc}.pt")
    if not os.path.isfile(auc_path):
        return None  # run not yet evaluated — skip silently
    d = torch.load(auc_path, map_location="cpu", weights_only=False)
    auc = _get(d, "results", "auc")
    if auc is None:
        return None
    n = actual_train_size(run_dir, proc, _get(cfg, "data", "n_train"))
    if n is None:
        return None
    return dict(variant=variant_of(run_dir), process=proc, arm=arm_of(cfg),
                n_train=int(n), auc=float(auc), run_dir=run_dir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=RUNS_ROOT)
    ap.add_argument("--campaign", default="finetune_*",
                    help="glob (under runs-root) for campaign dirs; each holds run sub-dirs")
    ap.add_argument("--out", default="./plots/finetune_efficiency.pdf")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="skip runs whose variant contains any of these substrings "
                         "(e.g. --exclude qwen3 long for a Qwen2-only base figure)")
    ap.add_argument("--yscale", choices=["log_relative", "linear"],
                    default="log_relative",
                    help="y-axis: log_relative = log of (AUC - floor) with floor just "
                         "below the lowest AUC (~chance 0.5), magnifying the converged "
                         "near-0.5 cluster (matches the val_loss figure).")
    ap.add_argument("--variants", nargs="*", default=None,
                    help="variants to plot, in order (default: the encoding set). For "
                         "the analogous long-training figure pass 'long' to use LONG_ORDER, "
                         "or list explicit variant keys.")
    ap.add_argument("--zeroshot", default=True, action=argparse.BooleanOptionalAction,
                    help="draw each variant's zero-shot (no-finetune) AUC as a dashed "
                         "horizontal line + ±std band, same color, NOT in the legend "
                         "(--no-zeroshot to disable).")
    ap.add_argument("--zeroshot-root", default=None,
                    help="read zero-shot AUC from dedicated zeroshot_<variant>_"
                         "<proc>/r*/ eval dirs under this root (for procs added after the "
                         "pretrained runs trained, which carry no classifier for them). "
                         "Default: the pretrained runs' own classifier_results.")
    ap.add_argument("--shortlong-edge", action="store_true",
                    help="overlay: edge-list finetuned from the SHORT (base) vs LONG "
                         "(long-pretrained) checkpoint, SAME green, short solid / "
                         "long dashed, with distinct labels. Overrides --variants. Off by "
                         "default so the existing per-variant figures are unchanged.")
    args = ap.parse_args()
    sel = VARIANT_ORDER if args.variants is None else (
        LONG_ORDER if args.variants == ["long"] else args.variants)
    # Optional short-vs-long edge-list overlay (separate figure): short = base
    # run (edge-list green), long = long-pretrained run (orange), both solid; a
    # custom "pretraining:" legend groups the two. Empty maps => default (solid,
    # VARIANT_STYLE color/label) so every other invocation is byte-identical.
    linestyle_of: dict = {}
    label_of: dict = {}
    color_of: dict = {}
    if args.shortlong_edge:
        sel = ["qwen2_edge_list", "qwen2_edge_list_long"]
        color_of = {"qwen2_edge_list": "#009E73", "qwen2_edge_list_long": "#D55E00"}
        label_of = {"qwen2_edge_list": "short", "qwen2_edge_list_long": "long"}

    run_dirs = sorted(glob.glob(os.path.join(args.runs_root, args.campaign, "*")))
    rows = [r for r in (read_run(rd) for rd in run_dirs) if r is not None]
    if args.exclude:
        rows = [r for r in rows if not any(x in r["variant"] for x in args.exclude)]
    if not rows:
        raise SystemExit(f"No evaluated runs found under {args.runs_root}/{args.campaign}")

    # One panel per process; in each, the encoding variants (finetune arm,
    # paper colors) overlaid against the single grey scratch_llm baseline.
    #   ft[proc][variant][n_train] -> [auc]      base[proc][n_train] -> [auc]
    ft: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    base: dict = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["variant"] == "baseline":
            if r["arm"] == "scratch_llm":
                base[r["process"]][r["n_train"]].append(r["auc"])
        elif r["variant"] in VARIANT_STYLE and r["arm"] == "finetune":
            ft[r["process"]][r["variant"]][r["n_train"]].append(r["auc"])

    procs = [p for p in PROC_ORDER if p in ft or p in base]
    procs += [p for p in sorted(set(ft) | set(base)) if p not in procs]
    if not procs:
        raise SystemExit("No qwen2 finetune / scratch_llm runs found to plot.")

    def _agg(by_n):
        ns = sorted(by_n)
        mean = np.array([np.mean(by_n[n]) for n in ns])
        std = np.array([np.std(by_n[n], ddof=1) if len(by_n[n]) > 1 else 0.0
                        for n in ns])
        return ns, mean, std

    def _series(proc):                          # (color, label, linestyle, ns, mean, std, zorder)
        out = []
        if base.get(proc):                      # grey baseline first (drawn under)
            out.append((BASELINE_COLOR, BASELINE_LABEL, "solid", *_agg(base[proc]), 2))
        for v in sel:                           # selected variants in paper colors
            if ft.get(proc, {}).get(v):
                color, label = VARIANT_STYLE[v]
                out.append((color_of.get(v, color), label_of.get(v, label),
                            linestyle_of.get(v, "solid"), *_agg(ft[proc][v]), 4))
        return out

    def _zeroshot_series(proc):        # (color, mean, std, markerfill) per pretrained variant; no baseline
        out = []
        for v in sel:
            zs = (zeroshot_auc(v, proc, zeroshot_root=args.runs_root)
                  or zeroshot_auc(v, proc, zeroshot_root=None))
            if zs is not None:
                color = color_of.get(v, VARIANT_STYLE[v][0])
                # mirror the line style on the marker: dashed (long) -> open, solid -> filled.
                fill = "none" if linestyle_of.get(v) == "dashed" else color
                out.append((color, zs[0], zs[1], fill))
        return out

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    stem, ext = os.path.splitext(args.out)
    written = []
    for proc in procs:                          # one SEPARATE figure/file per process
        series = _series(proc)
        if not series:
            continue
        zs_series = _zeroshot_series(proc)        # zero-shot points (pretrained variants only)
        # y-range spans the curves AND the zero-shot points (so the ~1.0 zero-shot
        # fits). A matched process borrows its reference panel's span so the two
        # share an identical y-axis (ttx matches WW).
        _ref = Y_MATCH.get(proc)
        gmax, gmin, means_min = _yspan(
            *( (_series(_ref), _zeroshot_series(_ref)) if _ref else (series, zs_series) ))
        # broken axis: thin left panel = zero-shot ("no finetune data"); wide right
        # panel = the log-x finetune curves. Identical y-transform on both panels.
        # Left (zero-shot) panel width scales with the number of zero-shot points,
        # so the 2-point selected/long figures aren't as wide as the 5-point all ones.
        K = len(zs_series)
        zs_margin = 0.8                                   # x-margin in point-spacing units
        zs_half = (K - 1) / 2.0
        left_ratio = 0.26 * K + 0.3                       # K=5 -> 1.6 (unchanged), K=2 -> 0.82
        fig = plt.figure(figsize=(7.4, 5.2))
        gs = fig.add_gridspec(1, 2, width_ratios=[left_ratio, 8], wspace=0.05)
        axL, axR = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
        if args.yscale == "log_relative":
            # log of distance to a floor just below the lowest point (~chance 0.5),
            # magnifying the converged near-0.5 cluster (val_loss-style).
            floor = gmin - 0.05 * max(gmax - gmin, 1e-6)
            yfns = (lambda y, f=floor: np.log10(np.maximum(y - f, 1e-12)),
                    lambda y, f=floor: np.power(10.0, y) + f)
            _fwd = lambda y, f=floor: float(np.log10(max(y - f, 1e-12)))
            ylim = (min(0.50, gmin) - 0.003, gmax + 0.03 * (gmax - floor))
            yticks = _nice_yticks(min(0.50, means_min), gmax, _fwd)
            for a in (axL, axR):
                a.set_yscale("function", functions=yfns)
                a.set_ylim(*ylim)
                a.yaxis.set_minor_locator(ticker.NullLocator())
                a.yaxis.set_major_locator(ticker.FixedLocator(yticks))
                a.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        # --- right panel: finetune curves on log-x ---
        handles, labels = [], []
        for color, label, ls, ns, mean, std, z in series:
            line, = axR.plot(ns, mean, marker="o", color=color, linewidth=1.8,
                             linestyle=ls, zorder=z)
            if np.any(std > 0):
                band = axR.fill_between(ns, mean - std, mean + std, color=color,
                                        alpha=0.22, linewidth=0, zorder=z - 1)
                handles.append((line, band))    # mean line + ±std band, overlaid
            else:
                handles.append(line)            # single run (e.g. long): no band
            labels.append(label)
        axR.set_xscale("log")
        x_left = min(float(np.min(ns)) for _, _, _, ns, _, _, _ in series)
        x_right = max(float(np.max(ns)) for _, _, _, ns, _, _, _ in series)
        axR.set_xlim(left=x_left / 1.03, right=x_right * 1.03)   # tight margins, both sides
        axR.set_xlabel("finetune dataset size", fontsize=FT_FONT)
        # --- left panel: zero-shot points (spread for visibility; no-pretraining excluded) ---
        xs = [i - zs_half for i in range(K)]             # integer-spaced, centered (const physical spacing)
        for (color, zm, zsd, fill), xi in zip(zs_series, xs):
            axL.errorbar(xi, zm, yerr=zsd, fmt="o", color=color, markersize=5,
                         markerfacecolor=fill, elinewidth=1.2, capsize=2.5, zorder=4)
        axL.set_xlim(-zs_half - zs_margin, zs_half + zs_margin)
        axL.set_xticks([0])
        axL.set_xticklabels(["zero-\nshot"], fontsize=FT_FONT)
        axL.set_ylabel("AUC", fontsize=FT_FONT)
        # --- cosmetics: y numbers only on the left panel; inward ticks; thin spines ---
        axR.tick_params(labelleft=False)
        axL.tick_params(direction="in", length=4, width=0.7, top=True, left=True, right=False,
                        which="major", labelsize=FT_FONT)
        # categorical single-column panel: keep the "zero-shot" label, drop its
        # meaningless x tick mark (top + bottom).
        axL.tick_params(axis="x", length=0)
        axR.tick_params(direction="in", length=4, width=0.7, top=True, right=True, left=False,
                        which="major", labelsize=FT_FONT)
        axR.tick_params(direction="in", length=2.5, width=0.6, top=True, right=True, left=False,
                        which="minor")
        for a in (axL, axR):
            for sp in a.spines.values():
                sp.set_linewidth(0.8)
        _lx, _ly, _lha, _lva = PROC_LABEL_POS.get(proc, (0.04, 0.02, "left", "bottom"))
        axR.text(_lx, _ly, PROC_LABEL.get(proc, proc), transform=axR.transAxes,
                 ha=_lha, va=_lva, fontsize=FT_FONT)    # process label (default bottom-left)
        if args.shortlong_edge:     # custom "pretraining:" legend (analogous to the resonance plot)
            band_of = {lbl: bool(np.any(sd > 0)) for _, lbl, _, _, _, sd, _ in series}
            _draw_shortlong_legend(
                axR,
                scratch=(BASELINE_COLOR, BASELINE_LABEL, band_of.get(BASELINE_LABEL, True)),
                pretrain=[(color_of[v], label_of[v], band_of.get(label_of[v], False))
                          for v in sel],
                top=0.89, x0=0.58, dy=0.085, gap=0.035, ln=0.085, pad=0.02,
                fontsize=FT_FONT)
        else:
            axR.legend(handles, labels, frameon=False, fontsize=FT_FONT,
                       loc=LEGEND_LOC.get(proc, "best"),
                       bbox_to_anchor=LEGEND_BBOX.get(proc),
                       handlelength=2.4, handleheight=1.0,
                       handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)})
        # Plot standard: fixed margins + NO tight crop so W_pdf = figsize (7.4) and
        # the on-page font is the predictable 9 pt.
        fig.subplots_adjust(left=0.15, right=0.965, top=0.98, bottom=0.19)
        out = f"{stem}_{proc}{ext}"
        fig.savefig(out, bbox_inches=fig.bbox_inches)
        plt.close(fig)
        written.append(out)
    print(f"Wrote {len(written)} file(s) ({len(rows)} runs): {', '.join(written)}")
    for proc in procs:
        print(f"\n[{proc}]")
        if base.get(proc):
            pts = " | ".join(f"{n}:{np.mean(base[proc][n]):.4f}(x{len(base[proc][n])})"
                             for n in sorted(base[proc]))
            print(f"  {BASELINE_LABEL:14s} {pts}")
        for v in sel:
            if ft.get(proc, {}).get(v):
                pts = " | ".join(f"{n}:{np.mean(ft[proc][v][n]):.4f}(x{len(ft[proc][v][n])})"
                                 for n in sorted(ft[proc][v]))
                print(f"  {VARIANT_STYLE[v][1]:18s} {pts}")


if __name__ == "__main__":
    main()
