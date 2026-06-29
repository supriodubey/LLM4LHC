#!/usr/bin/env python3
"""Process-encoding aggregate plots (mean +/- std across runs).

Produces 4 PDFs in each of two sets ("all", "selected") under the
``--output-base`` directory (defaults to ``./plots/encoding_comparison``):

    {set}/auc_grid.pdf       -- AUC histograms over all kept processes
    {set}/auc_grid_2to2.pdf  -- 2->2 process slice
    {set}/auc_grid_2to3.pdf  -- 2->3 process slice
    {set}/val_loss.pdf       -- mean +/- std validation loss vs epoch

Runs are discovered as ``LLM_*/`` subdirs of each process-encoding run's
experiment directory (``${JETLLM_RUNS}/<exp_name>/``). A run is treated as
fully evaluated when its ``classifier_results/`` contains >= MIN_CLS_FILES
``classifier_*.pt`` files.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from experiment_comparison import (  # noqa: E402
    OKABE_ITO,
    ExperimentResult,
    _trim_to_main_training,
    load_experiment,
)

# Roots resolved from the environment (see README): JETLLM_RUNS for run
# outputs and JETLLM_DATA for the input datasets, both with sensible
# defaults relative to JETLLM_ROOT.
_ROOT = os.environ.get("JETLLM_ROOT", ".")
RUNS_ROOT = os.environ.get("JETLLM_RUNS", os.path.join(_ROOT, "runs"))
DATA_ROOT = os.environ.get("JETLLM_DATA", os.path.join(_ROOT, "data"))
PARTON = os.path.join(DATA_ROOT, "parton")
TEST_SPLIT = os.path.join(PARTON, "test_split.json")
PROCESS_CATALOG = os.path.join(PARTON, "process_catalog_sm.json")
OUTPUT_BASE = os.path.join(_ROOT, "plots", "encoding_comparison")
MIN_CLS_FILES = 1491  # require ALL classifier files; partial runs distort mean/std

# Single source of truth for the process-encoding runs (display order). One row
# per shipped encoding config; the run directory is ${JETLLM_RUNS}/<exp_name>/.
# `label_selected` is the paper-facing label; None omits a run from the headline
# `selected` set (val_loss + headline AUC grid) while keeping it in `all`.
# `label_qwen3` drives the appendix Qwen3-only AUC grid (an explicit "(Qwen3)"
# suffix disambiguates it from the Qwen2 main figure).
# Tuple order: (key, exp_dir, label_selected, label_all, label_qwen3).
ENCODING_RUNS = [
    ("encoding_qwen2_onehot",        f"{RUNS_ROOT}/encoding_qwen2_onehot",        "one-hot",       "Q2 One-Hot",       None),
    ("encoding_qwen2_in_out",        f"{RUNS_ROOT}/encoding_qwen2_in_out",        "in-out",        "Q2 In-Out",        None),
    ("encoding_qwen2_in_interm_out", f"{RUNS_ROOT}/encoding_qwen2_in_interm_out", "in-interm-out", "Q2 In-Interm-Out", None),
    ("encoding_qwen2_edge_list",     f"{RUNS_ROOT}/encoding_qwen2_edge_list",     "edge-list",     "Q2 Edge-List",     None),
    ("encoding_qwen3_onehot",        f"{RUNS_ROOT}/encoding_qwen3_onehot",        None,            "Q3 One-Hot",       "one-hot (Qwen3)"),
    ("encoding_qwen3_in_interm_out", f"{RUNS_ROOT}/encoding_qwen3_in_interm_out", None,            "Q3 In-Interm-Out", "in-interm-out (Qwen3)"),
    ("encoding_qwen3_edge_list",     f"{RUNS_ROOT}/encoding_qwen3_edge_list",     None,            "Q3 Edge-List",     "edge-list (Qwen3)"),
    ("encoding_qwen3_image",         f"{RUNS_ROOT}/encoding_qwen3_image",         "image",         "Q3 Image",         "image (Qwen3)"),
]

# Graph-embedding figure (`fig:graph_embedding_comparison`): the SAME auc_grid as
# the LLM `selected` set, but for a non-LLM Transformer backbone. Rows /
# labels / order mirror the paper image (one-hot, in-out, diagram pooled, diagram
# separate). Colours reuse the representation palette where the conditioning is
# equivalent (one-hot=blue, in-out=pink, edge-list=green); the novel
# "diagram pooled" mechanism gets its own colour. One finished replica per
# conditioning -> no run-to-run band. Loaded via the existing `load_config`
# (display label carried in the `label_all` slot) and rendered with the existing
# `plot_auc_grid`; this set is fully separate from ENCODING_RUNS so the LLM figures
# are unaffected. Same TEST_SPLIT / PROCESS_CATALOG -> identical hold-out and
# 2->2 / 2->3 classification.
GRAPH_WORKSPACE = RUNS_ROOT
GRAPH_RUNS = [
    # (key, campaign_dir, label, color) — row order top->bottom: one-hot, in-out,
    # diagram separate, diagram pooled (diagram pooled last).
    ("graph_onehot",   f"{GRAPH_WORKSPACE}/graph_nodiagram_baseline", "one-hot",          "#0072B2"),  # blue
    ("graph_inout",    f"{GRAPH_WORKSPACE}/graph_pooled_external",    "in-out",           "#CC79A7"),  # pink
    ("graph_separate", f"{GRAPH_WORKSPACE}/graph_per_diagram",        "diagram separate", "#009E73"),  # green
    ("graph_pooled",   f"{GRAPH_WORKSPACE}/graph_pooled",             "diagram pooled",   "#E69F00"),  # gold
]
GRAPH_SET = "graph_embedding"

# Histogram axes for AUC plots — different bin counts for the two
# categories to match the very different process counts (~1376 in-training
# vs ~129 hold-out). Same x-range [0.45, 1.00] keeps the axes comparable.
AUC_BINS_TRAIN = np.linspace(0.45, 1.00, 51)   # 50 bins, width 0.011
AUC_BINS_HOLDOUT = np.linspace(0.45, 1.00, 26) # 25 bins, width 0.022

# auc_grid quantile bins are additionally capped so no single bin exceeds this
# width: a sparse-region quantile bin wider than this is subdivided into equal
# sub-bins (see _quantile_bin_edges). Keeps the dense cluster's fine quantile
# resolution while stopping the sparse tails from becoming one giant bin.
# Applies to auc_grid only — NOT delta_auc (whose ΔAUC axis is ~±0.1).
AUC_MAX_BIN_WIDTH = 0.05

# Lower floor on auc_grid bin width: a quantile bin narrower than this is merged
# into its neighbour (see _quantile_bin_edges). Without it, a very tight cluster
# (e.g. one-hot hold-out AUCs all ~0.93) produces a razor-thin bin whose density
# spikes off the panel. Applies to auc_grid only — env override AUC_MIN_BIN_WIDTH
# for quick experimentation. Set to 0/None to disable.
AUC_MIN_BIN_WIDTH = float(os.environ.get("AUC_MIN_BIN_WIDTH", "0.005"))

# Plot standard: one uniform on-page 9 pt for every
# text element in the auc_grid (titles, "AUC", row labels, AUC boxes, density,
# ticks). The grid is figsize-width 7.4 in, included at f=0.99 \linewidth,
# L=5.906 in => source = 9*7.4/(0.99*5.906) ~= 11.39 pt. Saved at full figsize
# (no bbox_inches="tight") so the width/font are predictable. Same for Fig 7/8.
AUC_GRID_FONT = round(9.0 * 7.4 / (0.99 * 5.906), 2)

# Per-panel manual override of the AUC-label corner (otherwise auto-placed to
# avoid the data mass). Keyed by (config key, category) so it scopes to ONE
# figure's panel (cfg.key differs: graph 'graph_inout' vs LLM 'encoding_qwen2_in_out').
AUC_LABEL_POS = {
    ("graph_inout", "training"): "right",   # Fig 8 in-out in-training: top-right
}

plt.rcParams.update({
    'font.family': 'serif',
    # Match mathtext (the auc_grid "$\widetilde{AUC}=…$" label) to the serif body
    # font; the default 'dejavusans' rendered it in a different (sans) face.
    'mathtext.fontset': 'dejavuserif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.dpi': 150,
    'savefig.bbox': 'tight',
})

# Plot standard: val_loss (fig:loss_curves) on-page
# target 9 pt (caption 10.5 pt). Legend is now INSIDE the axes, so the figure is
# saved at the FULL figsize width W=7.0 in (NO bbox_inches="tight"; see the save
# path), included at f=0.5 \linewidth, L=5.906 in =>
# source = 9 * W_in / (f * L), used for EVERY text element (uniform).
# Legend is OUTSIDE-right (the one-hot curve sweeps through the whole upper band,
# so no inside spot is clear). The canvas reserves a right strip for it; saved at
# the full figsize width (no tight crop).
VAL_LOSS_W, VAL_LOSS_H = 9.0, 4.0     # figsize (incl. the outside-legend strip)
VAL_LOSS_PLOT_RIGHT = 0.66            # axes right edge; [0.66, 1.0] holds the legend
                                      # (wide enough for the longest label "in-interm-out")
VAL_LOSS_INCL_FRAC = float(os.environ.get("VAL_LOSS_INCL_FRAC", "0.7"))  # \includegraphics frac
VAL_LOSS_FONT = round(9.0 * VAL_LOSS_W / (VAL_LOSS_INCL_FRAC * 5.906), 2)


@dataclass
class ConfigAggregate:
    """Aggregated runs for one process-encoding config."""
    key: str
    label_selected: str | None
    label_all: str | None
    label_qwen3: str | None
    color: str
    replicas: list[ExperimentResult]

    @property
    def n_replicas(self) -> int:
        return len(self.replicas)


def discover_replicas(campaign_dir: str) -> list[str]:
    """Return list of fully-evaluated ``LLM_*/`` sub-run paths."""
    candidates = sorted(glob.glob(os.path.join(campaign_dir, "LLM_*")))
    out = []
    for sub in candidates:
        cls_dir = os.path.join(sub, "classifier_results")
        if not os.path.isdir(cls_dir):
            continue
        n = len(glob.glob(os.path.join(cls_dir, "classifier_*.pt")))
        if n >= MIN_CLS_FILES:
            out.append(sub)
    return out


# Optional val-history stitching: map a run key to a predecessor experiment dir
# whose val-loss curve should be prepended. Only needed for a tail-only warm
# resume that logged just its own later epochs; the shipped encoding runs each
# hold their full history, so this is empty by default. Populate it if you add a
# long-training run that warm-resumed partway through.
VAL_HISTORY_PREPEND = {}


def _prepend_val_history(replicas, pred_dir, display_label):
    """Prepend a predecessor campaign's val-loss curve to each replica's val
    arrays so a tail-only resume plots its full trajectory. Mutates only
    ``val_loss_steps`` / ``val_loss_values``; leaves AUC/process metrics
    untouched. Predecessor and successor share steps_per_epoch and use
    absolute step numbers, so concatenation + the existing epoch conversion
    yield one continuous curve."""
    pred_paths = discover_replicas(pred_dir)
    if not pred_paths:
        print(f"  [Warning] no predecessor at {pred_dir}; val curve stays tail-only")
        return
    try:
        pred = load_experiment(
            name=f"{display_label} [val-history]",
            run_dir=pred_paths[0], eval_dir=pred_paths[0],
            test_split_path=TEST_SPLIT, process_catalog_path=PROCESS_CATALOG,
            exclude_2to1=True, use_post_json=False,
        )
    except Exception as e:
        print(f"  [Warning] predecessor val load failed ({e}); val curve stays tail-only")
        return
    ps = np.asarray(pred.val_loss_steps)
    pv = np.asarray(pred.val_loss_values)
    n_pre = 0
    for rep in replicas:
        own_s = np.asarray(rep.val_loss_steps)
        own_v = np.asarray(rep.val_loss_values)
        if own_s.size == 0:
            continue
        keep = ps < own_s.min()
        n_pre = int(keep.sum())
        rep.val_loss_steps = np.concatenate([ps[keep], own_s])
        rep.val_loss_values = np.concatenate([pv[keep], own_v])
    print(f"  stitched {n_pre} prior val records from {os.path.basename(pred_dir)}")


def load_config(key: str, campaign_dir: str, label_selected, label_all, label_qwen3, color):
    print(f"\n=== Loading {key} ({campaign_dir}) ===")
    replicas_paths = discover_replicas(campaign_dir)
    print(f"  fully-evaluated replicas: {len(replicas_paths)}")
    for p in replicas_paths:
        print(f"    {os.path.basename(p)}")
    if not replicas_paths:
        return None

    display_label = label_all or label_selected or label_qwen3
    replicas = []
    for sub_path in replicas_paths:
        try:
            res = load_experiment(
                name=f"{display_label} [{os.path.basename(sub_path)}]",
                run_dir=sub_path,
                eval_dir=sub_path,
                test_split_path=TEST_SPLIT,
                process_catalog_path=PROCESS_CATALOG,
                exclude_2to1=True,
                use_post_json=False,
            )
            replicas.append(res)
        except Exception as e:
            print(f"  [Warning] Failed to load {sub_path}: {e}")
    if not replicas:
        return None
    pred_dir = VAL_HISTORY_PREPEND.get(key)
    if pred_dir is not None:
        _prepend_val_history(replicas, pred_dir, display_label)
    return ConfigAggregate(
        key=key,
        label_selected=label_selected,
        label_all=label_all,
        label_qwen3=label_qwen3,
        color=color,
        replicas=replicas,
    )


# ---------------------------------------------------------------------------
# Val-loss aggregation
# ---------------------------------------------------------------------------

def _replica_epoch_curve(rep: ExperimentResult):
    """Return (epochs, val_loss) for main training, predict-zero baseline dropped.

    Only the baseline (the sub-epoch-1 record at step ~1, val ~2.4) is
    removed; every real per-epoch validation from epoch 1 on is kept. A
    fixed *fraction* would over-trim long runs (5% of 100 epochs = the
    first 5), pushing the plotted curve's start past epoch 1 and leaving a
    white gap once the x-axis is anchored at 1.
    """
    vs, vv = _trim_to_main_training(rep.val_loss_steps, rep.val_loss_values)
    if len(vs) == 0:
        return None
    if rep.train_steps_per_epoch is None or rep.train_steps_per_epoch <= 0:
        return None
    epochs = vs.astype(float) / float(rep.train_steps_per_epoch)
    m = epochs >= 0.5  # drop only the pre-epoch-1 predict-zero baseline
    epochs, vv = epochs[m], vv[m]
    if len(epochs) == 0:
        return None
    return epochs, np.asarray(vv, dtype=float)


def aggregate_val_loss(replicas: list[ExperimentResult]):
    """Aggregate val-loss across replicas onto a common epoch grid.

    Returns (epochs, mean, std). ``std`` is None when only one replica
    contributes (the user wants no band in that case).
    """
    curves = []
    for r in replicas:
        c = _replica_epoch_curve(r)
        if c is not None:
            curves.append(c)
    if not curves:
        return None, None, None

    if len(curves) == 1:
        ep, vv = curves[0]
        return ep, vv, None

    # Common epoch grid: intersect ranges and use the densest replica's points.
    e_min = max(c[0].min() for c in curves)
    e_max = min(c[0].max() for c in curves)
    if e_max <= e_min:
        # No overlap (shouldn't happen for same-config replicas). Fall back to
        # the first replica.
        ep, vv = curves[0]
        return ep, vv, None
    densest = max(curves, key=lambda c: len(c[0]))
    grid_mask = (densest[0] >= e_min) & (densest[0] <= e_max)
    grid = densest[0][grid_mask]

    stack = []
    for ep, vv in curves:
        stack.append(np.interp(grid, ep, vv))
    stack = np.vstack(stack)
    return grid, stack.mean(axis=0), stack.std(axis=0, ddof=1)


# ---------------------------------------------------------------------------
# AUC histogram aggregation
# ---------------------------------------------------------------------------

def _aucs_for_replica(rep: ExperimentResult, category: str, n_outgoing: int | None):
    """Return AUC list for one replica filtered by category and (optional) topology."""
    out = []
    for m in rep.process_metrics.values():
        if 'auc' not in m:
            continue
        cat = m.get('category')
        if category == 'training' and cat != 'training':
            continue
        if category == 'holdout' and cat not in ('interpolation', 'extrapolation'):
            continue
        if n_outgoing is not None and m.get('n_outgoing') != n_outgoing:
            continue
        out.append(float(m['auc']))
    return np.asarray(out, dtype=float)


def _quantile_bin_edges(data: np.ndarray, n_bins: int,
                        max_bin_width: float | None = None,
                        min_bin_width: float | None = None) -> np.ndarray:
    """Quantile-based bin edges, deduplicated.

    Coincident quantile boundaries (many procs at the same AUC value) are
    collapsed via ``np.unique`` rather than separated by an epsilon — the
    epsilon approach produced bins of width 1e-9 with one proc each, whose
    density blew up to a single huge spike at the duplicated value.
    Dedupe gives FEWER than ``n_bins+1`` actual edges when the data has
    heavy ties, but every bin has real positive width.

    ``min_bin_width`` (if set) is a lower floor applied FIRST: walking left to
    right, an interior edge closer than the floor to the last kept edge is
    dropped, merging over-narrow quantile bins in a dense cluster into one bin
    of at least the floor width (so a tight spike spreads over a readable bin
    instead of one razor-thin one). The final edge is always kept; if that
    leaves a sub-floor last bin it is merged back into its neighbour.

    ``max_bin_width`` (if set) caps every bin's width: a quantile bin wider
    than the cap is subdivided into the fewest equal sub-bins that each stay
    <= the cap. This preserves the fine quantile resolution inside the dense
    cluster while preventing a sparse tail from collapsing into one wide bin.
    Min is applied before max, so the two operate on disjoint regions (dense
    vs sparse) and never fight.
    """
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(data, qs))
    if edges.size < 2:
        v = float(edges[0]) if edges.size else 0.0
        return np.array([v - 0.005, v + 0.005], dtype=float)

    if min_bin_width is not None and min_bin_width > 0 and edges.size > 2:
        kept = [float(edges[0])]
        for e in edges[1:-1]:
            if e - kept[-1] >= min_bin_width:
                kept.append(float(e))
        last = float(edges[-1])
        if last - kept[-1] < min_bin_width and len(kept) > 1:
            kept[-1] = last           # merge a sub-floor final bin into the previous one
        else:
            kept.append(last)
        edges = np.asarray(kept, dtype=float)
    if max_bin_width is not None and max_bin_width > 0:
        refined = [float(edges[0])]
        for lo, hi in zip(edges[:-1], edges[1:]):
            k = int(np.ceil((hi - lo) / max_bin_width))
            refined.extend(np.linspace(lo, hi, k + 1)[1:].tolist())
        edges = np.asarray(refined, dtype=float)
    return edges


def aggregate_auc_histogram(
    replicas: list[ExperimentResult],
    *,
    category: str,
    n_outgoing: int | None = None,
    n_bins: int = 50,
    edges: np.ndarray | None = None,
    max_bin_width: float | None = None,
    min_bin_width: float | None = None,
):
    """Density histogram on quantile (or pre-supplied) bin edges.

    ``edges`` defaults to per-config quantile edges (pooled across this
    config's replicas). Pass an explicit array to share edges across
    configs in the same column of an ``auc_grid`` — same x-binning per
    column makes rows directly comparable. Heights are ``fraction /
    bin_width`` — a true density.

    Returns ``(edges, mean_density, std_density)``. ``std`` is None when
    only one replica contributes. Returns ``(None, None, None)`` when no
    procs match.
    """
    per_replica = [_aucs_for_replica(r, category, n_outgoing) for r in replicas]
    pooled = np.concatenate([a for a in per_replica if a.size]) if per_replica else np.array([])
    if pooled.size == 0:
        return None, None, None
    if edges is None:
        n_eff = max(2, min(n_bins, pooled.size))
        edges = _quantile_bin_edges(pooled, n_eff, max_bin_width=max_bin_width,
                                    min_bin_width=min_bin_width)
    widths = np.diff(edges)
    densities = []
    for aucs in per_replica:
        if aucs.size == 0:
            continue
        counts, _ = np.histogram(aucs, bins=edges)
        density = counts.astype(float) / (aucs.size * widths)
        densities.append(density)
    if not densities:
        return None, None, None
    if len(densities) == 1:
        return edges, densities[0], None
    stack = np.vstack(densities)
    return edges, stack.mean(axis=0), stack.std(axis=0, ddof=1)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_val_loss(
    configs: list[ConfigAggregate],
    set_name: str,
    set_label_attr: str,
    *,
    y_scale: str = 'log_relative',
) -> plt.Figure:
    # Per-plot geometry (each figure refined on its
    # own). `selected` has the high one-hot curve sweeping the whole upper band,
    # so its legend goes OUTSIDE-right on a wide canvas. The appendix sets (e.g.
    # `selected_q3`) have fewer / lower curves -> a compact canvas with an INSIDE
    # legend (upper-right empty band) and is included at 0.5\linewidth.
    # One uniform font for every element; saved at full figsize (no tight crop).
    is_selected = (set_name == 'selected')
    if is_selected:
        W, H, incl, legend_mode = VAL_LOSS_W, VAL_LOSS_H, VAL_LOSS_INCL_FRAC, 'outside'
    else:
        W, H, incl, legend_mode = 7.0, 4.5, 0.5, 'inside'   # appendix sets (e.g. selected_q3)
    font = round(9.0 * W / (incl * 5.906), 2)
    fig, ax = plt.subplots(figsize=(W, H))

    legend_handles = []
    legend_labels = []

    # First pass: collect curves to determine a sensible "floor" for
    # log_relative scaling. floor sits just below the lowest observed
    # loss across all plotted configs.
    curves = []  # list of (cfg, label, epochs, mean, std)
    for cfg in configs:
        label = getattr(cfg, set_label_attr)
        if label is None:
            continue
        epochs, mean, std = aggregate_val_loss(cfg.replicas)
        if epochs is None:
            print(f"  [Warning] {cfg.key}: no val-loss curves usable, skipping in val_loss plot")
            continue
        curves.append((cfg, label, epochs, mean, std))

    if y_scale == 'log_relative' and curves:
        global_min = min(float(m.min()) for _, _, _, m, _ in curves)
        global_max = max(float(m.max()) for _, _, _, m, _ in curves)
        # Reserve ~5% of the loss span as headroom below the lowest point.
        floor = global_min - 0.05 * max(global_max - global_min, 1e-6)
        ax.set_yscale('function', functions=(
            lambda y, f=floor: np.log10(np.maximum(y - f, 1e-12)),
            lambda y, f=floor: np.power(10.0, y) + f,
        ))
    elif y_scale == 'log':
        ax.set_yscale('log')
    elif y_scale != 'linear':
        raise ValueError(
            f"Unknown y_scale={y_scale!r}; expected one of "
            "'linear', 'log', 'log_relative'."
        )

    for cfg, label, epochs, mean, std in curves:
        (line,) = ax.plot(
            epochs, mean, color=cfg.color, linewidth=1.8, zorder=3,
        )
        if std is not None:
            band = ax.fill_between(
                epochs, mean - std, mean + std,
                color=cfg.color, alpha=0.22, linewidth=0, zorder=2,
            )
            handle = (line, band)
        else:
            handle = line
        legend_handles.append(handle)
        legend_labels.append(label)

    ax.set_xlabel('epoch', fontsize=font)
    ax.set_ylabel('validation loss', fontsize=font)
    ax.grid(True, which='both', alpha=0.20, linewidth=0.5)
    ax.tick_params(direction='in', length=4, width=0.7, top=True, right=True, which='major', labelsize=font)
    ax.tick_params(direction='in', length=2.5, width=0.6, top=True, right=True, which='minor')
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    # Integer-epoch ticks starting at 1 (matching old `validation_loss_comparison_4runs`).
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))
    # X-limits = the data's full epoch range, no padding. Only the
    # predict-zero baseline is dropped (see _replica_epoch_curve), so for
    # from-scratch sets the curve starts at epoch 1 and fills the axis with
    # no white gap. For a warm-resumed tail (e.g. a long-training run that
    # resumed later) the data legitimately starts later, so anchor the left edge at the
    # actual minimum epoch rather than hardcoding 1 (which would leave a
    # large empty strip). Right edge = latest epoch across configs.
    if curves:
        x_min = min(float(e.min()) for _, _, e, _, _ in curves)
        x_max = max(float(e.max()) for _, _, e, _, _ in curves)
        ax.set_xlim(x_min, x_max)

    # For log_relative, place y-ticks at "nice" loss values across the
    # visible range; the custom transform handles the spacing.
    if y_scale == 'log_relative':
        # No minor ticks: AutoMinorLocator assumes uniform major spacing and
        # would scatter a misaligned second set across this nonlinear scale.
        ax.yaxis.set_minor_locator(ticker.NullLocator())
        if is_selected:
            # Paper Fig 3: a few round reference ticks suffice. The converged
            # cluster sits between 1.24 and 1.25, kept distinct by the
            # magnification rather than by reading 4-decimal tick values.
            ax.yaxis.set_major_locator(ticker.FixedLocator([1.24, 1.25, 1.30, 1.45]))
            ax.set_ylim(bottom=1.24)
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
        elif curves:
            # Round 0.01-spaced reference ticks within the data range (NOT the
            # arbitrary transform-spaced 4-decimal values, which read as weird);
            # the magnification still separates the converged cluster visually.
            lo_r = np.floor(global_min * 100) / 100
            hi_r = np.ceil(global_max * 100) / 100
            ticks = [round(t, 2) for t in np.arange(lo_r, hi_r + 1e-9, 0.01)
                     if global_min - 1e-6 <= t <= global_max + 1e-6]
            ax.yaxis.set_major_locator(ticker.FixedLocator(ticks))
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
        else:
            ax.yaxis.set_major_locator(
                ticker.MaxNLocator(nbins=8, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.4f'))

    # Fixed margins + (in main) NO tight crop so the PDF is exactly figsize-wide.
    leg_kw = dict(handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)},
                  frameon=False, handlelength=1.5, handleheight=1.0, fontsize=font)
    if legend_mode == 'outside':
        # one-hot sweeps the whole upper band -> legend in a reserved right strip.
        ax.legend(legend_handles, legend_labels, loc='center left',
                  bbox_to_anchor=(1.02, 0.5), ncols=1, **leg_kw)
        fig.subplots_adjust(left=1.15 / W, right=VAL_LOSS_PLOT_RIGHT,
                            top=1 - 0.10 / H, bottom=0.72 / H)
    else:
        # appendix sets: few descending curves -> inside, upper-right (top band is empty).
        # Wider left margin for the 4-decimal y-tick labels.
        ax.legend(legend_handles, legend_labels, loc='upper right',
                  borderaxespad=0.8, ncols=1, **leg_kw)
        fig.subplots_adjust(left=1.55 / W, right=1 - 0.35 / W,
                            top=1 - 0.10 / H, bottom=0.72 / H)
    return fig


def plot_auc_grid(
    configs: list[ConfigAggregate],
    set_label_attr: str,
    *,
    n_outgoing: int | None = None,
    title_suffix: str = '',
) -> plt.Figure:
    """N rows x 2 cols AUC histograms, dedicated y-axis per panel.

    Each row = one config; left col = in-training, right col = hold-out.
    Bin heights are mean process-fraction across replicas; std shown via
    fill_between.
    """
    configs_plotted = [c for c in configs if getattr(c, set_label_attr) is not None]
    n = len(configs_plotted)
    H = max(2.6, n * 1.45)
    fig, axes = plt.subplots(
        nrows=n, ncols=2,
        figsize=(7.4, H),
        sharex=True, sharey=False,
        gridspec_kw={'wspace': 0.32, 'hspace': 0.18},
    )
    if n == 1:
        axes = np.array([axes])

    # Per-config quantile edges: each row's bins are computed from its
    # OWN pooled-across-replicas data, not from a global cross-config
    # pool. Mixing very different distributions (e.g. One-Hot at AUC≈0.9
    # vs Edge-List at AUC≈0.55) into one quantile pool would crowd
    # >90% of the bin edges into the densest config's range, producing
    # super-narrow bins for the small-AUC configs and super-wide bins
    # wherever the lone outlier config lives. Per-config edges keep each
    # panel's resolution matched to its own data while preserving the
    # within-config replica averaging (std band).
    for i, cfg in enumerate(configs_plotted):
        ax_train, ax_test = axes[i, 0], axes[i, 1]
        label = getattr(cfg, set_label_attr)

        for ax, category, n_bins in [
            (ax_train, 'training', 25),
            (ax_test, 'holdout', 12),
        ]:
            edges, mean, std = aggregate_auc_histogram(
                cfg.replicas, category=category, n_outgoing=n_outgoing,
                n_bins=n_bins, max_bin_width=AUC_MAX_BIN_WIDTH,
                min_bin_width=AUC_MIN_BIN_WIDTH,
            )
            if edges is None:
                ax.text(0.5, 0.5, 'no data', transform=ax.transAxes,
                        ha='center', va='center', color='0.5', fontsize=AUC_GRID_FONT)
                continue
            # Stepped line + filled-step underlay (matching the old style).
            # ``edges`` are per-config quantile boundaries, so bin widths
            # are narrow in the dense cluster (more resolution there) and
            # wide in the sparse tails. Bar heights are densities so the
            # area under the stairs equals 1 — taller bars in the cluster
            # really do mean more procs per unit AUC.
            ax.stairs(mean, edges, color=cfg.color, linewidth=1.3,
                      baseline=0, fill=False, zorder=4)
            ax.stairs(mean, edges, color=cfg.color, alpha=0.30,
                      baseline=0, fill=True, edgecolor='none', zorder=2)

            # Std band drawn as a stepped fill_between around the mean.
            if std is not None:
                xs = np.repeat(edges, 2)[1:-1]
                m_step = np.repeat(mean, 2)
                s_step = np.repeat(std, 2)
                ax.fill_between(
                    xs, m_step - s_step, m_step + s_step,
                    color=cfg.color, alpha=0.18, linewidth=0, zorder=3,
                )

            # Median annotation: compute one median per replica, then
            # report mean +/- std of those per-replica medians.
            # Single-replica configs get no uncertainty.
            per_replica_medians = []
            for r in cfg.replicas:
                aucs_r = _aucs_for_replica(r, category, n_outgoing)
                if aucs_r.size:
                    per_replica_medians.append(float(np.median(aucs_r)))
            if per_replica_medians:
                med = float(np.mean(per_replica_medians))
                med_std = float(np.std(per_replica_medians, ddof=1)) if len(per_replica_medians) > 1 else None

                # Bold dashed line at the mean of per-replica medians,
                # plus two thin low-alpha dashed lines at mean +/- std as
                # uncertainty markers. The std is across replicas, so
                # only drawn when n>1.
                ax.axvline(med, color=cfg.color, linestyle='--', linewidth=1.4,
                           alpha=0.95, zorder=5)
                if med_std is not None and med_std > 0:
                    for m_bound in (med - med_std, med + med_std):
                        ax.axvline(m_bound, color=cfg.color, linestyle='--',
                                   linewidth=0.7, alpha=0.35, zorder=4)

                # Annotation placement: avoid the side with mass. The
                # axis range is fixed at [0.45, 1.00] (set below), so use
                # that fixed range — not the data-dependent edges.
                pooled = np.concatenate([
                    _aucs_for_replica(r, category, n_outgoing) for r in cfg.replicas
                ])
                upper_x = 0.45 + 0.75 * (1.00 - 0.45)
                right_mass = float(np.mean(pooled > upper_x)) if pooled.size else 0.0
                if right_mass > 0.15:
                    x_pos, ha = 0.03, 'left'
                else:
                    x_pos, ha = 0.97, 'right'
                # manual per-panel override (see AUC_LABEL_POS)
                ov = AUC_LABEL_POS.get((getattr(cfg, 'key', None), category))
                if ov == 'left':
                    x_pos, ha = 0.03, 'left'
                elif ov == 'right':
                    x_pos, ha = 0.97, 'right'
                if med_std is not None:
                    text = (f'$\\widetilde{{\\mathrm{{AUC}}}} = '
                            f'{med:.3f} \\pm {med_std:.3f}$')
                else:
                    text = f'$\\widetilde{{\\mathrm{{AUC}}}} = {med:.3f}$'
                ax.text(x_pos, 0.93, text,
                        transform=ax.transAxes, ha=ha, va='top', fontsize=AUC_GRID_FONT,
                        zorder=6,
                        bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='0.7',
                                  lw=0.4, alpha=1.0))

            # Dedicated y range per panel — slight pad above the maximum.
            panel_ymax = float(mean.max() if std is None else (mean + std).max())
            ax.set_ylim(0, panel_ymax * 1.15 if panel_ymax > 0 else 1.0)

        # Per-row config label (left of left col, rotated). With y-tick
        # labels now on the right side of the left column, the left edge
        # is clear — smaller labelpad is fine.
        ax_train.set_ylabel(label, rotation=0, ha='right', va='center',
                            labelpad=4, fontsize=AUC_GRID_FONT)

    for i in range(n):
        for j in range(2):
            ax = axes[i, j]
            # Right limit a touch past 1.0 so the "1.0" tick leaves the right edge
            # and the right-side y "0.00" sits beyond it with a gap (no corner
            # collision; both labels kept). AUC can't exceed 1, so it's just margin.
            ax.set_xlim(0.45, 1.05)
            ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
            ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
            ax.tick_params(direction='in', length=4, width=0.7,
                           top=True, right=True, which='major', labelsize=AUC_GRID_FONT)
            ax.tick_params(direction='in', length=2.5, width=0.6,
                           top=True, right=True, which='minor')
            ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3, prune='upper'))
            ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
            for spine in ax.spines.values():
                spine.set_linewidth(0.8)
            # Each panel has its OWN ylim (sharey=False). User asked
            # for y-tick labels on the RIGHT side of every panel — both
            # columns. Left-column labels live in the gap between the
            # two columns; right-column labels stay on the figure edge.
            ax.tick_params(labelleft=False, labelright=True)

    axes[0, 0].set_title(f'in-training processes{title_suffix}', fontsize=AUC_GRID_FONT, pad=7)
    axes[0, 1].set_title(f'hold-out processes{title_suffix}', fontsize=AUC_GRID_FONT, pad=7)
    axes[-1, 0].set_xlabel('AUC', fontsize=AUC_GRID_FONT)
    axes[-1, 1].set_xlabel('AUC', fontsize=AUC_GRID_FONT)

    fig.text(0.965, 0.51, 'density', rotation=-90,
             va='center', ha='center', fontsize=AUC_GRID_FONT)
    # Left margin auto-sized to the longest row label so a longer label set
    # (e.g. the "(Qwen3)" suffix in the `qwen3` set) is not clipped, but clamped
    # to >= 0.205 so grids whose longest label is "in-interm-out" (selected/all)
    # keep their existing, approved margin unchanged. Right margin leaves room for
    # the y-ticks + "density" label. Vertical margins are ABSOLUTE (inches/H) so
    # short grids (n=2) keep room for the "AUC" x-label and column titles.
    fig.canvas.draw()  # lay out text so the row-label widths can be measured
    _r = fig.canvas.get_renderer()
    _w_in = fig.get_size_inches()[0]
    _lbl_in = max((axes[i, 0].yaxis.label.get_window_extent(_r).width
                   for i in range(n)), default=0.0) / fig.dpi
    left = max(0.205, (_lbl_in + 0.12) / _w_in)  # +0.12 in pad from the canvas edge
    fig.subplots_adjust(left=left, right=0.875,
                        top=1 - 0.42 / H, bottom=0.62 / H)
    return fig


def _auc_dict_for_replica(
    rep: ExperimentResult,
    n_outgoing: int | None,
    category: str | None = None,
) -> dict[str, float]:
    """Per-process AUC dict for one replica, optionally filtered.

    Unlike :func:`_aucs_for_replica` (which discards proc_k), this keeps
    the keying so paired-config arithmetic (e.g. AUC[String] − AUC[IO])
    can be computed on the intersection of process sets.

    ``category``:
      - ``'training'``  → keep only `category == 'training'` procs
      - ``'holdout'``   → keep `category in {'interpolation','extrapolation'}`
      - ``None``        → no category filter (all procs)
    """
    out: dict[str, float] = {}
    for proc_k, m in rep.process_metrics.items():
        if 'auc' not in m:
            continue
        if n_outgoing is not None and m.get('n_outgoing') != n_outgoing:
            continue
        cat = m.get('category')
        if category == 'training' and cat != 'training':
            continue
        if category == 'holdout' and cat not in ('interpolation', 'extrapolation'):
            continue
        out[proc_k] = float(m['auc'])
    return out


def _plot_delta_auc_panel(ax, deltas: np.ndarray, color: str, panel_title: str,
                          n_bins: int = 20, edges: np.ndarray | None = None) -> None:
    """Draw one delta-AUC histogram panel into ``ax``.

    Quantile-binned density histogram: bin widths are narrow inside the
    dense cluster around 0 and wider in the tails, so the cluster's
    internal shape is resolved. Heights are densities (proc fraction per
    unit ΔAUC) — equivalent to ``np.histogram(density=True)``. When
    ``edges`` is supplied (typically the shared edges across the in-train
    and hold-out panels), bin boundaries match across panels.
    """
    if deltas.size == 0:
        ax.text(0.5, 0.5, 'no data', transform=ax.transAxes,
                ha='center', va='center', color='0.5', fontsize=9)
        ax.set_title(panel_title, fontsize=11)
        return
    if edges is None:
        n_eff = max(2, min(n_bins, deltas.size))
        edges = _quantile_bin_edges(deltas, n_eff)
    widths = np.diff(edges)
    counts, _ = np.histogram(deltas, bins=edges)
    density = counts.astype(float) / (deltas.size * widths)
    ax.stairs(density, edges, color=color, linewidth=1.3,
              baseline=0, fill=False, zorder=4)
    ax.stairs(density, edges, color=color, alpha=0.30,
              baseline=0, fill=True, edgecolor='none', zorder=2)
    ax.axvline(0.0, color='0.3', linestyle='-', linewidth=0.8, zorder=3)
    median = float(np.median(deltas))
    mean = float(np.mean(deltas))
    ax.axvline(median, color='#D55E00', linestyle='--', linewidth=1.4,
               label=f'median = {median:+.3f}', zorder=5)
    ax.axvline(mean, color='#009E73', linestyle=':', linewidth=1.4,
               label=f'mean = {mean:+.3f}', zorder=5)
    ax.set_title(panel_title, fontsize=11)
    ax.grid(True, which='both', alpha=0.20, linewidth=0.5)
    ax.tick_params(direction='in', length=4, width=0.7,
                   top=True, right=True, which='major')
    ax.tick_params(direction='in', length=2.5, width=0.6,
                   top=True, right=True, which='minor')
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator(2))
    for spine in ax.spines.values():
        spine.set_linewidth(0.8)
    ax.legend(frameon=False, loc='best', fontsize=9)


def plot_delta_auc_histogram(
    io_cfg: ConfigAggregate,
    string_cfg: ConfigAggregate,
    *,
    n_outgoing: int | None = None,
    title_suffix: str = '',
) -> plt.Figure | None:
    """Two-panel histogram of per-process AUC[Edge-List] − AUC[In-Interm-Out].

    Left panel: in-training procs. Right panel: held-out procs.
    Mirrors the train/holdout split in :func:`plot_auc_grid`.

    Only the first run of each config is used (long-training runs are
    typically single-run). Returns None if neither category has any
    shared procs.
    """
    if not io_cfg.replicas or not string_cfg.replicas:
        return None
    fig, axes = plt.subplots(
        nrows=1, ncols=2,
        figsize=(10.0, 4.0),
        sharey=False,
        gridspec_kw={'wspace': 0.22},
    )
    # Compute per-category deltas first, then quantile edges from the
    # POOLED deltas so both panels use the same x-bins. Shared edges
    # make the in-train vs hold-out comparison direct.
    panel_deltas: dict[str, np.ndarray] = {}
    for category in ('training', 'holdout'):
        aucs_io = _auc_dict_for_replica(io_cfg.replicas[0], n_outgoing, category=category)
        aucs_str = _auc_dict_for_replica(string_cfg.replicas[0], n_outgoing, category=category)
        shared = sorted(set(aucs_io) & set(aucs_str))
        panel_deltas[category] = np.asarray([aucs_str[k] - aucs_io[k] for k in shared], dtype=float)
    pooled = np.concatenate([d for d in panel_deltas.values() if d.size]) if any(d.size for d in panel_deltas.values()) else np.array([])
    shared_edges = _quantile_bin_edges(pooled, 20) if pooled.size else None
    # Tail clip: focus on the peak region instead of the long thin tails.
    # 1st–99th percentile of the pooled deltas with a small symmetric pad
    # cuts the most extreme 2% of procs from the x-axis.
    if pooled.size:
        p_lo, p_hi = np.percentile(pooled, [1.0, 99.0])
        pad = 0.05 * max(p_hi - p_lo, 1e-6)
        xlim = (p_lo - pad, p_hi + pad)
    else:
        xlim = None

    drew_any = False
    for ax, category, panel_title in [
        (axes[0], 'training', 'In-training processes'),
        (axes[1], 'holdout',  'Hold-out processes'),
    ]:
        deltas = panel_deltas[category]
        _plot_delta_auc_panel(ax, deltas, color='#0072B2', panel_title=panel_title,
                              edges=shared_edges)
        ax.set_xlabel(r'AUC[Edge-List] $-$ AUC[In-Interm-Out]')
        if xlim is not None:
            ax.set_xlim(*xlim)
        if deltas.size:
            drew_any = True
    axes[0].set_ylabel('density')
    if not drew_any:
        plt.close(fig)
        return None
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

SET_DEFS = {
    'all':      'label_all',
    'selected': 'label_selected',
    'selected_q3': 'label_qwen3',  # appendix Qwen3-only AUC grid (4 input reps);
                                   # the Qwen3 analog of `selected` (Fig 4)
}


def render_graph_embedding(output_base: str) -> None:
    """Render the non-LLM Transformer-backbone auc_grid (`fig:graph_embedding_comparison`)
    into ``<output_base>/graph_embedding/``. Mirrors the LLM auc_grid exactly via
    ``plot_auc_grid``; only the run set / labels / colours differ. No val_loss or
    delta-AUC (single-replica, no LLM val history)."""
    configs = []
    for key, campaign, label, color in GRAPH_RUNS:
        cfg = load_config(key, campaign, None, label, None, color)
        if cfg is None:
            print(f"  [graph] {key}: no fully-evaluated replica at {campaign}; skipping")
            continue
        configs.append(cfg)
    if not configs:
        print(f"\n[{GRAPH_SET}] no eligible configs; skipping")
        return
    out_dir = os.path.join(output_base, GRAPH_SET)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n[{GRAPH_SET}] -> {out_dir}")
    print(f"  configs: {[c.key for c in configs]}")
    for fname, n_out, suffix in [
        ('auc_grid.pdf',      None, ''),
        ('auc_grid_2to2.pdf', 2,    r' (2 $\to$ 2)'),
        ('auc_grid_2to3.pdf', 3,    r' (2 $\to$ 3)'),
    ]:
        fig = plot_auc_grid(configs, 'label_all', n_outgoing=n_out, title_suffix=suffix)
        out = os.path.join(out_dir, fname)
        # Full canvas (no tight crop) so W_pdf = figsize (7.4) -> on-page font is
        # the predictable 9 pt, matching Fig 5/7.
        fig.savefig(out, bbox_inches=fig.bbox_inches)
        plt.close(fig)
        print(f"  wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-base', default=OUTPUT_BASE)
    parser.add_argument('--sets', nargs='+',
                        default=['all', 'selected', 'selected_q3', GRAPH_SET],
                        choices=list(SET_DEFS.keys()) + [GRAPH_SET])
    parser.add_argument('--y-scale', default='log_relative',
                        choices=['linear', 'log', 'log_relative'],
                        help=("Validation-loss y axis. 'log_relative' = "
                              "log scale on (loss - floor), where floor sits "
                              "5%% below the lowest observed loss, so both "
                              "the high warmup values and the plateau region "
                              "are resolvable. Tick labels stay in original "
                              "loss units."))
    args = parser.parse_args()

    # The graph-embedding set is fully separate (different workspace, its own run
    # list, single replica) and does not use ENCODING_RUNS. Split it out so a
    # graph-only invocation skips all encoding-run loading.
    run_sets = [s for s in args.sets if s != GRAPH_SET]
    if not run_sets:
        render_graph_embedding(args.output_base)
        print("\nDone.")
        return

    # Explicit color map per config short name. Keyed (not positional) so
    # adding/removing entries from ENCODING_RUNS does not shift the colors of
    # the existing series. The four `selected`-set configs use the canonical
    # Okabe-Ito palette in the order [blue, orange, green, yellow] requested
    # by the paper. The four `all`-set-only configs use the remaining
    # Okabe-Ito slots (pink, sky-blue, golden-orange, brown).
    colors = {
        # Selected set (paper-facing): one-hot, in-interm-out, edge-list, image.
        "encoding_qwen2_onehot":        "#0072B2",  # blue
        "encoding_qwen2_in_interm_out": "#D55E00",  # orange
        "encoding_qwen2_edge_list":     "#009E73",  # green
        "encoding_qwen3_image":         "#6A3D9A",  # deep violet
        # Additional runs that only appear in the "all" set:
        "encoding_qwen2_in_out":        "#CC79A7",  # pink
        "encoding_qwen3_onehot":        "#56B4E9",  # sky-blue
        "encoding_qwen3_in_interm_out": "#E69F00",  # gold
        "encoding_qwen3_edge_list":     "#A65628",  # brown
    }
    for k, *_ in ENCODING_RUNS:
        if k not in colors:
            raise ValueError(
                f"Missing color for ENCODING_RUNS entry {k!r}. Add it to the "
                f"`colors` dict above. Accepted keys: {sorted(colors)}."
            )

    print(f"Output base: {args.output_base}")
    print(f"Sets: {args.sets}")

    # Load each process-encoding run once.
    configs_by_key: dict[str, ConfigAggregate] = {}
    for key, campaign, label_sel, label_all, label_qwen3 in ENCODING_RUNS:
        cfg = load_config(key, campaign, label_sel, label_all, label_qwen3, colors[key])
        if cfg is None:
            print(f"  -> {key}: no replicas; skipping")
            continue
        configs_by_key[key] = cfg

    if not configs_by_key:
        print("ERROR: no replicas loaded for any config", file=sys.stderr)
        sys.exit(1)

    for set_name in run_sets:
        source = configs_by_key
        label_attr = SET_DEFS[set_name]
        # Filter to configs that have a label for this set
        configs_in_set = [
            c for c in (source.get(k) for k, *_ in ENCODING_RUNS)
            if c is not None and getattr(c, label_attr) is not None
        ]
        if not configs_in_set:
            print(f"\n[{set_name}] no eligible configs; skipping")
            continue

        out_dir = os.path.join(args.output_base, set_name)
        os.makedirs(out_dir, exist_ok=True)
        print(f"\n[{set_name}] -> {out_dir}")
        print(f"  configs: {[c.key for c in configs_in_set]}")

        # 1) val_loss
        fig = plot_val_loss(configs_in_set, set_name, label_attr,
                            y_scale=args.y_scale)
        out = os.path.join(out_dir, 'val_loss.pdf')
        # Override the global savefig.bbox='tight': save the FULL fixed canvas
        # (fig.bbox_inches) so W_pdf = figsize (7.0 in) and the on-page font is
        # the predictable standard 9 pt (tight crop would make it content-dependent).
        fig.savefig(out, bbox_inches=fig.bbox_inches)
        plt.close(fig)
        print(f"  wrote {out}")

        # 2) AUC grids: all topologies, then 2->2, then 2->3
        for fname, n_out, suffix in [
            ('auc_grid.pdf',      None, ''),
            ('auc_grid_2to2.pdf', 2,    r' (2 $\to$ 2)'),
            ('auc_grid_2to3.pdf', 3,    r' (2 $\to$ 3)'),
        ]:
            fig = plot_auc_grid(
                configs_in_set, label_attr,
                n_outgoing=n_out, title_suffix=suffix,
            )
            out = os.path.join(out_dir, fname)
            # Full canvas (no tight crop) so W_pdf = figsize (7.4) and the on-page
            # font is the predictable 9 pt.
            fig.savefig(out, bbox_inches=fig.bbox_inches)
            plt.close(fig)
            print(f"  wrote {out}")

    if GRAPH_SET in args.sets:
        render_graph_embedding(args.output_base)

    print("\nDone.")


if __name__ == '__main__':
    main()
