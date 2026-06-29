#!/usr/bin/env python
"""Per-"dataset-size" observable plots for the finetune study (appendix figures).

For each finetune dataset size (and the zero-shot "no finetune data" extreme),
render the two t-tbar observables for a hold-out process, overlaying the TEST
truth (black) with the generated distribution (mean +- std over replicas) of
each model shown in the *selected* AUC_data_efficiency plot.

Two processes, each with the two Fig-6-style observables:

  * ``gg_ttxh``  -> ``y_ttxh``  (rapidity of the t-tbar-H system) and
                    ``m_inv_tt`` (m_tt: threshold-and-tail, log-y).
  * ``gg_btxwp`` -> ``y_btxw``  (rapidity of the b-tbar-W+ system) and
                    ``m_inv_bw`` (m(b,W+): the intermediate TOP RESONANCE, a
                    Breit-Wigner peak at m_t ~ 173 GeV, since t -> b W+).

Two "size" modes, written side by side under ``observables/``:

  * ``ds_<size>/``  -- the finetune runs at that dataset size: truth + the 3
                       selected models (no-pretraining / one-hot / edge-list).
  * ``zeroshot/``   -- the pretrained encoding runs evaluated on the hold-out proc
                       with NO finetuning: truth + one-hot + edge-list (no
                       baseline -- a from-scratch model has no zero-shot).

Differences from Fig 6: NO uu->ttH reference, NO size text (the dir path carries
it). Everything else reuses ``plot_fig6`` verbatim (DY-matched geometry/fonts,
2-page density / pred-true ratio, the process label).

Run directories (user-supplied). These are appendix figures: the long-pretraining /
resonance modes consume runs that no shipped config produces out of the box.
Discovery follows the SAME convention as ``plot_finetune_efficiency.py`` -- under
``$JETLLM_RUNS`` (or ``--runs-root``), the finetune campaigns are named
``finetune_<variant>_<proc>`` and the from-scratch baseline ``finetune_baseline_<proc>``,
with ``<variant>`` matching a shipped finetune config (``qwen2_<encoding>`` /
``qwen3_image``); the ``*_long`` variants finetune from a longer-pretrained checkpoint.
Each campaign holds per-size run sub-dirs (``finetune_n<size>_r*`` /
``scratch_llm_n<size>_r*``) with a generated ``samples/``.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_fig6 as F  # noqa: E402

# Run-output root from the environment (see README); both the finetune runs and
# the pretrained process-encoding runs live under it.
RUNS_ROOT = os.environ.get(
    "JETLLM_RUNS", os.path.join(os.environ.get("JETLLM_ROOT", "."), "runs")
)
DEFAULT_OUT_BASE = "./plots/finetune_observables"

# --- gg_btxwp observables, injected into plot_fig6's observable library + label
# map so plot_panel can resolve them by key (verified ranges: m(bW+) median 173.0
# GeV, 92.6% within +-8 GeV; y symmetric, 99.9% within +-2.7).
F.OBSERVABLES["y_btxw"] = {
    "kind": "system_rapidity",
    "system": ["b", "t~", "w+"],
    "xlabel": r"$y_{b\bar{t}W^+}$",
    "auto_range_kind": "sym",
    "xrange": [-3.0, 3.0],
    "n_bins": 80,
    "label_loc": "upper right",
    "legend_loc": "upper left",
}
F.OBSERVABLES["m_inv_bw"] = {
    # m(b, W+) = the reconstructed top: a Breit-Wigner resonance at m_t ~ 173 GeV
    # (linear y -- a peak, unlike m_tt's log-y threshold-and-tail).
    "kind": "virtual_obs",
    "channel": 3,                    # mass channel of (b + W+)
    "components": ["b", "w+"],
    "xlabel": r"$m_{bW^+}$ [GeV]",
    "auto_range_kind": "pos",
    "xrange": [160.0, 190.0],     # tight on the peak (173 GeV); 5-95% is [167.5, 178.6]
    "n_bins": 80,
    "label_loc": "upper right",
    "legend_loc": "upper left",
    "panel_xmajor": [170, 180],   # interior only -- edge ticks collide across packed panels
    "panel_xminor": [165, 175, 185],
}
# Wide + log-y view of the top resonance (paragraph-3 merged figure): the narrow
# m_t spike on the broad continuum, so the failure to learn it shows across orders
# of magnitude. ~85-400 GeV spans threshold..tail (99.9% < ~400 for both procs).
F.OBSERVABLES["m_inv_bw_wide"] = {
    **F.OBSERVABLES["m_inv_bw"],
    "xrange": [90.0, 400.0],      # placeholder; the merged mode sets it from truth quantiles
    "logy": True,
    "ylog_floor": 1e-5,           # show the truth tail; below this is mostly single-run noise
    "n_bins": 90,
    # offset-log x: log10(m - threshold) expands the resonance, compresses the tail.
    # The merged mode fills bin_edges / x_ticks / xrange from the data at run time.
    "xscale": "log_relative",
    "x_offset": 84.0,             # just below the m_b + m_W+ threshold (~85.1 GeV)
}
F.PROCESS_LABELS["gg_btxwp"] = r"$gg \to b\bar{t}W^+$"
F.PROCESS_LABELS["uux_btxwp"] = r"$u\bar{u} \to b\bar{t}W^+$"   # in-training top-resonance reference

# plot_fig6's y_ttxh xrange is [-2.9, 3.1] -- sized for Fig 6, whose gg panel
# overlays the forward-boosted uu->ttH reference (y up to ~3.1). The finetune
# figures have NO such reference, so use a SYMMETRIC range matching the gg->ttH
# data (~[-2.85, 2.79]); otherwise the right side shows an empty margin while the
# left is tight. (Separate process from Fig 6, so Fig 6 keeps its range.)
# Also raise the top ylim (Fig 6 uses 0.62): the finetune efficiency figure has
# 4 legend entries (truth + 2 scratch + edge-list) and a ~0.56 peak, so the
# default headroom is too small and the upper-left legend overlaps the peak's
# rising flank. 0.74 opens enough empty space above the curves for the legend.
F.OBSERVABLES["y_ttxh"] = {
    **F.OBSERVABLES["y_ttxh"], "xrange": [-2.9, 2.9], "ylim": 0.82,
    "legend_ncol": 2, "label_loc": "lower center", "legend_loc": "upper center",
    # 2-col legend centered in the top headroom (balanced, not lopsided); tight
    # column gap + short handles.
    "legend_kwargs": {"columnspacing": 0.6, "handlelength": 1.1,
                      "handletextpad": 0.4, "borderaxespad": 0.4},
}

# Observables per process (the two Fig-6-style ones).
PROC_OBS = {
    "gg_ttxh":  ["y_ttxh", "m_inv_tt"],
    "gg_btxwp": ["y_btxw", "m_inv_bw"],
}

# Per variant-set (the AUC_data_efficiency.pdf subfolder), the models to overlay:
#   "finetune": (label, exp-dir template, run glob, color) -- {proc}/{size} filled.
#   "zeroshot": (label, pretrained-encoding-run dir, color) -- NO baseline.
# Colors/labels match plot_finetune_efficiency.VARIANT_STYLE. (Long-training and
# pretrained runs may have 1 run -> the drawing falls back to Poisson error bands.)
# Finetune run dirs follow the finetune_<variant>_<proc> convention, where
# <variant> matches the shipped finetune config (qwen2_<encoding> / qwen3_image);
# the "long" variants finetune from a longer-pretrained checkpoint (user-supplied).
VARIANT_SETS = {
    "selected": {
        "finetune": [
            ("scratch",        "finetune_baseline_{proc}",        "scratch_llm_n{size}_r*", "0.5"),
            ("one-hot",        "finetune_qwen2_onehot_{proc}",    "finetune_n{size}_r*",    "#0072B2"),
            ("edge-list",      "finetune_qwen2_edge_list_{proc}", "finetune_n{size}_r*",    "#009E73"),
        ],
        "zeroshot": [
            ("one-hot",   "encoding_qwen2_onehot",    "#0072B2"),
            ("edge-list", "encoding_qwen2_edge_list", "#009E73"),
        ],
    },
    "long": {
        "finetune": [
            ("scratch",        "finetune_baseline_{proc}",                    "scratch_llm_n{size}_r*", "0.5"),
            ("in-interm-out",  "finetune_qwen2_in_interm_out_long_{proc}",    "finetune_n{size}_r*",    "#D55E00"),
            ("edge-list",      "finetune_qwen2_edge_list_long_{proc}",        "finetune_n{size}_r*",    "#009E73"),
        ],
        "zeroshot": [
            ("in-interm-out", "encoding_qwen2_in_interm_out", "#D55E00"),
            ("edge-list",     "encoding_qwen2_edge_list",     "#009E73"),
        ],
    },
}
SIZES = ["2048", "5000", "10000", "20000", "50000", "100000", "full"]


def build_finetune(proc: str, size: str, finetune_spec) -> list[F.Experiment]:
    exps: list[F.Experiment] = []
    for label, dtmpl, gtmpl, color in finetune_spec:
        pattern = os.path.join(RUNS_ROOT, dtmpl.format(proc=proc), gtmpl.format(size=size))
        reps = sorted(d for d in glob.glob(pattern)
                      if os.path.isdir(os.path.join(d, "samples")))
        if not reps:
            print(f"  [skip] {label}: no replica samples for n{size}")
            continue
        exps.append(F.Experiment(name=label, run_dirs=reps, eval_dirs=reps, color=color))
        print(f"  {label:16s} {len(reps)} replicas")
    return exps


def build_zeroshot(zeroshot_spec) -> list[F.Experiment]:
    exps: list[F.Experiment] = []
    for label, mdir, color in zeroshot_spec:
        parent = os.path.join(RUNS_ROOT, mdir)
        exps.append(F.Experiment(name=label, run_dir=parent, multi_run=True, color=color))
        print(f"  {label:16s} {exps[-1].n_runs} runs (pretrained)")
    return exps


# Curated data-efficiency paper figure: the pretrained models at a SMALL finetune
# budget vs from-scratch at that budget AND a larger one -- shows "finetune@2k
# already beats from-scratch@10k". From-scratch is greyscale (light=small budget,
# dark=larger budget); the pretrained models keep their variant colors.
EFF_FINETUNE_SIZE = "2048"
EFF_SCRATCH_SIZES = ["2048", "10000"]
# Distinct colors for the two from-scratch budgets (was one grey solid/dashed,
# too close to truth=black and to each other). Both SOLID — color carries 2k vs
# 10k. Unused Okabe-Ito slots, so no clash with truth/edge-list or the
# representation colors. Order matches EFF_SCRATCH_SIZES (2k, 10k).
EFF_SCRATCH_COLORS = ["#56B4E9", "#E69F00"]    # 2k sky-blue, 10k orange
EFF_PRETRAINED_KEEP = ("edge-list",)  # which pretrained variants to show (one-hot dropped here)
_SHORT = {"2048": "2k", "5000": "5k", "10000": "10k", "20000": "20k",
          "50000": "50k", "100000": "100k", "full": "full"}


def build_efficiency(proc: str, vset: str = "selected") -> list[F.Experiment]:
    """Curve set: from-scratch at {2k,10k} (distinct colors, both solid) + the
    pretrained variants at 2k (their variant colors). The dataset size is in
    every label."""
    spec = VARIANT_SETS[vset]["finetune"]
    base = next(e for e in spec if "baseline" in e[1])
    pretrained = [e for e in spec if "baseline" not in e[1]]
    exps: list[F.Experiment] = []

    def _add(name, dtmpl, gtmpl, size, color, ls="solid"):
        pat = os.path.join(RUNS_ROOT, dtmpl.format(proc=proc), gtmpl.format(size=size))
        reps = sorted(d for d in glob.glob(pat) if os.path.isdir(os.path.join(d, "samples")))
        if not reps:
            print(f"  [skip] {name}: no samples for n{size}")
            return
        exps.append(F.Experiment(name=name, run_dirs=reps, eval_dirs=reps,
                                 color=color, linestyle=ls))
        print(f"  {name:24s} {len(reps)} replicas")

    # Order: pretrained kept variant(s) FIRST, then the two from-scratch budgets.
    # With truth prepended + a 2-column column-major legend this puts truth+edge-list
    # in the left column and BOTH scratch in the right column (see the y_ttxh
    # legend_ncol=2 override). Edge-list under scratch in draw order is fine — the
    # curves coincide near the peak.
    blabel, bdt, bgt, _ = base
    for label, dt, gt, color in pretrained:    # the kept pretrained variant(s) at the finetune budget
        if label not in EFF_PRETRAINED_KEEP:
            continue
        _add(f"{label} ({_SHORT[EFF_FINETUNE_SIZE]})", dt, gt, EFF_FINETUNE_SIZE, color)
    for size, color in zip(EFF_SCRATCH_SIZES, EFF_SCRATCH_COLORS):
        _add(f"{blabel} ({_SHORT[size]})", bdt, bgt, size, color)   # both solid
    return exps


# --- "long vs short pretraining" top-resonance figure -----------------------
# m(bW+) of gg_btxwp (the top Breit-Wigner peak) at three finetune budgets
# (zero-shot / 2k / 10k), comparing edge-list finetuned from the SHORT (base)
# vs LONG (long-pretrained) checkpoint. SAME color (edge-list green); short =
# solid, long = dashed. The from-scratch baseline (grey) is added for the two
# finetuned budgets only (a from-scratch model has no zero-shot). Shows that
# longer pretraining captures the top peak that then survives finetuning.
RESONANCE_PROC = "gg_btxwp"
RESONANCE_OBS = "m_inv_bw"
RESONANCE_GREEN = "#009E73"               # edge-list (matches VARIANT_STYLE)
RESONANCE_GREY = "0.5"                    # no pretraining
RESONANCE_LS_LEGEND = "0.3"              # dark grey: short/long linestyle key (colour-neutral)
RESONANCE_BUDGETS = ["2048", "10000"]     # finetuned cases (zero-shot is implicit)
_RES_CASE_LABEL = {"2048": "2k finetune events", "10000": "10k finetune events"}
_RES_FT = {  # finetune run dirs (RUNS_ROOT): edge-list short=base, long=long-pretrained, + baseline
    "short":    ("finetune_qwen2_edge_list_gg_btxwp",      "finetune_n{size}_r*"),
    "long":     ("finetune_qwen2_edge_list_long_gg_btxwp", "finetune_n{size}_r*"),
    "baseline": ("finetune_baseline_gg_btxwp",             "scratch_llm_n{size}_r*"),
}
_RES_ZS = {  # zero-shot pretrained runs (RUNS_ROOT): edge-list short / long, NO baseline
    "short": "encoding_qwen2_edge_list",
    "long":  "encoding_qwen2_edge_list",
}
# (key, legend label, linestyle) per pretraining length -- same green for both.
# Used by the appendix `merged` figure (green solid/dashed + size-shade ramp) and
# the standalone resonance/trainref figures -- DO NOT repurpose for merged2k.
_RES_PRETRAIN = [("short", "edge-list (short)", "solid"),
                 ("long",  "edge-list (long)",  "dashed")]
# merged2k (split): short/long encoded by COLOR,
# both solid, lowercase legend labels. Separate from _RES_PRETRAIN above.
MERGED2K_COLORS = {"short": "#009E73", "long": "#D55E00"}   # short green, long orange
# In-training analog of the held-out gg_btxwp (same b t~ w+ final state + [b,W+]
# top): the model TRAINED on this one, so its prediction is the resonance the
# transfer draws from (the in-training reference).
TRAINREF_PROC = "uux_btxwp"
# Truth quantiles that set the merged figure's shared x-window (so the resonance
# tails are visible instead of a hand-picked cut).
MERGED_QUANTILES = (0.002, 0.998)


def _res_finetune_exp(key: str, size: str, label: str, ls: str):
    dtmpl, gtmpl = _RES_FT[key]
    pat = os.path.join(RUNS_ROOT, dtmpl, gtmpl.format(size=size))
    reps = sorted(d for d in glob.glob(pat) if os.path.isdir(os.path.join(d, "samples")))
    if not reps:
        print(f"  [skip] {label} n{size}: no replica samples")
        return None
    color = RESONANCE_GREY if key == "baseline" else RESONANCE_GREEN
    print(f"  {label:20s} n{size:6s}: {len(reps)} replicas")
    return F.Experiment(name=label, run_dirs=reps, eval_dirs=reps, color=color, linestyle=ls)


def _zeroshot_pretrain_exps() -> list[F.Experiment]:
    """The pretrained edge-list models (short + long-pretrained), as multi-run
    experiments over the pretrained-run dirs. Used both for the hold-out zero-shot and
    (with a different proc) for the in-training prediction."""
    exps: list[F.Experiment] = []
    for key, label, ls in _RES_PRETRAIN:
        parent = os.path.join(RUNS_ROOT, _RES_ZS[key])
        exps.append(F.Experiment(name=label, run_dir=parent, multi_run=True,
                                 color=RESONANCE_GREEN, linestyle=ls))
    return exps


def _finetune_exps(size: str) -> list[F.Experiment]:
    """no-pretraining baseline + edge-list short + long, finetuned at one budget."""
    exps: list[F.Experiment] = []
    base = _res_finetune_exp("baseline", size, "no pretraining", "solid")
    if base is not None:
        exps.append(base)
    for key, label, ls in _RES_PRETRAIN:
        e = _res_finetune_exp(key, size, label, ls)
        if e is not None:
            exps.append(e)
    return exps


def _merged2k_intraining_exps() -> list[F.Experiment]:
    """In-training panel (uux_btxwp): short/long PRETRAINED (zero-shot) edge-list,
    short=green / long=orange, both solid."""
    exps: list[F.Experiment] = []
    for key in ("short", "long"):
        parent = os.path.join(RUNS_ROOT, _RES_ZS[key])
        exps.append(F.Experiment(name=key, run_dir=parent, multi_run=True,
                                 color=MERGED2K_COLORS[key], linestyle="solid"))
    return exps


def _merged2k_holdout_exps(size: str) -> list[F.Experiment]:
    """Hold-out panel (gg_btxwp): short/long edge-list FINETUNED at one budget,
    short=green / long=orange, both solid. No baseline."""
    exps: list[F.Experiment] = []
    for key in ("short", "long"):
        dtmpl, gtmpl = _RES_FT[key]
        pat = os.path.join(RUNS_ROOT, dtmpl, gtmpl.format(size=size))
        reps = sorted(d for d in glob.glob(pat) if os.path.isdir(os.path.join(d, "samples")))
        if not reps:
            print(f"  [skip] {key} n{size}: no samples")
            continue
        exps.append(F.Experiment(name=key, run_dirs=reps, eval_dirs=reps,
                                 color=MERGED2K_COLORS[key], linestyle="solid"))
    return exps


def _draw_pretraining_legend(ax, handles, labels):
    """In-panel legend for the split merged2k figure: a 'truth' row, a gap, a
    'pretraining:' sub-header at the line column, then the short/long rows
    (colored). Each multi-run arm shows its band as a filled swatch (Fig-9/12
    style). Colors/band flags are read from the collected (line[, band]) handles;
    labels[0] is assumed to be truth."""
    from matplotlib.patches import Rectangle
    fs = F.FONTSIZE_LEGEND
    x0, ln, pad, dy, gap = 0.04, 0.10, 0.02, 0.085, 0.03
    bh = dy * 0.6
    tx = x0 + ln + pad

    def color_band(h):
        elems = h if isinstance(h, tuple) else (h,)
        color = next((e.get_color() for e in elems if hasattr(e, "get_color")), "black")
        return color, len(elems) > 1     # >1 element (line + band) => show a band swatch

    def row(y, color, label, band):
        if band:
            ax.add_patch(Rectangle((x0, y - bh / 2), ln, bh, transform=ax.transAxes,
                                   facecolor=color, alpha=0.22, edgecolor="none",
                                   clip_on=False, zorder=2))
        ax.plot([x0, x0 + ln], [y, y], color=color, lw=1.6, transform=ax.transAxes,
                clip_on=False, solid_capstyle="round", zorder=3)
        ax.text(tx, y, label, transform=ax.transAxes, va="center", ha="left",
                fontsize=fs, zorder=3)

    top = 0.90                                        # inset from the top edge
    c0, b0 = color_band(handles[0])
    row(top, c0, labels[0], b0)                       # truth
    ax.text(x0, top - dy - gap, "pretraining:", transform=ax.transAxes,
            va="center", ha="left", fontsize=fs)      # sub-header
    for i, (h, l) in enumerate(zip(handles[1:], labels[1:])):
        c, b = color_band(h)
        row(top - (i + 2) * dy - gap, c, l, b)        # short, long


def build_resonance_cases() -> list[tuple[str, str, list[F.Experiment]]]:
    """(panel_label, proc, [experiments]) cases for the standalone hold-out figure:
    zero-shot (short + long), then each finetune budget (baseline + short + long)."""
    cases = [("zero-shot", RESONANCE_PROC, _zeroshot_pretrain_exps())]
    for size in RESONANCE_BUDGETS:
        cases.append((_RES_CASE_LABEL[size], RESONANCE_PROC, _finetune_exps(size)))
    return cases


def build_trainref() -> list[tuple[str, str, list[F.Experiment]]]:
    """Single in-training reference 'case' (uux_btxwp), labeled by the process."""
    return [(F.PROCESS_LABELS.get(TRAINREF_PROC, TRAINREF_PROC),
             TRAINREF_PROC, _zeroshot_pretrain_exps())]


def _quantile_xrange(cases, obs_key: str, qlo: float, qhi: float) -> list[float]:
    """Shared x-range from the TRUTH distribution(s): [min over procs of the qlo
    quantile, max over procs of the qhi quantile]. Lets the resonance + its tails set
    the window instead of a hand-picked cut. Uses each proc's own test truth."""
    import numpy as np
    spec = F.OBSERVABLES[obs_key]
    los, his, seen = [], [], set()
    for _, proc, exps in cases:
        if proc in seen:
            continue
        seen.add(proc)
        pdir = exps[0].parton_dir
        meta = F.load_metadata(pdir, proc)
        fn, _ = F.build_observable(meta, spec)
        _, test = F.load_truth(pdir, proc, exps[0].train_test_val, exps[0].subsample)
        v = fn(test).detach().cpu().numpy()
        los.append(float(np.quantile(v, qlo)))
        his.append(float(np.quantile(v, qhi)))
    return [min(los), max(his)]


def build_merged_cases() -> list[tuple[str, str, list[F.Experiment]]]:
    """Paragraph-3 merged figure: the in-training reference (uux_btxwp, the
    resonance the model learned) followed by the held-out gg_btxwp at each finetune
    budget (zero-shot / 2k / 10k). Panel 0 is a different process -> the page builder
    sets it off with an extra gap."""
    cases = [(F.PROCESS_LABELS.get(TRAINREF_PROC, TRAINREF_PROC),
              TRAINREF_PROC, _zeroshot_pretrain_exps()),
             ("zero-shot", RESONANCE_PROC, _zeroshot_pretrain_exps())]
    for size in RESONANCE_BUDGETS:
        cases.append((_RES_CASE_LABEL[size], RESONANCE_PROC, _finetune_exps(size)))
    return cases


# Green shades for the dataset-size ramp in the merged right panel (light -> dark
# = pretrained/zero-shot -> finetuned 2k -> finetuned 10k); solid = short, dashed =
# long pretraining. Widely spaced in lightness so the three are easy to tell apart.
RES_SIZE_RAMP = [("pretrained",      "zeroshot", "#46C39C"),
                 ("finetuned (2k)",  "2048",     "#1E8A66"),
                 ("finetuned (10k)", "10000",    "#0C5238")]
RES_SIZE_SHADES = [c for _, _, c in RES_SIZE_RAMP]
# Merged appendix figure: clarity over a 2-D encoding. ONE linestyle (solid) +
# 6 DISTINCT colors for the 3 sizes x short/long (was 3 near-identical green
# shades x solid/dashed). short = cool, long = warm (all Okabe-Ito, ≠ truth black).
MERGED6 = {
    ("zeroshot", "short"): "#56B4E9", ("zeroshot", "long"): "#E69F00",
    ("2048",     "short"): "#0072B2", ("2048",     "long"): "#D55E00",
    ("10000",    "short"): "#009E73", ("10000",    "long"): "#CC79A7",
}
MERGED_SIZE_LABEL = {"zeroshot": "zero-shot", "2048": "finetuned (2k)",
                     "10000": "finetuned (10k)"}


def _merged2_left_exps() -> list[F.Experiment]:
    """Left panel of the merged figure: in-training (uux) zero-shot short/long,
    colored to match the 'pretrained' row of MERGED6 (solid), so it's consistent
    with the hold-out panel's 6-color scheme."""
    exps: list[F.Experiment] = []
    for key in ("short", "long"):
        parent = os.path.join(RUNS_ROOT, _RES_ZS[key])
        exps.append(F.Experiment(name=f"{key}_zs", run_dir=parent, multi_run=True,
                                 color=MERGED6[("zeroshot", key)], linestyle="solid"))
    return exps


def build_merged2_right() -> list[F.Experiment]:
    """Right panel of the 2-panel merged figure: hold-out gg_btxwp with zero-shot /
    2k / 10k overlaid -- size = green shade (light->dark), short = solid / long =
    dashed. No baseline."""
    exps: list[F.Experiment] = []
    for _, size, _shade in RES_SIZE_RAMP:
        for key, _label, _ls in _RES_PRETRAIN:
            color = MERGED6[(size, key)]                    # distinct color per size x short/long
            if size == "zeroshot":
                parent = os.path.join(RUNS_ROOT, _RES_ZS[key])
                e = F.Experiment(name=f"{key}_zs", run_dir=parent, multi_run=True,
                                 color=color, linestyle="solid")
            else:
                dtmpl, gtmpl = _RES_FT[key]
                pat = os.path.join(RUNS_ROOT, dtmpl, gtmpl.format(size=size))
                reps = sorted(d for d in glob.glob(pat) if os.path.isdir(os.path.join(d, "samples")))
                if not reps:
                    print(f"  [skip] {key} n{size}: no samples")
                    continue
                e = F.Experiment(name=f"{key}_{size}", run_dirs=reps, eval_dirs=reps,
                                 color=color, linestyle="solid")
            exps.append(e)
    print(f"  right panel: {len(exps)} curves (3 sizes x short/long)")
    return exps


def _resonance_page(cases, obs_key, with_ratio, legend_draw=None):
    """One page of a 1xN resonance figure. ``cases`` = [(panel_label, proc,
    [experiments])]; panels may be DIFFERENT processes (in-training vs hold-out),
    sharing one observable, y-axis, and a legend on top. The first panel is set off
    by an extra gap when its process differs from the rest. ``with_ratio`` adds the
    pred/true sub-panel; per-panel geometry/fonts = a Fig-6 single panel."""
    import matplotlib.pyplot as plt
    from matplotlib.legend_handler import HandlerTuple

    N = len(cases)
    GAP = 0.12                      # inter-panel gap (panels share the y-axis)
    procs = [p for _, p, _ in cases]
    SEP = 0.55 if (N > 1 and procs[0] != procs[-1]) else 0.0   # set the in-training panel apart
    obs_spec = F.OBSERVABLES[obs_key]
    logy = bool(obs_spec.get("logy", False))
    log_rel = obs_spec.get("xscale") == "log_relative"   # ticks handled by _overlay, not here
    x_explicit = "xrange" in obs_spec
    xmajor, xminor = obs_spec.get("panel_xmajor"), obs_spec.get("panel_xminor")
    # Log-y panels: the 10^{-n} tick labels are wider than the linear ticks
    # MARGIN_L was sized for, so the rotated "density" label would clip off the left
    # canvas edge. Give a little extra left room; keep W = FIG_W (so the on-page
    # font scaling is unchanged) by shrinking the axes width instead of the canvas.
    ml = F.MARGIN_L + (0.20 if logy else 0.0)
    aw = (F.FIG_W - ml - F.MARGIN_R) if N == 1 else \
         (2 * F.FIG_W - ml - F.MARGIN_R - 2 * GAP) / 3   # N>=2: kinematics per-panel width
    W = ml + N * aw + (N - 1) * GAP + SEP + F.MARGIN_R
    n_leg = max(len(exps) for _, _, exps in cases) + 1   # +1 for truth (merged=4, single=3)
    legend_strip = 0.30 if N == 1 else 0.85    # single panel: in-panel legend, just a top margin
    if with_ratio:
        total = F.H_RATIO - F.MARGIN_T - F.MARGIN_B
        rd, rr = F.RATIO_HEIGHT_RATIOS
        dens_h, rat_h = total * rd / (rd + rr), total * rr / (rd + rr)
    else:
        dens_h, rat_h, total = F.H_NORATIO - F.MARGIN_T - F.MARGIN_B, 0.0, None
    H = F.MARGIN_B + (total if with_ratio else dens_h) + legend_strip
    fig = plt.figure(figsize=(W, H))

    tops: list = []
    legend_src = None
    for i, (case_label, cproc, exps) in enumerate(cases):
        x0 = ml + i * (aw + GAP) + (SEP if i >= 1 else 0.0)
        if with_ratio:
            ax_top = fig.add_axes([x0 / W, (F.MARGIN_B + rat_h) / H, aw / W, dens_h / H])
            ax_mid = fig.add_axes([x0 / W, F.MARGIN_B / H, aw / W, rat_h / H], sharex=ax_top)
        else:
            ax_top = fig.add_axes([x0 / W, F.MARGIN_B / H, aw / W, dens_h / H])
            ax_mid = None
        meta = F.load_metadata(exps[0].parton_dir, cproc)
        fn, defaults = F.build_observable(meta, obs_spec)
        style = {k: obs_spec[k] for k in F._PLOT_STYLE_KEYS if k in obs_spec}
        bins = F._resolve_special_bins(style, defaults, int(defaults.get("n_bins", 90)))
        plot_xrange = ((defaults.get("xrange") if x_explicit else None)
                       if bins is not None else defaults.get("xrange"))
        collected: list = []
        F._overlay_into_axes(
            experiments=exps, proc=cproc, observable=fn,
            xlabel=defaults.get("xlabel", obs_key), ax_top=ax_top, ax_mid=ax_mid, ax_bot=None,
            bins=bins, xrange=plot_xrange, n_bins=int(defaults.get("n_bins", 90)),
            logy=logy, logx=bool(defaults.get("logx", False)),
            xscale=str(style.get("xscale", "linear")), x_offset=style.get("x_offset"),
            x_ticks=style.get("x_ticks"), x_minor_ticks=style.get("x_minor_ticks"),
            title=None, show_train=False, truth_only=False, reference_truths=[],
            show_legend=False, legend_outside=False, use_latex=False,
            auto_range_kind=defaults.get("auto_range_kind", "linear"),
            xrange_is_explicit=x_explicit, ylabel=F.DEFAULT_YLABEL,
            suppress_ylabel=(i > 0),
            show_delta_panels=with_ratio, collect_legend=collected,
        )
        if i > 0:
            ax_top.set_yticklabels([])
            if ax_mid is not None:
                ax_mid.set_yticklabels([])
        lloc = obs_spec.get("label_loc", "upper right")
        lx, ly, lha, lva = F._LABEL_POS.get(lloc, F._LABEL_POS["upper right"])
        ax_top.text(lx, ly, case_label, transform=ax_top.transAxes,
                    ha=lha, va=lva, multialignment="left", fontsize=F.FONTSIZE)
        # Interior x-ticks (from the obs spec): the range-endpoint ticks of adjacent
        # packed panels otherwise collide. Set on the bottom axis -> shared to the top.
        bottom_ax = ax_mid if ax_mid is not None else ax_top
        if xmajor is not None and not log_rel:
            bottom_ax.set_xticks(xmajor)
        if xminor is not None and not log_rel:
            bottom_ax.set_xticks(xminor, minor=True)
        if plot_xrange:
            ax_top.set_xlim(plot_xrange[0], plot_xrange[1])
        tops.append(ax_top)
        if legend_src is None and len(exps) + 1 >= n_leg:
            legend_src = collected

    if logy:                          # shared log y-axis across panels
        import numpy as np
        import matplotlib.ticker as mticker
        ymax = max(ax.get_ylim()[1] for ax in tops)
        floor = obs_spec.get("ylog_floor")
        ymin = floor if floor is not None else min(ax.get_ylim()[0] for ax in tops)
        # Drop the bottom decade (floor) major tick: its label collides with the
        # ratio panel's "pred/true". Keep the full range (tail preserved) by only
        # removing the tick, not raising the floor.
        lo_e = int(np.floor(np.log10(ymin) + 1e-9))
        hi_e = int(np.floor(np.log10(ymax) + 1e-9))
        decades = [10.0 ** e for e in range(lo_e + 1, hi_e + 1)]
        for ax in tops:
            ax.set_ylim(ymin, ymax)
            ax.yaxis.set_major_locator(mticker.FixedLocator(decades))
    else:
        ymax = max(ax.get_ylim()[1] for ax in tops)    # shared linear density scale
        for ax in tops:
            ax.set_ylim(0.0, ymax)

    handles, labels = (legend_src or collected)[0]
    if N == 1 and legend_draw is not None:   # custom in-panel legend (e.g. merged2k)
        legend_draw(tops[0], handles, labels)
    elif N == 1:                    # single panel: legend inside, upper-left, no top strip
        tops[0].legend(handles, labels, loc="upper left", frameon=False,
                       fontsize=F.FONTSIZE_LEGEND, handlelength=1.8, borderaxespad=0.6,
                       handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)})
    else:
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99),
                   ncol=n_leg, frameon=False, fontsize=F.FONTSIZE_LEGEND,
                   columnspacing=1.4, handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)})
    return fig


def render_resonance_combined(cases, obs_key, outpath, legend_draw=None) -> None:
    """2-page PDF (density / +ratio) of the 1xN resonance figure."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    with PdfPages(outpath) as pdf:
        for with_ratio in (False, True):
            fig = _resonance_page(cases, obs_key, with_ratio, legend_draw=legend_draw)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"  saved {outpath} (2 pages: density / +ratio)")


def _draw_resonance_legend(ax):
    """Manual legend for the merged appendix figure — a VERTICAL list in the same
    style as the body legends: 'truth', then 'short'/'long' sub-headers
    each with the 3 finetune sizes (pretrained/2k/10k). Every entry is a filled
    ±std band SWATCH behind a solid line, in that curve's distinct `MERGED6` color
    (one linestyle, distinct colors)."""
    from matplotlib.patches import Rectangle
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fs = F.FONTSIZE_LEGEND
    ln, pad, bh = 0.20, 0.05, 0.045         # line length, text pad, band-swatch height

    def row(y, color, label, x0=0.0):
        ax.add_patch(Rectangle((x0, y - bh / 2), ln, bh, transform=ax.transAxes,
                               facecolor=color, alpha=0.22, edgecolor="none"))
        ax.plot([x0, x0 + ln], [y, y], color=color, lw=1.8, transform=ax.transAxes,
                solid_capstyle="round")
        ax.text(x0 + ln + pad, y, label, transform=ax.transAxes, va="center",
                ha="left", fontsize=fs)

    y, dy = 0.95, 0.088
    row(y, "black", "truth"); y -= dy * 1.5
    for grp in ("short", "long"):
        ax.text(0.0, y, f"{grp} pretraining:", transform=ax.transAxes,
                va="center", ha="left", fontsize=fs); y -= dy
        for _lbl, size, _shade in RES_SIZE_RAMP:
            row(y, MERGED6[(size, grp)], MERGED_SIZE_LABEL[size]); y -= dy   # left-aligned, no indent
        y -= dy * 0.5


def _merged2_page(cases, obs_key, with_ratio):
    """2-panel resonance page (left in-training | right hold-out, 3 sizes overlaid)
    with a manual legend (``_draw_resonance_legend``) in a strip to the RIGHT of the
    panels. Panels share the (log) y-axis and offset-log x-axis."""
    import matplotlib.pyplot as plt

    N = len(cases)                 # 2
    GAP = 0.45                     # gap between the two (different-process) panels
    aw = 4.2
    obs_spec = F.OBSERVABLES[obs_key]
    logy = bool(obs_spec.get("logy", False))
    x_explicit = "xrange" in obs_spec
    # Log-y panels need extra left room for the wide 10^{-n} ticks so "density"
    # isn't clipped; keep total W (and the on-page font) fixed by trimming the
    # legend strip by the same amount.
    lpad = 0.18 if logy else 0.0
    ml = F.MARGIN_L + lpad
    legend_w = 3.4 - lpad          # vertical list; fits the side-by-side short/long handle
    W = ml + N * aw + (N - 1) * GAP + legend_w + F.MARGIN_R
    top_margin = 0.30              # no top legend now -- just a small margin
    if with_ratio:
        total = F.H_RATIO - F.MARGIN_T - F.MARGIN_B
        rd, rr = F.RATIO_HEIGHT_RATIOS
        dens_h, rat_h = total * rd / (rd + rr), total * rr / (rd + rr)
    else:
        dens_h, rat_h, total = F.H_NORATIO - F.MARGIN_T - F.MARGIN_B, 0.0, None
    H = F.MARGIN_B + (total if with_ratio else dens_h) + top_margin
    fig = plt.figure(figsize=(W, H))

    tops = []
    for i, (case_label, cproc, exps) in enumerate(cases):
        x0 = ml + i * (aw + GAP)
        if with_ratio:
            ax_top = fig.add_axes([x0 / W, (F.MARGIN_B + rat_h) / H, aw / W, dens_h / H])
            ax_mid = fig.add_axes([x0 / W, F.MARGIN_B / H, aw / W, rat_h / H], sharex=ax_top)
        else:
            ax_top = fig.add_axes([x0 / W, F.MARGIN_B / H, aw / W, dens_h / H])
            ax_mid = None
        meta = F.load_metadata(exps[0].parton_dir, cproc)
        fn, defaults = F.build_observable(meta, obs_spec)
        style = {k: obs_spec[k] for k in F._PLOT_STYLE_KEYS if k in obs_spec}
        bins = F._resolve_special_bins(style, defaults, int(defaults.get("n_bins", 90)))
        plot_xrange = ((defaults.get("xrange") if x_explicit else None)
                       if bins is not None else defaults.get("xrange"))
        F._overlay_into_axes(
            experiments=exps, proc=cproc, observable=fn,
            xlabel=defaults.get("xlabel", obs_key), ax_top=ax_top, ax_mid=ax_mid, ax_bot=None,
            bins=bins, xrange=plot_xrange, n_bins=int(defaults.get("n_bins", 90)),
            logy=logy, logx=bool(defaults.get("logx", False)),
            xscale=str(style.get("xscale", "linear")), x_offset=style.get("x_offset"),
            x_ticks=style.get("x_ticks"), x_minor_ticks=style.get("x_minor_ticks"),
            title=None, show_train=False, truth_only=False, reference_truths=[],
            show_legend=False, legend_outside=False, use_latex=False,
            auto_range_kind=defaults.get("auto_range_kind", "linear"),
            xrange_is_explicit=x_explicit, ylabel=F.DEFAULT_YLABEL,
            suppress_ylabel=(i > 0), show_delta_panels=with_ratio, collect_legend=None,
        )
        if i > 0:
            ax_top.set_yticklabels([])
            if ax_mid is not None:
                ax_mid.set_yticklabels([])
        lloc = obs_spec.get("label_loc", "upper right")
        lx, ly, lha, lva = F._LABEL_POS.get(lloc, F._LABEL_POS["upper right"])
        ax_top.text(lx, ly, case_label, transform=ax_top.transAxes,
                    ha=lha, va=lva, fontsize=F.FONTSIZE)
        # in-training (left, uux) vs hold-out (right, gg) tag in the free top-left corner
        panel_tag = "in-training" if cproc == TRAINREF_PROC else "hold-out"
        ulx, uly, ulha, ulva = F._LABEL_POS["upper left"]
        ax_top.text(ulx, uly, panel_tag, transform=ax_top.transAxes,
                    ha=ulha, va=ulva, fontsize=F.FONTSIZE)
        if plot_xrange:
            ax_top.set_xlim(plot_xrange[0], plot_xrange[1])
        tops.append(ax_top)

    if logy:
        import numpy as np
        import matplotlib.ticker as mticker
        ymax = max(ax.get_ylim()[1] for ax in tops)
        floor = obs_spec.get("ylog_floor")
        ymin = floor if floor is not None else min(ax.get_ylim()[0] for ax in tops)
        # Drop the bottom decade (floor) major tick: its label collides with the
        # ratio panel's "pred/true"; keep the range so the tail is preserved.
        lo_e = int(np.floor(np.log10(ymin) + 1e-9))
        hi_e = int(np.floor(np.log10(ymax) + 1e-9))
        decades = [10.0 ** e for e in range(lo_e + 1, hi_e + 1)]
        for ax in tops:
            ax.set_ylim(ymin, ymax)
            ax.yaxis.set_major_locator(mticker.FixedLocator(decades))
    else:
        ymax = max(ax.get_ylim()[1] for ax in tops)
        for ax in tops:
            ax.set_ylim(0.0, ymax)

    lx0 = ml + N * aw + (N - 1) * GAP + 0.25
    lax = fig.add_axes([lx0 / W, F.MARGIN_B / H, (legend_w - 0.35) / W, dens_h / H])
    _draw_resonance_legend(lax)
    return fig


def render_merged2_combined(left_exps, right_exps, obs_key, outpath) -> None:
    """2-page PDF of the 2-panel merged figure (left in-training | right hold-out 3
    sizes). Legend (right, manual): truth + the three size shades, then a short/long
    block (solid over dashed) with a single 'pretraining' label spanning both."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    cases = [(F.PROCESS_LABELS.get(TRAINREF_PROC, TRAINREF_PROC), TRAINREF_PROC, left_exps),
             (F.PROCESS_LABELS.get(RESONANCE_PROC, RESONANCE_PROC), RESONANCE_PROC, right_exps)]
    os.makedirs(os.path.dirname(outpath) or ".", exist_ok=True)
    with PdfPages(outpath) as pdf:
        for with_ratio in (False, True):
            fig = _merged2_page(cases, obs_key, with_ratio)
            pdf.savefig(fig)
            plt.close(fig)
    print(f"  saved {outpath} (2 pages: density / +ratio)")


def render(exps: list[F.Experiment], proc: str, obs_keys: list[str], outdir: str) -> None:
    os.makedirs(outdir, exist_ok=True)
    for obs in obs_keys:
        panel = F.PanelSpec(proc, "test", obs)   # compare_truth_folders=() -> no reference
        F.plot_panel(exps, panel, os.path.join(outdir, f"{proc}_{obs}.pdf"))


def run(out_base: str, procs: list[str], vsets: list[str], modes: list[str],
        sizes: list[str], obs_filter: list[str] | None = None) -> None:
    F.configure_matplotlib(use_latex=False)
    for proc in procs:
        obs_keys = [o for o in PROC_OBS[proc] if not obs_filter or o in obs_filter]
        if not obs_keys:
            continue
        for vset in vsets:
            spec = VARIANT_SETS[vset]
            base = os.path.join(out_base, proc, vset, "observables")
            if "ds" in modes:
                for size in sizes:
                    print(f"== {proc} {vset} ds_{size} ==")
                    exps = build_finetune(proc, size, spec["finetune"])
                    if exps:
                        render(exps, proc, obs_keys, os.path.join(base, f"ds_{size}"))
            if "zeroshot" in modes:
                print(f"== {proc} {vset} zeroshot ==")
                render(build_zeroshot(spec["zeroshot"]), proc, obs_keys,
                       os.path.join(base, "zeroshot"))
            if "efficiency" in modes:
                print(f"== {proc} {vset} efficiency ==")
                # Split into one single-observable PDF per observable (in-panel
                # legend), assembled side-by-side in LaTeX like fig:uuvsggcomparison
                # -> <base>/efficiency/{proc}_{y_ttxh,m_inv_tt}.pdf (page 2).
                exps = build_efficiency(proc, vset)
                if exps:
                    render(exps, proc, obs_keys, os.path.join(base, "efficiency"))

    if "resonance" in modes:   # standalone hold-out gg_btxwp m(bW+): zero-shot / 2k / 10k
        print("== resonance: gg_btxwp m(bW+) short vs long pretraining ==")
        out = os.path.join(out_base, RESONANCE_PROC, "long", "observables", "resonance.pdf")
        render_resonance_combined(build_resonance_cases(), RESONANCE_OBS, out)

    if "trainref" in modes:    # standalone in-training reference: uux_btxwp m(bW+)
        print("== trainref: uux_btxwp m(bW+) in-training reference ==")
        out = os.path.join(out_base, RESONANCE_PROC, "long", "observables", "resonance_intraining.pdf")
        render_resonance_combined(build_trainref(), RESONANCE_OBS, out)

    if "merged" in modes:      # paragraph-3 figure: 2 panels, in-training | hold-out (3 sizes overlaid)
        print("== merged: in-training uux_btxwp | hold-out gg_btxwp (zero-shot/2k/10k overlaid) ==")
        import numpy as np
        left_exps = _merged2_left_exps()            # in-training uux: pretrained short/long (MERGED6 colors)
        right_exps = build_merged2_right()          # hold-out gg: 3 sizes x short/long, distinct colors
        spec = F.OBSERVABLES["m_inv_bw_wide"]
        qlo, qhi = MERGED_QUANTILES
        qcases = [("", TRAINREF_PROC, left_exps), ("", RESONANCE_PROC, right_exps)]
        lo, hi = _quantile_xrange(qcases, "m_inv_bw_wide", qlo, qhi)
        off = spec["x_offset"]
        spec["xrange"] = [lo, hi]
        spec["bin_edges"] = (off + np.geomspace(lo - off, hi - off, spec["n_bins"] + 1)).tolist()
        spec["x_ticks"] = [t for t in (100, 150, 200, 300, 400, 500, 700, 1000) if lo * 1.05 < t < hi * 0.96]
        spec["x_minor_ticks"] = [t for t in (90, 120, 250, 350, 450, 600, 800) if lo < t < hi]
        print(f"   quantile x-range [{qlo:.1%}, {qhi:.1%}] = [{lo:.0f}, {hi:.0f}] GeV, offset-log off={off}")
        out = os.path.join(out_base, RESONANCE_PROC, "long", "observables", "resonance_merged.pdf")
        render_merged2_combined(left_exps, right_exps, "m_inv_bw_wide", out)

    if "merged2k" in modes:    # split: in-training | hold-out @2k
        print("== merged2k: split in-training uux_btxwp | hold-out gg_btxwp m(bW+) @2k ==")
        import numpy as np
        left_exps = _merged2k_intraining_exps()      # in-training uux: short/long pretrained
        right_exps = _merged2k_holdout_exps("2048")  # hold-out gg: short/long finetuned 2k
        spec = F.OBSERVABLES["m_inv_bw_wide"]
        qlo, qhi = MERGED_QUANTILES
        qcases = [("", TRAINREF_PROC, left_exps), ("", RESONANCE_PROC, right_exps)]
        lo, hi = _quantile_xrange(qcases, "m_inv_bw_wide", qlo, qhi)
        off = spec["x_offset"]
        spec["xrange"] = [lo, hi]
        spec["bin_edges"] = (off + np.geomspace(lo - off, hi - off, spec["n_bins"] + 1)).tolist()
        spec["x_ticks"] = [t for t in (100, 150, 200, 300, 400, 500, 700, 1000) if lo * 1.05 < t < hi * 0.96]
        spec["x_minor_ticks"] = [t for t in (90, 120, 250, 350, 450, 600, 800) if lo < t < hi]
        print(f"   shared x-range [{qlo:.1%}, {qhi:.1%}] = [{lo:.0f}, {hi:.0f}] GeV, offset-log off={off}")
        odir = os.path.join(out_base, RESONANCE_PROC, "long", "observables")
        intrain_tag = "in-training\n" + F.PROCESS_LABELS.get(TRAINREF_PROC, TRAINREF_PROC)
        holdout_tag = "hold-out\n" + F.PROCESS_LABELS.get(RESONANCE_PROC, RESONANCE_PROC)
        render_resonance_combined([(intrain_tag, TRAINREF_PROC, left_exps)], "m_inv_bw_wide",
                                  os.path.join(odir, "resonance_2k_intraining.pdf"),
                                  legend_draw=_draw_pretraining_legend)
        render_resonance_combined([(holdout_tag, RESONANCE_PROC, right_exps)], "m_inv_bw_wide",
                                  os.path.join(odir, "resonance_2k_holdout.pdf"),
                                  legend_draw=_draw_pretraining_legend)


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", "--out-base", dest="out_base", default=DEFAULT_OUT_BASE,
                   help=f"output base dir for the figures (default: {DEFAULT_OUT_BASE})")
    p.add_argument("--runs-root", default=RUNS_ROOT,
                   help="run-output root holding the finetune / encoding runs "
                        "(default: $JETLLM_RUNS)")
    p.add_argument("--procs", nargs="*", default=list(PROC_OBS), choices=list(PROC_OBS))
    p.add_argument("--variant-sets", nargs="*", default=["selected"],
                   choices=list(VARIANT_SETS),
                   help="AUC subfolder model sets to plot (default: selected)")
    p.add_argument("--modes", nargs="*", default=["ds", "zeroshot"],
                   choices=["ds", "zeroshot", "efficiency", "resonance", "trainref", "merged", "merged2k"])
    p.add_argument("--sizes", nargs="*", default=SIZES)
    p.add_argument("--obs", nargs="*", default=None,
                   help="restrict to these observable keys (default: all for the proc)")
    return p.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    RUNS_ROOT = a.runs_root   # rebind the module global the discovery helpers read
    run(a.out_base, a.procs, a.variant_sets, a.modes, a.sizes, obs_filter=a.obs)
