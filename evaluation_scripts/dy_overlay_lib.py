"""Shared library for the Drell-Yan overlay plots.

Provides:
  * the Run / truth loader,
  * observable extractors (virtual_obs for m_ee, particle_obs for pT, ...),
  * `density(values, bins)` and `replica_meanstd(...)` helpers,
  * `draw_proc_panel(...)` — a (hist + pred/test ratio subpanel) drawing
    primitive used by plot_dy_figA.py (per-config mean+-std bands).

plot_dy_figA.py imports this; it does not produce figures on its own.
"""
import os
import sys
import math
import json
import glob
import shutil
import subprocess
from dataclasses import dataclass, field
from typing import Callable, Optional

# --- make src/ importable regardless of CWD ---
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
REPO_ROOT = _REPO_ROOT

import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.legend_handler import HandlerTuple

from omegaconf import OmegaConf
from src.utils.momenta import (
    fourmomenta_to_PtPhiEtaM_pt,
    delta_eta_pt,
    delta_phi_pt,
    delta_r_pt,
)


# ---------------------------------------------------------------------------
# Matplotlib style (LaTeX only if a working binary exists)
# ---------------------------------------------------------------------------
def _find_latex_binary() -> Optional[str]:
    latex_bin = shutil.which("latex")
    if latex_bin:
        return latex_bin
    for cand in (
        "/usr/bin/latex",
        "/usr/local/bin/latex",
        "/opt/homebrew/bin/latex",
        "/Library/TeX/texbin/latex",
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _enable_latex_if_available() -> bool:
    latex_bin = _find_latex_binary()
    if not latex_bin:
        return False
    latex_dir = os.path.dirname(latex_bin)
    if latex_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = latex_dir + os.pathsep + os.environ.get("PATH", "")
    # matplotlib usetex also needs dvipng (and gs); without them it crashes at
    # *draw* time, so bail out to mathtext if either is missing.
    if not shutil.which("dvipng"):
        return False
    try:
        subprocess.run(
            [latex_bin, "--version"], check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    except Exception:
        return False
    return True


USE_LATEX = _enable_latex_if_available()
plt.rcParams["font.family"] = "serif"
# Match mathtext ($m_{ee}$, $p_{T,e}$, $m_Z$, ratio label) to the serif body font;
# the default 'dejavusans' rendered math in a different (sans) face (matters only
# when not using real LaTeX).
plt.rcParams["mathtext.fontset"] = "dejavuserif"
plt.rcParams["text.usetex"] = USE_LATEX
if USE_LATEX:
    plt.rcParams["text.latex.preamble"] = (
        r"\usepackage[bitstream-charter]{mathdesign} \usepackage{amsmath}"
    )

# Plot standard: on-page target T=9 pt (caption is
# 10.5 pt, measured from the compiled paper). DY split-panel geometry: the PDF is
# saved at the FULL figsize width W=6.9 in (NO bbox_inches="tight" — see the save
# path in plot_dy_figA; tight crop made linear/log panels unequal), included at
# f=0.495 \linewidth, L=5.906 in => source = 9*6.9/(0.495*5.906) ~= 21.2 pt.
# One uniform size for every text element (labels/legend/ticks).
FONTSIZE, FONTSIZE_LEGEND, TICKLABELSIZE = 21.2, 21.2, 21.2
TRAIN_COLOR = "black"
TEST_COLOR = "#0343DE"
DEFAULT_GEN_COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]
OKABELITO = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00",
    "#56B4E9", "#F0E442", "#000000", "#A65628",
]


# ---------------------------------------------------------------------------
# Run / truth loader
# ---------------------------------------------------------------------------
def _resolve_run_dir(path: str) -> str:
    """Accept an exp_name dir (containing LLM_* / <name>_* run dirs) or a concrete
    run dir; return the latest run dir if a parent is given."""
    path = os.path.abspath(path)
    if os.path.isfile(os.path.join(path, "config.yaml")):
        return path
    candidates = sorted(
        glob.glob(os.path.join(path, "LLM_*")) + glob.glob(os.path.join(path, "*_*"))
    )
    candidates = [c for c in candidates if os.path.isfile(os.path.join(c, "config.yaml"))]
    if not candidates:
        raise FileNotFoundError(f"No config.yaml found in or under {path}")
    return candidates[-1]


def process_meta(parton_dir: str, proc: str) -> dict:
    """Read the per-process metadata.json (virtuals, outgoing names, masses)."""
    meta_path = os.path.join(parton_dir, "processes", proc, "metadata.json")
    with open(meta_path) as f:
        m = json.load(f)
    m["_proc"] = proc
    m["virtuals"] = m.get("virtuals", [])
    m["virtual_names"] = [
        "".join(m["outgoing"][i] for i in comp) for comp in m["virtuals"]
    ]
    return m


@dataclass
class Run:
    path: str
    label: str
    color: Optional[str] = None
    run_idx: int = 0
    # Explicit sample-file overrides (abs paths); when set, used instead of the
    # default samples/samples_{run_idx}_{proc}.npy.npz lookup.  Keyed by proc.
    sample_override: dict = field(default_factory=dict)

    cfg: OmegaConf = field(init=False, repr=False)
    run_dir: str = field(init=False, repr=False)
    parton_dir: str = field(init=False, repr=False)
    train_test_val: tuple = field(init=False, repr=False)
    subsample: Optional[int] = field(init=False, repr=False)

    def __post_init__(self):
        self.run_dir = _resolve_run_dir(self.path)
        self.cfg = OmegaConf.load(os.path.join(self.run_dir, "config.yaml"))
        base_dir = self.cfg.get("base_dir", ".")
        parton_dir = self.cfg.data.get("parton_dir")
        if parton_dir is None:
            raise KeyError("cfg.data.parton_dir missing in run config")
        if not os.path.isabs(parton_dir):
            parton_dir = os.path.normpath(os.path.join(REPO_ROOT, base_dir, parton_dir))
        self.parton_dir = parton_dir
        self.train_test_val = tuple(self.cfg.data.train_test_val)
        self.subsample = self.cfg.data.get("subsample", None)

    def samples_path(self, proc: str) -> str:
        if proc in self.sample_override:
            return self.sample_override[proc]
        return os.path.join(
            self.run_dir, "samples", f"samples_{self.run_idx}_{proc}.npy.npz"
        )

    def load_samples(self, proc: str, sample_path: str = None) -> torch.Tensor:
        """Generated fourmomenta (N, P, 4) for one process."""
        p = sample_path if sample_path is not None else self.samples_path(proc)
        if not os.path.isfile(p):
            raise FileNotFoundError(
                f"No saved samples at {p}. Did this run finish evaluation with "
                f"evaluation.save_samples=true?"
            )
        data = np.load(p)
        return torch.from_numpy(data["samples_raw"]).to(torch.float64)


_TRUTH_CACHE: dict = {}


def load_truth(parton_dir, proc, train_test_val, subsample=None):
    """(train, test) truth fourmomenta (N, P, 4), mirroring PartonDataset.load:
    subsample first, then split by train_test_val=[train, val, test]."""
    key = (os.path.abspath(parton_dir), proc, tuple(train_test_val), subsample)
    if key in _TRUTH_CACHE:
        return _TRUTH_CACHE[key]
    raw = np.load(os.path.join(parton_dir, "processes", proc, "momenta.npy"))
    if subsample is not None:
        raw = raw[:subsample]
    if raw.ndim == 2:
        raw = raw.reshape(raw.shape[0], raw.shape[1] // 4, 4)
    n = raw.shape[0]
    n_trn = int(n * train_test_val[0])
    n_val = int(n * train_test_val[-1])
    train = torch.from_numpy(raw[:n_trn]).to(torch.float64)
    test = torch.from_numpy(raw[n_trn + n_val:]).to(torch.float64)
    _TRUTH_CACHE[key] = (train, test)
    return train, test


# ---------------------------------------------------------------------------
# Observables
# ---------------------------------------------------------------------------
Observable = Callable[[torch.Tensor], torch.Tensor]
_OBS_NAMES = ["p_T", "\\phi", "\\eta", "m"]


def particle_obs(particle_idx: int, channel: int, name: Optional[str] = None):
    def _f(ev):
        x = fourmomenta_to_PtPhiEtaM_pt(ev)
        return x[:, particle_idx, channel].to(torch.float64)
    _f.__name__ = name or f"{_OBS_NAMES[channel]}_p{particle_idx}"
    return _f


def virtual_obs(components, channel: int, name: Optional[str] = None):
    """(p_T, phi, eta, m) of a virtual from summing daughter fourmomenta;
    channel=3 is the invariant mass."""
    comp = list(components)
    def _f(ev):
        v = ev[..., comp, :].sum(dim=-2)
        x = fourmomenta_to_PtPhiEtaM_pt(v)
        return x[:, channel].to(torch.float64)
    _f.__name__ = name or f"{_OBS_NAMES[channel]}_v{'-'.join(map(str, comp))}"
    return _f


def _auto_xrange(arr, channel_kind="linear"):
    a = arr.cpu().numpy()
    if a.size == 0:
        return (0.0, 1.0)
    if channel_kind == "angle":
        return (-math.pi, math.pi)
    if channel_kind == "pos":
        return (0.0, float(np.quantile(a, 0.99)))
    if channel_kind == "sym":
        b = max(abs(float(np.quantile(a, 0.005))), abs(float(np.quantile(a, 0.995))))
        return (-b, b)
    return (float(np.quantile(a, 0.005)), float(np.quantile(a, 0.995)))


# ---------------------------------------------------------------------------
# Density helpers
# ---------------------------------------------------------------------------
def density(values, bins):
    """Normalized density (integral == 1) + its Poisson error, on shared bins."""
    if torch.is_tensor(values):
        values = values.cpu().numpy()
    counts, _ = np.histogram(values, bins=bins)
    widths = bins[1:] - bins[:-1]
    integ = float(np.sum(widths * counts))
    s = 1.0 / integ if integ > 0 else 1.0
    return counts * s, np.sqrt(np.maximum(counts, 0.0)) * s


def replica_meanstd(values_list, bins):
    """Per-bin mean and (ddof=1) std of the *density* histograms of several
    replicas that share `bins`.  `values_list` is a list of 1-D arrays/tensors."""
    dens = np.stack([density(v, bins)[0] for v in values_list], axis=0)  # (R, nbins)
    mean = dens.mean(axis=0)
    std = dens.std(axis=0, ddof=1) if dens.shape[0] > 1 else np.zeros_like(mean)
    return mean, std


# ---------------------------------------------------------------------------
# Notebook-style drawing primitive: one proc -> (top hist + pred/test ratio).
# Step histograms + fill_between bands, ratio
# subpanel with reference lines.  `curves` is a list of dicts:
#   {y (density), yerr (band half-width or None), color, label, linestyle, lw}
# ---------------------------------------------------------------------------
def _step_xy(bins, y):
    return bins, np.append(y, y[-1])


def draw_proc_panel(
    ax_top, ax_ratio, bins, y_test, yerr_test, curves,
    *, logy=False, yrange=None, xrange=None, ylabel="density",
    error_range=(0.65, 1.35), error_ticks=(0.8, 1.0, 1.2),
    truth_color=TEST_COLOR, truth_label="truth", truth_linestyle="solid", band_alpha=0.25,
    truth_band=False,
    legend=True, legend_loc="upper left", legend_ncols=2, legend_blank_at=None,
    legend_bbox=None,
    add_text=None, vlines=None, xlabel=None,
):
    # --- truth (test) on top: a clean solid line; no shaded band by default (it's
    # the reference, not a multi-run mean). truth_band=True restores the Poisson band.
    bx, by = _step_xy(bins, y_test)
    ax_top.step(bx, by, where="post", color=truth_color, ls=truth_linestyle,
                label=truth_label, lw=1.2)
    if truth_band:
        ax_top.fill_between(
            bins, np.append(y_test - yerr_test, (y_test - yerr_test)[-1]),
            np.append(y_test + yerr_test, (y_test + yerr_test)[-1]),
            step="post", color=truth_color, alpha=0.25, linewidth=0,
        )
    # --- generators ---
    for c in curves:
        y = c["y"]
        ax_top.step(*_step_xy(bins, y), where="post", color=c["color"],
                    label=c.get("label"), lw=c.get("lw", 1.2),
                    linestyle=c.get("linestyle", "solid"),
                    alpha=c.get("alpha", 1.0))
        ye = c.get("yerr")
        if ye is not None:
            ax_top.fill_between(
                bins, np.append(y - ye, (y - ye)[-1]), np.append(y + ye, (y + ye)[-1]),
                step="post", color=c["color"], alpha=band_alpha, linewidth=0,
            )
    # --- ratio subpanel (skipped entirely when ax_ratio is None) ---
    if ax_ratio is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            denom = np.where(y_test > 0, y_test, np.nan)
            for c in curves:
                ratio = c["y"] / denom
                rdisp = np.where(np.isfinite(ratio), ratio, np.nan)
                ax_ratio.step(*_step_xy(bins, rdisp), where="post", color=c["color"],
                              lw=c.get("lw", 1.2), linestyle=c.get("linestyle", "solid"),
                              alpha=c.get("alpha", 1.0))
                ye = c.get("yerr")
                if ye is not None:
                    rerr = ye / denom
                    lo = np.where(np.isfinite(ratio - rerr), ratio - rerr, np.nan)
                    hi = np.where(np.isfinite(ratio + rerr), ratio + rerr, np.nan)
                    ax_ratio.fill_between(
                        bins, np.append(lo, lo[-1]), np.append(hi, hi[-1]),
                        step="post", color=c["color"], alpha=band_alpha, linewidth=0,
                    )

    ax_top.set_ylabel(ylabel, fontsize=FONTSIZE)
    if logy:
        ax_top.set_yscale("log")
    elif yrange is None:
        ax_top.set_ylim(0.0, ax_top.get_ylim()[1])
    if yrange is not None:
        ax_top.set_ylim(*yrange)
    if xrange is not None:
        ax_top.set_xlim(*xrange)
    ax_top.tick_params(axis="both", labelsize=TICKLABELSIZE)
    if legend:
        # legend handles show the line OVER its fill band (Patch + Line2D overlaid);
        # truth is a plain line unless its band is shown.
        truth_line = Line2D([0], [0], color=truth_color, ls=truth_linestyle, lw=1.2)
        h = [((Patch(facecolor=truth_color, alpha=0.25, linewidth=0), truth_line)
              if truth_band else truth_line)]
        lab = [truth_label]
        for c in curves:
            if c.get("label") is None:
                continue
            line = Line2D([0], [0], color=c["color"], lw=c.get("lw", 1.2),
                          ls=c.get("linestyle", "solid"))
            if c.get("yerr") is not None:
                h.append((Patch(facecolor=c["color"], alpha=band_alpha, linewidth=0), line))
            else:
                h.append(line)
            lab.append(c["label"])
        # optional blank slot so column-major fill pushes later entries down a row
        if legend_blank_at is not None and 0 <= legend_blank_at <= len(h):
            h.insert(legend_blank_at, Line2D([], [], color="none"))
            lab.insert(legend_blank_at, " ")
        ax_top.legend(h, lab, frameon=False, fontsize=FONTSIZE_LEGEND, loc=legend_loc,
                      bbox_to_anchor=legend_bbox,
                      ncols=legend_ncols, handlelength=1.0, handletextpad=0.3,
                      columnspacing=0.5, handler_map={tuple: HandlerTuple(ndivide=1)})
    if vlines:
        for x in vlines:
            ax_top.axvline(x, color="grey", ls="dashed", lw=0.8)
            if ax_ratio is not None:
                ax_ratio.axvline(x, color="grey", ls="dashed", lw=0.5, alpha=0.7)
    if add_text:
        for text, xy in add_text:
            ax_top.text(xy[0], xy[1], text, transform=ax_top.transAxes,
                        fontsize=FONTSIZE, ha="center", va="center")

    if ax_ratio is not None:
        ax_ratio.set_ylabel("pred/true", fontsize=FONTSIZE)
        ax_ratio.set_yticks(list(error_ticks))
        ax_ratio.set_ylim(*error_range)
        ax_ratio.axhline(error_ticks[0], c="black", ls="dotted", lw=0.5)
        ax_ratio.axhline(error_ticks[1], c="black", ls="--", lw=0.7)
        ax_ratio.axhline(error_ticks[2], c="black", ls="dotted", lw=0.5)
        ax_ratio.tick_params(axis="both", labelsize=TICKLABELSIZE)
        if xlabel is not None:
            ax_ratio.set_xlabel(xlabel, fontsize=FONTSIZE)
    elif xlabel is not None:
        # no ratio panel -> the x-axis label belongs on the density panel
        ax_top.set_xlabel(xlabel, fontsize=FONTSIZE)
