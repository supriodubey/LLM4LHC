#!/usr/bin/env python3
"""
plot_fig6.py
============

Standalone reproduction of the four panels of Figure 6
(``fig:uuvsggcomparison``) of the paper: the *uu vs gg* comparison of the
``t t~ H`` final state, for the in-training process ``uux_ttxh`` and the
hold-out process ``gg_ttxh``, in two observables each.

    panels = {uux_ttxh, gg_ttxh} x {y_ttxh, m_inv_tt}

    uux_ttxh_y_ttxh.pdf    gg_ttxh_y_ttxh.pdf
    uux_ttxh_m_inv_tt.pdf  gg_ttxh_m_inv_tt.pdf

Each panel is a single-panel normalized-density overlay (no ratio / delta
sub-panel) of:

  * the TEST split of the parton truth (black, "truth"),
  * the "edge-list" model (Qwen2 edge-list conditioning), mean +- 1 SD over the
    5 runs, color #009E73, and
  * the "image" model (Qwen3-VL image conditioning), mean +- 1 SD over the
    5 runs, color #6A3D9A (deep violet).

For the hold-out process ``gg_ttxh`` only, the ``uux_ttxh`` TEST truth is also
overlaid as a dashed reference curve (the paper's ``compare_truth_processes``).

This file is intentionally self-contained: the physics (truth/sample loading,
particle-index resolution, the rapidity / invariant-mass observables) and the
drawing (histogram + density normalization + mean+-SD-over-runs band, the
log-relative x-axis, the matplotlib styling, the reference-truth overlay) are
all self-contained here, so the panels are reproducible from this single file.
Only the top-level orchestration -- which processes / observables / experiments
to draw, and the output loop -- is hardcoded for this one figure.

The small ``PANELS`` / ``OBSERVABLES`` / ``EXPERIMENTS`` structures at the top
let a couple more processes be added later by editing them.

Usage
-----
    python plot_fig6.py
    python plot_fig6.py --out-dir ./plots/fig6 --parton-dir /path/to/parton
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import torch
from omegaconf import OmegaConf
import matplotlib.ticker as ticker


# ---------------------------------------------------------------------------
# Repo root + import wiring
# ---------------------------------------------------------------------------

def _locate_repo_root() -> str:
    """Locate the JetLLM repo root by walking up from this script."""
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (here, os.path.dirname(here), os.getcwd(), os.path.dirname(os.getcwd())):
        if os.path.isdir(os.path.join(cand, "src")):
            return cand
    env = os.environ.get("JETLLM_ROOT")
    if env and os.path.isdir(os.path.join(env, "src")):
        return env
    return here


REPO_ROOT = _locate_repo_root()
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Run-output root, resolved from the environment (see README).
RUNS_ROOT = os.environ.get(
    "JETLLM_RUNS", os.path.join(os.environ.get("JETLLM_ROOT", REPO_ROOT), "runs")
)

try:
    from src.utils.momenta import (  # type: ignore  # noqa: F401
        fourmomenta_to_PtPhiEtaM_pt,
        delta_phi_pt,
        delta_r_pt,
    )
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        f"Could not import src.utils.momenta from REPO_ROOT={REPO_ROOT}. "
        f"Set $JETLLM_ROOT or run this script from inside the repo. "
        f"Original error: {e}"
    )

# --- Styling constants ----------------
# Plot standard: one uniform on-page 9 pt. The
# picked_comparison panels are FIG_W=6.68 in wide, included at f=0.495 \linewidth,
# L=5.906 => source = 9*6.68/(0.495*5.906) ~= 20.56 pt. (The finetune_observables
# figures reuse this at 2*FIG_W width / f=1.0 -> also ~9 pt on-page.)
FONTSIZE        = round(9.0 * 6.68 / (0.495 * 5.906), 2)   # ~20.56
FONTSIZE_LEGEND = FONTSIZE
TICKLABELSIZE   = FONTSIZE
RATIO_YLABEL    = "pred/true"   # ratio sub-panel label (model / truth)

TRAIN_COLOR = "#666666"
TEST_COLOR  = "black"
TEST_LABEL  = "truth"
DEFAULT_YLABEL = "density"

DEFAULT_GEN_COLORS = ['#0072B2', '#D55E00', '#009E73', '#CC79A7',
             '#E69F00', '#56B4E9', '#F0E442', '#000000',
             '#A65628', '#5E3C99']
REFERENCE_TRUTH_COLORS = ["black", "#2ca02c", "#9467bd", "#8c564b"]


# ===========================================================================
# Physics and drawing helpers.
# Do not "improve" these -- they must match the source byte-for-byte so the
# panels are reproduced exactly.
# ===========================================================================

def _banded_legend_handle(color: str, linestyle: str = "solid",
                          linewidth: float = 1.4) -> tuple[Patch, Line2D]:
    return (
        Patch(facecolor=color, edgecolor="none", alpha=0.25),
        Line2D([], [], color=color, linestyle=linestyle, linewidth=linewidth),
    )


def configure_matplotlib(use_latex: bool = False):
    """Reference overlay styling: DejaVu Serif text + Computer Modern math.

    Matches the m_ee / p_T,e overlay figures: no system LaTeX, serif text
    (DejaVu Serif), and `mathtext.fontset="cm"` so `$m_{ee}$`, `$p_{T,e}$`
    render as Computer Modern math italic. `use_latex` is accepted for call-site
    compatibility but does not switch the family -- both reference figures
    (overlay and AUC grid) are no-LaTeX, so the look is fixed here.
    """
    plt.rcParams.update({
        "text.usetex":      False,
        "font.family":      "serif",          # -> DejaVu Serif (text)
        "mathtext.fontset": "cm",             # -> Computer Modern (math)
        "font.size":        FONTSIZE,
        "axes.labelsize":   FONTSIZE,
        "axes.titlesize":   FONTSIZE,
        "xtick.labelsize":  TICKLABELSIZE,
        "ytick.labelsize":  TICKLABELSIZE,
        "legend.fontsize":  FONTSIZE_LEGEND,
        # inward ticks on all four sides, matching the overlay figures
        "xtick.direction": "out",  "ytick.direction": "out",
        "xtick.top":  False,       "ytick.right": False,
        "xtick.major.size":  5,   "ytick.major.size":  5,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7,
        "xtick.minor.size":  2.8, "ytick.minor.size":  2.8,
        "xtick.minor.width": 0.6, "ytick.minor.width": 0.6,
    })


def _format_xlabel(xlabel: str, use_latex: bool) -> str:
    if "$" in xlabel:
        return xlabel
    if use_latex:
        return r"${%s}$" % xlabel
    return xlabel


# ---------------------------------------------------------------------------
# Experiment / run loader
# ---------------------------------------------------------------------------

def _resolve_run_dir(path: str) -> str:
    """Accept either a concrete run dir (with config.yaml) or its parent."""
    path = os.path.abspath(path)
    if os.path.isfile(os.path.join(path, "config.yaml")):
        return path
    cands = sorted(
        glob.glob(os.path.join(path, "LLM_*"))
        + glob.glob(os.path.join(path, "*_*"))
    )
    cands = [c for c in cands if os.path.isfile(os.path.join(c, "config.yaml"))]
    if not cands:
        raise FileNotFoundError(f"No config.yaml found in or under {path}")
    return cands[-1]


def _resolve_eval_dir(path: str) -> str:
    path = os.path.abspath(path)
    if os.path.isdir(os.path.join(path, "samples")):
        return path
    cands = sorted(
        glob.glob(os.path.join(path, "LLM_*"))
        + glob.glob(os.path.join(path, "*_*"))
    )
    cands = [c for c in cands if os.path.isdir(os.path.join(c, "samples"))]
    if not cands:
        raise FileNotFoundError(f"No samples/ found in or under {path}")
    return cands[-1]


def _discover_run_dirs(path: str) -> list[str]:
    path = os.path.abspath(path)
    if os.path.isfile(os.path.join(path, "config.yaml")):
        return [path]
    cands = sorted(set(
        glob.glob(os.path.join(path, "LLM_*"))
        + glob.glob(os.path.join(path, "*_*"))
    ))
    return [c for c in cands if os.path.isfile(os.path.join(c, "config.yaml"))]


def _discover_eval_dirs(path: str) -> list[str]:
    path = os.path.abspath(path)
    if os.path.isdir(os.path.join(path, "samples")):
        return [path]
    cands = sorted(set(
        glob.glob(os.path.join(path, "LLM_*"))
        + glob.glob(os.path.join(path, "*_*"))
    ))
    return [c for c in cands if os.path.isdir(os.path.join(c, "samples"))]


def _find_sample_file(eval_dir: str, proc: str, preferred_idx: Optional[int] = None) -> Optional[str]:
    """Return the path to ``samples_<run_idx>_<proc>.npy.npz`` in ``eval_dir``.

    The run index baked into the filename is whatever the run that produced
    ``eval_dir`` used, which need not equal this experiment's ``run_idx`` (an
    ensemble may be auto-discovered from sibling run folders, each with its own
    index). ``proc`` is matched *exactly* against the filename tail after the
    leading integer index, so a process name that is a substring of another
    (``ttx`` vs ``gg_ttx``) never cross-matches. If several indices are present
    for the same process, prefer ``preferred_idx``, else the lowest. Returns
    ``None`` when nothing matches.
    """
    sdir = os.path.join(eval_dir, "samples")
    if not os.path.isdir(sdir):
        return None
    suffix = ".npy.npz"
    matches: dict[int, str] = {}
    for fn in sorted(os.listdir(sdir)):
        if not fn.startswith("samples_") or not fn.endswith(suffix):
            continue
        core = fn[len("samples_"):-len(suffix)]   # "<run_idx>_<proc>"
        head, sep, rest = core.partition("_")
        if not sep or not head.isdigit() or rest != proc:
            continue
        matches[int(head)] = os.path.join(sdir, fn)
    if not matches:
        return None
    if preferred_idx is not None and int(preferred_idx) in matches:
        return matches[int(preferred_idx)]
    return matches[min(matches)]


@dataclass
class Experiment:
    name: str
    run_dir: str = ""
    eval_dir: str = ""
    run_dirs: list[str] = field(default_factory=list)
    eval_dirs: list[str] = field(default_factory=list)
    multi_run: bool = False
    color: Optional[str] = None
    linestyle: str = "solid"
    run_idx: int = 0
    parton_dir_override: Optional[str] = None

    cfg: Any = field(init=False, repr=False, default=None)
    resolved_run_dirs: list[str] = field(init=False, repr=False, default_factory=list)
    resolved_eval_dirs: list[str] = field(init=False, repr=False, default_factory=list)
    parton_dir: str = field(init=False, repr=False, default="")
    train_test_val: tuple = field(init=False, repr=False, default=(0.8, 0.1, 0.1))
    subsample: Optional[int] = field(init=False, repr=False, default=None)

    def __post_init__(self):
        if self.run_dirs:
            self.resolved_run_dirs = [_resolve_run_dir(p) for p in self.run_dirs]
        elif self.multi_run:
            if not self.run_dir:
                raise ValueError(
                    f"{self.name}: multi_run=true requires either run_dir (parent folder) "
                    f"or run_dirs (explicit list)."
                )
            disc = _discover_run_dirs(self.run_dir)
            if not disc:
                raise FileNotFoundError(
                    f"{self.name}: no runs with config.yaml found under {self.run_dir}"
                )
            self.resolved_run_dirs = disc
        else:
            if not self.run_dir:
                raise ValueError(f"{self.name}: run_dir is required for single-run mode.")
            self.resolved_run_dirs = [_resolve_run_dir(self.run_dir)]

        self.run_dir = self.resolved_run_dirs[0]

        if self.eval_dirs:
            self.resolved_eval_dirs = [_resolve_eval_dir(p) for p in self.eval_dirs]
        elif self.eval_dir:
            if self.multi_run:
                disc = _discover_eval_dirs(self.eval_dir)
                if not disc:
                    raise FileNotFoundError(
                        f"{self.name}: no eval dirs with samples/ found under {self.eval_dir}"
                    )
                self.resolved_eval_dirs = disc
            else:
                self.resolved_eval_dirs = [_resolve_eval_dir(self.eval_dir)]
        else:
            self.resolved_eval_dirs = list(self.resolved_run_dirs)

        self.eval_dir = self.resolved_eval_dirs[0]

        self.cfg = OmegaConf.load(os.path.join(self.run_dir, "config.yaml"))

        if self.parton_dir_override:
            parton_dir = os.path.abspath(os.path.expanduser(self.parton_dir_override))
        else:
            base_dir = self.cfg.get("base_dir", ".")
            parton_dir = self.cfg.data.get("parton_dir")
            if parton_dir is None:
                raise KeyError(f"cfg.data.parton_dir missing in {self.run_dir}/config.yaml")
            if not os.path.isabs(parton_dir):
                parton_dir = os.path.normpath(os.path.join(REPO_ROOT, base_dir, parton_dir))
        self.parton_dir = parton_dir

        self.train_test_val = tuple(self.cfg.data.train_test_val)
        self.subsample = self.cfg.data.get("subsample", None)

    @property
    def n_runs(self) -> int:
        return len(self.resolved_eval_dirs)

    def samples_path(self, proc: str, eval_dir: Optional[str] = None) -> Optional[str]:
        """Locate the samples file for ``proc`` in one eval dir, tolerating a
        run index that differs from this experiment's ``run_idx`` (e.g. an
        auto-discovered ensemble of sibling runs). Returns ``None`` if absent.
        """
        ed = eval_dir if eval_dir is not None else self.eval_dir
        return _find_sample_file(ed, proc, preferred_idx=self.run_idx)

    def load_samples(self, proc: str) -> torch.Tensor:
        return self.load_samples_all(proc)[0]

    def load_samples_all(self, proc: str) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for ed in self.resolved_eval_dirs:
            p = self.samples_path(proc, eval_dir=ed)
            if p is not None and os.path.isfile(p):
                out.append(torch.from_numpy(np.load(p)["samples_raw"]).to(torch.float64))
        if not out:
            raise FileNotFoundError(
                f"No samples found for {proc} across {len(self.resolved_eval_dirs)} eval dir(s) "
                f"of {self.name}. Did this experiment finish evaluation with "
                f"evaluation.save_samples=true?"
            )
        return out


# ---------------------------------------------------------------------------
# Truth loader
# ---------------------------------------------------------------------------

_TRUTH_CACHE: dict = {}


def load_truth(
    parton_dir: str,
    proc: str,
    train_test_val: tuple,
    subsample: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (os.path.abspath(parton_dir), proc, tuple(train_test_val), subsample)
    if key in _TRUTH_CACHE:
        return _TRUTH_CACHE[key]
    npy_path = os.path.join(parton_dir, "processes", proc, "momenta.npy")
    raw = np.load(npy_path)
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


def load_metadata(parton_dir: str, proc: str) -> dict:
    meta_path = os.path.join(parton_dir, "processes", proc, "metadata.json")
    with open(meta_path) as f:
        m = json.load(f)
    m["_proc"] = proc
    m.setdefault("outgoing", [])
    m.setdefault("virtuals", [])
    return m


# ---------------------------------------------------------------------------
# Particle-name resolution
# ---------------------------------------------------------------------------

def _normalize_name(n: str) -> str:
    return n.strip().lower().replace(" ", "")


def resolve_particle_indices(
    meta: dict,
    spec: list,
    *,
    allow_repeats: bool = True,
) -> list[int]:
    outgoing = [_normalize_name(n) for n in meta["outgoing"]]
    used: list[bool] = [False] * len(outgoing)
    indices: list[int] = []
    for s in spec:
        if isinstance(s, int):
            if s < 0 or s >= len(outgoing):
                raise ValueError(f"particle index {s} out of range for {meta['_proc']}")
            used[s] = True
            indices.append(s)
            continue
        target = _normalize_name(str(s))
        found = None
        for i, name in enumerate(outgoing):
            if name == target and not used[i]:
                found = i
                break
        if found is None:
            if allow_repeats:
                for i, name in enumerate(outgoing):
                    if name == target:
                        found = i
                        break
        if found is None:
            raise ValueError(
                f"particle {s!r} not found in outgoing of {meta['_proc']} "
                f"(have {meta['outgoing']})"
            )
        used[found] = True
        indices.append(found)
    return indices


# ---------------------------------------------------------------------------
# Observable library
# ---------------------------------------------------------------------------

Observable = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class ReferenceTruth:
    folder: str
    label: str
    observable: Observable


_CHANNEL_NAMES = ["p_T", "phi", "eta", "m"]


def _obs_virtual(meta: dict, spec: dict) -> tuple[Observable, dict]:
    ch = spec.get("channel", 3)
    if isinstance(ch, str):
        ch = {"pt": 0, "phi": 1, "eta": 2, "m": 3, "mass": 3}[ch.lower()]
    comps = spec["components"]
    indices = resolve_particle_indices(meta, comps)
    ch_int = int(ch)

    def _f(ev: torch.Tensor) -> torch.Tensor:
        v = ev[..., indices, :].sum(dim=-2)
        x = fourmomenta_to_PtPhiEtaM_pt(v)
        return x[:, ch_int].to(torch.float64)

    label = "".join(meta["outgoing"][i] for i in indices)
    defaults = {
        "auto_range_kind": {"0": "pos", "1": "angle", "2": "sym", "3": "pos"}[str(ch_int)],
        "logy": False,
        "xlabel": f"{_CHANNEL_NAMES[ch_int]}({label})",
    }
    return _f, defaults


def _obs_system_rapidity(meta: dict, spec: dict) -> tuple[Observable, dict]:
    system = spec["system"]
    sys_idx = resolve_particle_indices(meta, system)

    def _f(ev: torch.Tensor) -> torch.Tensor:
        P = ev[..., sys_idx, :].sum(dim=-2)
        E = P[:, 0]
        pz = P[:, 3]
        num = (E + pz).clamp_min(1e-12)
        den = (E - pz).clamp_min(1e-12)
        return (0.5 * torch.log(num / den)).to(torch.float64)

    label = "".join(meta["outgoing"][i] for i in sys_idx)
    return _f, {
        "auto_range_kind": "sym",
        "logy": False,
        "xlabel": f"y({label})",
    }


# Observable-kind dispatch. Fig 6 only needs ``virtual_obs`` (m_inv_tt) and
# ``system_rapidity`` (y_ttxh); the other observable kinds are
# dropped because no Fig-6 panel uses them.
_OBS_BUILDERS: dict[str, Callable[[dict, dict], tuple[Observable, dict]]] = {
    "virtual_obs": _obs_virtual,
    "system_rapidity": _obs_system_rapidity,
}


def build_observable(meta: dict, spec: dict) -> tuple[Observable, dict]:
    """Build the observable callable + its style defaults from a spec dict.

    Same merge semantics as build_observable for a plain
    dict spec (no library / ``ref`` indirection -- Fig 6's two observables are
    given inline), but restricted to the two kinds Fig 6 uses.
    """
    if not isinstance(spec, dict):
        raise TypeError(f"observable spec must be dict, got {type(spec)}")
    kind = spec.get("kind")
    if kind is None:
        raise KeyError(f"observable spec missing 'kind': {spec}")
    if kind not in _OBS_BUILDERS:
        raise KeyError(f"unknown observable kind {kind!r}; have {list(_OBS_BUILDERS)}")

    fn, defaults = _OBS_BUILDERS[kind](meta, spec)
    for k in ("xlabel", "xrange", "logy", "logx", "auto_range_kind", "n_bins"):
        if k in spec:
            defaults[k] = spec[k]
    return fn, defaults


# Per-observable styling knobs that ``build_observable`` does NOT fold into the
# returned ``defaults`` (they govern presentation, not the observable itself).
# [keys from PLOT_STYLE_KEYS]
_PLOT_STYLE_KEYS = (
    "xscale", "x_offset", "x_ticks", "x_minor_ticks",
    "bin_edges", "bin_log", "bin_equal_stats", "ylim",
)


def _resolve_special_bins(
    style: dict,
    defaults: dict,
    n_bins_default: int,
) -> Optional[np.ndarray]:
    """Return explicit bin edges for ``bin_edges``, or ``None`` for the plain
    equal-width case (which ``_overlay_into_axes`` builds itself from
    xrange + n_bins).

    [``bin_edges`` branch of resolve_special_bins.
    The ``bin_equal_stats`` / ``bin_log`` branches are dropped because neither
    Fig-6 observable uses them -- m_inv_tt supplies explicit ``bin_edges``.]
    """
    explicit_edges = style.get("bin_edges")
    if explicit_edges is not None:
        edges = np.asarray([float(x) for x in explicit_edges], dtype=float)
        if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
            raise ValueError(
                f"bin_edges must be a strictly increasing list of length >= 2; "
                f"got {explicit_edges!r}"
            )
        return edges
    return None


# ---------------------------------------------------------------------------
# Histogramming / overlay plot
# ---------------------------------------------------------------------------

def _auto_xrange(arr: torch.Tensor, kind: str = "linear") -> tuple[float, float]:
    a = arr.cpu().numpy()
    if a.size == 0:
        return (0.0, 1.0)
    if kind == "angle":
        return (-math.pi, math.pi)
    if kind == "pos":
        return (0.0, float(np.quantile(a, 0.99)))
    if kind == "sym":
        b = max(abs(float(np.quantile(a, 0.005))), abs(float(np.quantile(a, 0.995))))
        return (-b, b)
    return (float(np.quantile(a, 0.005)), float(np.quantile(a, 0.995)))


def _validate_experiments_compatible(experiments: list[Experiment]) -> Experiment:
    if not experiments:
        raise ValueError("plot_overlay called with no experiments")
    ref = experiments[0]
    for r in experiments[1:]:
        same = (
            os.path.abspath(r.parton_dir) == os.path.abspath(ref.parton_dir)
            and tuple(r.train_test_val) == tuple(ref.train_test_val)
            and r.subsample == ref.subsample
        )
        if not same:
            raise ValueError(
                f"Experiment {r.name!r} disagrees with {ref.name!r} on "
                f"(parton_dir, train_test_val, subsample)."
            )
    return ref


def _apply_log_relative_xscale(ax, offset: float, tick_values=None, minor_values=None):
    """Log scale on (x - offset): expands resolution just above a threshold.

    Mirrors the y-axis trick in plot_encoding_comparison.py. `tick_values` are real
    x positions (e.g. masses in GeV) for labeled major ticks; `minor_values`
    are unlabeled minor-tick positions. Both are placed via FixedLocator
    because matplotlib's LogLocator cannot locate ticks on a custom
    function scale.
    """
    ax.set_xscale('function', functions=(
        lambda x, f=offset: np.log10(np.maximum(x - f, 1e-12)),
        lambda x, f=offset: np.power(10.0, x) + f,
    ))
    if tick_values is not None:
        ax.xaxis.set_major_locator(ticker.FixedLocator(list(tick_values)))
        ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _p: f"{v:g}"))
    if minor_values is not None:
        ax.xaxis.set_minor_locator(ticker.FixedLocator(list(minor_values)))
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    else:
        ax.xaxis.set_minor_locator(ticker.NullLocator())


def _overlay_into_axes(
    experiments: list[Experiment],
    proc: str,
    observable: Observable,
    xlabel: str,
    ax_top: Axes,
    ax_mid: Optional[Axes],
    ax_bot: Optional[Axes],
    bins: Optional[np.ndarray] = None,
    xrange: Optional[tuple] = None,
    n_bins: int = 60,
    logy: bool = False,
    logx: bool = False,
    xscale: str = "linear",          # "linear" | "log" | "log_relative"
    x_offset: Optional[float] = None,
    x_ticks: Optional[list] = None,
    x_minor_ticks: Optional[list] = None,
    title: Optional[str] = None,
    show_train: bool = True,
    truth_only: bool = False,
    reference_truths: Optional[list[ReferenceTruth]] = None,
    error_range: tuple = (0.65, 1.35),
    error_ticks: tuple = (0.8, 1.0, 1.2),
    show_legend: bool = True,
    use_latex: bool = False,
    quiet_missing_samples: bool = False,
    auto_range_kind: str = "linear",
    show_delta_panels: bool = True,
    zoom: bool = False,
    zoom_quantile: tuple[float, float] = (0.02, 0.98),
    zoom_pad: float = 0.05,
    xrange_is_explicit: bool = False,
    legend_outside: bool = True,
    legend_inside_loc: str = "best",
    legend_ncol: int = 1,
    legend_extra: Optional[dict] = None,
    suppress_ylabel: bool = False,
    suppress_xlabel: bool = False,
    ylabel: str = DEFAULT_YLABEL,
    collect_legend: Optional[list] = None,
) -> bool:
    """Render the overlay into pre-existing axes.

    [from overlay_into_axes, with the dead
    ``zoom`` / ``show_delta_panels`` code paths inert for Fig 6 (always
    single-panel, never zoom) but left intact so the drawing math is identical.]
    """
    ref = _validate_experiments_compatible(experiments)
    train, test = load_truth(ref.parton_dir, proc, ref.train_test_val, ref.subsample)

    train_v = None
    if show_train and not truth_only and train.shape[0] > 0:
        train_v = observable(train)
    test_v = observable(test)

    reference_truth_values: list[tuple[ReferenceTruth, torch.Tensor]] = []
    for ref_truth in reference_truths or []:
        _, ref_test = load_truth(
            ref.parton_dir,
            ref_truth.folder,
            ref.train_test_val,
            ref.subsample,
        )
        reference_truth_values.append((ref_truth, ref_truth.observable(ref_test)))

    gens_per_exp: list[tuple[Experiment, list[torch.Tensor]]] = []
    if not truth_only:
        for e in experiments:
            try:
                ev_list = e.load_samples_all(proc)
            except FileNotFoundError as err:
                if not quiet_missing_samples:
                    print(f"  [skip] {e.name}: {err}")
                continue
            n_have = len(ev_list)
            n_want = len(e.resolved_eval_dirs)
            if n_have < n_want and not quiet_missing_samples:
                print(f"  [warn] {e.name}: only {n_have}/{n_want} runs have samples for {proc}")
            obs_list = [observable(ev) for ev in ev_list]
            gens_per_exp.append((e, obs_list))

    if bins is None:
        if xrange is None:
            truth_for_range = [test_v] + [v for _, v in reference_truth_values]
            xrange = _auto_xrange(torch.cat(truth_for_range, dim=0), auto_range_kind)
        bins = np.linspace(xrange[0], xrange[1], n_bins + 1)
    else:
        bins = np.asarray(bins)
        if xrange is None:
            xrange = (float(bins[0]), float(bins[-1]))

    def to_numpy(values):
        if isinstance(values, torch.Tensor):
            return values.detach().cpu().numpy()
        return np.asarray(values)

    widths = np.diff(bins)

    def hist(t: torch.Tensor) -> np.ndarray:
        y, _ = np.histogram(to_numpy(t), bins=bins)
        return y.astype(np.float64)

    def scale(y: np.ndarray) -> np.ndarray:
        y_np = to_numpy(y)
        n_total = float(np.sum(y_np))
        return (1.0 / widths) / (n_total if n_total > 0 else 1.0)

    reference_truth_hist_values = [
        (ref_truth, hist(y_vals)) for ref_truth, y_vals in reference_truth_values
    ]

    y_test = hist(test_v)
    y_train = hist(train_v) if train_v is not None else None
    s_test = scale(y_test)
    s_train = scale(y_train) if y_train is not None else None
    truth_density = y_test * s_test

    gen_stats: list[tuple[Experiment, np.ndarray, np.ndarray]] = []
    for e, obs_list in gens_per_exp:
        counts = np.array([hist(v) for v in obs_list])
        scales_arr = np.array([scale(c) for c in counts])   # shape (n_runs, n_bins)
        gen_stats.append((e, counts, scales_arr))

    def draw_step(ax, y, s, color, lw=1.0, alpha=1.0, ls="solid"):
        y_np = to_numpy(y)
        s_np = np.asarray(s, dtype=float)
        y_ext = np.append(y_np, y_np[-1])
        s_ext = np.append(s_np, s_np[-1])
        ax.step(bins, y_ext * s_ext, where="post", color=color,
                linewidth=lw, alpha=alpha, linestyle=ls)

    def draw_band(ax, y, s, color):
        y_np = to_numpy(y)
        s_np = np.asarray(s, dtype=float)
        err = np.sqrt(np.maximum(y_np, 0.0))
        s_ext = np.append(s_np, s_np[-1])
        upper = np.append(y_np + err, (y_np + err)[-1]) * s_ext
        lower = np.append(y_np - err, (y_np - err)[-1]) * s_ext
        ax.fill_between(bins, lower, upper, step="post", color=color, alpha=0.25, linewidth=0)

    def draw_density_step(ax, density, color, lw=1.0, alpha=1.0, ls="solid"):
        d_ext = np.append(density, density[-1])
        ax.step(bins, d_ext, where="post", color=color,
                linewidth=lw, alpha=alpha, linestyle=ls)

    def draw_density_band(ax, lower, upper, color):
        lower_ext = np.append(lower, lower[-1])
        upper_ext = np.append(upper, upper[-1])
        ax.fill_between(bins, lower_ext, upper_ext, step="post",
                        color=color, alpha=0.25, linewidth=0)

    legend_handles: list[tuple[Patch, Line2D]] = []
    legend_labels: list[str] = []
    truth_handles: list[tuple[Patch, Line2D]] = []
    truth_labels: list[str] = []

    # Top panel
    if y_train is not None:
        draw_step(ax_top, y_train, s_train, TRAIN_COLOR, lw=1.0)
        draw_band(ax_top, y_train, s_train, TRAIN_COLOR)
        truth_handles.append(_banded_legend_handle(TRAIN_COLOR, linestyle="solid", linewidth=1.0))
        truth_labels.append("Train")

    draw_step(ax_top, y_test, s_test, TEST_COLOR, lw=1.4)
    draw_band(ax_top, y_test, s_test, TEST_COLOR)
    truth_handles.append(_banded_legend_handle(TEST_COLOR, linestyle="solid", linewidth=1.4))
    truth_labels.append(TEST_LABEL)

    for i, (ref_truth, y_vals) in enumerate(reference_truth_hist_values):
        color = REFERENCE_TRUTH_COLORS[i % len(REFERENCE_TRUTH_COLORS)]
        s_ref = scale(y_vals)
        draw_step(ax_top, y_vals, s_ref, color, lw=1.2, alpha=0.95, ls="dashed")
        draw_band(ax_top, y_vals, s_ref, color)
        truth_handles.append(_banded_legend_handle(color, linestyle="dashed", linewidth=1.2))
        truth_labels.append(ref_truth.label)

    palette = {}
    linestyles = {}
    for i, e in enumerate(experiments):
        palette[id(e)] = e.color or DEFAULT_GEN_COLORS[i % len(DEFAULT_GEN_COLORS)]
        linestyles[id(e)] = e.linestyle or "solid"

    for e, counts, scales_arr in gen_stats:
        color = palette[id(e)]
        ls = linestyles[id(e)]
        n_runs = counts.shape[0]
        densities = counts * scales_arr
        mean_d = densities.mean(axis=0)
        if n_runs >= 2:
            sd_d = densities.std(axis=0, ddof=1)
            band_lower = mean_d - sd_d
            band_upper = mean_d + sd_d
        else:
            err = np.sqrt(np.maximum(counts[0], 0.0)) * scales_arr[0]
            band_lower = mean_d - err
            band_upper = mean_d + err

        draw_density_step(ax_top, mean_d, color, lw=1.4, ls=ls)
        draw_density_band(ax_top, band_lower, band_upper, color)
        legend_handles.append(_banded_legend_handle(color, linestyle=ls, linewidth=1.4))
        legend_labels.append(e.name)

    legend_handles = truth_handles + legend_handles
    legend_labels = truth_labels + legend_labels

    # Ratio panel (drawn whenever ax_mid is given) + optional |delta|% panel (ax_bot).
    if show_delta_panels and ax_mid is not None and not truth_only:
        with np.errstate(divide="ignore", invalid="ignore"):
            for e, counts, scales_arr in gen_stats:
                color = palette[id(e)]
                ls = linestyles[id(e)]
                n_runs = counts.shape[0]
                densities = counts * scales_arr

                truth_safe = np.where(truth_density > 0, truth_density, np.nan)
                ratios = densities / truth_safe

                if n_runs >= 2:
                    mean_ratio = np.nanmean(ratios, axis=0)
                    sd_ratio = np.nanstd(ratios, axis=0, ddof=1)
                else:
                    y = counts[0]
                    s = scales_arr[0]
                    err_y = np.sqrt(np.maximum(y, 0.0))
                    err_t = np.sqrt(np.maximum(y_test, 0.0))
                    rel_err = np.sqrt(
                        np.where(y > 0, (err_y / np.where(y > 0, y, 1)) ** 2, 0.0)
                        + np.where(y_test > 0, (err_t / np.where(y_test > 0, y_test, 1)) ** 2, 0.0)
                    )
                    mean_ratio = ratios[0]
                    sd_ratio = mean_ratio * rel_err

                ratio_disp = np.where(np.isfinite(mean_ratio), mean_ratio, 1.0)
                sd_ratio_disp = np.where(np.isfinite(sd_ratio), sd_ratio, 0.0)

                r_ext = np.append(ratio_disp, ratio_disp[-1])
                ax_mid.step(bins, r_ext, where="post", color=color, linewidth=1.2, linestyle=ls)
                ax_mid.fill_between(
                    bins,
                    np.append(ratio_disp - sd_ratio_disp, (ratio_disp - sd_ratio_disp)[-1]),
                    np.append(ratio_disp + sd_ratio_disp, (ratio_disp + sd_ratio_disp)[-1]),
                    step="post", color=color, alpha=0.25, linewidth=0,
                )

                if n_runs >= 2:
                    delta_per_run = np.fabs(ratios - 1.0) * 100
                    mean_delta = np.nanmean(delta_per_run, axis=0)
                    sd_delta = np.nanstd(delta_per_run, axis=0, ddof=1)
                    mean_delta = np.where(np.isfinite(mean_delta), mean_delta, 0.0)
                    sd_delta = np.where(np.isfinite(sd_delta), sd_delta, 0.0)
                else:
                    mean_delta = np.fabs(ratio_disp - 1.0) * 100
                    sd_delta = sd_ratio_disp * 100

                if ax_bot is not None:
                    centers = 0.5 * (bins[:-1] + bins[1:])
                    ax_bot.errorbar(
                        centers, mean_delta, yerr=sd_delta,
                        fmt=".", markersize=3, color=color, ecolor=color,
                        elinewidth=0.5, capsize=2, alpha=0.8, linewidth=0,
                    )

    # Cosmetics
    if not suppress_ylabel:
        ax_top.set_ylabel(ylabel, fontsize=FONTSIZE)
    if logy:
        ax_top.set_yscale("log")
    else:
        _, ymax = ax_top.get_ylim()
        ax_top.set_ylim(0.0, ymax)
    # Honor an explicit xrange that extends beyond the bins (e.g. to show an
    # empty sub-threshold gap on the left).
    if xrange is not None:
        xlim = (float(xrange[0]), float(xrange[1]))
    else:
        xlim = (float(bins[0]), float(bins[-1]))

    # Resolve effective x-scale: explicit xscale wins, else fall back to logx.
    eff_xscale = xscale if xscale != "linear" else ("log" if logx else "linear")

    if eff_xscale == "log_relative":
        off = x_offset if x_offset is not None else (xlim[0] - 0.02 * (xlim[1] - xlim[0]))
        if xlim[0] - off <= 0:
            raise ValueError(
                f"log_relative requires x_offset < min x; got offset={off}, xmin={xlim[0]}"
            )
        for a in (ax_top, ax_mid, ax_bot):
            if a is not None:
                _apply_log_relative_xscale(a, off, tick_values=x_ticks,
                                           minor_values=x_minor_ticks)
    elif eff_xscale == "log":
        if xlim[0] <= 0.0 or xlim[1] <= 0.0:
            raise ValueError(f"log x-scale requires a positive x-range, got {xlim}")
        for a in (ax_top, ax_mid, ax_bot):
            if a is not None:
                a.set_xscale("log")
                if x_ticks is not None:
                    a.xaxis.set_major_locator(ticker.FixedLocator(list(x_ticks)))
                    a.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _p: f"{v:g}"))
                    a.xaxis.set_minor_locator(ticker.NullLocator())
    ax_top.set_xlim(*xlim)

    # Collect handles for caller (figure-level legend), in addition to or
    # instead of drawing locally.
    if collect_legend is not None:
        collect_legend.append((list(legend_handles), list(legend_labels)))

    if show_legend:
        legend_kwargs = dict(
            handles=legend_handles,
            labels=legend_labels,
            frameon=False,
            fontsize=FONTSIZE_LEGEND,
            ncol=legend_ncol,
            handler_map={tuple: HandlerTuple(ndivide=1, pad=0.0)},
        )
        if legend_extra:
            legend_kwargs.update(legend_extra)
        if legend_outside:
            ax_top.legend(
                **legend_kwargs,
                loc="upper left",
                bbox_to_anchor=(1.02, 1.0),
                borderaxespad=0.0,
            )
        else:
            ax_top.legend(**legend_kwargs, loc=legend_inside_loc)
    ax_top.tick_params(axis="both", labelsize=TICKLABELSIZE)
    if title:
        ax_top.set_title(title, fontsize=FONTSIZE, pad=4)

    xlab = _format_xlabel(xlabel, use_latex)

    if ax_mid is not None:
        if not suppress_ylabel:
            ax_mid.set_ylabel(RATIO_YLABEL, fontsize=FONTSIZE)
        ax_mid.set_yticks(list(error_ticks))
        ax_mid.set_ylim(*error_range)
        ax_mid.axhline(error_ticks[0], c="black", ls="dotted", lw=0.5)
        ax_mid.axhline(error_ticks[1], c="black", ls="--", lw=0.7)
        ax_mid.axhline(error_ticks[2], c="black", ls="dotted", lw=0.5)
        ax_mid.tick_params(axis="both", labelsize=TICKLABELSIZE)
        ax_top.tick_params(labelbottom=False)   # x ticks/label live on the panel below

    if ax_bot is not None:
        ax_bot.set_ylim(0.05, 50)
        ax_bot.set_yscale("log")
        ax_bot.set_yticks([0.1, 1.0, 10.0])
        ax_bot.set_yticklabels(["0.1", "1.0", "10.0"])
        ax_bot.axhline(1.0, lw=0.5, ls="--", color="grey")
        ax_bot.axhspan(0, 1.0, facecolor="#cccccc", alpha=0.3)
        if not suppress_ylabel:
            ax_bot.set_ylabel(r"$\delta\,[\%]$" if use_latex else "|delta| [%]",
                              fontsize=FONTSIZE)
        ax_mid.tick_params(labelbottom=False)   # delta panel sits below the ratio
        if not suppress_xlabel:
            ax_bot.set_xlabel(xlab, fontsize=FONTSIZE)
        ax_bot.tick_params(axis="both", labelsize=TICKLABELSIZE)
    else:
        # bottom-most panel gets the x-label: ax_mid (ratio) if present, else ax_top
        bottom = ax_mid if ax_mid is not None else ax_top
        if not suppress_xlabel:
            bottom.set_xlabel(xlab, fontsize=FONTSIZE)

    return True


# ===========================================================================
# Fig-6-specific orchestration  [REWRITTEN -- not from the observables pipeline]
# ===========================================================================
#
# Everything below replaces the observables pipeline's YAML-config driver
# (`run`, `_experiments_from_config`, `plot_overlay`, the 51-process loop, the
# legend-placement / tiling / zoom / delta-panel knobs). It hardcodes exactly
# the four Fig-6 panels and the single fixed layout they use.

# --- The two model curves (5-run ensembles each). ----------------------
# `color` here is the *paper* color: in particular "image" is the deep-violet
# #6A3D9A, NOT the #F0E442 yellow that the original plotting config still
# carries (that yellow is outdated). `multi_run=True` auto-discovers the 5
# replica LLM_* sub-dirs under each parent run_dir.
def build_experiments(parton_dir_override: Optional[str]) -> list[Experiment]:
    return [
        Experiment(
            name="edge-list",
            run_dir=os.path.join(RUNS_ROOT, "encoding_qwen2_edge_list"),
            multi_run=True,
            color="#009E73",
            parton_dir_override=parton_dir_override,
        ),
        Experiment(
            name="image",
            run_dir=os.path.join(RUNS_ROOT, "encoding_qwen3_image"),
            multi_run=True,
            color="#6A3D9A",
            parton_dir_override=parton_dir_override,
        ),
    ]


# --- The two observables, hardcoded from the original plotting config. ---
# These are the exact `uux_ttxh` / `gg_ttxh` entries (`y_ttxh` and the
# log-relative `m_inv_tt` with explicit `bin_edges`), copied verbatim.
OBSERVABLES: dict[str, dict[str, Any]] = {
    "y_ttxh": {
        "kind": "system_rapidity",
        "system": ["t", "t~", "h"],
        "xlabel": r"$y_{t\bar t H}$",
        "auto_range_kind": "sym",
        # Full data support (no clip): combined truth spans ~[-2.85, 3.09] (uux is
        # forward-boosted), rounded outward to the 0.1 grid. No empty [-4,4] margin.
        "xrange": [-4.1, 3.1],       # extra left room so the upper-left legend clears the gg peak
        "ylim": 0.62,                # extra top headroom for the legend
        "n_bins": 80,                # matches DY N_BINS (150 was too many)
        # Label and legend in opposite corners so they never collide: the gg
        # peak (center) + uux-ref peak (right) leave the LEFT free for the
        # legend; the far-right top corner is empty in both panels for the label.
        "label_loc": "upper right",
        "legend_loc": "upper left",
    },
    "m_inv_tt": {
        # subthreshold vertical line fills lower-left, the falling tail keeps
        # lower-right busy -> the upper-right corner is the free one for the
        # label; the legend stays on "best" (the empty wedge below the tail).
        "label_loc": "upper right",
        "kind": "virtual_obs",
        "channel": 3,
        "components": ["t", "t~"],
        "xlabel": r"$m_{t\bar t}$ [GeV]",
        "auto_range_kind": "pos",
        "logy": True,
        "xscale": "log_relative",
        "x_offset": 330,
        "x_ticks": [350, 400, 500, 700, 1400],
        "x_minor_ticks": [375, 450, 550, 600, 650, 800, 900, 1100, 1200, 1300],
        # 80 log-spaced bins, uniform in (m - x_offset=330). Starts at 345, just
        # below the 2*m_t = 346.0 GeV threshold (measured data min 346.03), so the
        # sharp vertical threshold edge sits right against the left axis with only
        # one sub-threshold bin of space. Replaces the old hand-tuned edges + densify.
        "bin_edges": (330.0 + np.geomspace(345.0 - 330.0, 1400.0 - 330.0, 81)).tolist(),
        "ylim": [2.0e-5, 7.0e-3],   # floor >1e-5 drops the 10^{-5} tick (it collided with the
                                    # ratio panel's "pred/true" label) and trims empty space
    },
}


@dataclass(frozen=True)
class PanelSpec:
    """One output panel = one process x one observable.

    `compare_truth_folders` lists processes whose TEST truth is overlaid as a
    dashed reference (the config's `compare_truth_processes`); for Fig 6 only
    the hold-out `gg_ttxh` panels reference `uux_ttxh`.
    """
    process_folder: str
    role: str                     # "train" (in-training) | "test" (hold-out)
    observable_key: str
    compare_truth_folders: tuple[str, ...] = ()


# The four Fig-6 panels. Add ~2 more processes later by extending this list
# (and `PROCESS_LABELS` for any new reference folder's dashed-curve label).
PANELS: list[PanelSpec] = [
    PanelSpec("uux_ttxh", "train", "y_ttxh"),
    PanelSpec("uux_ttxh", "train", "m_inv_tt"),
    PanelSpec("gg_ttxh",  "test",  "y_ttxh",   compare_truth_folders=("uux_ttxh",)),
    PanelSpec("gg_ttxh",  "test",  "m_inv_tt", compare_truth_folders=("uux_ttxh",)),
]

# Labels for any folder used as a dashed reference curve (legend entry).
# Matches the config's process `label:` for uux_ttxh.
PROCESS_LABELS: dict[str, str] = {
    "uux_ttxh": r"$u\bar u \to t\bar t H$",
    "gg_ttxh":  r"$gg \to t\bar t H$",
}

# Figure geometry: a FIXED canvas + FIXED axes box for ALL four panels, so they
# render EQUALLY large at a fixed 0.495\linewidth. (A bbox-tight save would crop
# each panel to its own y-tick-label width -- the rapidity panels' linear ticks
# vs m_tt's wide "10^-3" log ticks -- making them unequal, which is exactly what
# we are fixing.) Dimensions are a measured DY Fig 2 panel: pdf 6.68 in wide
# (-> same on-page fonts as DY at 0.495\linewidth), axes box 0.80 of width,
# no-ratio 4.99 in tall / with-ratio 5.95 in. The shared left margin is sized
# for the widest content (m_tt's decade labels) so the box is identical across
# all four panels.
FIG_W        = 6.68             # = DY panel pdf width -> on-page fonts match DY
H_NORATIO    = 4.99             # = DY no-ratio panel height
H_RATIO      = 5.95             # = DY with-ratio panel height
MARGIN_L     = 1.05             # left: y-label + widest y-ticks (m_tt 10^-n decades)
MARGIN_R     = 0.40             # right: last x-tick label overflow
MARGIN_T     = 0.15             # top
MARGIN_B     = 0.80             # bottom: x-label
RATIO_HEIGHT_RATIOS = (3.0, 1.15)   # DY density:ratio split (stacked, no gap)
LEGEND_INSIDE_LOC = "best"          # data-aware default; per-observable override via legend_loc
# In-figure process name. DY's m_Z label is 18 pt, but it is tall digits/caps;
# Plot standard: uniform font (rule 2). The process label is the same size as
# everything else; the old 22-vs-18 bump (to compensate the math x-height) is
# dropped so the on-page size is the single 9 pt target, matching the DY figures
# (which also draw their math m_Z label at the common size).
PROCESS_LABEL_FONTSIZE = FONTSIZE

# Anchor coords (axes fraction) + alignment for the in-figure process label.
_LABEL_POS = {
    "upper left":   (0.03, 0.97, "left",   "top"),
    "upper right":  (0.97, 0.97, "right",  "top"),
    "upper center": (0.5,  0.97, "center", "top"),
    "lower left":   (0.03, 0.03, "left",   "bottom"),
    "lower right":  (0.97, 0.03, "right",  "bottom"),
    "lower center": (0.5,  0.03, "center", "bottom"),
}


def _resolve_reference_truths(
    reference_experiment: Experiment,
    observable_spec: dict,
    reference_folders: tuple[str, ...],
) -> list[ReferenceTruth]:
    """Build the dashed-reference-truth overlays for a panel.

    [Adapted from resolve_reference_truths: same per-folder
    metadata load + observable rebuild, but the label comes from the local
    PROCESS_LABELS map instead of a config-built `process_label_by_folder`.]
    """
    resolved: list[ReferenceTruth] = []
    for folder in reference_folders:
        meta = load_metadata(reference_experiment.parton_dir, folder)
        observable, _ = build_observable(meta, observable_spec)
        label = PROCESS_LABELS.get(folder, folder)
        resolved.append(ReferenceTruth(folder=folder, label=label, observable=observable))
    return resolved


def _densify_edges(edges, factor: int = 2) -> list[float]:
    """Insert geometric midpoints so a (log-spaced) edge list gets ``factor``x bins."""
    edges = np.asarray(edges, dtype=float)
    if factor <= 1:
        return edges.tolist()
    out: list[float] = []
    for a, b in zip(edges[:-1], edges[1:]):
        out.extend(np.geomspace(a, b, factor + 1)[:-1].tolist())
    out.append(float(edges[-1]))
    return out


def _panel_axes(n_panels: int, left_pad: float = 0.0):
    """Fixed DY-Fig-2 canvas. Every panel uses the SAME figure size and the SAME
    axes rectangle (the MARGIN_* budget), so all four render equally large at a
    fixed 0.495\\linewidth -- unlike a bbox-tight save, whose crop width depends
    on the y-tick-label width. ``n_panels=1`` -> a single density panel
    (H_NORATIO); ``n_panels=2`` -> density + ratio (H_RATIO) stacked with the DY
    ``[3, 1.15]`` split and no gap. No tight-crop: the PDF is exactly the figure
    size, identical for all four panels."""
    # ``left_pad`` (inches) widens the left margin for log-y panels, whose
    # 10^{-n} tick labels are wider than the linear ticks MARGIN_L was sized for
    # (otherwise the rotated "density" label clips off the left edge). FIG_W is
    # kept fixed (the axes width shrinks) so the on-page font scaling is unchanged.
    L, R, T, B = MARGIN_L + left_pad, MARGIN_R, MARGIN_T, MARGIN_B
    x0 = L / FIG_W
    aw = (FIG_W - L - R) / FIG_W                 # shared axes-width fraction
    if n_panels == 1:
        H = H_NORATIO
        fig = plt.figure(figsize=(FIG_W, H))
        return fig, fig.add_axes([x0, B / H, aw, (H - T - B) / H])
    H = H_RATIO
    fig = plt.figure(figsize=(FIG_W, H))
    total = H - T - B                            # density + ratio span (no gap)
    rd, rr = RATIO_HEIGHT_RATIOS
    dens_h = total * rd / (rd + rr)
    rat_h  = total * rr / (rd + rr)
    ax_top = fig.add_axes([x0, (B + rat_h) / H, aw, dens_h / H])
    ax_mid = fig.add_axes([x0, B / H, aw, rat_h / H], sharex=ax_top)
    plt.setp(ax_top.get_xticklabels(), visible=False)
    return fig, (ax_top, ax_mid)


def _draw_process_label(ax, label: str, loc: str = "lower left") -> None:
    """Process name inside the panel, in the given corner (loc in _LABEL_POS)."""
    x, y, ha, va = _LABEL_POS.get(loc, _LABEL_POS["lower left"])
    ax.text(x, y, label, transform=ax.transAxes, ha=ha, va=va,
            fontsize=PROCESS_LABEL_FONTSIZE)


def _apply_ylim(ax, ylim, logy: bool) -> None:
    """Per-observable y-limit (scalar = upper with lower 0; [lo,hi] as-is; on log y
    only when positive) -- the same rule plot_overlay used."""
    if ylim is None:
        return
    if isinstance(ylim, (list, tuple)) and len(ylim) == 2:
        ylo, yhi = float(ylim[0]), float(ylim[1])
    else:
        ylo, yhi = None, float(ylim)
    if logy:
        if ylo is not None and ylo > 0 and yhi is not None and yhi > 0:
            ax.set_ylim(ylo, yhi)
    else:
        ax.set_ylim(ylo if ylo is not None else 0.0, yhi)


def plot_panel(
    experiments: list[Experiment],
    panel: PanelSpec,
    savepath: str,
) -> None:
    """Render and save one Fig-6 panel (single density panel, no sub-panels).

    This is the Fig-6 replacement for plot_overlay: it sets
    up the fixed DY-Fig-2 canvas (see `_panel_axes`) and calls
    `_overlay_into_axes`. The fixed figure size + axes box (no tight-crop) make
    all four panels render equally large, at DY Fig 2's scale, at 0.495 linewidth.
    """
    obs_spec = OBSERVABLES[panel.observable_key]
    meta = load_metadata(experiments[0].parton_dir, panel.process_folder)
    fn, defaults = build_observable(meta, obs_spec)

    # Per-observable presentation knobs (xscale, ticks, bin_edges, ylim),
    # resolved exactly as the original driver does.
    style = {k: obs_spec[k] for k in _PLOT_STYLE_KEYS if k in obs_spec}
    bins = _resolve_special_bins(style, defaults, int(defaults.get("n_bins", 90)))
    if obs_spec.get("densify") and bins is not None:
        bins = np.asarray(_densify_edges(bins, int(obs_spec["densify"])), dtype=float)

    # Explicit obs-level xrange wins; otherwise explicit bins define the span.
    x_range_is_explicit = "xrange" in obs_spec
    if bins is not None:
        plot_xrange = defaults.get("xrange") if x_range_is_explicit else None
    else:
        plot_xrange = defaults.get("xrange")

    reference_truths = _resolve_reference_truths(
        reference_experiment=experiments[0],
        observable_spec=obs_spec,
        reference_folders=panel.compare_truth_folders,
    )

    # Drawing args shared by both pages; the axes + the show_delta_panels flag
    # are supplied per page below.
    logy = bool(defaults.get("logy", False))
    ylim = style.get("ylim")
    proc_label = PROCESS_LABELS.get(panel.process_folder, panel.process_folder)
    label_loc = obs_spec.get("label_loc", "lower left")
    common = dict(
        experiments=experiments,
        proc=panel.process_folder,
        observable=fn,
        xlabel=defaults.get("xlabel", panel.observable_key),
        bins=bins,
        xrange=plot_xrange,
        n_bins=int(defaults.get("n_bins", 90)),
        logy=logy,
        logx=bool(defaults.get("logx", False)),
        xscale=str(style.get("xscale", "linear")),
        x_offset=style.get("x_offset"),
        x_ticks=style.get("x_ticks"),
        x_minor_ticks=style.get("x_minor_ticks"),
        title=None,                       # process written INSIDE the panel, not as a title
        show_train=False,                 # config: show_train=false
        truth_only=False,
        reference_truths=reference_truths,
        show_legend=True,
        legend_outside=False,             # config: legend_loc=inside
        legend_inside_loc=obs_spec.get("legend_loc", LEGEND_INSIDE_LOC),
        legend_ncol=int(obs_spec.get("legend_ncol", 1)),
        legend_extra=obs_spec.get("legend_kwargs"),
        use_latex=False,                  # built-in MathText (configure_matplotlib)
        auto_range_kind=defaults.get("auto_range_kind", "linear"),
        xrange_is_explicit=x_range_is_explicit,
        ylabel=DEFAULT_YLABEL,
    )

    os.makedirs(os.path.dirname(savepath) or ".", exist_ok=True)
    # Log-y panels need extra left room for the wide 10^{-n} ticks so "density"
    # isn't clipped (linear panels are fine at MARGIN_L).
    left_pad = 0.20 if logy else 0.0
    from matplotlib.backends.backend_pdf import PdfPages
    with PdfPages(savepath) as pdf:
        # Page 1: density only (no ratio panel).
        fig, ax = _panel_axes(1, left_pad=left_pad)
        _overlay_into_axes(**common, ax_top=ax, ax_mid=None, ax_bot=None,
                           show_delta_panels=False)
        _apply_ylim(ax, ylim, logy)
        _draw_process_label(ax, proc_label, label_loc)
        pdf.savefig(fig)
        plt.close(fig)
        # Page 2: density (main) + one ratio panel (pred/test).
        fig, (ax_top, ax_mid) = _panel_axes(2, left_pad=left_pad)
        _overlay_into_axes(**common, ax_top=ax_top, ax_mid=ax_mid, ax_bot=None,
                           show_delta_panels=True)
        _apply_ylim(ax_top, ylim, logy)
        _draw_process_label(ax_top, proc_label, label_loc)
        pdf.savefig(fig)
        plt.close(fig)
    print(f"  saved {savepath} (2 pages)")


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def run(out_dir: str, parton_dir_cli: Optional[str] = None) -> None:
    configure_matplotlib(use_latex=False)

    experiments = build_experiments(parton_dir_cli)
    print(f"Loaded {len(experiments)} experiments:")
    for e in experiments:
        print(f"  {e.name:12s}  [{e.n_runs} replica eval dirs]  run_dir={e.run_dir}")
        for ed in e.resolved_eval_dirs:
            print(f"               eval={ed}")

    print(f"\nRendering {len(PANELS)} Fig-6 panels into {out_dir}\n")
    for panel in PANELS:
        # Output filename: "<process>_<observable>.pdf"
        out_path = os.path.join(out_dir, f"{panel.process_folder}_{panel.observable_key}.pdf")
        ref = (f"  (+ ref truths: {', '.join(panel.compare_truth_folders)})"
               if panel.compare_truth_folders else "")
        print(f"==> [{panel.role}] {panel.process_folder} / {panel.observable_key}{ref}")
        plot_panel(experiments, panel, out_path)

    print("\nDone.")


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", default="./plots/fig6",
                   help="Directory for the 4 output PDFs (default: ./plots/fig6).")
    p.add_argument("--parton-dir", default=None,
                   help="Override cfg.data.parton_dir for ALL experiments.")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(args.out_dir, parton_dir_cli=args.parton_dir)
