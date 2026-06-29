#!/usr/bin/env python
"""DY m_truth-vs-m_pred extrapolation figure.

For each conditioning method and each Z mass we sampled, measure the predicted
m_ee peak and scatter it against the true m_Z. Extended to multiple runs; the
one-hot zero-shot (no embedding-finetuning) curve is intentionally dropped.

The output PDF has **two pages** (so the dense per-replica scatter never blurs
the means):
  * page 1 -- mean +/- std (ddof=1) across replicas, error bars.
  * page 2 -- the individual replica predictions (small dots).

  m_pred = peak of the sampled m_ee distribution (parabolic-interpolated mode of a
           0.1-GeV histogram, sub-bin precision like the original CSV).
  m_truth = nominal m_Z conditioned on (real-data peak is within ~0.02 GeV).

Peaks are persisted to ``peak_centers.csv`` (method, replica, mass, m_pred) the
first time they're measured; re-run with ``--from-csv`` to re-plot instantly.

Layout (per Fig A): one-hot blue, mass-adapter green, text-Qwen2 vermillion,
text-Qwen3 purple. Top panel m_pred vs m_Z + y=x diagonal; lower panel pred/true;
shaded extrapolation bands (<80, 90-100, >110).
"""
import argparse
import csv
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D

OKABELITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442"]
PURPLE = "#9467bd"
# Plot standard: on-page target 9 pt (caption 10.5 pt).
# Single panel saved at the FULL figsize width W=7.2 in (NO bbox_inches="tight";
# see the save path), included at f=0.495 \linewidth, L=5.906 in =>
# source = 9*7.2/(0.495*5.906) ~= 22.16 pt, used for every text element.
FONTSIZE = 22.16
MARKER = "o"
LEGEND_MS = 10   # enlarged legend marker (data points stay small) for legibility

# method key -> (label, color). Order = legend order. Color alone distinguishes
# configs (Okabe-Ito is colorblind-safe).
METHODS = [
    ("onehot", "one-hot", OKABELITO[0]),
    ("massadapter", "mass adapter", OKABELITO[2]),
    ("textq2", "text, Qwen2", OKABELITO[1]),
    ("textq3", "text, Qwen3", PURPLE),
]


def m_ee_peak(samples_raw: np.ndarray) -> float:
    """Parabolic-interpolated mode of the e+e- invariant-mass histogram.
    ``samples_raw`` is (N, 2, 4) = (E, px, py, pz) per lepton."""
    p = samples_raw.sum(axis=1)
    e, px, py, pz = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    m = np.sqrt(np.clip(e * e - (px * px + py * py + pz * pz), 0.0, None))
    w = 0.1
    counts, edges = np.histogram(m, bins=np.arange(40.0, 170.0 + w, w))
    centers = 0.5 * (edges[:-1] + edges[1:])
    i = int(np.argmax(counts))
    if 0 < i < len(counts) - 1:
        y0, y1, y2 = (float(counts[i - 1]), float(counts[i]), float(counts[i + 1]))
        denom = y0 - 2.0 * y1 + y2
        if denom != 0.0:
            return float(centers[i] + 0.5 * (y0 - y2) / denom * w)
    return float(centers[i])


def measure(base: str) -> list[dict]:
    rows: list[dict] = []
    for method, *_ in METHODS:
        for rp in sorted(glob.glob(os.path.join(base, method, "r*"))):
            mr = re.search(r"r(\d+)$", os.path.basename(rp))
            replica = int(mr.group(1)) if mr else 0
            for npz in glob.glob(os.path.join(rp, "**", "samples_*_DY_mz_*.npz"), recursive=True):
                mo = re.search(r"DY_mz_(\d+)\.npy\.npz$", npz)
                if not mo:
                    continue
                try:
                    peak = m_ee_peak(np.load(npz)["samples_raw"])
                except Exception as exc:  # noqa: BLE001
                    print(f"  WARN {npz}: {exc}")
                    continue
                rows.append({"method": method, "replica": replica, "mass": int(mo.group(1)), "m_pred": peak})
    return rows


def write_csv(rows: list[dict], path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "replica", "mass", "m_pred"])
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["method"], r["mass"], r["replica"])):
            w.writerow({**r, "m_pred": f"{r['m_pred']:.4f}"})


def read_csv(path: str) -> list[dict]:
    with open(path) as f:
        return [
            {"method": r["method"], "replica": int(r["replica"]),
             "mass": int(r["mass"]), "m_pred": float(r["m_pred"])}
            for r in csv.DictReader(f)
        ]


def by_mass(rows: list[dict], method: str) -> dict[int, list[float]]:
    out: dict[int, list[float]] = {}
    for r in rows:
        if r["method"] == method:
            out.setdefault(r["mass"], []).append(r["m_pred"])
    return out


def _page(rows: list[dict], mode: str, xlo: float, xhi: float):
    """One single-panel page (no ratio). mode = 'meanstd' or 'individual'."""
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    present = []
    for method, label, color in METHODS:
        data = by_mass(rows, method)
        if not data:
            continue
        present.append((label, color))
        masses = np.array(sorted(data))
        if mode == "meanstd":
            means = np.array([np.mean(data[m]) for m in masses])
            stds = np.array([np.std(data[m], ddof=1) if len(data[m]) > 1 else 0.0 for m in masses])
            # Smaller markers + semi-transparent FILL (crisp dark edge kept) so where
            # two methods coincide on the diagonal in [90,100] the underlying point
            # shows through instead of being fully occluded by the one drawn on top.
            ax.errorbar(masses, means, yerr=stds, marker=MARKER, ls="none", color=color,
                        ecolor=color, label=label, ms=2.5, capsize=1.5, elinewidth=0.9,
                        mfc=to_rgba(color, 0.6), mec="k", mew=0.3)
        else:  # individual replica points, small (many per x)
            for m in masses:
                ax.plot([m] * len(data[m]), data[m], marker=MARKER, ls="none",
                        color=color, alpha=0.6, ms=2, mew=0)

    ax.plot([xlo, xhi], [xlo, xhi], color="gray", ls="--", lw=1, zorder=0)
    # grey = in-training mass ranges [80,90] & [100,110]; white = hold-out (the
    # interpolation gap [90,100] incl. m_Z=95, and the extrapolation tails).
    ax.axvspan(80, 90, color="gray", alpha=0.07, zorder=0)
    ax.axvspan(100, 110, color="gray", alpha=0.07, zorder=0)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(xlo, xhi)
    ax.tick_params(labelsize=FONTSIZE)
    ax.set_xlabel(r"true $m_Z$ [GeV]", fontsize=FONTSIZE)
    ax.set_ylabel(r"predicted $m_Z$ [GeV]", fontsize=FONTSIZE)
    # Enlarged proxy handles (LEGEND_MS) so the legend is clearly visible even
    # though the in-plot markers are small (rule 6 / clarity). meanstd: marker WITH
    # error bar (matches the plotted mean +- std); individual: plain marker.
    if mode == "meanstd":
        # Proxy errorbars for the legend: enlarged marker AND capped error bar,
        # matching the plotted points' capped style (scaled up for visibility).
        # NOTE: the dummy point must be NON-empty and placed off-axis (clipped) so
        # matplotlib actually creates cap artists — empty data => no caps in the
        # legend handle (that was the mismatch).
        off = xlo - 1e4
        handles = [ax.errorbar([off], [off], yerr=[1.0], marker=MARKER, ls="none",
                               color=c, ecolor=c, ms=LEGEND_MS, capsize=4, elinewidth=1.6,
                               capthick=1.6, mfc=to_rgba(c, 0.6), mec="k", mew=0.4, label=l)
                   for (l, c) in present]
    else:
        handles = [Line2D([0], [0], marker=MARKER, ls="none", color=c,
                          mfc=to_rgba(c, 0.6), mec="k", mew=0.4, ms=LEGEND_MS, label=l)
                   for (l, c) in present]
    # handlelength small (entries are point markers, not lines) + tight
    # borderaxespad so the dots sit flush at the legend's left edge (otherwise
    # the wide default handle slot centers the dot and the legend looks
    # not-left-aligned).
    ax.legend(handles=handles, fontsize=FONTSIZE, frameon=False, loc="upper left",
              handletextpad=0.3, handlelength=0.6, borderaxespad=0.4)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="./dy_mtruth_mpred")
    ap.add_argument("--out", default="./plots/DY_mtruth_vs_mpred.pdf")
    ap.add_argument("--peaks-csv", default=None, help="default: <out dir>/peak_centers.csv")
    ap.add_argument("--from-csv", action="store_true", help="read peaks from --peaks-csv, skip sample reads")
    ap.add_argument("--xlim", default="58,152")
    args = ap.parse_args()
    xlo, xhi = (float(v) for v in args.xlim.split(","))
    peaks_csv = args.peaks_csv or os.path.join(os.path.dirname(args.out), "peak_centers.csv")

    if args.from_csv:
        rows = read_csv(peaks_csv)
        print(f"loaded {len(rows)} peaks from {peaks_csv}")
    else:
        rows = measure(args.base)
        write_csv(rows, peaks_csv)
        print(f"measured {len(rows)} peaks -> wrote {peaks_csv}")

    for method, label, _ in METHODS:
        d = by_mass(rows, method)
        if d:
            nrep = max(len(v) for v in d.values())
            mz95 = f", mz95={np.mean(d[95]):.2f}±{np.std(d[95], ddof=1):.2f}" if 95 in d and len(d[95]) > 1 else ""
            print(f"{method:11s}: {len(d)} masses, up to {nrep} replicas{mz95}")

    plt.rcParams["font.family"] = "serif"
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pages = [("meanstd", "_page1_meanstd"), ("individual", "_page2_individual")]
    with PdfPages(args.out) as pdf:
        for mode, suffix in pages:
            fig = _page(rows, mode, xlo, xhi)
            # Plot standard: fixed margins + NO bbox_inches="tight" so the PDF is
            # exactly figsize-wide (7.2 in) and the on-page font is the predictable
            # 9 pt (tight crop would change the width and the font scale).
            fig.subplots_adjust(left=1.05 / 7.2, right=1 - 0.20 / 7.2,
                                top=1 - 0.15 / 6.2, bottom=0.85 / 6.2)
            pdf.savefig(fig)
            fig.savefig(args.out.replace(".pdf", f"{suffix}.png"), dpi=200)
            plt.close(fig)
    print(f"wrote {args.out} (2 pages: mean+-std, individual)")


if __name__ == "__main__":
    main()
