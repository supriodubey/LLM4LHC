#!/usr/bin/env python3
"""Fig A (paper Fig 2 style) — 2x2 grid:

    rows    = m_Z 90 GeV (top, in-training) / 95 GeV (bottom, held-out)
    columns = m_ee (left, linear) / p_T,e (right, log-y)

Each cell: the four conditioning methods drawn as per-bin MEAN (line) + STD
(fill_between) across the runs of each method (shared-bin density histograms),
overlaid against the shared Test truth, with a run/test ratio subpanel.

  one-hot        = dy_onehot (one-hot id + embedding finetuning)
  mass adapter   = dy_massadapter
  text (Qwen2)   = dy_prompt
  text (Qwen3-VL)= dy_prompt_qwen3

The one-hot held-out m_Z=95 sample is the embedding-finetuned one written in the
dy_onehot run dir itself (``embed_finetuning.enabled=true``).
"""
import os
import glob
import argparse
import numpy as np
import matplotlib.pyplot as plt

from dy_overlay_lib import (
    Run, load_truth, process_meta, virtual_obs, particle_obs, density,
    replica_meanstd, draw_proc_panel, OKABELITO, DEFAULT_GEN_COLORS,
)

RUNS_DIR = os.environ.get(
    "JETLLM_RUNS", os.path.join(os.environ.get("JETLLM_ROOT", "."), "runs")
)
# Each DY run writes its sample replicas to ${JETLLM_RUNS}/<exp_name>/LLM_*/.
RUN_GLOB = "LLM_*"
REQUIRE_ALL_PROCS = False  # set True to require EVERY plotted proc's sample per run
DEFAULT_OUT = "./plots/dy_figA_2x2.pdf"

# (label, exp_name, color) — the four DY conditioning methods (shipped configs):
#   truth black, one-hot blue, mass-adapter green, text-Qwen2 pink, text-Qwen3-VL purple
CONFIGS = [
    ("one-hot",      "dy_onehot",       OKABELITO[0]),
    ("mass adapter", "dy_massadapter",  OKABELITO[2]),
    ("text, Qwen2",  "dy_prompt",       OKABELITO[1]),
    ("text, Qwen3",  "dy_prompt_qwen3", DEFAULT_GEN_COLORS[4]),
]
PROCS = ["DY_mz_90", "DY_mz_95"]                       # rows
PROC_TEXT = {"DY_mz_90": r"$m_Z = 90$ GeV", "DY_mz_95": r"$m_Z = 95$ GeV"}
N_BINS = 80


def _replica_dirs(exp):
    # Require a COMPLETED run: saved mz=90 samples (always present post-eval).
    # This excludes failed/partial runs that wrote a config but never reached
    # evaluation (e.g. partial attempts that wrote a config but no samples).
    dirs = sorted(glob.glob(os.path.join(RUNS_DIR, exp, RUN_GLOB)))
    if REQUIRE_ALL_PROCS:
        # Require EVERY plotted proc's sample so a mid-sampling run (mz_90 on
        # disk, mz_95 not yet) is skipped, not crashed on.
        return [d for d in dirs
                if all(glob.glob(os.path.join(d, "samples", f"samples_*_{p}.npy.npz"))
                       for p in PROCS)]
    return [d for d in dirs
            if os.path.isfile(os.path.join(d, "samples", "samples_0_DY_mz_90.npy.npz"))]


def _load_replica_samples(label, exp, proc):
    """The per-run (N, P, 4) sample tensors for one (config, proc).

    For the one-hot method the held-out m_Z=95 sample is the embedding-finetuned
    one written in the run dir itself (``dy_onehot`` enables ``embed_finetuning``),
    so no special handling is needed here."""
    return [Run(d, label).load_samples(proc) for d in _replica_dirs(exp)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--paged", action="store_true",
                    help="write a multi-page PDF, each page the full 2x2 grid "
                         "(mean+-std / individual +-ratio / subset +-ratio); else a "
                         "single 2x2 mean+-std page (+ .png)")
    ap.add_argument("--split-by-mass", action="store_true",
                    help="implies --paged, but write ONE PDF PER PROCESS "
                         "(<out>_90.pdf, <out>_95.pdf), each a 1x2 row (m_ee + p_T,e) "
                         "for that single mass with the same page variants")
    ap.add_argument("--split-panels", action="store_true",
                    help="implies --paged, but write ONE PDF PER (mass, observable): "
                         "<out>_90_mee.pdf, <out>_90_pTe.pdf, <out>_95_mee.pdf, "
                         "<out>_95_pTe.pdf — each a single-column panel for that mass "
                         "and observable, with the same page variants")
    args = ap.parse_args()

    ref = Run(_replica_dirs(CONFIGS[0][1])[0], "ref")
    comp = process_meta(ref.parton_dir, PROCS[0])["virtuals"][0]

    # columns: (observable, xlabel, xrange, logy, yrange, ratio-range)
    columns = [
        (virtual_obs(comp, 3, "m_ee"), r"$m_{ee}$ [GeV]", (85.0, 105.0), False,
         (0.0, 0.48), (0.5, 1.5)),
        (particle_obs(0, 0, "pT_e"),   r"$p_{T,e}$ [GeV]", (10.0, 60.0), True,
         None,        (0.65, 1.35)),
    ]
    OBS_TAGS = ["mee", "pTe"]   # filename tag per column (order matches `columns`)

    # preload each (method, proc) sample set once (reused for both observables)
    cache = {(lbl, proc): _load_replica_samples(lbl, exp, proc)
             for (lbl, exp, _) in CONFIGS for proc in PROCS}

    def _draw(ax_top, ax_ratio, proc, ci, obs, xlabel, xr, logy, yr, err, show_xlabel,
              mode="meanstd", configs=None, mz_top_right=False):
        # configs defaults to the full set; pages 4/5 pass a subset. ax_ratio=None
        # -> draw_proc_panel omits the run/test subpanel (and puts xlabel on top).
        configs = CONFIGS if configs is None else configs
        bins = np.linspace(xr[0], xr[1], N_BINS + 1)
        _, test = load_truth(ref.parton_dir, proc, ref.train_test_val, ref.subsample)
        y_test, yerr_test = density(obs(test), bins)
        curves = []
        for label, exp, color in configs:
            samples = cache[(label, proc)]
            if mode == "individual":
                # One curve per replica, SAME color per config; the config is named
                # ONCE (label only on the first replica), and each curve carries its
                # own per-bin Poisson band (density() 2nd return).
                for k, s in enumerate(samples):
                    y, yerr = density(obs(s), bins)
                    curves.append({"y": y, "yerr": yerr, "color": color,
                                   "label": (label if k == 0 else None),
                                   "lw": 1.0, "alpha": 0.65})
            else:
                mean, std = replica_meanstd([obs(s) for s in samples], bins)
                curves.append({"y": mean, "yerr": std, "color": color, "label": label, "lw": 1.2})
        if mz_top_right and ci == 0:
            label_xy = (0.78, 0.90)            # last page: lift m_ee label to top-right
        else:
            label_xy = (0.78, 0.50) if ci == 0 else (0.24, 0.93)
        # 2-col legend only for the full 4-config set; the blank-slot layout hack is
        # likewise 4-config-only. Subsets (test + <=2 methods) read better in 1 col.
        n_cfg = len(configs)
        ncols = 2 if n_cfg >= 4 else 1
        blank_at = (3 if (ci == 1 and n_cfg == 4) else None)
        draw_proc_panel(
            ax_top, ax_ratio, bins, y_test, yerr_test, curves,
            xrange=xr, yrange=yr, logy=logy, error_range=err,
            truth_color="black", truth_linestyle="solid",
            legend=True,
            legend_loc=("upper left" if ci == 0 else "lower left"),
            legend_ncols=ncols, legend_blank_at=blank_at,
            add_text=[(PROC_TEXT[proc], label_xy)],
            xlabel=(xlabel if show_xlabel else None),
        )

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    SUBSET_LABELS = ("mass adapter", "text, Qwen3")
    SUBSET = [c for c in CONFIGS if c[0] in SUBSET_LABELS]

    def _grid(procs, mode, configs, with_ratio, mz_top_right=False, col_indices=None):
        """Build one grid figure: rows = `procs` (1 -> a 1x2 row; 2 -> the 2x2 grid),
        cols = observables. `mode` is 'meanstd'/'individual'; `configs` selects
        methods; `with_ratio` toggles the run/test subpanel; `mz_top_right` lifts the
        m_ee-column m_Z label to the top-right corner. `col_indices` selects which
        observable columns to draw (default both); e.g. [0] -> m_ee only (single
        column), [1] -> p_T,e only — the TRUE column index is passed to `_draw` so the
        per-observable m_Z label placement is preserved regardless of layout."""
        col_indices = list(range(len(columns))) if col_indices is None else col_indices
        nrows = len(procs); ncols = len(col_indices)
        # per-row height: taller with the ratio subpanel so its run/test y-ticks
        # aren't cramped (keeps the 2-row 13.0/10.5 per-row proportions). One column
        # -> half the width so the single panel keeps its grid-cell aspect ratio.
        row_h = 6.5 if with_ratio else 5.25
        fig_w = 13.5 if ncols == 2 else 6.9
        fig = plt.figure(figsize=(fig_w, row_h * nrows))
        outer = fig.add_gridspec(nrows, ncols, hspace=(0.16 if with_ratio else 0.22), wspace=0.24)
        for ri, proc in enumerate(procs):
            for cj, ci in enumerate(col_indices):
                obs, xlabel, xr, logy, yr, err = columns[ci]
                if with_ratio:
                    inner = outer[ri, cj].subgridspec(2, 1, height_ratios=[3, 1.15], hspace=0.0)
                    at = fig.add_subplot(inner[0]); ar = fig.add_subplot(inner[1], sharex=at)
                    plt.setp(at.get_xticklabels(), visible=False)
                else:
                    at = fig.add_subplot(outer[ri, cj]); ar = None
                _draw(at, ar, proc, ci, obs, xlabel, xr, logy, yr, err,
                      show_xlabel=(ri == nrows - 1), mode=mode, configs=configs,
                      mz_top_right=mz_top_right)
        return fig

    if args.paged or args.split_by_mass or args.split_panels:
        # Page variants (each applied as a row per process):
        #   1 mean±std (all, +ratio)   2 individual (all, +ratio)   3 (all, no ratio)
        #   4 individual (subset, +ratio)   5 (subset, no ratio, m_Z label top-right)
        # Subset = test + mass-adapter + text-Qwen3; pages 4/5 are added only when
        # that subset exists and is a proper subset (the 4 methods).
        from matplotlib.backends.backend_pdf import PdfPages
        # tuple: (mode, configs, with_ratio, mz_top_right, png_suffix)
        pages = [
            ("meanstd",    CONFIGS, True,  False, "_page1_meanstd"),
            ("individual", CONFIGS, True,  False, "_page2_individual"),
            ("individual", CONFIGS, False, False, "_page3_individual_noratio"),
        ]
        if SUBSET and len(SUBSET) < len(CONFIGS):
            pages += [
                ("individual", SUBSET, True,  True, "_page4_subset"),           # m_Z label top-right
                ("individual", SUBSET, False, True, "_page5_subset_noratio"),    # m_Z label top-right
            ]

        if args.split_panels:
            # ONE PDF PER (mass, observable); each page is a SINGLE-COLUMN panel
            # (just m_ee OR just p_T,e) for that mass, with the same page variants.
            for proc in PROCS:
                mass = proc.split("_")[-1]                       # DY_mz_90 -> "90"
                for ci, tag in enumerate(OBS_TAGS):
                    out_mo = args.out.replace(".pdf", f"_{mass}_{tag}.pdf")
                    with PdfPages(out_mo) as pdf:
                        for mode, cfgs, with_ratio, mz_tr, png in pages:
                            fig = _grid([proc], mode, cfgs, with_ratio,
                                        mz_top_right=mz_tr, col_indices=[ci])
                            # Plot standard: fixed
                            # margins + NO bbox_inches="tight" so every single-panel
                            # PDF is exactly figsize-wide (6.9 in). Tight crop made
                            # the linear (m_ee) and log (p_T,e) panels save at
                            # different widths -> unequal on-page size + font. Fixed
                            # absolute margins (inches) sized for the wide log/ratio
                            # y-ticks keep the axes rectangle identical across panels.
                            _h = fig.get_size_inches()[1]
                            fig.subplots_adjust(left=1.25 / 6.9, right=1 - 0.25 / 6.9,
                                                top=1 - 0.15 / _h, bottom=0.85 / _h)
                            pdf.savefig(fig)
                            fig.savefig(out_mo.replace(".pdf", png + ".png"), dpi=150)
                            plt.close(fig)
                    print(f"[Fig A] wrote {out_mo} ({len(pages)} pages, mz={mass}, {tag})")
        elif args.split_by_mass:
            # ONE PDF PER PROCESS; each page is a 1x2 row (m_ee + p_T,e) for that mass.
            # Plot standard: this row is FIG_W=13.5 in, included at f=\linewidth, so
            # for 9 pt on-page the source font is 9*13.5/5.906 ~= 20.6 (vs 21.2 for the
            # narrow split-panels). NO bbox_inches="tight" -> W_pdf = figsize.
            import dy_overlay_lib as _dol
            _dol.FONTSIZE = _dol.FONTSIZE_LEGEND = _dol.TICKLABELSIZE = 20.6
            for proc in PROCS:
                mass = proc.split("_")[-1]                       # DY_mz_90 -> "90"
                out_m = args.out.replace(".pdf", f"_{mass}.pdf")
                with PdfPages(out_m) as pdf:
                    for mode, cfgs, with_ratio, mz_tr, png in pages:
                        fig = _grid([proc], mode, cfgs, with_ratio, mz_top_right=mz_tr)
                        _h = fig.get_size_inches()[1]
                        fig.subplots_adjust(left=1.25 / 13.5, right=1 - 0.25 / 13.5,
                                            top=1 - 0.15 / _h, bottom=0.85 / _h)
                        pdf.savefig(fig)
                        fig.savefig(out_m.replace(".pdf", png + ".png"), dpi=150)
                        plt.close(fig)
                print(f"[Fig A] wrote {out_m} ({len(pages)} pages, mz={mass}, 1x2)")
        else:
            with PdfPages(args.out) as pdf:
                for mode, cfgs, with_ratio, mz_tr, png in pages:
                    fig = _grid(PROCS, mode, cfgs, with_ratio, mz_top_right=mz_tr)
                    pdf.savefig(fig, bbox_inches="tight", pad_inches=0.15)
                    fig.savefig(args.out.replace(".pdf", png + ".png"),
                                bbox_inches="tight", pad_inches=0.15, dpi=150)
                    plt.close(fig)
            print(f"[Fig A] wrote {args.out} ({len(pages)} pages: "
                  + ", ".join(p[4].lstrip('_') for p in pages) + ")")
    else:
        fig = _grid(PROCS, "meanstd", CONFIGS, True)
        fig.savefig(args.out, bbox_inches="tight", pad_inches=0.15)
        fig.savefig(args.out.replace(".pdf", ".png"), bbox_inches="tight", pad_inches=0.15, dpi=150)
        print(f"[Fig A] wrote {args.out} (+ .png)")


if __name__ == "__main__":
    main()
