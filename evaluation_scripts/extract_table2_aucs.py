#!/usr/bin/env python3
"""Extract the mean and median AUC summary numbers for Table 2 of the paper.

Reuses the exact aggregation logic of ``plot_auc_grid`` in
``plot_encoding_comparison.py``: compute one median and one mean per run, then
report ``mean ± std`` of those per-run values across runs. Std is
computed with ``ddof=1`` to match the plot.

Default rows are the headline ``label_selected``-set encodings:

    One-Hot         → encoding_qwen2_onehot
    In-Out          → encoding_qwen2_in_out
    In-Interm-Out   → encoding_qwen2_in_interm_out
    Edge-List       → encoding_qwen2_edge_list
    Image           → encoding_qwen3_image

Output is plain text that maps to the LaTeX cells of Table 2, in the column
order ``training median, training mean, holdout median, holdout mean``. Paste
each row into the table by hand.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))
from experiment_comparison import load_experiment  # noqa: E402
from plot_encoding_comparison import (  # noqa: E402
    ENCODING_RUNS,
    TEST_SPLIT,
    PROCESS_CATALOG,
    discover_replicas,
    _aucs_for_replica,
)


# Display name (label_selected) → ENCODING_RUNS key.
DEFAULT_ROWS = [
    ("One-Hot",       "encoding_qwen2_onehot"),
    ("In-Out",        "encoding_qwen2_in_out"),
    ("In-Interm-Out", "encoding_qwen2_in_interm_out"),
    ("Edge-List",     "encoding_qwen2_edge_list"),
    ("Image",         "encoding_qwen3_image"),
]

CATEGORIES = [
    ("training", "training procs"),
    ("holdout",  "hold-out procs"),
]


def _campaign_dir_for(key: str) -> str:
    for k, campaign_dir, *_ in ENCODING_RUNS:
        if k == key:
            return campaign_dir
    raise KeyError(f"Unknown ENCODING_RUNS key: {key!r}")


def _load_replicas(campaign_dir: str, display_name: str):
    """Load every fully-evaluated replica for this campaign."""
    paths = discover_replicas(campaign_dir)
    out = []
    for p in paths:
        try:
            res = load_experiment(
                name=f"{display_name} [{os.path.basename(p)}]",
                run_dir=p,
                eval_dir=p,
                test_split_path=TEST_SPLIT,
                process_catalog_path=PROCESS_CATALOG,
                exclude_2to1=True,
                use_post_json=False,
            )
            out.append(res)
        except Exception as e:
            print(f"  [Warning] failed to load {p}: {e}", file=sys.stderr)
    return out


def _agg(values: list[float]) -> tuple[float, float | None]:
    """Mean and std (ddof=1) across replicas. std=None if only one replica."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return float("nan"), None
    if arr.size == 1:
        return float(arr[0]), None
    return float(arr.mean()), float(arr.std(ddof=1))


def _fmt(value: float, std: float | None, digits: int = 3) -> str:
    """Match the paper's `$0.XXX \\pm 0.XXX$` style with adaptive digit count.

    The existing table mixes 2- and 3-decimal entries; this script defaults
    to 3 decimals. Override per-cell if needed.
    """
    if np.isnan(value):
        return "n/a"
    if std is None:
        return f"${value:.{digits}f}$"
    return f"${value:.{digits}f} \\pm {std:.{digits}f}$"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--digits', type=int, default=3,
                        help="Decimal digits for the formatted cells (default: 3).")
    parser.add_argument('--n-outgoing', type=int, default=None,
                        choices=[2, 3],
                        help="Restrict to 2→2 or 2→3 procs only (default: all).")
    args = parser.parse_args()

    rows_info = []
    for display_name, key in DEFAULT_ROWS:
        campaign_dir = _campaign_dir_for(key)
        print(f"\n=== {display_name}  ({key}) ===")
        print(f"  campaign_dir = {campaign_dir}")
        replicas = _load_replicas(campaign_dir, display_name)
        print(f"  fully-evaluated replicas: {len(replicas)}")

        row = {"display_name": display_name, "key": key, "n_replicas": len(replicas)}
        for cat_key, cat_label in CATEGORIES:
            medians = []
            means = []
            for r in replicas:
                aucs = _aucs_for_replica(r, cat_key, args.n_outgoing)
                if aucs.size:
                    medians.append(float(np.median(aucs)))
                    means.append(float(np.mean(aucs)))
            med_mean, med_std = _agg(medians)
            mean_mean, mean_std = _agg(means)
            row[f"{cat_key}_median"] = (med_mean, med_std)
            row[f"{cat_key}_mean"] = (mean_mean, mean_std)
            print(f"  {cat_label}:")
            print(f"    median across procs, per-replica: {[f'{m:.4f}' for m in medians]}")
            print(f"    mean   across procs, per-replica: {[f'{m:.4f}' for m in means]}")
            print(f"    -> median: mean±std = {med_mean:.{args.digits}f} ± {(med_std if med_std is not None else 0):.{args.digits}f}")
            print(f"    -> mean:   mean±std = {mean_mean:.{args.digits}f} ± {(mean_std if mean_std is not None else 0):.{args.digits}f}")
        rows_info.append(row)

    # Final LaTeX-cell summary. Column order matches Table 2:
    #   display_name & train-median & train-mean & holdout-median & holdout-mean
    print("\n\n=== Table 2 cells (column order: name | train median | train mean | holdout median | holdout mean) ===\n")
    width = max(len(r["display_name"]) for r in rows_info)
    for row in rows_info:
        name = row["display_name"].ljust(width)
        tr_med = _fmt(*row["training_median"], digits=args.digits)
        tr_mean = _fmt(*row["training_mean"], digits=args.digits)
        ho_med = _fmt(*row["holdout_median"], digits=args.digits)
        ho_mean = _fmt(*row["holdout_mean"], digits=args.digits)
        print(f"        {name} & {tr_med} & {tr_mean} & {ho_med} & {ho_mean} \\\\")
    print()


if __name__ == '__main__':
    main()
