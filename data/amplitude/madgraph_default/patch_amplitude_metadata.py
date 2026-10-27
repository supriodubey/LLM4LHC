#!/usr/bin/env python3
"""
patch_amplitude_metadata.py
============================
Patches metadata.json in every process folder of an amplitude dataset
(generate_amplitudes.py's output) with the row layout of
data_const_alpha.npy / data_running_alpha.npy ("amplitude_data": files,
row layout, n_part, particle order, dtype) and the value ranges (min, max)
of the running alpha_s and of me2 at both alpha_s, so the dataset can be
sanity-scanned without loading the full (~350 MB/process) arrays.

Does not touch the .npy files or recompute anything -- purely reads the
alpha_s/me2 columns (via mmap, not the momenta columns) and writes derived
scalars into the existing metadata.json. Folders without both data files
and metadata.json are skipped and reported.

Main functions: patch_one (one folder; the Complete-LO generator also calls
it, in generate_variants.write_version_folder) and main (every folder of
--amplitude-root). Usage (data/amplitude/madgraph_default/README.md):
    python3 data/amplitude/madgraph_default/patch_amplitude_metadata.py \
        --amplitude-root "$AMPLITUDE_OUTPUT_BASE"
"""
import argparse
import json
import os

import numpy as np


def patch_one(process_dir: str) -> bool:
    const_path = os.path.join(process_dir, "data_const_alpha.npy")
    running_path = os.path.join(process_dir, "data_running_alpha.npy")
    meta_path = os.path.join(process_dir, "metadata.json")
    if not (os.path.isfile(const_path) and os.path.isfile(running_path)
            and os.path.isfile(meta_path)):
        return False

    const = np.load(const_path, mmap_mode="r")
    running = np.load(running_path, mmap_mode="r")
    n_part = (const.shape[1] - 2) // 4
    alpha_running = running[:, 4 * n_part]
    me2_const = const[:, 4 * n_part + 1]
    me2_running = running[:, 4 * n_part + 1]

    with open(meta_path) as f:
        metadata = json.load(f)

    metadata["amplitude_data"] = {
        "files": ["data_const_alpha.npy", "data_running_alpha.npy"],
        "row_layout": "momenta(4*n_part), alpha_s, me2",
        "n_part": n_part,
        "particle_order": "incoming (process-definition order), "
                           "then outgoing (metadata 'outgoing' order)",
        "dtype": "float64",
    }
    metadata["alpha_s_running_range"] = [float(alpha_running.min()),
                                          float(alpha_running.max())]
    metadata["me2_const_range"] = [float(me2_const.min()), float(me2_const.max())]
    metadata["me2_running_range"] = [float(me2_running.min()), float(me2_running.max())]

    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")
    return True


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--amplitude-root", required=True,
                        help="Root containing per-process folders "
                             "(generate_amplitudes.py's output_dir parent)")
    args = parser.parse_args()

    folders = sorted(
        d for d in os.listdir(args.amplitude_root)
        if os.path.isdir(os.path.join(args.amplitude_root, d))
    )
    patched, skipped = 0, []
    for i, folder in enumerate(folders):
        process_dir = os.path.join(args.amplitude_root, folder)
        if patch_one(process_dir):
            patched += 1
        else:
            skipped.append(folder)
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(folders)} processed ...")

    print(f"Patched {patched}/{len(folders)} metadata.json files.")
    if skipped:
        print(f"Skipped {len(skipped)} (missing data files): {skipped[:10]}"
              f"{' ...' if len(skipped) > 10 else ''}")


if __name__ == "__main__":
    main()
