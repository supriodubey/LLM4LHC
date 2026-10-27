#!/usr/bin/env python3
"""Stage stored (mode b) of the Complete-LO generation: regenerate processes of the MadGraph-default store with
data/amplitude/madgraph_default/generate_amplitudes.py and the cards and catalog of data/parton, unchanged, except
that MadGraph imports a private copy of the sm model (cv_common.model_copy), so no pickle is written into the shared
MadGraph install.

  b_stored_task.py --catalog-index I [I ...] --out OUT_PROCESSES [--compare STORED_PROCESSES]

repro/stored/b_task.sh runs it for the catalog indices of one array task. Per index, main runs generate_amplitudes,
which writes OUT_PROCESSES/<folder>/{data_const_alpha.npy, data_running_alpha.npy, diagrams/, metadata.json}, and
sets the model field of metadata.json back to "sm" (the private copy is the same model). Stage stored_post then
patches metadata.json with patch_amplitude_metadata.py, as the store was patched after its generation. With
--compare, compare() checks the two data files against that existing store (events and |M|^2), and the script exits 2
on a difference.
On bbx_aemep, gg_ccx, uux_emep and uux_ttxa the regeneration reproduces the stored data files bit for bit, the
patched metadata.json byte for byte and the edge lists; the PNG images differ (the Complete-LO dataset does not use
them)."""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "scripts"))
import cv_common as cv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog-index", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compare")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    wb = os.environ.get("MG5_WORK_BASE") or os.path.join(os.environ.get("TMPDIR", "/tmp"), "b_work")
    os.makedirs(wb, exist_ok=True)
    gp, ga, _ = cv.load_pipeline(wb, out)
    model = cv.model_copy(wb)
    gp.SHARED_PARAM_CARDS[model] = gp.SHARED_PARAM_CARDS["sm"]
    gp.CATALOG_PATHS[model] = gp.CATALOG_PATHS["sm"]
    catalog = json.load(open(gp.CATALOG_PATHS["sm"]))
    bad = []
    for idx in a.catalog_index:
        folder = catalog[idx]["folder"]
        sys.argv = ["generate_amplitudes.py", "--catalog-index", str(idx), "--model", model]
        ga.main()
        mp = os.path.join(out, folder, "metadata.json")
        meta = json.load(open(mp))
        if meta.get("model") != model:
            raise SystemExit(f"{folder}: unexpected model field {meta.get('model')!r}")
        meta["model"] = "sm"
        with open(mp + ".tmp", "w") as f:
            json.dump(meta, f, indent=2)
        os.replace(mp + ".tmp", mp)
        if a.compare:
            bad += compare(a.compare, out, folder)
    sys.exit(2 if bad else 0)


def compare(stored, out, folder):
    bad = []
    for fn in ("data_const_alpha.npy", "data_running_alpha.npy"):
        x = np.load(os.path.join(stored, folder, fn), mmap_mode="r")
        y = np.load(os.path.join(out, folder, fn), mmap_mode="r")
        if x.shape != y.shape:
            bad.append(f"{fn}: shape {x.shape} vs {y.shape}"); continue
        ev = np.array_equal(x[:, :-1], y[:, :-1])
        nrow = int(np.sum(np.any(x[:, :-1] != y[:, :-1], axis=1))) if not ev else 0
        me = np.array_equal(x[:, -1], y[:, -1])
        rel = float(np.max(np.abs(y[:, -1] / x[:, -1] - 1))) if ev and not me else None
        print(f"COMPARE {folder} {fn}: events identical={ev} (rows differing {nrow}), |M|^2 identical={me}"
              + (f", max rel {rel:.2e}" if rel is not None else ""))
        if not (ev and me):
            bad.append(fn)
    print(f"COMPARE {folder}: {'IDENTICAL' if not bad else 'DIFFERS ' + str(bad)}")
    return bad


if __name__ == "__main__":
    main()
