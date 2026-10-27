#!/usr/bin/env python3
"""Stage materialize of the Complete-LO generation (generation/README.md): make the rebuilt dataset self-contained.

The earlier stages link data files (and, in a subset run, whole folders) into the MadGraph-default store instead of
copying them (338 GB in the full set); the validator uses those links to prove that the files are the unchanged
stored ones. After stage validate, main replaces every symlink below processes/, heldout_std/processes/ and
heldout_fresh/processes/ by a real copy of its target: a linked file is copied to a temporary name, checked byte for
byte and renamed over the link; a linked folder is copied whole. The dataset then no longer depends on the store. The
contents, and so the hash list, stay the same. It stops on a dangling link or a differing copy, and exits 1 if a
symlink is left in scope. run_stage.sh runs it; make_dataset.sh --keep-links skips it.

  materialize.py ROOT [--subset FILE]     (subset: only folders of these processes; other folders stay links)
"""
import argparse
import filecmp
import os
import shutil
import sys

TREES = ["processes", "heldout_std/processes", "heldout_fresh/processes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--subset")
    a = ap.parse_args()
    root = os.path.realpath(a.root)
    keep = {l.split()[0] for l in open(a.subset) if l.strip()} if a.subset else None
    n_files = n_bytes = 0
    for t in TREES:
        base = os.path.join(root, t)
        if not os.path.isdir(base):
            continue
        for folder in sorted(os.listdir(base)):
            if keep is not None and folder.split("__")[0] not in keep:
                continue
            fdir = os.path.join(base, folder)
            if os.path.islink(fdir):                       # a whole folder linked to the stored dataset
                tgt = os.path.realpath(fdir)
                tmp = fdir + ".materialize"
                shutil.copytree(tgt, tmp, symlinks=False)
                os.unlink(fdir)
                os.rename(tmp, fdir)
                for dp, _, fns in os.walk(fdir):
                    for fn in fns:
                        n_files += 1; n_bytes += os.path.getsize(os.path.join(dp, fn))
                continue
            for dp, dns, fns in os.walk(fdir):
                for fn in fns + [d for d in dns if os.path.islink(os.path.join(dp, d))]:
                    p = os.path.join(dp, fn)
                    if not os.path.islink(p):
                        continue
                    tgt = os.path.realpath(p)
                    if not os.path.exists(tgt):
                        sys.exit(f"dangling link {p} -> {os.readlink(p)}")
                    tmp = p + ".materialize"
                    if os.path.isdir(tgt):
                        shutil.copytree(tgt, tmp, symlinks=False)
                    else:
                        shutil.copyfile(tgt, tmp)
                        if not filecmp.cmp(tgt, tmp, shallow=False):
                            sys.exit(f"copy of {tgt} differs")
                        n_bytes += os.path.getsize(tmp)
                    os.unlink(p)
                    os.rename(tmp, p)
                    n_files += 1
    left = [os.path.join(dp, x) for t in TREES if os.path.isdir(os.path.join(root, t))
            for dp, dns, fns in os.walk(os.path.join(root, t)) for x in fns + dns
            if os.path.islink(os.path.join(dp, x))
            and (keep is None or os.path.relpath(os.path.join(dp, x), os.path.join(root, t)).split(os.sep)[0].split("__")[0] in keep)]
    print(f"materialized {n_files} files, {n_bytes / 1e9:.1f} GB; symlinks left in scope: {len(left)}")
    if left:
        print("\n".join(left[:20]))
        sys.exit(1)


if __name__ == "__main__":
    main()
