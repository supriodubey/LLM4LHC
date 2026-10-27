#!/usr/bin/env python3
"""Compare a rebuilt Complete-LO dataset folder (ROOT, made by repro/make_dataset.sh) with a reference copy of the
released dataset (REL), file by file, over the paths that ROOT contains (generation/README.md, "Running").

  compare_release.py REL ROOT [--paths P ...] [--subset FILE] [--map NEW=OLD ...] [--tol T] [--out report.json]

main walks the given paths below ROOT (default PER_PROCESS: every per-process output tree) and compares each file
with the same relative path below REL (compare_file):
- data_*_alpha.npy: the event columns (momenta, alpha_s) must be identical; only the |M|^2 column may differ by
  round-off;
- other .npy and .npz arrays: bit-identical, else the max relative difference (round-off between CPU types is
  ~1e-14: the stored |M|^2 differ at that level between milan and genoa nodes);
- .png: identical decoded pixels (the files carry render dates);
- .json (metadata.json included): equal after dropping the run-specific keys (VOLATILE) and mapping ROOT paths to
  REL; keys present only in the rebuilt file count as `added_keys` (fields that scripts write and the release lacks,
  e.g. the round-off fields of cms_compare.py);
- everything else (edge lists, text): byte-identical;
- symlinks: the same final target (ROOT mapped to REL), counted as `linked` (not regenerated, so no evidence);
plus the files present in only one tree. --subset compares only the files of the listed stored processes and their
variants; --map NEW=OLD reads the path prefix NEW in the rebuilt files as OLD (another store or pipeline folder).
Exit 1 if anything differs beyond round-off (--tol, default 1e-12)."""
import argparse, json, os, sys
import numpy as np

VOLATILE = {"finished", "started", "created", "minutes", "host"}     # the run-specific keys the scripts write
PER_PROCESS = ["processes", "heldout_std/processes", "heldout_fresh/processes", "extra/catalog", "extra/checks",
               "extra/cross_targets", "extra/helicity", "extra/width", "extra/width_extras", "heldout_std/extra",
               "heldout_fresh/extra", "cms_compare", "twins"]


ROOTMAP = []          # (regenerated root, release root) pairs, logical and real forms


def strip(o, root, rel):
    if isinstance(o, dict):
        return {k: strip(v, root, rel) for k, v in o.items() if k not in VOLATILE}
    if isinstance(o, list):
        return [strip(v, root, rel) for v in o]
    if isinstance(o, str):
        for r_, l_ in ROOTMAP:
            o = o.replace(r_, l_)
        return o
    return o


def diff_json(a, b, path=""):
    out = []
    if type(a) != type(b):
        return [f"{path}: type {type(a).__name__} vs {type(b).__name__}"]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'release' if k in a else 'regenerated'}")
            else:
                out += diff_json(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += diff_json(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        if a != b and not (np.isnan(a) and np.isnan(b)):
            if max(abs(a), abs(b)) < 1e-12:      # a physically-zero residual at round-off size: report, not a failure
                out.append(f"{path}: {a!r} vs {b!r} (rel 0.0e+00) [both below 1e-12]")
            else:
                out.append(f"{path}: {a!r} vs {b!r} (rel {abs(a - b) / max(abs(a), abs(b)):.1e})")
    elif isinstance(a, str) and isinstance(b, str) and a != b and _num(a) is not None and _num(b) is not None:
        out += diff_json(_num(a), _num(b), path)          # numbers written as text (e.g. MadGraph check output)
    elif a != b:
        out.append(f"{path}: {str(a)[:80]!r} vs {str(b)[:80]!r}")
    return out


def _num(t):
    try:
        return float(t)
    except ValueError:
        return None


def maxrel(x, y):
    """Max relative difference. Rows of a 2-d array (momenta+alpha_s+|M|^2 rows, per-helicity values) are scaled by
    the row's largest entry, so a component near zero (p_x ~ 0, a forbidden helicity) does not turn round-off of the
    row into an O(1) relative difference."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    d = np.abs(x - y)
    if x.ndim >= 2:
        s = np.maximum(np.abs(x).max(axis=-1, keepdims=True), np.abs(y).max(axis=-1, keepdims=True))
    else:
        s = np.maximum(np.abs(x), np.abs(y))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(d == 0, 0.0, d / np.where(s == 0, 1, s))
    if not r.size:
        return 0.0
    m = float(np.max(r))
    return m if np.isfinite(m) else float("inf")


def cmp_arrays(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        return "shape/dtype", f"{a.shape} {a.dtype} vs {b.shape} {b.dtype}", float("inf")
    if a.dtype.kind in "fc":
        if np.array_equal(a, b, equal_nan=True):
            return "identical", "", 0.0
        if not (np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(np.isinf(a), np.isinf(b))):
            return "differs", "nan/inf pattern differs", float("inf")
        fin = np.isfinite(a)
        if not np.array_equal(a[~fin], b[~fin]):
            return "differs", "inf signs differ", float("inf")
        m = maxrel(np.where(fin, a, 0), np.where(fin, b, 0))
        return "roundoff", f"max rel {m:.2e}, {int(np.sum(a != b))} of {a.size} values differ", m
    return ("identical", "", 0.0) if np.array_equal(a, b) else ("differs", "non-float array differs", float("inf"))


def compare_file(pr, pg, root, rel):
    ext = os.path.splitext(pr)[1]
    if ext == ".npy" and os.path.basename(pr).startswith("data_") and os.path.basename(pr).endswith("_alpha.npy"):
        a, b = np.load(pr, mmap_mode="r"), np.load(pg, mmap_mode="r")
        if a.shape != b.shape or a.dtype != b.dtype:
            return "shape/dtype", f"{a.shape} {a.dtype} vs {b.shape} {b.dtype}", float("inf")
        # momenta and alpha_s (all columns but the last) come from the event file: they must be identical; only the
        # |M|^2 column (last) may carry round-off
        if not np.array_equal(a[:, :-1], b[:, :-1]):
            nrow = int(np.sum(np.any(a[:, :-1] != b[:, :-1], axis=1)))
            return "differs", f"event columns (momenta, alpha_s) differ in {nrow} of {len(a)} rows", float("inf")
        v, n, m = cmp_arrays(np.asarray(a[:, -1]), np.asarray(b[:, -1]))
        return v, ("events identical; |M|^2 " + n) if n else "events identical", m
    if ext == ".npy":
        return cmp_arrays(np.load(pr, mmap_mode="r"), np.load(pg, mmap_mode="r"))
    if ext == ".npz":
        za, zb = np.load(pr, allow_pickle=False), np.load(pg, allow_pickle=False)
        if set(za.files) != set(zb.files):
            return "differs", f"keys {sorted(set(za.files) ^ set(zb.files))}", float("inf")
        worst, notes, mx = "identical", [], 0.0
        for k in za.files:
            v, n, m = cmp_arrays(za[k], zb[k])
            mx = max(mx, m)
            if v != "identical":
                notes.append(f"{k}: {n}")
                worst = v if worst in ("identical", "roundoff") else worst
        return worst, "; ".join(notes), mx
    if ext == ".png":
        from PIL import Image
        a, b = np.asarray(Image.open(pr).convert("RGBA")), np.asarray(Image.open(pg).convert("RGBA"))
        same = a.shape == b.shape and np.array_equal(a, b)
        return ("identical", "pixels", 0.0) if same else ("differs", "pixels differ", float("inf"))
    if ext == ".json":
        try:
            ja, jb = strip(json.load(open(pr)), root, rel), strip(json.load(open(pg)), root, rel)
        except Exception as e:
            return "differs", f"json read: {e}", float("inf")
        d = diff_json(ja, jb)
        if not d:
            return "identical", "after dropping run-specific keys", 0.0
        added = [x for x in d if x.endswith("only in regenerated")]
        num = [x for x in d if "(rel " in x]
        other = [x for x in d if x not in added and x not in num]
        if other:
            return "differs", "; ".join(other[:6]) + (f" (+{len(other) - 6} more)" if len(other) > 6 else ""), float("inf")
        mx = max([float(x.split("(rel ")[1].split(")")[0]) for x in num] or [0.0])
        note = (f"{len(num)} values, max rel {mx:.1e}: " + "; ".join(num[:3])) if num else ""
        if added:
            note += (" | " if note else "") + "added keys: " + ", ".join(x.split(":")[0] for x in added[:8])
        return ("roundoff" if num else "added_keys"), note, mx
    same = open(pr, "rb").read() == open(pg, "rb").read()
    return ("identical", "", 0.0) if same else ("differs", "bytes differ", float("inf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rel"); ap.add_argument("root")
    ap.add_argument("--paths", nargs="*", default=PER_PROCESS)
    ap.add_argument("--tol", type=float, default=1e-12)
    ap.add_argument("--out")
    ap.add_argument("--subset", help="file of stored process names: compare only their files (subset runs)")
    ap.add_argument("--map", action="append", default=[], metavar="NEW=OLD",
                    help="path prefix in the regenerated tree that corresponds to OLD in the release (e.g. the stored "
                         "dataset or the pipeline folder at another place); repeatable")
    a = ap.parse_args()
    keep = {l.split()[0] for l in open(a.subset) if l.strip()} if a.subset else None

    def wanted(r):
        if keep is None:
            return True
        return any(os.path.splitext(c)[0].split("__")[0] in keep for c in r.split(os.sep))
    rel, root = os.path.realpath(a.rel), os.path.realpath(a.root)
    pairs = {(os.path.abspath(a.root), os.path.abspath(a.rel)), (root, rel)}
    for m in a.map:
        new, old = m.split("=", 1)
        pairs |= {(new, old), (os.path.realpath(new), os.path.realpath(old))}
    ROOTMAP.extend(sorted(pairs, key=lambda x: -len(x[0])))

    def mapped(path):
        for r_, l_ in ROOTMAP:
            if path == r_ or path.startswith(r_ + os.sep):
                return l_ + path[len(r_):]
        return path
    res = {}
    for top in a.paths:
        base = os.path.join(root, top)
        if not os.path.exists(base):
            continue
        walk = [(os.path.dirname(base), [], [os.path.basename(base)])] if os.path.isfile(base) else os.walk(base)
        for dp, dns, fns in walk:
            for fn in fns + [d for d in dns if os.path.islink(os.path.join(dp, d))]:
                pg = os.path.join(dp, fn); r = os.path.relpath(pg, root); pr = os.path.join(rel, r)
                if "/__pycache__/" in pg or not wanted(r):
                    continue
                if not os.path.lexists(pr):
                    res[r] = ("only_regenerated", ""); continue
                if os.path.islink(pg) and not os.path.isfile(pg):          # symlinked folder
                    tg, tr = mapped(os.path.realpath(pg)), os.path.realpath(pr)
                    res[r] = ("linked", "") if tg == tr else ("differs", f"link {tg} vs {tr}"); continue
                if os.path.islink(pg) and mapped(os.path.realpath(pg)) == os.path.realpath(pr):
                    res[r] = ("linked", "same link target, not regenerated"); continue
                try:
                    v, n, m = compare_file(pr, pg, root, rel)
                except Exception as e:
                    v, n, m = "error", repr(e)[:200], float("inf")
                if v == "roundoff" and not m <= a.tol:
                    v = "differs"
                res[r] = (v, n)
    # release files of the same paths (subset filter applied) that ROOT lacks
    for top in a.paths:
        base = os.path.join(rel, top)
        if not os.path.exists(base):
            continue
        walk = [(os.path.dirname(base), [], [os.path.basename(base)])] if os.path.isfile(base) else os.walk(base)
        for dp, dns, fns in walk:
            for fn in fns:
                r = os.path.relpath(os.path.join(dp, fn), rel)
                if "/__pycache__/" in r or not wanted(r) or r in res:
                    continue
                if not os.path.lexists(os.path.join(root, r)):
                    res[r] = ("only_release", "")
    counts = {}
    for v, _ in res.values():
        counts[v] = counts.get(v, 0) + 1
    print("counts:", json.dumps(counts))
    for r, (v, n) in sorted(res.items()):
        if v not in ("identical", "linked"):
            print(f"{v:16s} {r}  {n}")
    if a.out:
        json.dump(dict(rel=rel, root=root, counts=counts, files={r: list(x) for r, x in res.items()}), open(a.out, "w"), indent=1)
    bad = sum(c for v, c in counts.items() if v in ("differs", "error", "shape/dtype", "only_release", "only_regenerated"))
    if not res:
        print("nothing compared"); sys.exit(1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
