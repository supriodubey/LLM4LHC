r"""Downsize Feynman-diagram PNGs for vision-language conditioning.

Why
---
The raw Feynman-diagram PNGs shipped with this dataset are ~1435 x 1385
grayscale images produced from the MadGraph/TikZ rendering pipeline. When
fed into Qwen3-VL's vision tower (patch_size=16, merge_size=2 => one LLM
token per 32x32 pixel block), each such image expands to ~1935 image
tokens that the language model sees at the start of its prefix. That
is massive overkill for line-art diagrams whose content is a handful of
vertices, a few propagators, and small particle labels. The raw images
also carry substantial whitespace margin around the actual drawing.

This script produces downsized copies that preserve legibility while
cutting the per-diagram token count by 10-100x. Originals are never
modified; outputs land in a sibling folder named
``{subdir}_{suffix}`` (e.g. ``without_couplings_adaptive``).

Pipeline (per diagram)
----------------------
1. **Crop to content.** Threshold the grayscale image against a
   near-white background, find the tight bounding box of ink pixels,
   expand by a small margin (``--crop-margin``), and crop. Typical
   diagrams are ~60-70% content and ~30-40% margin; this step alone
   removes the wasted pixels.

2. **Resize to a ``max_pixels`` budget** (aspect-ratio preserving).
   Given a target pixel-count budget ``M``, scale each axis by
   ``sqrt(M / (h * w))`` and round H, W independently to multiples of
   32 (= patch_size * merge_size). No padding-to-square: that would
   burn tokens on whitespace for landscape/portrait diagrams. The
   resulting image lands exactly on the ViT's token grid, so the LLM
   will receive ``(H/32) * (W/32) ~= M / 1024`` tokens per image.

Deliberately no step 3 (padding). ``smart_resize`` aspect rounding is
at most +/- 16 px per axis => ~1-3% distortion, imperceptible for a
line drawing. Padding to square would inflate the token count for
non-square diagrams with zero information gain.

Complexity-aware binning
------------------------
Not every diagram carries the same information. A 2->3 tree diagram
(5 external legs + 2 internal propagators = 7 edges) packs fewer
features than a 2->4 loop (6 externals + 3+ internals). We parse the
total edge count from the companion edgelist file
(``diagrams/edgelists/diagram_N.txt``) and pick a per-diagram
``max_pixels`` budget from a bin table. Simple diagrams get a tighter
budget; complex ones keep more tokens for fidelity.

Edge count is derived from the edgelist's textual form. Naive
tilde-counting would double-count antiquark particle names (``u~``,
``b~``, ...), so we use a structural parse:

* ``n_vertices = count of unique ``V\d+`` tokens``.
* ``n_externals = count of ``(digit)`` occurrences`` -- one per
  external leg.
* Tree-level graph theory: a tree with V vertices has exactly
  ``V - 1`` internal propagators. The MadGraph LO output in this
  dataset is tree-level, so ``n_propagators = n_vertices - 1``
  (clamped to >= 0 for the single-vertex case).
* ``edges = n_externals + n_propagators``.

The default bin table (``EDGE_BINS`` below) is conservative. Tune it
after visually inspecting the output folder(s) and decide whether you
want to push token budgets lower (more aggressive) or raise them
(preserve more detail in complex diagrams).

Usage
-----

Downsize all processes under ``data/parton/processes/`` to a sibling
folder ``without_couplings_adaptive`` with the default bin table::

    cd data/parton/tools
    python downsize_diagrams.py

Other common invocations::

    # Inspect the edge-count histogram and the bin assignments without
    # writing any files.
    python downsize_diagrams.py --dry-run

    # Override the subdirs to also downsize with_couplings.
    python downsize_diagrams.py --subdirs without_couplings with_couplings

    # Flat (non-adaptive) mode: one fixed budget for every diagram.
    python downsize_diagrams.py --fixed-max-pixels 147456 \\
        --output-suffix e384

    # Target a specific process only.
    python downsize_diagrams.py --processes ub_ubz gbx_bxvmvmx

After regeneration, point the experiment config at the new folder by
updating the per-process ``image_paths`` to ``..._{suffix}/diagram_N.png``.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


# Default edge-count -> max_pixels (pre-round) bin table. Keys are the
# UPPER INCLUSIVE bound for the bin; the last entry (``None``) catches
# anything higher. Values are pixel-count budgets; the actual token
# count after ``/ 1024`` rounding lands at approximately the second
# column. Tuned for tree-level 2->3 through 2->5 processes plus some
# headroom for loop topologies.
#
# Raise the budgets if visual inspection shows label / arrowhead loss;
# lower them to squeeze the prefix further once fidelity is comfortable.
EDGE_BINS: tuple[tuple[int | None, int], ...] = (
    # edges <= 7  -> 256^2 =  65 536  => ~64 tokens/diagram
    #   Covers the current dataset (2->2 and 2->3 tree topologies).
    #   Readability validated: labels + arrowheads preserved.
    (7, 256 * 256),
    # edges <= 9  -> 320^2 = 102 400  => ~100 tokens/diagram
    #   Future 2->4 tree-level processes (6 ext + 3 prop).
    (9, 320 * 320),
    # fallback     -> 384^2 = 147 456 => ~144 tokens/diagram
    #   Loop topologies / 2->5+ processes.
    (None, 384 * 384),
)

# ViT grid alignment: patch_size * merge_size = 16 * 2 = 32.
TOKEN_GRID = 32

# Pixels below this 8-bit gray value are considered "ink" for bbox
# detection. 245 is generous against near-white anti-aliased halos.
INK_THRESHOLD = 245


def count_edges(edgelist_str: str) -> int:
    """Parse edge count from the compact edgelist string.

    See ``Feynman_to_edgelist/edgelist.py`` for the format. Antiquark
    particle names contain a tilde (``u~``, ``b~``, ...), so naive
    tilde-counting over-counts propagators. Instead, count vertices
    (``V\\d+``) and external legs (``(\\d+)``), then use the tree
    identity ``n_propagators = n_vertices - 1``.
    """
    n_vertices = len(set(re.findall(r"V\d+", edgelist_str)))
    n_externals = len(re.findall(r"\(\d+\)", edgelist_str))
    n_propagators = max(0, n_vertices - 1)
    return n_externals + n_propagators


def pick_budget(edges: int, bins: tuple[tuple[int | None, int], ...] = EDGE_BINS) -> int:
    for upper, budget in bins:
        if upper is None or edges <= upper:
            return budget
    raise RuntimeError("EDGE_BINS must end with a None-upper catch-all")


def content_bbox(img: Image.Image, threshold: int = INK_THRESHOLD, margin: int = 16) -> tuple[int, int, int, int]:
    """Return ``(left, upper, right, lower)`` tight bounding box of
    non-background pixels, expanded by ``margin`` and clipped to image
    bounds. If the image is entirely background, returns the full image
    rectangle as a safe fallback."""
    gray = np.asarray(img.convert("L"))
    mask = gray < threshold
    if not mask.any():
        return (0, 0, img.width, img.height)
    ys, xs = np.where(mask)
    top, bottom = int(ys.min()), int(ys.max()) + 1
    left, right = int(xs.min()), int(xs.max()) + 1
    top = max(0, top - margin)
    left = max(0, left - margin)
    bottom = min(img.height, bottom + margin)
    right = min(img.width, right + margin)
    return (left, top, right, bottom)


def resize_to_budget(img: Image.Image, max_pixels: int, grid: int = TOKEN_GRID) -> Image.Image:
    """Aspect-preserving resize so the result's pixel count is <=
    ``max_pixels`` and each side is a multiple of ``grid``."""
    w, h = img.size
    scale = (max_pixels / max(1, w * h)) ** 0.5
    new_w = max(grid, int(round(w * scale / grid) * grid))
    new_h = max(grid, int(round(h * scale / grid) * grid))
    # Step over budget on the tiny edge case where both axes round up.
    while new_w * new_h > max_pixels and (new_w > grid or new_h > grid):
        if new_w >= new_h and new_w > grid:
            new_w -= grid
        elif new_h > grid:
            new_h -= grid
        else:
            break
    return img.resize((new_w, new_h), Image.LANCZOS)


@dataclass
class DiagramTask:
    src_png: Path
    edgelist_txt: Path | None
    out_png: Path


def collect_tasks(
    parton_dir: Path,
    subdirs: list[str],
    output_suffix: str,
    processes: list[str] | None,
) -> list[DiagramTask]:
    tasks: list[DiagramTask] = []
    proc_root = parton_dir / "processes"
    if processes:
        proc_dirs = [proc_root / p for p in processes]
    else:
        proc_dirs = sorted(p for p in proc_root.iterdir() if p.is_dir())
    for proc_dir in proc_dirs:
        diagrams_root = proc_dir / "diagrams"
        if not diagrams_root.is_dir():
            continue
        edgelist_root = diagrams_root / "edgelists"
        for sub in subdirs:
            src_dir = diagrams_root / sub
            if not src_dir.is_dir():
                continue
            out_dir = diagrams_root / f"{sub}_{output_suffix}"
            for png_path in sorted(src_dir.glob("diagram_*.png")):
                txt_path = edgelist_root / f"{png_path.stem}.txt"
                tasks.append(
                    DiagramTask(
                        src_png=png_path,
                        edgelist_txt=txt_path if txt_path.is_file() else None,
                        out_png=out_dir / png_path.name,
                    )
                )
    return tasks


def process_task(task: DiagramTask, crop_margin: int, fixed_budget: int | None) -> tuple[int, int, int, int]:
    """Execute one downsize. Returns ``(edges, budget, out_w, out_h)``
    for reporting."""
    if fixed_budget is not None:
        edges = -1
        budget = fixed_budget
    else:
        if task.edgelist_txt is None:
            # Fall back to the largest bin if no edgelist available.
            edges = 10**6
        else:
            edges = count_edges(task.edgelist_txt.read_text().strip())
        budget = pick_budget(edges)

    img = Image.open(task.src_png).convert("RGB")
    img = img.crop(content_bbox(img, margin=crop_margin))
    img = resize_to_budget(img, budget)

    task.out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(task.out_png, format="PNG", optimize=True)
    return edges, budget, img.width, img.height


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    default_parton_dir = here.parent  # data/parton/

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--parton-dir", type=Path, default=default_parton_dir,
                        help="Path to data/parton. Default: parent of this script.")
    parser.add_argument("--subdirs", nargs="+", default=["without_couplings"],
                        help="Diagrams subfolders to process. Default: without_couplings")
    parser.add_argument("--processes", nargs="*", default=None,
                        help="Restrict to these process folders. Default: all.")
    parser.add_argument("--output-suffix", default="adaptive",
                        help="Suffix appended to each subdir name. Default: adaptive -> "
                             "<subdir>_adaptive/")
    parser.add_argument("--crop-margin", type=int, default=16,
                        help="Pixels of whitespace to keep around the content bbox.")
    parser.add_argument("--fixed-max-pixels", type=int, default=None,
                        help="If set, ignore the edge-count bins and use this budget for "
                             "every diagram (e.g. 147456 for 384x384-equivalent).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Report what would be written without touching disk.")
    args = parser.parse_args(argv)

    tasks = collect_tasks(args.parton_dir, args.subdirs, args.output_suffix, args.processes)
    if not tasks:
        print("No diagrams found. Check --parton-dir / --subdirs / --processes.", file=sys.stderr)
        return 1

    print(f"Found {len(tasks)} diagrams under {args.parton_dir}/processes/*/diagrams/")
    print(f"Output suffix: _{args.output_suffix}")
    print(f"Mode: {'fixed max_pixels=' + str(args.fixed_max_pixels) if args.fixed_max_pixels else 'adaptive (edge-count binning)'}")

    if args.dry_run:
        # Just report bin / edge distribution.
        from collections import Counter
        edge_hist = Counter()
        budget_hist = Counter()
        for t in tasks:
            if t.edgelist_txt is None:
                continue
            e = count_edges(t.edgelist_txt.read_text().strip())
            edge_hist[e] += 1
            budget_hist[pick_budget(e)] += 1
        print("\nEdge-count histogram:")
        for k in sorted(edge_hist):
            print(f"  {k:3d} edges : {edge_hist[k]:6d} diagrams")
        print("\nBudget histogram (pixels -> approx tokens):")
        for b in sorted(budget_hist):
            tok = b // (TOKEN_GRID * TOKEN_GRID)
            print(f"  {b:8d} px (~{tok:3d} tokens) : {budget_hist[b]:6d} diagrams")
        return 0

    n_done = 0
    from collections import Counter
    size_hist: Counter = Counter()
    for task in tasks:
        edges, budget, w, h = process_task(task, args.crop_margin, args.fixed_max_pixels)
        tokens = (w // TOKEN_GRID) * (h // TOKEN_GRID)
        size_hist[tokens] += 1
        n_done += 1
        if n_done % 1000 == 0 or n_done == len(tasks):
            print(f"  [{n_done:>6d}/{len(tasks)}] latest: {task.out_png.relative_to(args.parton_dir)} "
                  f"({w}x{h}, {tokens} tokens, budget={budget})")

    print("\nToken-count histogram (per diagram):")
    for tok in sorted(size_hist):
        print(f"  {tok:4d} tokens : {size_hist[tok]:6d} diagrams")
    print(f"\nDone. Wrote {n_done} diagrams under {args.parton_dir}/processes/*/diagrams/*_{args.output_suffix}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
