"""Checks a dataset of data/amplitude/ on this server before a job reads it (exit status 1 on any problem).

For every DATASET[:VIEW] given (data/amplitude/README.md):
  1. the files of the checkout that [server_copies] lists are identical to their copies on this server;
  2. its |M|^2 folder on this server holds [counts] process folders, each in the registry and with a data file of at
     least `rows_used` rows of 4n + 2 columns; the held-out list has [counts] held_out folders, all in the view if
     `held_out_in_view`;
  3. if it has a `view_check` (Complete LO: data/amplitude/complete_lo/tools/check_view.py, the frozen view rules),
     the view passes it.
The server and its folders come from src/utils/servers.py. Standard library only, python3 >= 3.6 (3.7 for the
Complete-LO view check). Main function: check (the problems of one dataset view); run_scripts/amplitude/train.slurm
runs this file before training.

Usage:  python3 run_scripts/amplitude/check_dataset.py madgraph_default complete_lo:standards complete_lo:diagrams
        python3 run_scripts/amplitude/check_dataset.py --all
"""

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src", "utils"))
import servers  # noqa: E402  (this checkout's resolver, whatever the working directory or PYTHONPATH)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def npy_shape(path):
    """The array shape in a .npy header, without numpy and without reading the data."""
    with open(path, "rb") as f:
        if f.read(6) != b"\x93NUMPY":
            raise ValueError("not a .npy file")
        major = f.read(2)[0]
        size = int.from_bytes(f.read(2 if major == 1 else 4), "little")
        header = ast.literal_eval(f.read(size).decode("latin1"))
    return tuple(header["shape"])


def held_out_folders(split_file):
    with open(split_file) as f:
        split = json.load(f)
    return {f for kind in ("interpolation", "extrapolation") for g in split.get(kind, []) for f in g.get("folders", [])}


def check(server, dataset, root=None):
    """Problems of one dataset view on `server` (empty list = OK); prints what was checked."""
    root = root or servers.REPO
    p = dataset.parser
    problems = []
    for rel, location in (p.items("server_copies") if p.has_section("server_copies") else []):
        key, _, sub = location.partition("/")
        if key not in server.paths:
            problems.append(f"{dataset.file} [server_copies] {rel}: {server.file} [paths] has no {key}")
            continue
        copy = os.path.join(server.paths[key], sub)
        if not os.path.isfile(os.path.join(root, rel)):
            problems.append(f"missing {rel}")
        elif not os.path.isfile(copy):
            problems.append(f"missing the server's copy {copy}")
        elif sha256(copy) != sha256(os.path.join(root, rel)):
            problems.append(f"the server's copy {copy} differs from {rel}")
    try:
        view_dir = dataset.amplitude_dir(server)
    except servers.ServerError as e:
        return problems + [str(e)]
    pdir = os.path.join(view_dir, "processes")
    registry_file = os.path.join(dataset.parton_dir, "metadata", "processes.json")
    for label, path in (("folder", pdir), ("registry", registry_file), ("held-out list", dataset.split_file)):
        if not os.path.exists(path):
            return problems + [f"missing the {label} {path}"]
    with open(registry_file) as f:
        registry = {e["folder"] for e in json.load(f)["processes"]}
    held = held_out_folders(dataset.split_file)
    rows_used = p.getint("dataset", "rows_used")
    entries = sorted(os.listdir(pdir))
    no_file, unreadable, short, rows = [], [], [], []
    for name in entries:
        path = os.path.join(pdir, name, dataset.amplitude_file)
        if not os.path.isfile(path):
            no_file.append(name)
            continue
        try:
            shape = npy_shape(path)
        except (OSError, ValueError, SyntaxError, KeyError, IndexError) as e:
            unreadable.append(f"{name} ({e})")
            continue
        if len(shape) != 2 or shape[0] < rows_used or (shape[1] - 2) % 4:
            short.append(f"{name} {shape}")
        else:
            rows.append(shape[0])
    if no_file:
        problems.append(f"{len(no_file)} folders without {dataset.amplitude_file} (a run would skip them silently): "
                        f"{no_file[:5]}")
    if unreadable:
        problems.append(f"{len(unreadable)} unreadable data files: {unreadable[:5]}")
    if short:
        problems.append(f"{len(short)} data files with fewer than {rows_used} rows or not 4n + 2 columns: {short[:5]}")
    unregistered = sorted(set(entries) - registry)
    if unregistered:
        problems.append(f"{len(unregistered)} folders not in the registry {dataset.parton_dir}: {unregistered[:5]}")
    expected = p.getint("counts", dataset.view)
    if len(entries) != expected:
        problems.append(f"{len(entries)} process folders in {pdir}, expected {expected}")
    if len(held) != p.getint("counts", "held_out"):
        problems.append(f"{len(held)} folders in the held-out list {dataset.split_file}, "
                        f"expected {p.getint('counts', 'held_out')}")
    if p.getboolean("dataset", "held_out_in_view") and held - set(entries):
        problems.append(f"held-out folders missing in the view: {sorted(held - set(entries))[:5]}")
    print(f"{dataset.spec} on {server.name}: {len(entries)} folders in {pdir}, "
          f"rows {min(rows) if rows else 0}-{max(rows) if rows else 0}; held-out list {len(held)} folders")
    script = p.get("dataset", "view_check", fallback="")
    if script:
        key = p.get("dataset", "view_check_root")
        if key not in server.paths:
            return problems + [f"{dataset.file} view_check_root: {server.file} [paths] has no {key}"]
        result = subprocess.run([sys.executable, os.path.join(root, script), view_dir, dataset.view],
                                env=dict(os.environ, COMPLETE_LO_ROOT=server.paths[key]), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, universal_newlines=True)
        print("  " + result.stdout.strip().replace("\n", "\n  "))
        if result.returncode != 0:
            problems.append(f"{script} failed for {view_dir} [{dataset.view}]")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="*", help="DATASET[:VIEW], e.g. madgraph_default complete_lo:diagrams")
    parser.add_argument("--all", action="store_true", help="every dataset and view of data/amplitude/")
    args = parser.parse_args(argv)
    specs = servers.all_dataset_specs() if args.all else args.datasets
    if not specs:
        parser.error("name a dataset, or use --all")
    try:
        server, reason = servers.current()
        print(f"server {server.name} ({reason})")
        failed = 0
        for spec in specs:
            dataset = servers.Dataset(spec)
            problems = check(server, dataset)
            for problem in problems:
                print(f"!! {dataset.spec}: {problem}")
            print(f"{dataset.spec}: {'OK' if not problems else f'FAILED ({len(problems)} problems)'}")
            failed += bool(problems)
    except servers.ServerError as e:
        print(f"check_dataset.py: {e}", file=sys.stderr)
        return 1
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
