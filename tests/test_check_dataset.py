"""Tests of run_scripts/amplitude/check_dataset.py on a small fake dataset and a fake server: a complete dataset
passes, the .npy header gives the array shape, and each fault is reported (a missing data file, too few rows, not
4n + 2 columns, a folder not in the registry, a wrong folder or held-out count, a changed server copy, a missing
held-out list, a held-out folder missing in the view).

Standard library only, from any folder:

    python3 tests/test_check_dataset.py
"""

import importlib.util
import json
import os
import shutil
import sys
import tempfile
import textwrap
import unittest

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(REPO, "src", "utils"))
import servers  # noqa: E402

_spec = importlib.util.spec_from_file_location("check_dataset",
                                               os.path.join(REPO, "run_scripts", "amplitude", "check_dataset.py"))
check_dataset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_dataset)


def write_npy(path, rows, cols):
    """A float64 .npy file (format 1.0) of zeros, written without numpy."""
    header = f"{{'descr': '<f8', 'fortran_order': False, 'shape': ({rows}, {cols}), }}"
    header += " " * (63 - (10 + len(header)) % 64) + "\n"
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header.encode("latin1"))
        f.write(bytes(8 * rows * cols))


def append(path):
    with open(path, "a") as f:
        f.write(" ")


class TestCheckDataset(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()                          # a fake checkout and a fake server
        self.store = os.path.join(self.root, "server", "store")
        self.parton = os.path.join(self.root, "data", "toy", "parton")
        os.makedirs(os.path.join(self.parton, "metadata"))
        with open(os.path.join(self.parton, "metadata", "processes.json"), "w") as f:
            json.dump({"processes": [{"id": i, "folder": n} for i, n in enumerate(["p1", "p2", "p3"])]}, f)
        open(os.path.join(self.parton, "metadata", "particles.json"), "w").close()
        with open(os.path.join(self.parton, "split.json"), "w") as f:
            json.dump({"interpolation": [{"folders": ["p3"]}], "extrapolation": []}, f)
        for name in ("p1", "p2", "p3"):
            os.makedirs(os.path.join(self.store, "processes", name))
            write_npy(os.path.join(self.store, "processes", name, "data.npy"), 5, 18)
        shutil.copy(os.path.join(self.parton, "split.json"), os.path.join(self.root, "server", "split.json"))
        server_ini = os.path.join(self.root, "server.ini")
        with open(server_ini, "w") as f:
            f.write(textwrap.dedent(f"""\
                [detect]
                hostnames = x
                markers = {self.root}
                [paths]
                toy_store = {self.store}
                toy_root = {os.path.join(self.root, "server")}
                [python]
                kind = prefix
                prefix = /usr
                """))
        self.server = servers.Server(server_ini)
        self.write_ini()

    def tearDown(self):
        shutil.rmtree(self.root)

    def write_ini(self, counts="store = 3\nheld_out = 1", rows_used=4):
        split = "data/toy/parton/split.json"
        with open(os.path.join(self.root, "data", "toy", "dataset.ini"), "w") as f:
            f.write(f"[dataset]\namplitude_file = data.npy\nrows_used = {rows_used}\nheld_out_in_view = yes\n"
                    f"[views]\nstore = toy_store\n[registry]\nparton_dir = data/toy/parton\n"
                    f"exclude_from_training_file = {split}\n[counts]\n{counts}\n"
                    f"[server_copies]\n{split} = toy_root/split.json\n")

    def problems(self):
        dataset = servers.Dataset("toy", datasets_dir=os.path.join(self.root, "data"), root=self.root)
        return "\n".join(check_dataset.check(self.server, dataset, root=self.root))

    def test_a_complete_dataset_passes(self):
        self.assertEqual(self.problems(), "")

    def test_npy_header(self):
        self.assertEqual(check_dataset.npy_shape(os.path.join(self.store, "processes", "p1", "data.npy")), (5, 18))

    def test_each_fault_is_found(self):
        cases = {
            "without data.npy": lambda: os.remove(os.path.join(self.store, "processes", "p2", "data.npy")),
            "fewer than 6 rows": lambda: self.write_ini(rows_used=6),
            "not 4n + 2 columns": lambda: write_npy(os.path.join(self.store, "processes", "p1", "data.npy"), 5, 17),
            "not in the registry": lambda: os.makedirs(os.path.join(self.store, "processes", "p9")),
            "expected 4": lambda: self.write_ini(counts="store = 4\nheld_out = 1"),
            "held-out list": lambda: self.write_ini(counts="store = 3\nheld_out = 2"),
            "server's copy": lambda: append(os.path.join(self.root, "server", "split.json")),
            "missing the held-out list": lambda: os.remove(os.path.join(self.parton, "split.json")),
            "missing in the view": lambda: shutil.rmtree(os.path.join(self.store, "processes", "p3")),
        }
        for expected, fault in cases.items():
            with self.subTest(expected):
                self.tearDown()
                self.setUp()
                fault()
                self.assertIn(expected, self.problems())


if __name__ == "__main__":
    unittest.main()
