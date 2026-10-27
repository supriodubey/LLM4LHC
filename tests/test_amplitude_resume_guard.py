"""
Amplitude experiment, resume guard (CPU):

The pipeline auto-resumes from models/*_latest.pt. A run started with other
code must not silently continue:
1. a fresh run writes code_fingerprint.json;
2. a resume with unchanged src/ passes (infrastructure crash, time limit);
3. a resume with changed src/ raises;
4. amplitude.allow_resume_after_code_change=true lets it continue;
5. a resume of a run without the file (older runs) passes.

    python tests/test_amplitude_resume_guard.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.experiments.amplitude.experiment as amp_exp  # noqa: E402

FAILS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        FAILS.append(what)


def experiment(run_dir: str, resume: bool, allow: bool = False):
    e = object.__new__(amp_exp.AmplitudeExperiment)
    e.cfg = OmegaConf.create({"run_dir": run_dir, "save": True,
                              "amplitude": {"allow_resume_after_code_change": allow}})
    e.resume = resume
    return e


def raises(fn) -> bool:
    try:
        fn()
    except RuntimeError:
        return True
    return False


def main() -> None:
    print("== resume guard")
    real_src = amp_exp.SRC_DIR
    with tempfile.TemporaryDirectory() as src, tempfile.TemporaryDirectory() as run:
        amp_exp.SRC_DIR = Path(src)
        (Path(src) / "model.py").write_text("x = 1\n")
        experiment(run, resume=False)._check_code_on_resume()
        path = Path(run) / amp_exp.FINGERPRINT_FILE
        check(path.is_file() and len(json.loads(path.read_text())["src_sha256"]) == 64,
              "fresh run writes code_fingerprint.json")
        check(not raises(experiment(run, resume=True)._check_code_on_resume),
              "resume with unchanged src/ passes")
        (Path(src) / "model.py").write_text("x = 2\n")
        check(raises(experiment(run, resume=True)._check_code_on_resume),
              "resume with changed src/ raises")
        check(not raises(experiment(run, resume=True, allow=True)._check_code_on_resume),
              "allow_resume_after_code_change=true continues")
        (Path(src) / "extra.py").write_text("")
        check(raises(experiment(run, resume=True)._check_code_on_resume),
              "a new file in src/ counts as a change")
    with tempfile.TemporaryDirectory() as run:
        amp_exp.SRC_DIR = real_src
        check(not raises(experiment(run, resume=True)._check_code_on_resume),
              "resume of a run without the file (older runs) passes")
    check("allow_resume_after_code_change" in amp_exp.AMPLITUDE_KEYS, "key is part of the validated amplitude block")
    fp1, fp2 = amp_exp.code_fingerprint(real_src), amp_exp.code_fingerprint(real_src)
    check(fp1 == fp2, f"fingerprint of the real src/ is deterministic ({fp1[:12]})")


if __name__ == "__main__":
    main()
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)
