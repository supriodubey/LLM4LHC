"""Replaces the 'description' string of every extra/width_extras/<folder>.npz (written by scripts/width_extras.py) by
the corrected text DESC, and writes extra/width_extras/README.md with DESC and the findings of the width extras. DESC
states that the CM-frame target equals MadEvent's event-density |M|^2 only where no t-channel propagator carries a
width. The arrays stay unchanged: each rewritten file is checked bit-equal before it replaces the old one.

Run as a script, without arguments (COMPLETE_LO_ROOT = the dataset root), by the stage we_post (repro/run_stage.sh),
after we_summary.py."""
import os, glob
import numpy as np
NW = os.environ["COMPLETE_LO_ROOT"]
D = os.path.join(NW, "extra", "width_extras")
DESC = ("Rows as data_*_alpha.npy of this folder (same order). "
        "me_const_g0, me_run_g0: all widths (t, Z, W, H) set to 0, lab frame, alpha_s 0.13 / the row's alpha_s: the "
        "gauge-invariant tree-level stable-particle reference (frame independent to <= 2.2e-7, the precision floor of "
        "the stored momenta). me_const_cm, me_run_cm: the dataset target (fixed widths) evaluated in the partonic CM "
        "frame; it reproduces MadEvent's event-density |M|^2 up to that round-off only where no t-channel propagator "
        "carries a width (MadEvent zeroes t-channel widths by default): all folders except bbx_* ew/all (t-channel W). "
        "x = m_t Gamma_t / min(2 p_t.k, 2 p_tbar.k), k = external photon/gluon (scheme-sensitivity label; <= 0.48 here). "
        "me_run_g0_cm: zero-width target in the CM frame on rows [0, g0_cm_rows) (frame-independence test). "
        "The default training target is unchanged: the data file (fixed widths, lab frame).")
README = """# extra/width_extras — width and frame extras for the t t~ + photon/gluon folders

Folders (30, the tested set): {u,d,s,c,b}x_ttxa and {u,d,s,c,b}x_gttx, each parent/__ew/__all. The data files are
unchanged and remain the default target (fixed widths, lab frame; reproduced bit for bit on 1000 rows per folder).

Per folder: `<folder>.npz` (arrays, see its `description`), `<folder>.json` (checks and summary), `SUMMARY.json`.

""" + DESC + """

Findings (labels: verified / hypothesis / unexplained):
- Fixed widths make the summed |M|^2 frame dependent (external photon/gluon polarisations are built per frame and the
  fixed width breaks k.M = 0); with all widths 0 lab and CM agree to <= 2.2e-7 [verified, first 20k rows per folder].
- Every x-dependent deviation requires Gamma_t != 0 [verified]; x <= 0.48 in the data; internal tops never reach their
  pole (2p.k >= 2.1 m_t Gamma_t; Breit-Wigner factor 1/(1+x^2) >= 0.81).
- QCD class and 12 of 20 ew/all folders: deviation ~x^2 [verified, fit]. 8 ew/all folders (all ttxa__ew,
  bbx_ttxa__all, bbx_gttx ew/all): dev/x roughly flat, fixed-vs-zero medians 2.4e-4..7.0e-4 [verified, fit; the power
  of Gamma_t is not tested] — unexplained; excluded: Gamma_t x Gamma_Z (Gamma_Z = 0 test), t-tbar cross term (test d);
  open: a P-odd absorptive term from the axial Z couplings, an x^2 term with a ~1/x kinematic factor, and in bbx a
  Gamma_t x Gamma_W product.
- bbx_ttxa ew/all: the t-channel W width adds an x-independent ~1e-4 (bbx_gttx 1e-5..3e-5) [verified size; mechanism
  hypothesis: fixed space-like W width breaks the photon Ward identity via WWgamma].
- Size: fixed vs zero width 0.2-3.7% of rows above 5e-3, max 0.82; lab vs CM 0-1.5% above 5e-3, max 0.36 [verified].
- The class "top + external photon/gluon" has 79 catalog processes; 30 are tested here (7 others are held out).
"""
for p in sorted(glob.glob(os.path.join(D, "*.npz"))):
    z = np.load(p); arrs = {k: z[k] for k in z.files if k != "description"}
    tmp = p[:-4] + ".tmp.npz"
    np.savez(tmp, **arrs, description=DESC)
    z2 = np.load(tmp)
    assert set(z2.files) == set(z.files) and all(np.array_equal(arrs[k], z2[k]) for k in arrs), p
    os.replace(tmp, p)
    print("ok", os.path.basename(p))
open(os.path.join(D, "README.md"), "w").write(README)
print("README written")
