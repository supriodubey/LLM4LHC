"""Summary of the width extras of the t t~ + photon/gluon folders (scripts/width_extras.py), printed per folder and
written to extra/width_extras/SUMMARY.json. Per folder: the checks, the deviation quantiles, and, for lab vs CM and
fixed vs zero width, the log-log slope of the median deviation against x = m_t Gamma_t / min(2 p_t.k, 2 p_tbar.k)
(slope 2: the deviation scales as x^2). Then the row of bbx_ttxa with the largest lab-vs-CM deviation, with its
kinematics.

Run as a script, without arguments (COMPLETE_LO_ROOT = the dataset root), by the stage we_post (repro/run_stage.sh),
before we_fixdesc.py; it reads bbx_ttxa, so the stage skips it in a subset run."""
import json, os, glob
import numpy as np
NW = os.environ["COMPLETE_LO_ROOT"]
out = {"folders": {}, "slopes": {}}
for p in sorted(glob.glob(f"{NW}/extra/width_extras/*.json")):
    d = json.load(open(p)); vf = d["folder"]
    z = np.load(p[:-5] + ".npz")
    r = np.load(f"{NW}/processes/{vf}/data_running_alpha.npy", mmap_mode="r")[:, -1]
    x = z["x"]; cmd = np.abs(r / z["me_run_cm"] - 1); g0d = np.abs(r / z["me_run_g0"] - 1)
    cls = "parent" if "__" not in vf else vf.split("__")[1]
    bins = np.logspace(np.log10(max(x.min(), 1e-4)), np.log10(x.max()), 16)
    sl = {}
    for name, dev in (("lab_vs_cm", cmd), ("fixed_vs_zero", g0d)):
        idx = np.digitize(x, bins); xs, ms = [], []
        for b in range(1, len(bins)):
            m = idx == b
            if m.sum() >= 50:
                xs.append(np.median(x[m])); ms.append(np.median(dev[m]))
        xs, ms = np.array(xs), np.array(ms)
        ok = ms > 1e-6
        sl[name] = float(np.polyfit(np.log(xs[ok]), np.log(ms[ok]), 1)[0]) if ok.sum() >= 3 else None
    out["folders"][vf] = dict(cls=cls, failures=d["failures"], reproduced=d["data_reproduced"], rows=d["rows"],
                              summary=d["summary"], slope=sl,
                              frac_fixed_vs_zero_gt_0p005=float(np.mean(g0d > 5e-3)))
    print(vf, cls, d["failures"], d["data_reproduced"]["run"] and d["data_reproduced"]["const"],
          "lab/cm max %.3g frac>5e-3 %.4f | fixed/zero med %.2g p99 %.2g max %.3g frac>5e-3 %.4f | g0 frame max %.1e | slopes %s" % (
          d["summary"]["fixed_width_lab_vs_cm"]["max"], d["summary"]["frac_lab_vs_cm_gt_0p005"],
          d["summary"]["fixed_width_vs_zero_width_lab"]["0.5"], d["summary"]["fixed_width_vs_zero_width_lab"]["0.99"],
          d["summary"]["fixed_width_vs_zero_width_lab"]["max"], float(np.mean(g0d > 5e-3)),
          d["summary"]["zero_width_lab_vs_cm"]["max"], sl), flush=True)
# the worst lab-vs-CM row of bbx_ttxa
vf = "bbx_ttxa"; z = np.load(f"{NW}/extra/width_extras/{vf}.npz")
r = np.load(f"{NW}/processes/{vf}/data_running_alpha.npy", mmap_mode="r")
dev = np.abs(r[:, -1] / z["me_run_cm"] - 1); i = int(np.argmax(dev))
p = np.array(r[i, :20]).reshape(5, 4)  # b b~ t t~ a
dot = lambda u, v: u[0] * v[0] - u[1:] @ v[1:]
E_t = [p[2, 0], p[3, 0]]
ang = [float(np.degrees(np.arccos(p[j, 1:] @ p[4, 1:] / np.linalg.norm(p[j, 1:]) / np.linalg.norm(p[4, 1:])))) for j in (2, 3)]
row = dict(row=i, dev=float(dev[i]), x=float(z["x"][i]), two_pt_k=[float(2 * dot(p[2], p[4])), float(2 * dot(p[3], p[4]))],
           E_t_lab=[float(e) for e in E_t], E_photon_lab=float(p[4, 0]), angle_photon_top_deg=ang,
           me_lab=float(r[i, -1]), me_cm=float(z["me_run_cm"][i]), me_g0=float(z["me_run_g0"][i]),
           me_median_folder=float(np.median(r[:, -1])))
out["worst_row_bbx_ttxa"] = row
print("worst row", json.dumps(row))
json.dump(out, open(f"{NW}/extra/width_extras/SUMMARY.json", "w"), indent=1)
