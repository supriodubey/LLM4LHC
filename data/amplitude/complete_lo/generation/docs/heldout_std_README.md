# heldout_std — all-diagram standards of the 45 held-out mismatched processes (evaluation only)

The standard target of every process is the complete tree-level ("complete-LO") |M|^2:
all coupling-order classes with interference, in the dataset scheme (fixed widths, unitary gauge, lab frame); its
prompt lists all diagrams. For these 45 held-out processes the stored targets were only the leading-alpha_s (default)
class, so the standards are new: fresh MadEvent events of the all-diagram line (density PDF x |M|^2_all, like every
other standard), 210,000 rows each, seeds in extra/provenance/<f>.json.

Folders (processes/):
- `<f>`: the standard. Prompt = the stored prompt (identical edge lists, name by name).
- `<f>__qcd`: EVALUATION-ONLY variant on the same events: the default (max-QCD) class = the stored target's
  convention; prompt = the corrected default-class prompt. Use: does the prediction follow the prompt at fixed
  particles and momenta? Informative only where the targets differ: by rows with |ln(M_qcd/M_std)| above a threshold
  fixed in advance from the network's resolution; strong in ssx_duxwp, ssx_udxwm, cb_sbwp, cxbx_sxbxwm and the four
  *_h processes, moderate in bsx_tsxwm, cb_ctwm, cxbx_cxtxwp, ssx_ddxa, ssx_ddxz, ssx_gddx; ~27 processes show no
  difference (an invariance test).
- NEVER training. Load this tree only with data.exclude_from_training_file = parton/test_split_eval.json
  (test_split.json plus a group naming the 45 __qcd folders); with the stock split the __qcd folders would be
  treated as training. All 90 folders are then held out (evaluation needs a trained checkpoint's normalisation).

Extras: extra/provenance (seeds, checks: stored default line reproduced bit for bit; check gauge passed on the all
line — with widths zeroed inside the check, so it says nothing about fixed-width effects; prompt checks;
sigma_qcd/sigma_standard), extra/bridge (all-line |M|^2 on 20k stored rows; effective sample size: the stored events
undersample the full answer where the EW class dominates, ESS/N 0.006-0.024 for 8 processes, 0.68-0.98 for 7, >= 0.997
for 30), extra/width (15 processes: all widths 0 and CM-frame values on all rows; frame dependence <= 1.2e-6; fixed vs
zero width is O(1) at on-shell W/top/Z resonances, where zero width is no valid reference; ~1e-4 for the *_h and
~1e-3 median for b*->tW processes).

Rate change vs the stored targets (sigma_qcd/sigma_standard): ~1/14 for ssx_duxwp, ssx_udxwm (resonant W in on-shell
W pairs, hypothesis); ~1/2 for the four *_h (Higgs off a t-channel Z, hypothesis), cb_sbwp, cxbx_sxbxwm (resonant
top, hypothesis); 7-12% for 6; 1-1.4% for 3; < 1% for 28. Per-row differences can be much larger than the rate ratio.
