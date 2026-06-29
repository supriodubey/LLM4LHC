# Parton-Level Datasets

Tree-level parton-level event samples generated with MadGraph5_aMC@NLO v3.5.12
at $\sqrt{s} = 13$ TeV ($pp$ collisions). No showering, hadronization, or
detector simulation.

## Exact generation setup

All 1501 processes share the same `param_card_sm.dat` and `run_card.dat`,
so every event in every sample is produced with identical physics
settings. Any discrepancy between processes therefore stems from the
hard process alone.

### Physics model

- **Model:** default `sm` with `restrict_default.dat` (`import model sm`)
- **CKM matrix:** diagonal — no cross-generation $W$ couplings
- **Yukawa couplings:** zero for $u,d,s,c,e,\mu$ (no Higgs couplings to
  these fermions, and therefore also massless in the mass spectrum
  below); non-zero for $b$, $\tau$, $t$
- **Flavor scheme:** five-flavor (`maxjetflavor = 5`); the $b$-quark is
  treated as an active (massive) final-state particle, not integrated
  into the PDFs as a sea parton

### Mass spectrum (`param_card_sm.dat`)

| Particle | Mass [GeV] | Width [GeV] |
|---|---:|---:|
| $u, d, s, c$ (and $\bar u, \bar d, \bar s, \bar c$) | 0 | — |
| $e^\pm, \mu^\pm, \nu_e, \nu_\mu, \nu_\tau$           | 0 | — |
| $\gamma, g$                                          | 0 | — |
| $b$ (and $\bar b$)                                   | 4.7   | 0 |
| $\tau^\pm$                                           | 1.777 | 0 |
| $t$ (and $\bar t$)                                   | 173.0 | 1.4915 |
| $Z$                                                  | 91.188 | 2.441404 |
| $W^\pm$                                              | 80.419 | 2.0476 |
| $H$                                                  | 125.0 | 6.38 × 10⁻³ |

SM input parameters (`BLOCK SMINPUTS`): $\alpha_{\mathrm{EW}}^{-1} = 132.507$,
$G_F = 1.16639\times10^{-5}$ GeV⁻², $\alpha_s(M_Z) = 0.13$ (not used when
a PDF set provides $\alpha_s$, which is our case).

### Beams, PDFs, scales (`run_card.dat`)

- **Beams:** $pp$ (`lpp1 = lpp2 = 1`), each beam at 6500 GeV — $\sqrt{s} = 13$ TeV
- **PDF set:** `nn23lo1` (NNPDF2.3 LO, LHAPDF id 230000) — fixes
  $\alpha_s(M_Z)$ and its evolution
- **Renormalization & factorization scales:** **dynamic**
  (`fixed_ren_scale = False`, `fixed_fac_scale = False`,
  `dynamical_scale_choice = -1`, `scalefact = 1.0`) — MG5 chooses the
  per-process default (typically the transverse mass of the final
  state); `scale = 91.188` GeV in the card is only the fallback static
  value and is **not** used here
- **Breit–Wigner cutoff:** 15 widths around each resonance (`bwcutoff = 15.0`)
- **Helicity handling:** explicit sum over all helicities (`nhel = 0`)
- **Phase-space integration strategy:** SDE strategy 1
  (`sde_strategy = 1`, the default "amp-square" strategy)
- **Event weight normalization:** `event_norm = average` — weights in the
  LHE file average to the cross-section divided by `nevents`
- **Number of events per process:** 1,000,000 (`nevents = 1000000`)
- **Random seed:** auto-assigned (`iseed = 0`)

### Generation-level cuts (`run_card.dat`)

The following uniform parton-level cuts are applied to every
final-state particle in every process:

- $p_T \geq 10$ GeV
- $|\eta| \leq 5$

Implementation in `run_card.dat`:

- Light jets / $b$-quarks / photons / charged leptons: `ptj = ptb = pta = ptl = 10.0`,
  `etaj = etab = etaa = etal = 5.0` (MadGraph standard-cut block).
- Neutrinos ($\nu_e, \nu_\mu, \nu_\tau$, PDG 12/14/16): per-PDG dictionaries
  `pt_min_pdg = {12: 10.0, 14: 10.0, 16: 10.0}` and
  `eta_max_pdg = {12: 5.0, 14: 5.0, 16: 5.0}` (these entries apply
  equally to particle and antiparticle).

No $\Delta R$, invariant-mass, or missing-$E_T$ cuts are applied.

### What is turned off

- Parton shower (Pythia): **OFF**
- Detector simulation (Delphes): **OFF**
- MadSpin decays: **OFF**
- Systematics weights (scale/PDF variations, `use_syst`): **False**
- MLM/CKKW merging: not used

## Contents

- `sm_processes.txt` — process list for the `sm` model (2→1, 2→2, and 2→3)
- `param_card_sm.dat` — SM parameters for the default model (`sm`): diagonal CKM, zero light Yukawas
- `run_card.dat` — run settings (shared across all processes)
- `process_catalog_sm.json` — catalog for the `sm` model (diagonal CKM, zero light Yukawas; 1501 processes: 10 2→1, 254 2→2, 1237 2→3)
- `metadata/particles.json` — particle vocabulary with compact 0-based IDs, PDG codes, masses, and antiparticle flags (30 particles). Masses are the **restriction-applied** on-shell values — what the generated momenta actually carry — not PDG book values. Under the default `sm` restriction the $u,d,s,c,e,\mu$ Yukawas are zeroed, so `mass_gev` is 0 for $c,\bar c,e^\pm,\mu^\pm$ as well as for $u,d,s$ (see the mass-spectrum table above). Per-process `outgoing_masses_gev` follows the same convention. If you change the model restriction, re-run `generate_metadata.py` so the metadata stays consistent with the generated spectrum.
- `metadata/processes.json` — process index mapping compact 0-based IDs to process folder names (1501 processes)
- `generate_processes.py` — automation script that runs the full MadGraph pipeline for processes in the catalog (supports `--model` flag, default `sm`)
- `generate_metadata.py` — automation script that scans all process directories and generates the metadata files (`metadata/particles.json` and `metadata/processes.json`)
- `processes/<process>/metadata.json` — process definition, model used, particle lists, intermediate particles, s-channel resonance topologies (`virtuals`), and on-shell masses (includes the `proc_str` field with the original string from `sm_processes.txt`)
- `processes/<process>/momenta.npy` — outgoing 4-momenta, shape `[num_events, num_outgoing, 4]`, columns are $(E, p_x, p_y, p_z)$ in GeV. **The particle-axis order matches `metadata.json["outgoing"]` (equivalently the final-state order in `metadata.json["proc_str"]`) exactly**: `momenta[:, i, :]` is the 4-momentum of the $i$-th particle listed in `outgoing`. Do not rely on any other ordering (e.g. PDG sorting).
- `processes/<process>/diagrams/` — Feynman diagrams for the process (produced by MadGraph during `output`):
  - `with_couplings/` — high-quality PNG diagrams with particle labels and QCD/QED coupling orders (300 DPI)
  - `without_couplings/` — same as `with_couplings/` but without QCD/QED coupling text
  - `without_couplings_adaptive/` — cropped + downscaled copies of `without_couplings/` aligned to the Qwen3-VL token grid (32 px), produced automatically by `generate_processes.py` via `tools/downsize_diagrams.py`. Per-diagram pixel budget is chosen from an edge-count bin table (read from the companion edgelist) so simple topologies use fewer VLM tokens while complex ones preserve detail. Use these for VLM conditioning; keep `without_couplings/` as the lossless source.
  - `edgelists/` — one `.txt` per diagram describing its edge list. **Particle names in the edge list use the same MadGraph process-string conventions as `proc_str` / `outgoing` / `incoming`** (e.g. `a` for the photon, `mu-` / `mu+` for muons, `ve~` for an electron anti-neutrino, `t~` for the anti-top). Leg numbers refer to the same particle ordering as the process definition: incoming particles first (indices 1..N\_in), then outgoing (indices N\_in+1..N\_in+N\_out), matching the order in `incoming` then `outgoing` in `metadata.json`.

### Folder naming convention

MadGraph convention: `x` = antiparticle, `p`/`m` = $+$/$-$ charge, `_` separates initial and final state.
E.g., `uux_emep` = $u\bar{u} \to e^-e^+$.

## How to produce additional datasets

Pick a process from `sm_processes.txt`. For example, line 82:

```
g g > [g, t] > t t~                                     # gg to tt̄
```

The MadGraph process string is the part without the mediator brackets: `g g > t t~`.

### Step 1: Generate events with MadGraph

```bash
# Launch MadGraph
"$MG5_DIR"/bin/mg5_aMC

# Inside the MadGraph prompt:
import model sm
generate g g > t t~
output gg_ttx
launch gg_ttx
```

When prompted during `launch`:
- Shower/hadronization: **OFF** (no Pythia)
- Detector simulation: **OFF** (no Delphes)
- MadSpin: **OFF**

To ensure identical physics parameters, copy the shared cards into the process
directory before launching:

```bash
cp param_card_sm.dat gg_ttx/Cards/param_card.dat
cp run_card.dat gg_ttx/Cards/run_card.dat
```

The `run_card.dat` is configured for 1,000,000 events. Edit `nevents` in the
run card if you need a different number.

### Step 2: Convert LHE to numpy

The generated events are in `gg_ttx/Events/run_01/unweighted_events.lhe.gz`.
Parse the LHE file and extract outgoing particle 4-momenta (status = 1):

```python
import gzip
import numpy as np

def lhe_to_numpy(lhe_path, pdg_order):
    """
    Parse LHE file and return outgoing 4-momenta as numpy array.

    Args:
        lhe_path: path to .lhe or .lhe.gz file
        pdg_order: list of PDG IDs defining the particle ordering
    Returns:
        numpy array of shape [num_events, len(pdg_order), 4] with (E, px, py, pz)
    """
    opener = gzip.open if lhe_path.endswith('.gz') else open
    events = []
    with opener(lhe_path, 'rt') as f:
        in_event = False
        particles = []
        for line in f:
            if '<event>' in line:
                in_event = True
                particles = []
            elif '</event>' in line:
                in_event = False
                # Sort outgoing particles to match pdg_order
                outgoing = [(pdg, mom) for pdg, mom in particles]
                pdg_remaining = list(pdg_order)
                ordered = []
                for pdg, mom in outgoing:
                    if pdg in pdg_remaining:
                        ordered.append((pdg_remaining.index(pdg), mom))
                        pdg_remaining[pdg_remaining.index(pdg)] = None
                ordered.sort(key=lambda x: x[0])
                events.append([mom for _, mom in ordered])
            elif in_event:
                parts = line.strip().split()
                if len(parts) >= 13:
                    pdg_id = int(parts[0])
                    status = int(parts[1])
                    if status == 1:  # outgoing
                        px, py, pz, E = float(parts[6]), float(parts[7]), float(parts[8]), float(parts[9])
                        particles.append((pdg_id, [E, px, py, pz]))
    return np.array(events)

# PDG IDs: u=2, d=1, s=3, c=4, b=5, t=6, g=21, a=22, z=23, w+=24, h=25
#           antiparticles have negative PDG ID; e-=11, e+=−11, etc.
momenta = lhe_to_numpy('unweighted_events.lhe.gz', [6, -6])  # [t, t~]
np.save('momenta.npy', momenta)
```

### Step 3: Create the output folder

Choose a folder name following the MadGraph naming convention (`x` for
antiparticles, `p`/`m` for charges). Create the folder, save `momenta.npy`,
and write a `metadata.json`. The `proc_str` field must contain the process
string from `sm_processes.txt` (including mediator brackets, but without the trailing comment):

```json
{
    "madgraph_process": "g g > t t~",
    "model": "sm",
    "incoming": ["g", "g"],
    "outgoing": ["t", "t~"],
    "outgoing_masses_gev": [173.0, 173.0],
    "intermediates": ["g", "t"],
    "virtuals": [[0, 1]],
    "num_events": 1000000,
    "proc_str": "g g > [g, t] > t t~"
}
```

The `virtuals` field lists s-channel resonance topologies: each entry is a list
of 0-based outgoing particle indices whose 4-momenta must be summed to
reconstruct the virtual particle's momentum. For example, `[0, 1]` means the
invariant mass of outgoing particles 0 and 1 can hit an on-shell resonance.

### Step 4: Feynman diagrams

The `generate_processes.py` script automatically renders individual Feynman
diagrams using MadGraph's Python API (in `with_couplings/` and
`without_couplings/` subdirectories). No manual diagram handling is needed.
