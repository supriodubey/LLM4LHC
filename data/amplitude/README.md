# Amplitude datasets

Squared matrix elements |M|^2 of the parton-level processes, for amplitude regression (`exp_type: amplitude`). Next
to `data/parton/`, which holds the events for the generative (CFM) head, this folder describes two datasets. They
keep separate folders, because their targets differ.

| dataset | target \|M\|^2 | process folders | held-out list |
|---|---|---|---|
| [`madgraph_default/`](madgraph_default/README.md) | MadGraph's default coupling orders | 1501, one per process | `data/parton/test_split.json` (149) |
| [`complete_lo/`](complete_lo/README.md) | complete tree level (all coupling-order classes) | two views: 1501 standards, 2451 with variants | `complete_lo/parton/test_split_eval.json` (149 + 45 evaluation-only) |

Each dataset folder holds the small files that define it: a `README.md`, a `dataset.ini`, the process registry and
held-out list, and its scripts. The data files are not in git (`.gitignore`: `/data/amplitude/*/processes/`); each
server's file names where they are (`config/servers/README.md`).

## What a run reads

Five config keys point a run at a dataset; `run_scripts/amplitude/train.slurm` sets them from `dataset.ini` and the
server file, so they always belong together:

| key | value |
|---|---|
| `data.parton_dir` | holds `metadata/processes.json` (folder -> process id) and `metadata/particles.json` (30 species) |
| `data.exclude_from_training_file` | the held-out list: groups of folders under `interpolation` and `extrapolation` |
| `data.amplitude_dir` | holds `processes/<folder>/<amplitude_file>`, one folder per process |
| `data.amplitude_file` | `data_running_alpha.npy`: \|M\|^2 at the event's running alpha_s |
| `data.max_events_per_process` | `rows_used` (120000): the loader reads silently fewer rows from a shorter file, so every server reads exactly these |

Every data file is a float64 array with one event per row: the four-momenta (E, px, py, pz in GeV, lab frame) of
the incoming partons and then the outgoing particles, in the order of the folder's `metadata.json`, then alpha_s,
then |M|^2. A process with n particles has 4n + 2 columns. A run reads the first 120,000 rows of every folder
(`data.max_events_per_process`), so every copy of a dataset holds at least these.

Each registry belongs to its dataset. Complete LO with the stock `test_split.json` would train on its 45
evaluation-only folders.

## `dataset.ini`

| section | meaning |
|---|---|
| `[dataset]` | `amplitude_file`; `rows_used` (rows every copy must hold); `held_out_in_view`; for Complete LO the pre-job check of its views (`view_check`) |
| `[views]` | `<view> = <server path key>[/<subfolder>]`: the folder that holds `processes/` on each server |
| `[registry]` | `parton_dir` and `exclude_from_training_file`, relative to the checkout |
| `[counts]` | process folders per view, and folders in the held-out list |
| `[server_copies]` | files here and their copies in the server's dataset folder, which must be identical |

## Checking and using a dataset

```bash
python3 run_scripts/amplitude/check_dataset.py madgraph_default            # or complete_lo:standards, --all
sbatch ... run_scripts/amplitude/train.slurm complete_lo:diagrams <config> [overrides]   # run_scripts/amplitude/README.md
```

The check verifies the files here, the server's copies and the data folders (counts, rows, registry), and runs the
frozen view rules of Complete LO. A training job runs it first. A study that needs more rows changes `rows_used` in
`dataset.ini`; the check then shows which copies are too short.
