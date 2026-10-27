# MadGraph-default amplitudes

|M|^2 for every event of the 1501 processes of `data/parton/` (10 2->1, 254 2->2, 1237 2->3), evaluated with each
process's **default coupling orders**, as MadGraph's `generate <process>` chooses them.

## What it is

- **Events:** MadGraph 5 v3.5.12 with the shared cards and settings of `data/parton/README.md` (sm model with
  `restrict_default`, 13 TeV pp, nn23lo1, dynamic scales, pT > 10 GeV and |eta| < 5), 1,000,000 events per process.
- **Target:** |M|^2 from MadGraph's standalone matrix element of the same process, summed over helicities, at the
  event's running alpha_s (AQCDUP of its dynamic scale): `data_running_alpha.npy`, which runs read. The generator
  also writes `data_const_alpha.npy`, the same events at alpha_s = 0.13.
- **Coupling orders:** for 548 of the 1501 processes the default keeps only part of the tree diagrams, while the
  in-interm-out and edge-list prompts list all of them. `complete_lo/` has the complete targets.
- **Registry and held-out list:** the files of `data/parton/`, unchanged: `metadata/processes.json` (1501 ids),
  `metadata/particles.json` (30 species) and `test_split.json` with 149 held-out folders, 72 interpolation (6 groups)
  and 77 extrapolation (8 groups).

| file here | meaning |
|---|---|
| `dataset.ini` | the paths and checks (`../README.md`) |
| `generate_amplitudes.py` | makes the dataset: events, standalone |M|^2 at both alpha_s, diagrams, `metadata.json` |
| `patch_amplitude_metadata.py` | adds the row layout and value ranges to every `metadata.json` (reads only) |
| `stored.sha256` | sha256 of every data file, `metadata.json` and edge list of the store; the Complete-LO generator checks a store against it |

## The data on a server

The data files are not in git. Each server's file (`config/servers/`) names the folder that holds their
`processes/<folder>/` as `madgraph_default_store`. In the existing Complete-LO copies, the data files of 953
standards are links into this folder, so it is never moved, deleted or shortened on its own.

## Using it

```bash
python3 run_scripts/amplitude/check_dataset.py madgraph_default
sbatch ... run_scripts/amplitude/train.slurm madgraph_default <config> [overrides]   # run_scripts/amplitude/README.md
```

A run on it gets `data.amplitude_dir=<store>`, `data.parton_dir=<checkout>/data/parton`,
`data.exclude_from_training_file=<checkout>/data/parton/test_split.json` and `data.max_events_per_process=120000`.

## Making it

`generate_amplitudes.py` makes one process after the other, or one per Slurm array task: the events with the shared
cards (through `data/parton/generate_processes.py`), the standalone matrix element of the process, |M|^2 at both
alpha_s, the diagrams and `metadata.json`. `patch_amplitude_metadata.py` then adds the row layout and value ranges.

```bash
# MadGraph 3.5.12 in $MG5_DIR, scratch in $MG5_WORK_BASE (as data/parton/generate_processes.py); output folder:
export AMPLITUDE_OUTPUT_BASE=/path/to/new/processes        # must end in /processes (the generator checks it)
python3 data/amplitude/madgraph_default/generate_amplitudes.py --catalog-index <i>   # one process (Slurm array)
python3 data/amplitude/madgraph_default/patch_amplitude_metadata.py --amplitude-root "$AMPLITUDE_OUTPUT_BASE"
```

It needs a Python with numpy and `f2py`, `gfortran`, and Ghostscript and ImageMagick on `PATH` for the diagram
images.

## Differences from Complete LO

- Default coupling orders instead of complete tree-level targets: the 548 processes above have other targets there.
- One folder per process and no variants, so a run reads the store itself; there are no views.
- The stock held-out list. Its 149 processes are also held out in Complete LO, where 45 of them have new targets.
