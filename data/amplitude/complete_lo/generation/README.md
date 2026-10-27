# Complete-LO generation

Makes the Complete-LO dataset (`../README.md`) from MadGraph and the MadGraph-default store: event pools, variants
and their targets, held-out standards, the check-only rule, the registry and the frozen files. One driver runs the
stages in order, on a Slurm cluster or on one machine.

## Stages

| stage | what |
|---|---|
| `stored`, `stored_post` (mode b) | the MadGraph-default store with `../../madgraph_default/generate_amplitudes.py`, then its metadata patch |
| `verify_stored` (mode a) | an existing store against `../../madgraph_default/stored.sha256` |
| `layout` | links to the stored folders; real folders with corrected prompts for the 548 processes whose stored prompt shows dropped diagrams; family-a re-render |
| `camp` | one task per (process, family): event pool, variants, targets, checks |
| `finalize` | registry, catalog, width checks |
| `twins` | held-out processes whose data equal a training process -> `parton/twin_flags.json` |
| `hf`, `hf_exc` | fresh events for those twins (`heldout_fresh/`) |
| `we`, `we_post` | width extras for the t t~ + photon/gluon folders |
| `rr` | the stored folders' diagrams re-rendered with one renderer |
| `hs` | all-diagram standards of the 45 held-out processes whose target changed (`heldout_std/`) |
| `post_std` | registry, `standard_versions.json`, `test_split_eval.json` |
| `wr` | width record of held-out standards |
| `w4` | the check-only rule: training versus check-only variants |
| `validate` | the validator over all trees; the loader dry run stays off (it needs the amplitude training code) |
| `cms`, `cms_exc` | fixed-width versus complex-mass comparison of 75 standards |
| `materialize` | data files equal to stored ones copied into the dataset (`--keep-links` keeps links instead) |
| `freeze`, `manifest` | hashes of the role files, which become read-only; sha256 of every file |

## Inputs and outputs

- **Inputs:** MadGraph 5 v3.5.12 with the cards and catalog of `data/parton/`; the MadGraph-default store, existing
  (mode a) or regenerated (mode b); the recorded inputs in `repro/inputs/`: the task lists with event counts, the
  families, the exceptions, the twin groups, the coupling-order survey `diagram_orders.json` and a test subset.
- **Output:** a new folder with `processes/`, `heldout_std/`, `heldout_fresh/`, `parton/` (registry,
  `standard_versions.json`, `test_split_eval.json`, `twin_flags.json`), `extra/`, `w4/`, `cms_compare/`, `twins/`,
  `manifest/`, the job logs, a copy of the generation scripts (`scripts/`, `diag/`, `repro/`, `docs/`) and, in
  `pipeline/`, a copy of the code they import. Every target comes at both alpha_s (`data_const_alpha.npy`,
  `data_running_alpha.npy`). The data files equal to stored ones are copies, or links into the store with
  `--keep-links`.
- **`docs/`:** the two texts the stage `freeze` writes into the dataset, the header of
  `parton/standard_versions.FROZEN.txt` and `heldout_std/README.md`. They keep the release's dates and job numbers,
  so a rebuild writes the same files as the release.

## Settings

The server's file `config/servers/<server>.ini`, section `[generation]` (`config/servers/README.md`): MadGraph
folder, diagram tools, Python (`python_venv`, `modules`), scheduler and its partition and account. The store is the
server's `madgraph_default_store`. The driver writes the settings into the new folder's `config.sh`, which every
job reads (`repro/site_env.sh`). It also copies this checkout's `data/parton/` and the two scripts of
`data/amplitude/madgraph_default/` into the new folder's `pipeline/`. The jobs import them from there, so a change
to the checkout during a run does not reach it.

## Running

```bash
G=data/amplitude/complete_lo/generation
$G/repro/make_dataset.sh /path/to/new_folder                                   # mode a: from the server's store
$G/repro/make_dataset.sh /path/to/new_folder --regenerate-stored               # mode b: from MadGraph alone
$G/repro/make_dataset.sh /path/to/new_folder --subset $G/repro/inputs/test_subset.txt   # a few processes only
$G/repro/make_dataset.sh /path/to/new_folder --from STAGE                      # resume after fixing a failure
python3 $G/repro/compare_release.py <reference folder> /path/to/new_folder     # file-by-file comparison
```

`--emit-only` writes the job files without running them. The new folder must be empty and lie outside the checkout,
the store's `processes/` and MadGraph. With `--subset` only the per-process stages run. A resume (`--from`,
`--only`) reads the new folder's `config.sh`, so it keeps the settings the run started with. It works with the
checkout's driver and with the copy `/path/to/new_folder/repro/make_dataset.sh`, which the message of a failed stage
names. If the new folder was made from another
store than the reference folder, `compare_release.py` needs `--map <new store>=<reference store>`; otherwise the
links and the paths in the metadata count as differences.

A rebuild from scratch reproduces the release bit for bit on the cluster where it was made. On other machines a small
fraction of the events can come out minimally shifted along the beam axis, from tiny floating-point differences, and the
hash check of the stage `stored_post` then stops the run. To continue with these events, resume with `--from layout`.

## Requirements

- MadGraph 5 v3.5.12 (`env/install_madgraph.sh`) and `gfortran`.
- Python 3.11 with `env/requirements.txt` (numpy, pillow, six).
- Ghostscript and ImageMagick in the versions of `env/diagram_tools.yml`: images are compared pixel by pixel. The
  setup and every job stop unless `gs` and `convert` are those of `diagram_tools`.
- Mode a needs the store with both alpha_s files; the stage `twins` reads them for every twin pair.
