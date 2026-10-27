# Complete-LO amplitudes

Training data in which the same external particles and momenta come with different interactions, so the network has
to read the process encoding (the diagrams) to get |M|^2 right. Every process gets a **standard**, its complete
tree-level |M|^2 (all coupling-order classes, with their interference), whose prompt lists all its diagrams.
**Variants** restrict the diagrams on the same events, and each variant's prompt shows exactly the diagrams in its
target.

## What it is

- **Toolchain:** MadGraph 5 v3.5.12 with the settings of `data/parton/README.md` (sm with `restrict_default`, 13
  TeV pp, nn23lo1, dynamic scales, pT > 10 GeV and |eta| < 5). |M|^2 from the standalone matrix element summed over
  helicities, unitary gauge, fixed widths (also in t-channel propagators), lab-frame momenta, at the event's running
  alpha_s (`data_running_alpha.npy`, which runs read) and at 0.13. Rows as in `madgraph_default/`.
- **Standards:** for 503 processes with several coupling-order classes (family b) the standard is `<f>__all`, on a
  new event pool of 210,000 rows; for 45 held-out processes it is `heldout_std/processes/<f>`, also on new events;
  for the other 953 the MadGraph-default folder already holds all diagrams and is the standard.
- **Variants:** family b adds the default class (the parent folder `<f>`) and `<f>__ew`; family a, on the stored
  events, adds `__photon` (69), `__zboson` (69) and `__honly` (5). A variant has its standard's events, row for row.
- **What trains** (frozen rules, `tools/check_view.py`):
  - a variant trains only if at least 1% of its rows differ from the standard by more than 0.05 in ln|M|^2 (950
    variants); the other 199 are **check-only**, compared after training, never trained;
  - the 45 `<f>__qcd` folders keep the default class of the changed held-out processes, **evaluation only**.
- **Two views,** folders of links that hold exactly what one kind of run may read:

  | view | for | training | held out |
  |---|---|---|---|
  | `standards` | in-out, species-only (pID embedding) | 1352 standards | 149 standards |
  | `diagrams` | edge-list, in-interm-out, image | 1352 standards + 950 variants | 149 standards |

- **Held-out list:** `test_split_eval.json`, the stock `test_split.json` plus the 45 `__qcd` folders (194). With
  the stock list a run would train on the `__qcd` folders. Nothing held out reaches training, not even a
  normalisation constant. 45 held-out processes have a new standard; the other 104 keep the targets of
  `madgraph_default/`.

| file here | meaning |
|---|---|
| `dataset.ini` | the paths and checks (`../README.md`) |
| `parton/metadata/processes.json` | registry, 2695 ids: 1501 processes, 1149 variants, 45 evaluation-only `__qcd` (2650-2694) |
| `parton/metadata/particles.json` | the 30 species, identical to `data/parton/metadata/particles.json` |
| `parton/test_split_eval.json` | the held-out list (frozen) |
| `parton/standard_versions.json` | per process: its standard, training and check-only variants, statistics (frozen) |
| `tools/build_views.py`, `tools/check_view.py` | build the views; check a view against the frozen rules (docstring) |
| `generation/` | makes the dataset (`generation/README.md`) |

The `parton/` files are copies of the dataset's own (`[server_copies]` in `dataset.ini`), and `check_dataset.py`
keeps them identical. The tools read the dataset folder from `COMPLETE_LO_ROOT` and the views folder from
`COMPLETE_LO_VIEWS`.

## The data on a server

The data files are not in git. Each server's file (`config/servers/`) names the dataset folder (`complete_lo_root`)
and the folder of the views (`complete_lo_views`). Every copy holds at least the 120,000 rows a run reads
(`rows_used`). In the existing copies, the data files of the 953 standards that are MadGraph-default folders are
links into the MadGraph-default store of the same server, so the two datasets stay together. A rebuild copies them,
unless it runs with `--keep-links` (`generation/README.md`).

## Using it

```bash
python3 run_scripts/amplitude/check_dataset.py complete_lo:standards complete_lo:diagrams
sbatch ... run_scripts/amplitude/train.slurm complete_lo:diagrams <config> [overrides]   # run_scripts/amplitude/README.md
```

The check runs `tools/check_view.py` on the view: the frozen hashes, exactly the allowed folders, links into the
dataset, the counts. A run gets `data.amplitude_dir=<views>/<view>`, `data.parton_dir=<checkout>/data/amplitude/complete_lo/parton`,
`data.exclude_from_training_file=<that>/test_split_eval.json` and `data.max_events_per_process=120000`.

To rebuild the views of a copy (they refuse to overwrite):

```bash
COMPLETE_LO_ROOT=<dataset folder> COMPLETE_LO_VIEWS=<new views folder> \
    python3 data/amplitude/complete_lo/tools/build_views.py
```

The script reads both folders from these variables; it builds `<new views folder>/standards` and `/diagrams`.

## Making it

`generation/` makes the dataset from MadGraph and the MadGraph-default store, every stage from the event pools to
the frozen files; `generation/README.md` describes the stages, the settings and how to run them.

## Differences from MadGraph default

- Complete tree-level targets: for 548 processes they differ from `madgraph_default/`, for 953 they are the same files.
- Variants and views: a run reads a view, never the dataset folder, which also holds check-only variants.
- Its own registry (2695 ids) and held-out list (`test_split_eval.json`); never the stock `test_split.json`.
