# LLM4LHC

[![arXiv](https://img.shields.io/badge/arXiv-2606.23791-b31b1b.svg)](https://arxiv.org/abs/2606.23791)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Hybrid LLM + Conditional Flow Matching (CFM) generative model for high-energy physics event simulation.

This is the official code repository for the paper *One Generator, Any Process: LLM-Conditioning for the LHC* (arXiv:2606.23791).

A pretrained transformer backbone (Qwen2 or Qwen3-VL) processes embedded particle momenta — not text — and an adaptive CFM head generates particles autoregressively, each conditioned on all previously generated ones. The physics process is supplied to the model through one of several **process encodings**, whose comparison is the central study of the paper.

## Installation

Requires PyTorch, transformers, hydra-core, torchdiffeq, and flash-attn. The BDT
classifier uses scikit-learn (xgboost is an optional alternative backend). Create
the environment, then download the pretrained backbones into `${JETLLM_ROOT}/models/`:

```bash
pip install -r requirements.txt
pip install flash-attn --no-build-isolation   # needs a CUDA toolchain; Triton ships with torch
huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct --local-dir ./models/qwen2.5-0.5b
huggingface-cli download Qwen/Qwen3-VL-2B-Instruct  --local-dir ./models/qwen3-vl-2b   # for the Qwen3-VL / Image runs
```

### Paths (environment variables)

All configs resolve their paths from three environment variables (each falls back
to a repo-relative default, so a self-contained checkout works out of the box):

| Variable       | Holds                                  | Default        |
|----------------|----------------------------------------|----------------|
| `JETLLM_ROOT`  | repo root; contains `models/`          | `.`            |
| `JETLLM_DATA`  | data root; contains `parton/`, `DY/`   | `${JETLLM_ROOT}/data` |
| `JETLLM_RUNS`  | output root for run directories        | `${JETLLM_ROOT}/runs` |

```bash
export JETLLM_DATA=/path/to/data        # /path/to/data/parton, /path/to/data/DY
export JETLLM_RUNS=/path/to/runs
```

## Quick start

Training, evaluation and plotting all run through the single Hydra entry point
`run.py`. Pick a campaign with `--config-name`; override anything from the CLI.

```bash
python run.py --config-name encoding_qwen2_onehot      # process-encoding comparison (Qwen2)
python run.py --config-name dy_prompt_qwen3            # Drell-Yan m_Z conditioning (Qwen3-VL)
python run.py --config-name finetune_qwen2_edge_list \    # finetune-on-holdout data efficiency
    finetune.pretrained_ckpt=/path/to/run/models/model_run0.pt 'data.processes=[<held_out_proc>]' data.n_train=10000
python run.py --config-name graph_per_diagram          # Feynman-diagram graph encoding

# any field is a CLI override
python run.py --config-name encoding_qwen2_in_interm_out training.phases.0.epochs=10
```

GPU runs go through your cluster scheduler. See `run_scripts/example_train.slurm`
for a minimal single-GPU SLURM template (adapt the `#SBATCH` directives and
`module load` lines to your cluster).

### Resuming or extending a run

Each run writes `models/model_run0_latest.pt` (weights + optimizer + scheduler +
the phase/step reached) into its run directory
`${JETLLM_RUNS}/<exp_name>/<run_name>`. Continue or extend a run from the CLI:

```bash
# Resume / extend: re-run with the SAME run_name. If that run directory holds a
# *_latest.pt, training auto-resumes from it (optimizer + scheduler + phase
# restored). Change any setting to extend — e.g. more epochs or a different decay:
python run.py --config-name encoding_qwen2_edge_list \
    run_name=<run_name> training.phases.0.epochs=100

# Warm-start a fresh run_idx from a previous run's best weights (no optimizer state):
python run.py --config-name encoding_qwen2_edge_list \
    run_dir=${JETLLM_RUNS}/encoding_qwen2_edge_list/<run_name> run_name=<run_name> warm_start_idx=0
```

Auto-resume also fires for a requeued or preempted SLURM job (same `run_name`), so
it picks up where it left off. This is how the paper's training-length extensions
were produced: resubmit the same run with a longer schedule.

## The four campaigns

| Campaign | Configs | What it studies |
|----------|---------|-----------------|
| **Process-encoding comparison** | `encoding_qwen2_{onehot,in_interm_out,in_out,edge_list}`, `encoding_qwen3_{onehot,in_interm_out,edge_list,image}` | How the physics process is conditioned into the model: one-hot id, in-interm-out / in-out text prompt, edge-list string, or rendered-diagram image (Qwen3-VL). |
| **Drell-Yan m_Z conditioning** | `dy_{onehot,massadapter,prompt,prompt_qwen3}` | Conditioning on a continuous scalar (the Z mass): categorical embedding + finetuning, a continuous mass-adapter MLP, or a text prompt. Held-out m_Z = 95 GeV. |
| **Finetune-on-holdout** | `finetune_common` + `finetune_qwen2_{onehot,in_interm_out,in_out,edge_list}`, `finetune_qwen3_image` | Data efficiency: finetune a pretrained encoding run on a single held-out process at varying `data.n_train`. |
| **Graph (Feynman-diagram) encoding** | `base_graph` + `graph_{nodiagram_baseline,per_diagram,pooled,pooled_external}` | A from-scratch Transformer with a graph-transformer `DiagramEncoder` over the Feynman edge-list, in three injection modes, vs a one-hot baseline. |

## Data

The parton-level dataset lives at `${JETLLM_DATA}/parton/` with one directory per
physics process: `processes/<name>/{momenta.npy, metadata.json, diagrams/}` plus a
top-level `metadata/` and `test_split.json` (train / held-out split). The Drell-Yan
dataset lives at `${JETLLM_DATA}/DY/` with the same layout, one process per m_Z.
The datasets can be downloaded here:

<p align="center">
  <a href="https://zenodo.org/records/21257432">https://zenodo.org/records/21257432</a>
</p>

Alternatively, they can be generated with the MadGraph
pipeline documented in [`data/parton/README.md`](data/parton/README.md) (full recipe:
MadGraph install, process catalog, run/param cards). The entry point drives MadGraph
to produce each process's `momenta.npy`, reading the MadGraph install from `$MG5_DIR`
and a scratch dir from `$MG5_WORK_BASE`, and writes into `data/parton/processes/`
(the default `${JETLLM_DATA}/parton/` location):

```bash
python data/parton/generate_processes.py            # see data/parton/README.md
```

The **graph encoding** additionally needs a schema-v4 `processes/<name>/diagrams.json`
per process. To (re)generate them — which drives MadGraph to enumerate the Feynman
diagrams, so it needs a local MadGraph install — run:

```bash
python data/parton/generate_diagram_jsons.py \
    --dataset-root ${JETLLM_DATA}/parton --mg-path /path/to/MG5_aMC
```

## Architecture

1. **Backbone** — a pretrained Qwen2 (or Qwen3-VL) transformer over a sequence of
   embedded momenta. The text embeddings are frozen; a learned projection maps
   4-momenta into the hidden space. The process encoding adds a process token (or,
   for Image, image patches through the ViT; for graph, a `DiagramEncoder` vector).
   Adaptation is by full-rank **replacement modules** at the physics positions
   (the backbone stays frozen).
2. **Head** — an adaptive-LayerNorm CFM network (`AdaLNCFMHead`, `src/networks/adacfm.py`)
   that learns a velocity field conditioned on the backbone output and integrates
   noise → particle with `torchdiffeq`.

Autoregressive sampling generates particles one-by-one: previously generated
particles pass through the backbone, and the backbone output at the current
position conditions the CFM head.

### Experiment lifecycle

`BaseExperiment.__call__()` runs `init_physics → init_coordinates → init_data →
init_model → init_static_data → train → evaluate`. Experiments register via
`@register_experiment("name")` (auto-imported by `src/experiments/registry.py`);
the public build ships `parton` (multi-process) and `dy` (Drell-Yan).

## Configuration

Hydra + OmegaConf, in a **composed** style: small base configs hold the shared
settings and each run is a short override.

```
config/
  base_qwen2.yaml        # shared Qwen2 settings (training/eval/classifier/plotting/backend)
  base_qwen3vl.yaml      # thin Qwen3-VL backbone override of base_qwen2
  base_dy.yaml           # Drell-Yan deltas (m_Z grid, 400-epoch phase, ...)
  base_graph.yaml        # from-scratch Transformer + DiagramEncoder base
  encoding_*.yaml        # one short file per process encoding
  dy_*.yaml  finetune_*.yaml  graph_*.yaml
  default.yaml           # -> encoding_qwen2_onehot (for a bare `python run.py`)
```

Training is a single `replacement` phase (frozen backbone + full-rank replacement
modules), except the from-scratch graph study, which trains its small Transformer
end-to-end as a single `full` phase; the split-attention kernel is
`hydragen_dq_triton`. Unknown / removed config keys raise (fail-loud).

## Reproducing the paper figures

After the runs complete, generate the figures with the scripts in
`evaluation_scripts/` (point them at your `JETLLM_RUNS`). The comparison plots
aggregate **all** runs of an encoding campaign, so train the full
`encoding_qwen2_{onehot,in_out,in_interm_out,edge_list}` set before the `selected`
figure (or pass `--sets all` for a single-run view).

Main-text figures — reproduce from the shipped configs above:

| Figure | Script |
|--------|--------|
| Fig 3/4 — loss curves + encoding AUC grid | `plot_encoding_comparison.py` |
| Graph-encoding AUC grid | `plot_encoding_comparison.py --sets graph_embedding` |
| Table 2 — encoding AUCs | `extract_table2_aucs.py` |
| Fig 6 — process observables (uu vs gg) | `plot_fig6.py` |
| Drell-Yan overlays | `plot_dy_figA.py` (+ `dy_overlay_lib.py`) |
| Drell-Yan predicted-vs-true m_Z | `plot_dy_mtruth_vs_mpred.py` (+ `build_dy_extrap_datadir.py`) |
| Finetune data-efficiency | `plot_finetune_efficiency.py` |

Appendix figures — additionally need user-supplied run directories (longer-pretrained
checkpoints, per-process from-scratch / finetune runs) that no shipped config produces
out of the box:

| Figure | Script |
|--------|--------|
| Long-training data-efficiency | `plot_finetune_efficiency.py --variants long` |
| Finetune / resonance observables | `plot_finetune_observables.py` |

## Extending

- **New process encoding** — encodings are selected by config keys
  (`use_usr_prompt`, `proc_str_format`, `use_diagram_text`, `use_image_input`,
  `diagram_source`, `model.model_config.diagram_token_config`); add a short config.
- **New coordinate system** — subclass `BaseCoordinates` and
  `@register_coordinates("Name")` in `src/utils/coordinates.py`; set `coordinates: Name`.
- **New CFM head** — subclass `BaseCFMHead` in `src/networks/adacfm.py`; point
  `model.head._target_` at it.
- **New backbone** — add `src/models/LLM/<Backbone>/` (configuration / modeling /
  construct_model / gen_static_data) and a `model._target_`. Backbone-internal
  freeze/forward routing lives on each `EventGenerator` subclass (the
  per-backbone-implementation principle below).

## Citation

If you use this code, please cite:

```bibtex
@article{Bahl:2026lsa,
    author = "Bahl, Henning and Plehn, Tilman and Schiller, Daniel and Sivagnanalingam, Thanush",
    title = "{One Generator, Any Process: LLM-Conditioning for the LHC}",
    eprint = "2606.23791",
    archivePrefix = "arXiv",
    primaryClass = "hep-ph",
    month = "6",
    year = "2026"
}
```
