# Amplitude runs

One job script for amplitude regression on every server and both datasets of `data/amplitude/`. The server comes
from `config/servers/` (found automatically), the data from the dataset you name, the model from the config.

| file | does |
|---|---|
| `train.slurm` | checks the server and the dataset, sets up the server's Python and job environment, runs `run.py` |
| `check_dataset.py` | checks a dataset on this server: the server's copies of its files, folders, rows, view rules |

## Running

```bash
cd <checkout>                     # the job runs in the folder sbatch is called from
mkdir -p logs                     # Slurm writes logs/<job name>_<id>.out
opts=$(python3 src/utils/servers.py sbatch-options) && sbatch $opts --mem=250G --time=1-00:00:00 \
    run_scripts/amplitude/train.slurm complete_lo:diagrams amplitude_qwen2_edge_list run_name=<name> seed=0
```

- First argument: the dataset and view, `madgraph_default`, `complete_lo:standards` or `complete_lo:diagrams`.
  Its five `data.*` overrides (`data/amplitude/README.md`) come only from here: the job refuses them among yours,
  also as `data={...}`, `+`, `++` or `~`.
- Second argument: the config name, as for `run.py --config-name`.
- Then any Hydra overrides, e.g. the run name, the seed and the training settings.
- `sbatch-options` adds the server's partition; with `opts=$(...) &&`, nothing is submitted if it fails. Memory
  and time depend on the run.
- Without Slurm: `bash run_scripts/amplitude/train.slurm <dataset> <config> [overrides]`.
- `JETLLM_DRY_RUN=1` runs every check and prints the command without starting it; it creates nothing.

Which view for which encoding (`data/amplitude/complete_lo/README.md`): `complete_lo:standards` for in-out and
species-only (pID embedding), `complete_lo:diagrams` for edge-list, in-interm-out and image.

## What a job does

1. `python3 src/utils/servers.py check --train --dataset <d>`: the server, its folders, the models, the Python, the
   dataset's files; no `JETLLM_*` from the shell that disagrees.
2. `servers.py shell --dataset <d>`, evaluated: the path variables, the server's `[env]`, its Python first on
   `PATH` (and checked), the dataset's overrides.
3. `check_dataset.py <d>`: the dataset is complete and unchanged here; for Complete LO the frozen view rules.
4. The caches of the server's `[env]`, and a private temporary folder if the server asks for one
   (`JETLLM_JOB_TMP`), removed at the end. A dry run stops before this step.
5. `python run.py --config-name <config> <dataset overrides> <your overrides>`, in the checkout.

Any failed step stops the job before training with a message that says what to change.

## Once per checkout on a server

- The server file, `config/servers/<name>.ini`, from the template in `config/servers/README.md`.
- A Python 3.11 environment with `requirements.txt`, the versions of the draft's runs; the server file names it in
  `[python]`:

  ```bash
  python3.11 -m venv <env>                       # or: conda create -p <env> python=3.11
  <env>/bin/pip install -r run_scripts/amplitude/requirements.txt
  <env>/bin/pip install flash-attn==2.8.3.post1 --no-build-isolation   # compiles against this torch; needs nvcc 12
  ```

  flash-attn compiles only with a gcc that the CUDA compiler accepts (CUDA 12.4: gcc 13 or older, e.g.
  `CC=gcc-12 CXX=g++-12`), and with glibc 2.41 or newer only with CUDA 12.9 or newer. Otherwise copy in a build of
  the same version for the same Python, torch and CUDA: every file its `RECORD` lists.

- The pretrained backbones in `<checkout>/models`, at the revisions of the draft's runs; the sha256 of the weights
  must match:

  ```bash
  hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 --local-dir models/qwen2.5-0.5b
  hf download Qwen/Qwen3-VL-2B-Instruct --revision 89644892e4d85e24eaac8bacfd4f463576704203 --local-dir models/qwen3-vl-2b
  sha256sum models/qwen2.5-0.5b/model.safetensors models/qwen3-vl-2b/model.safetensors
  # fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe  models/qwen2.5-0.5b/model.safetensors
  # 7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0  models/qwen3-vl-2b/model.safetensors
  ```

- Create `logs/` for the Slurm output.
