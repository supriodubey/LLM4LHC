# Servers

The code, the configs and the datasets mean the same on every server. Only the places differ: where the data and
the run folders are, how Python is set up, and which Slurm partition to use. Each server keeps one file here,
`config/servers/<name>.ini`, that holds exactly these places. `src/utils/servers.py` reads them, and everything else
asks it. The code never names a server.

The server files stay on their servers: `.gitignore` keeps `config/servers/*.ini` out of git, because they hold user
names, paths and host names. A new checkout gets its file once, from the template below or from a colleague's copy.

## What a server file holds

```ini
# config/servers/<name>.ini -- name the sources of the values here
[detect]
# a regular expression for the short host name of every machine of this server
hostnames = <login[0-9]+|node[0-9]{4}>
# folders that exist only on this server
markers = </path/that/exists/only/here>

[paths]
# absolute folders; ${repo} is the checkout, found at run time; ${key} is an earlier key
base = </path/to/the/data/folder>
runs = ${base}/runs
models = ${repo}/models
madgraph_default_store = ${base}/<folder that holds processes/>
complete_lo_root = ${base}/<the Complete-LO dataset folder>
complete_lo_views = ${base}/<the folder that holds standards/ and diagrams/>

[python]
# kind = prefix: <prefix>/bin goes first on PATH;  kind = conda: modules loaded, then conda_env activated
kind = conda
modules = <lmod modules>
conda_env = JetLLM

[slurm]
# options = the sbatch options of this server, e.g. its GPU partition
options = --partition=<gpu partition>

[generation]
# the Complete-LO generator (data/amplitude/complete_lo/generation/README.md); leave the section out if unused
# absolute paths: the generator takes every value literally ($HOME and ~ are not expanded)
mg5_dir = </path/to/MG5_aMC_v3_5_12>
diagram_tools = </path/to/env with bin/gs and bin/convert>
# empty: the python first on PATH; or a venv, "{arch}" replaced by the node's CPU type from arch_list
python_venv = </path/to/venv>
modules = <lmod modules loaded first>
scheduler = slurm
partition = <cpu partition>
account = <slurm account>

[env]
# environment variables for every job: ${key} is a path; $NAME and ${NAME:-default} in capitals stay for the shell
HF_HOME = ${repo}/.cache/huggingface
TORCHINDUCTOR_CACHE_DIR = ${runs}/.cache/inductor/${SLURM_JOB_PARTITION:-default}
TRITON_CACHE_DIR = ${runs}/.cache/triton/${SLURM_JOB_PARTITION:-default}
# JETLLM_JOB_TMP = /tmp     (optional: a private temporary folder below it per job, removed at the end)
```

Comments start with `#`, on their own line or after a value. The path keys the datasets use are
`madgraph_default_store`, `complete_lo_root` and `complete_lo_views` (`data/amplitude/README.md`); a training job
also needs `runs` and `models`. A server without a dataset leaves its key out, and a run on it stops with "server
<name> has no copy of <dataset>".

`[generation]` is read only by the Complete-LO generator (`python3 src/utils/servers.py generation-config`). It
needs `mg5_dir`, `diagram_tools` and `scheduler` (`slurm` or `local`); `mg5_dir`, `diagram_tools` and
`python_venv` must be absolute paths. The other keys are optional:

| key | default | meaning |
|---|---|---|
| `python_venv`, `modules`, `arch_list` | empty | the Python of the jobs (comments in the template) |
| `partition`, `account` | `cpu`, none | scheduler `slurm`: where the jobs run |
| `throttle` | 125 | scheduler `slurm`: the most tasks of one stage running at once |
| `local_jobs`, `local_cores` | 1, 1 | scheduler `local`: tasks in parallel, cores per task |

## How a server is chosen

1. `JETLLM_SERVER=<name>` chooses it. Its marker folders must exist; a host outside its `hostnames` only warns.
2. Otherwise detection: the one server whose `hostnames` match the host AND whose `markers` all exist. Neither
   signal alone decides: host names repeat across sites, and a folder may be mounted elsewhere.
3. Anything else stops with a message: no server fits, or several do. Then set `JETLLM_SERVER` or fix the files.

`JETLLM_ROOT`, `JETLLM_DATA`, `JETLLM_AMPLITUDES` and `JETLLM_RUNS` that are already set in the shell, e.g. by an
old `.bashrc`, must equal the server's values; otherwise the check stops instead of mixing two servers. To point
one run elsewhere, use a Hydra override on its command line; it is saved in the run's `config.yaml`.

## What must exist and what may be created

- Must exist before a job starts: the checkout, the Python, the models (`<checkout>/models`, which the configs
  read), the dataset's folders and files, and the `runs` folder. `servers.py check --train --dataset <d>` tests them.
- May be created by the job: the run folder below `runs`, the caches named in `[env]`, and a private temporary
  folder below `JETLLM_JOB_TMP`, which the job removes at its end.

On a server that keeps the models elsewhere, link them once: `ln -s <models> <checkout>/models`. The check prints
the exact command. `models/` is in `.gitignore`.

## Commands

```bash
python3 src/utils/servers.py which            # the server and why
python3 src/utils/servers.py paths            # its folders
python3 src/utils/servers.py check --train --dataset complete_lo:diagrams
python3 src/utils/servers.py sbatch-options   # opts=$(python3 src/utils/servers.py sbatch-options) && sbatch $opts ...
```

They run with any `python3` from 3.6 on and need no packages, so they work before the project's Python is set up,
from any folder.

## Adding a server

1. Write `config/servers/<name>.ini` from the template, with that server's real values. Its `hostnames` and
   `markers` must not fit the hosts of any other server.
2. Define the path keys of the datasets it holds.
3. Run `python3 src/utils/servers.py which` and `check --train --dataset <d>` there, and `python3 tests/test_servers.py`.
