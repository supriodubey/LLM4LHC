#!/bin/bash
# Amplitude regression on any server, on one dataset of data/amplitude/ (run_scripts/amplitude/README.md).
#
#   cd <checkout>            # the job runs in the folder sbatch is called from; logs/ must exist there
#   mkdir -p logs
#   opts=$(python3 src/utils/servers.py sbatch-options) && sbatch $opts --mem=250G --time=1-00:00:00 \
#       run_scripts/amplitude/train.slurm <dataset[:view]> <config-name> [hydra overrides ...]
#   bash run_scripts/amplitude/train.slurm ...                    # the same without Slurm
#   JETLLM_DRY_RUN=1 bash run_scripts/amplitude/train.slurm ...   # every check, then print the command only
#
# Steps: the server's inputs (src/utils/servers.py check), its job environment and Python (servers.py shell), the
# dataset (check_dataset.py), then run.py with the dataset's data.* overrides before yours. The dataset's files and
# row limit come only from the first argument, so a run never mixes two datasets or two servers.

#SBATCH --job-name=amplitude
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -euo pipefail

# ---- the checkout: this file's own; under sbatch, which runs a copy of this file, the job's folder
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2> /dev/null && pwd || true)
if [ -n "$HERE" ] && [ -f "$HERE/src/utils/servers.py" ]; then REPO=$HERE; else REPO=$PWD; fi
if [ ! -f "$REPO/src/utils/servers.py" ] || [ ! -f "$REPO/run_scripts/amplitude/train.slurm" ]; then
  echo "train.slurm: $REPO is not the checkout; call sbatch from the checkout, or add --chdir=<checkout>" >&2
  exit 1
fi
if [ $# -lt 2 ]; then
  echo "usage: train.slurm <dataset[:view]> <config-name> [hydra overrides ...]" >&2
  exit 1
fi
DATASET=$1
CONFIG=$2
shift 2
for override in "$@"; do
  key=${override#[+~]}
  key=${key#+}
  case $key in
    data=* | data.amplitude_dir=* | data.amplitude_file=* | data.parton_dir=* | data.exclude_from_training_file=* | \
    data.max_events_per_process=* | data | data.amplitude_dir | data.amplitude_file | data.parton_dir | \
    data.exclude_from_training_file | data.max_events_per_process)
      echo "train.slurm: $override: the dataset's files and row limit come from the first argument ($DATASET)," \
           "see data/amplitude/README.md" >&2
      exit 1 ;;
  esac
done

# ---- the server: inputs, then its job environment, its Python and the dataset's overrides
python3 "$REPO/src/utils/servers.py" check --train --dataset "$DATASET"
SETUP=$(python3 "$REPO/src/utils/servers.py" shell --dataset "$DATASET")
eval "$SETUP"
if [ "$(command -v python)" != "$JETLLM_PYTHON" ]; then
  echo "train.slurm: python is $(command -v python), expected $JETLLM_PYTHON (server $JETLLM_SERVER)" >&2
  exit 1
fi
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}" HYDRA_FULL_ERROR=1

# ---- the dataset: complete and unchanged on this server; for Complete LO also the frozen view rules
python "$REPO/run_scripts/amplitude/check_dataset.py" "$DATASET"

# ---- the run
COMMAND=(python "$REPO/run.py" --config-name "$CONFIG" "${JETLLM_DATA_OVERRIDES[@]}" "$@")
echo "server $JETLLM_SERVER, host $(hostname), dataset $DATASET, python $JETLLM_PYTHON"
printf '%q ' "${COMMAND[@]}"
echo
if [ -n "${JETLLM_DRY_RUN:-}" ]; then
  echo "JETLLM_DRY_RUN is set: not started, nothing created"
  exit 0
fi
# folders the job may create: the caches of [env], and a private temporary folder removed at its end
for folder in "${HF_HOME:-}" "${TORCHINDUCTOR_CACHE_DIR:-}" "${TRITON_CACHE_DIR:-}"; do
  if [ -n "$folder" ]; then mkdir -p "$folder"; fi
done
if [ -n "${JETLLM_JOB_TMP:-}" ]; then
  TMPDIR=$(mktemp -d "$JETLLM_JOB_TMP/${USER}_${SLURM_JOB_ID:-local}_XXXXXX")
  export TMPDIR
  trap 'rm -rf -- "$TMPDIR"' EXIT
fi
if command -v nvidia-smi > /dev/null; then nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true; fi
cd "$REPO"
"${COMMAND[@]}"
