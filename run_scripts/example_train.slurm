#!/bin/bash
# Minimal, portable SLURM example for a single-GPU JetLLM run.
#
# JetLLM is configured with Hydra; this script just wraps the single
# entry point `run.py` in an sbatch job. Adapt the #SBATCH directives,
# `module load` lines, and the conda environment name to your cluster,
# then submit:
#
#   sbatch run_scripts/example_train.slurm                       # default campaign
#   sbatch run_scripts/example_train.slurm dy_prompt_qwen3       # pick a config
#   sbatch run_scripts/example_train.slurm encoding_qwen2_in_interm_out training.phases.0.epochs=10
#
# The first argument is the Hydra --config-name; any further arguments
# are passed through as Hydra overrides (key=value).
#
# To resume or extend an existing run, pass its run_name; if that run dir has a
# *_latest.pt checkpoint, training auto-resumes from it (optimizer / scheduler /
# phase restored), so requeued or preempted jobs continue where they left off:
#
#   sbatch run_scripts/example_train.slurm encoding_qwen2_in_interm_out run_name=<run_name> training.phases.0.epochs=20
#
# For multi-GPU (DDP), launch `run.py` under `torchrun`/`srun` instead of
# bare `python`, request more GPUs, and set `backend.ddp=true`.

#SBATCH --job-name=jetllm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --partition=gpu               # <-- set to your cluster's GPU partition
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.out

set -euo pipefail

# --- Paths (each falls back to a repo-relative default) ----------------
export JETLLM_ROOT="${JETLLM_ROOT:-$(pwd)}"
export JETLLM_DATA="${JETLLM_DATA:-${JETLLM_ROOT}/data}"   # holds parton/, DY/
export JETLLM_RUNS="${JETLLM_RUNS:-${JETLLM_ROOT}/runs}"   # output run dirs
export HF_HOME="${HF_HOME:-${JETLLM_ROOT}/.cache/huggingface}"
mkdir -p logs

# --- Environment (adapt to your cluster) -------------------------------
# module load cuda/12.x cudnn/9.x          # uncomment + set versions
conda activate JetLLM
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export HYDRA_FULL_ERROR=1

# Optional: persist torch.compile / Triton caches across runs (skip the
# one-time autotune on every job). Keyed by partition so different GPU
# architectures don't share an incompatible cache.
arch="${SLURM_JOB_PARTITION:-default}"
export TORCHINDUCTOR_CACHE_DIR="${JETLLM_RUNS}/.cache/inductor/${arch}"
export TRITON_CACHE_DIR="${JETLLM_RUNS}/.cache/triton/${arch}"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

# --- Run ---------------------------------------------------------------
CONFIG_NAME="${1:-encoding_qwen2_onehot}"
shift || true   # remaining args are Hydra overrides

python "${JETLLM_ROOT}/run.py" --config-name "${CONFIG_NAME}" "$@"
