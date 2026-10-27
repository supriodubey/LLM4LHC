#!/usr/bin/env bash
# One array task of stage `stored` (mode b): regenerate catalog entries of the MadGraph-default store with
# repro/stored/b_stored_task.py, in a scratch folder with its own MadGraph configuration (multicore, nb_core = the
# task's cores). make_dataset.sh writes the job file.
#   b_task.sh LIST OUT PER_TASK   (LIST: one catalog index per line; task i does lines i*PER_TASK .. +PER_TASK-1;
#                                  more than one per task, as the cluster's array limit of 1001 is below 1501 processes)
set -euo pipefail
LIST="$1"; OUT="$2"; PER="$3"
source "${COMPLETE_LO_ROOT:?COMPLETE_LO_ROOT must be set}/repro/site_env.sh"
I0=$(( ${SLURM_ARRAY_TASK_ID:-0} * PER ))
IDX="$(sed -n "$((I0 + 1)),$((I0 + PER))p" "$LIST" | tr '\n' ' ')"
[[ -n "${IDX// }" ]] || { echo "no index for task ${SLURM_ARRAY_TASK_ID:-0}" >&2; exit 1; }
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/bs.XXXXXX")"; trap 'rm -rf "$SCRATCH"' EXIT
export TMPDIR="$SCRATCH" PYTHONDONTWRITEBYTECODE=1 XDG_STATE_HOME="$SCRATCH/state"
export MG5_WORK_BASE="$SCRATCH/work" MADGRAPH_BASE="$SCRATCH/mgcfg"; mkdir -p "$MG5_WORK_BASE" "$MADGRAPH_BASE"
NCORE="${SLURM_CPUS_PER_TASK:-1}"
sed -e "s/^#* *nb_core *=.*/nb_core = ${NCORE}/" -e "s/^#* *run_mode *=.*/run_mode = 2/" \
    "$MG5_DIR/input/mg5_configuration.txt" > "$MADGRAPH_BASE/mg5_configuration.txt"
echo "host $(hostname) arch ${ARCH:-} job ${SLURM_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-0} catalog $IDX cores $NCORE start $(date -Iseconds)"
python "$COMPLETE_LO_ROOT/repro/stored/b_stored_task.py" --catalog-index $IDX --out "$OUT"
echo "end $(date -Iseconds)"
