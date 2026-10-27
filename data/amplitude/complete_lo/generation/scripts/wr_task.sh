#!/usr/bin/env bash
# One array task of stage wr (data/amplitude/complete_lo/generation/README.md): width_record.py records the size of
# the fixed-width effects of one held-out standard: |M|^2 with all widths 0, and in the partonic CM frame.
#   wr_task.sh LIST_FILE ROOT UNUSED [width_record.py args...]   (ROOT: <dataset>/heldout_std)
# Task i (SLURM_ARRAY_TASK_ID) takes line i+1 of LIST_FILE, "folder".
# The stage's array job, written by repro/make_dataset.sh, passes the list made from repro/inputs/wr.txt.
# Environment from repro/site_env.sh (config.sh: modules, per-architecture venv, MG5_DIR, gs/convert), plus a
# per-job MadGraph config with nb_core = the allocated cores: MadGraph's launch otherwise uses every core of the node.
set -euo pipefail
LIST="$1"; ROOT="$2"; NEV="$3"; shift 3
# MadGraph, Python, gs/convert, pipeline paths
source "${COMPLETE_LO_ROOT:?COMPLETE_LO_ROOT must be set}/repro/site_env.sh"
LINE="$(sed -n "$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 ))p" "$LIST")"
FOLDER="${LINE%% *}"
[[ -n "$FOLDER" ]] || { echo "no folder for task ${SLURM_ARRAY_TASK_ID:-0}" >&2; exit 1; }
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/cv.XXXXXX")"
LOGDIR="$COMPLETE_LO_ROOT/jobs/logs/wr_$(basename "$ROOT")/${FOLDER}"
keep_logs() { mkdir -p "$LOGDIR"; cp "$SCRATCH"/work/_scripts/*.log "$SCRATCH"/work/_scripts/*.mg5 "$LOGDIR"/ 2>/dev/null || true; rm -rf "$SCRATCH"; }
trap keep_logs EXIT
# the job scratch takes f2py temporary files (TMPDIR) and mg5history (XDG_STATE_HOME); no __pycache__ anywhere;
# a fixed hash seed for bit-reproducible reruns
export TMPDIR="$SCRATCH" PYTHONDONTWRITEBYTECODE=1 XDG_STATE_HOME="$SCRATCH/state" PYTHONHASHSEED=0
export MG5_WORK_BASE="$SCRATCH/work"; mkdir -p "$MG5_WORK_BASE"
export MADGRAPH_BASE="$SCRATCH/mgcfg"; mkdir -p "$MADGRAPH_BASE"
NCORE="${SLURM_CPUS_PER_TASK:-1}"
sed -e "s/^#* *nb_core *=.*/nb_core = ${NCORE}/" -e "s/^#* *run_mode *=.*/run_mode = 2/" \
    "$MG5_DIR/input/mg5_configuration.txt" > "$MADGRAPH_BASE/mg5_configuration.txt"
grep -q "^nb_core = ${NCORE}" "$MADGRAPH_BASE/mg5_configuration.txt" || echo "nb_core = ${NCORE}" >> "$MADGRAPH_BASE/mg5_configuration.txt"
echo "host $(hostname) arch $ARCH job ${SLURM_JOB_ID:-none}_${SLURM_ARRAY_TASK_ID:-0} folder $FOLDER cores $NCORE start $(date -Iseconds)"
python "$COMPLETE_LO_ROOT/scripts/width_record.py" --folder "$FOLDER" --root "$ROOT" "$@"
echo "end $(date -Iseconds)"
