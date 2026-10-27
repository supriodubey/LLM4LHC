# Job environment of the Complete-LO generation (generation/README.md, "Settings"): every job and task sources it
# with COMPLETE_LO_ROOT = the dataset root, which holds a copy of the generator.
#   source "$COMPLETE_LO_ROOT/repro/site_env.sh"
# Reads $COMPLETE_LO_ROOT/config.sh (written by make_dataset.sh from the server file); loads MODULES, activates the
# Python venv ("{arch}" replaced by the node's CPU type from ARCH_LIST), checks MadGraph and gs/convert, and exports
# MG5_DIR, GS_BIN/CONVERT_BIN and the input paths that scripts/cv_common.py reads (CV_PARTON, CV_AMPGEN, CV_SURVEY,
# CV_STORED, CV_FAMILIES).
: "${COMPLETE_LO_ROOT:?COMPLETE_LO_ROOT (the dataset root) must be set}"
[[ -f "$COMPLETE_LO_ROOT/config.sh" ]] || { echo "missing $COMPLETE_LO_ROOT/config.sh" >&2; exit 1; }
# shellcheck disable=SC1091
source "$COMPLETE_LO_ROOT/config.sh"
if [[ -n "${MODULES:-}" ]]; then module load $MODULES; fi
ARCH=""
if [[ "${PYTHON_VENV:-}" == *"{arch}"* ]]; then
  if command -v scontrol >/dev/null 2>&1 && [[ -n "${SLURM_JOB_ID:-}" ]]; then
    ARCH="$(scontrol show node "$(hostname)" | grep -oE "$(echo $ARCH_LIST | tr ' ' '|')" | head -1)"
  fi
  [[ -n "$ARCH" ]] || ARCH="$(grep -m1 -oE "$(echo $ARCH_LIST | tr ' ' '|')" /proc/cpuinfo 2>/dev/null || true)"
  [[ -n "$ARCH" ]] || { echo "unknown node architecture (ARCH_LIST: $ARCH_LIST)" >&2; exit 1; }
fi
if [[ -n "${PYTHON_VENV:-}" ]]; then
  # shellcheck disable=SC1090
  source "${PYTHON_VENV//\{arch\}/$ARCH}/bin/activate"
fi
export MG5_DIR
export GS_BIN="${DIAGRAM_TOOLS_ENV}/bin/gs" CONVERT_BIN="${DIAGRAM_TOOLS_ENV}/bin/convert"
[[ -x "$GS_BIN" && -x "$CONVERT_BIN" ]] || { echo "gs/convert missing in $DIAGRAM_TOOLS_ENV" >&2; exit 1; }
[[ -x "$MG5_DIR/bin/mg5_aMC" ]] || { echo "MadGraph not found at $MG5_DIR" >&2; exit 1; }
# data/parton/generate_processes.py calls gs and convert from PATH: these two go first (links made by
# make_dataset.sh), and PATH must find exactly them
export PATH="$COMPLETE_LO_ROOT/jobs/diagram_tools_bin:$PATH"
[[ "$(command -v gs)" -ef "$GS_BIN" && "$(command -v convert)" -ef "$CONVERT_BIN" ]] || {
  echo "gs/convert on PATH are not those of $DIAGRAM_TOOLS_ENV (links in $COMPLETE_LO_ROOT/jobs/diagram_tools_bin)" >&2
  exit 1
}
# the code the jobs import, copied from the checkout by make_dataset.sh at setup: data/parton (the upstream generator)
# and the two scripts of data/amplitude/madgraph_default (the MadGraph-default generator); later changes to the
# checkout do not reach the run
export CV_PARTON="$COMPLETE_LO_ROOT/pipeline/parton" CV_AMPGEN="$COMPLETE_LO_ROOT/pipeline/amplitude/madgraph_default"
export CV_SURVEY="$COMPLETE_LO_ROOT/repro/inputs/diagram_orders.json"
export CV_STORED="${STORED_DIR:-$COMPLETE_LO_ROOT/stored/processes}"
export CV_FAMILIES="$COMPLETE_LO_ROOT/design/families_stepA.json"
