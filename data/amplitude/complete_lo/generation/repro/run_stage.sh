#!/usr/bin/env bash
# Run one non-array stage of the Complete-LO generation (generation/README.md, "Stages") inside its job;
# make_dataset.sh writes the job files and chains them. Stage gate runs after an array stage and fails unless every
# task completed.
#   run_stage.sh STAGE ROOT [ARGS]          (gate: run_stage.sh gate ROOT JOB_ID STAGE ARRAY_SPEC)
# Environment: repro/site_env.sh (the Python of the server file per CPU type, MG5_DIR, Ghostscript and ImageMagick);
# everything temporary goes to a scratch folder of the job. COMPLETE_LO_ROOT = ROOT: every script reads and writes
# below it. The array stages run their own task scripts instead (scripts/*_task.sh, repro/stored/b_task.sh).
set -euo pipefail
STAGE="$1"; ROOT="$(cd "$2" && pwd)"; shift 2
export COMPLETE_LO_ROOT="$ROOT"
source "$ROOT/repro/site_env.sh"          # MadGraph, Python, gs/convert, pipeline paths (config.sh)
SCRATCH="$(mktemp -d "${TMPDIR:-/tmp}/repro.XXXXXX")"; trap 'rm -rf "$SCRATCH"' EXIT
export MG5_WORK_BASE="$SCRATCH/work" XDG_STATE_HOME="$SCRATCH/state" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$SCRATCH"
mkdir -p "$MG5_WORK_BASE"
S="$ROOT/scripts"; D="$ROOT/diag"; R="$ROOT/repro"; L="$ROOT/repro_lists"
SINCE="$(cat "$ROOT/repro_start.txt")"
echo "host $(hostname) arch ${ARCH:-} job ${SLURM_JOB_ID:-none} stage $STAGE root $ROOT start $(date -Iseconds)"
cd "$SCRATCH"

case "$STAGE" in
  stored_post) # mode b: the metadata patch the store got after its generation, then (;&) the check of verify_stored
    python "$CV_AMPGEN/patch_amplitude_metadata.py" --amplitude-root "$CV_STORED"
    ;&
  verify_stored)   # the store (mode a: an existing copy; mode b: regenerated) against manifests/stored.sha256, the
                   # copy of data/amplitude/madgraph_default/stored.sha256: data files, metadata.json and edge lists
                   # of every process (images are not used, not checked)
    MAN="$ROOT/manifests/stored.sha256"
    if [[ -s "$L/subset.txt" ]]; then
      grep -E "  ($(paste -sd'|' "$L/subset.txt"))/" "$MAN" > "$SCRATCH/stored.sha256"; MAN="$SCRATCH/stored.sha256"
    fi
    (cd "$CV_STORED" && split -n l/"${SLURM_CPUS_PER_TASK:-4}" "$MAN" "$SCRATCH/m." \
      && for p in "$SCRATCH"/m.*; do [[ -s "$p" ]] || continue; sha256sum -c --quiet "$p" > "$p.out" 2>&1 & done; wait)
    [[ -s "$MAN" ]] || { echo "empty manifest selection"; exit 1; }
    if cat "$SCRATCH"/m.*.out 2>/dev/null | grep -q .; then
      cat "$SCRATCH"/m.*.out | head -40; echo "stored dataset does NOT match manifests/stored.sha256"; exit 1
    fi
    echo "stored dataset matches manifests/stored.sha256 ($(wc -l < "$MAN") files)" ;;
  layout)      # the process folders (build_layout.py --links); a subset run corrects only its own prompts (--only)
    if [[ -s "$L/subset.txt" ]]; then
      python "$S/build_layout.py" --root "$ROOT" --links --only $(cat "$L/layout_only.txt")
    else
      python "$S/build_layout.py" --root "$ROOT" --links
    fi ;;
  finalize)    # registry and catalog (build_layout.py --finalize), then the width checks; the validator and the
               # loader dry run come in stage validate
    mkdir -p "$ROOT/extra"                 # a subset run without tasks of stage camp has no extra/ yet
    python "$S/build_layout.py" --root "$ROOT" --finalize
    mkdir -p "$ROOT/extra/width"
    while read -r f; do
      python "$S/width_check.py" --folder "$f" --versions parent,ew,all --out "$ROOT/extra/width/$f.json" --npts 200 \
             --pool-file "$ROOT/processes/$f/data_running_alpha.npy"
    done < "$L/width_check.txt" ;;
  twins)       # held-out processes whose stored data equal a training process: twins_scan.py, then twin_flags.py
    mkdir -p "$ROOT/twins"
    python "$R/twins_scan.py" > "$ROOT/twins/cross_twins.txt"
    python "$R/twin_flags.py" ;;
  we_post)     # the summary (we_summary.py) and descriptions (we_fixdesc.py) of the width extras. we_summary.py needs
               # all 30 folders (one of its tests reads bbx_ttxa): skipped in a subset run, which then has no
               # SUMMARY.json
    if [[ ! -d "$ROOT/extra/width_extras" ]]; then echo "no width extras in this run: we_post skipped"
    else
      if [[ -s "$L/subset.txt" ]]; then echo "subset run: we_summary.py skipped"; else python "$D/we_summary.py"; fi
      python "$D/we_fixdesc.py"
    fi ;;
  post_std)    # registry and standard_versions.json (post_std.py), then test_split_eval.json (make_eval_split.py)
    python "$S/post_std.py" --root "$ROOT"
    python "$S/make_eval_split.py" "$ROOT" ;;
  w4)          # the check-only rule: its statistics (w4_stats.py, w4_rule.py), applied to standard_versions.json
               # (apply_w4.py), then checked independently (check_standard_versions.py)
    mkdir -p "$ROOT/w4"
    if [[ -f "$ROOT/parton/standard_versions.pre_w4.json" ]]; then   # rerun after a failure: undo apply_w4 first
      chmod u+w "$ROOT/parton/standard_versions.json" 2>/dev/null || true
      cp "$ROOT/parton/standard_versions.pre_w4.json" "$ROOT/parton/standard_versions.json"
      rm -f "$ROOT/parton/standard_versions.pre_w4.json"
    fi
    python "$D/w4_stats.py"
    python "$D/w4_rule.py"
    python "$S/apply_w4.py"
    python "$S/check_standard_versions.py" ;;
  validate)    # the validator over all trees (validate_dataset.py) and the optional loader dry run; fails on any error
    rc=0
    python "$S/validate_dataset.py" --root "$ROOT" --since "$SINCE" --expect-rows 210000 --one-renderer \
           --extra-trees heldout_fresh heldout_std || rc=1
    mkdir -p "$ROOT/tmp"
    if [[ -n "${LOADER_PYTHON:-}" && -n "${LLM4LHC_DIR:-}" ]]; then     # optional: needs the LLM4LHC training code
      "$LOADER_PYTHON" -B "$S/loader_dryrun.py" --repo "$LLM4LHC_DIR" --amplitude-dir "$ROOT" --parton-dir "$ROOT/parton" \
        --exclude-file "$ROOT/parton/test_split_eval.json" --dynamic-subsample 100000 --max-events 120000 \
        --amplitude-file data_running_alpha.npy --n-folders 2 --skip-event-count-check --scratch "$ROOT/tmp" || rc=1
    else echo "loader dry run skipped (LLM4LHC_DIR / LOADER_PYTHON not set)"; fi
    exit $rc ;;
  materialize) # replace the symlinks into the store by copies (after validate, which relies on them)
    if [[ -s "$L/subset.txt" ]]; then python "$R/materialize.py" "$ROOT" --subset "$L/subset.txt"
    else python "$R/materialize.py" "$ROOT"; fi ;;
  freeze)      # parton/standard_versions.FROZEN.txt: hashes of the role files (which folders train, which are
               # check-only or held out), which become read-only; then the texts of docs/ into the dataset
    cd "$ROOT"
    { cat "$ROOT/docs/FROZEN_header.txt"
      sha256sum parton/standard_versions.json w4/w4_rule.json parton/standard_versions.pre_w4.json \
                parton/test_split_eval.json; } > parton/standard_versions.FROZEN.txt
    chmod a-w parton/standard_versions.json w4/w4_rule.json parton/standard_versions.pre_w4.json parton/test_split_eval.json
    cat parton/standard_versions.FROZEN.txt
    if [[ -f "$ROOT/docs/RELEASE_NOTE.md" ]]; then cp "$ROOT/docs/RELEASE_NOTE.md" "$ROOT/RELEASE_NOTE.md"; fi   # not in git
    cp "$ROOT/docs/heldout_std_README.md" "$ROOT/heldout_std/README.md" ;;
  manifest)    # sha256 of every file of the dataset (symlinks followed) and the list of symlinks
    cd "$ROOT"; OUT="$ROOT/manifest"; mkdir -p "$OUT"
    TREES="RELEASE_NOTE.md parton processes heldout_std heldout_fresh extra w4 cms_compare scripts diag repro"
    TREES="$(for t in $TREES; do [[ -e "$t" ]] && echo "$t"; done)"   # only those that exist
    find $TREES -type l -printf '%p\t%l\n' | LC_ALL=C sort > "$OUT/links.tsv"
    find -L $TREES -type f ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z > "$SCRATCH/files.lst0"
    xargs -0 -n 64 -P "${SLURM_CPUS_PER_TASK:-4}" sha256sum < "$SCRATCH/files.lst0" | LC_ALL=C sort -k2 > "$OUT/MANIFEST.sha256"
    n_files=$(tr -cd '\0' < "$SCRATCH/files.lst0" | wc -c); n_hash=$(wc -l < "$OUT/MANIFEST.sha256")
    [[ "$n_files" == "$n_hash" ]] || { echo "HASH COUNT MISMATCH files $n_files hashes $n_hash"; exit 2; }
    (cd "$ROOT" && sha256sum manifest/MANIFEST.sha256 manifest/links.tsv > manifest/MANIFEST.self.sha256)
    echo "hashed $n_hash files" ;;
  gate)        # after an array: fail (and stop the chain) unless every task COMPLETED
    JOB="$1"; NAME="$2"; SPEC="${3:-}"
    recs="$(sacct -j "$JOB" -X -n -P -o JobID,State)"
    bad="$(echo "$recs" | awk -F'|' 'NF == 2 && $2 != "COMPLETED" {sub(/.*_/, "", $1); print $1 "(" $2 ")"}')"
    want=$(python3 -c "import sys,re; s=sys.argv[1].split('%')[0]; print(sum((int(b)-int(a)+1) if '-' in p else 1 for p in s.split(',') if p for a,b in [(p.split('-')+[p])[:2]]))" "$SPEC" 2>/dev/null || echo 0)
    got=$(echo "$recs" | grep -c "|COMPLETED$" || true)
    if [[ -n "$bad" || "$want" -eq 0 || "$got" -ne "$want" ]]; then
      echo "stage $NAME: $got of $want tasks COMPLETED in sacct; not completed: $(echo $bad)"
      echo "stage $NAME: tasks not completed: $(echo $bad)"
      echo "inspect $ROOT/jobs/logs, fix, then resubmit:  $ROOT/repro/make_dataset.sh $ROOT --from $NAME"
      exit 1
    fi
    echo "stage $NAME: all tasks completed" ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
echo "end $(date -Iseconds)"
