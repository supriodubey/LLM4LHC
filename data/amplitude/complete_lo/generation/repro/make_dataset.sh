#!/usr/bin/env bash
# Make the Complete-LO dataset end to end, from MadGraph and the MadGraph-default store (generation/README.md).
#
#   repro/make_dataset.sh ROOT [--regenerate-stored] [--keep-links] [--subset FILE] [--from STAGE] [--tasks LIST]
#                              [--only STAGE] [--emit-only] [--throttle N] [--account A] [--name-prefix P]
#
#   ROOT                new, empty output folder, outside the checkout, the store and MadGraph
#   --regenerate-stored mode b: first regenerate the MadGraph-default store (1501 processes, 1M events each) into
#                       ROOT/stored/processes; without it (mode a) STORED_DIR (the server file's store) must hold a
#                       copy. Either way the store must match data/amplitude/madgraph_default/stored.sha256
#   --keep-links        keep the data files that equal stored ones as symlinks into the store (saves 338 GB; the
#                       dataset then depends on the store). Default: copied (stage materialize)
#   --subset F          stored process names, one per line: only the per-process stages, for these processes (a test);
#                       the dataset-wide stages (post_std, w4, validate, freeze, manifest) need the full set
#   --from S            restart the chain at stage S (after fixing a failure); --tasks L: only these array tasks
#   --only S            stage S alone;  --emit-only: write the job files to ROOT/repro_jobs/, run nothing
#   --throttle N, --account A, --name-prefix P   override THROTTLE, ACCOUNT and the SLURM job-name prefix (cx-)
#
# Settings: [generation] of this server's config/servers/<server>.ini, read through src/utils/servers.py.
# SCHEDULER=slurm submits the stages as a chain of SLURM jobs (run this on a login node: it only copies small files
# and submits); SCHEDULER=local runs them here, one stage after the other (LOCAL_JOBS tasks in parallel, LOCAL_CORES
# cores each). Setup copies the generator (scripts/, diag/, repro/, docs/), the code it imports (pipeline/) and the
# settings (config.sh) into ROOT and writes the task lists (repro_lists/). Then each stage gets a job file: the
# non-array stages run repro/run_stage.sh, the array stages their task scripts (scripts/*_task.sh,
# repro/stored/b_task.sh). Under SLURM a gate job after each array stops the chain unless every task completed.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
[[ $# -ge 1 ]] || { sed -n '2,19p' "$0"; exit 2; }
ROOT="$1"; shift
# the settings as KEY=value lines. Setup gets this server's from src/utils/servers.py of the checkout and writes them
# to ROOT/config.sh, which every job reads (repro/site_env.sh); a resume reads ROOT/config.sh, so it keeps the
# settings the run started with and works from either copy of this driver (the checkout's or ROOT/repro/)
if [[ -f "$ROOT/config.sh" ]]; then
  SETTINGS="$(cat "$ROOT/config.sh")"
else
  CHECKOUT="$(cd "$REPO/../../../.." && pwd)"     # the LLM4LHC checkout that holds data/amplitude/complete_lo/generation
  SETTINGS="$(python3 "$CHECKOUT/src/utils/servers.py" generation-config)" || exit 2
fi
ENV_ACCOUNT="${ACCOUNT:-}"; ENV_THROTTLE="${THROTTLE:-}"
eval "$SETTINGS"
ACCOUNT="${ENV_ACCOUNT:-${ACCOUNT:-}}"; THROTTLE="${ENV_THROTTLE:-${THROTTLE:-125}}"   # environment wins over config
SCHEDULER="${SCHEDULER:-slurm}"; PARTITION="${PARTITION:-cpu}"
REGEN=0; KEEPLINKS=0; SUBSET=""; FROM=""; TASKS=""; ONLY=""; EMIT=0; THR="$THROTTLE"; PFX="cx-"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --regenerate-stored) REGEN=1; shift ;;
    --keep-links) KEEPLINKS=1; shift ;;
    --subset) SUBSET="$(realpath "$2")"; shift 2 ;;
    --from) FROM="$2"; shift 2 ;;
    --tasks) TASKS="$2"; shift 2 ;;
    --only) ONLY="$2"; shift 2 ;;
    --emit-only) EMIT=1; shift ;;
    --throttle) THR="$2"; shift 2 ;;
    --account) ACCOUNT="$2"; shift 2 ;;
    --name-prefix) PFX="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
[[ -z "$FROM$ONLY" || -f "$ROOT/config.sh" ]] || { echo "--from/--only: $ROOT has no config.sh (not made by this driver)" >&2; exit 2; }

# the stages: the stored stages, then the others in the order in which the release ran them; per stage the cores,
# time and memory of its SLURM job
ALL_STAGES="stored stored_post verify_stored layout camp finalize twins hf hf_exc we we_post rr hs post_std wr w4 validate cms cms_exc materialize freeze manifest"
GLOBAL_STAGES="post_std w4 validate freeze manifest"
declare -A CORES=([stored]=8 [stored_post]=4 [verify_stored]=8 [layout]=1 [camp]=16 [finalize]=8 [twins]=2 [hf]=16
                  [hf_exc]=16 [we]=16 [we_post]=2 [rr]=1 [hs]=16 [post_std]=8 [wr]=8 [w4]=2 [validate]=8 [cms]=8
                  [cms_exc]=8 [materialize]=4 [freeze]=1 [manifest]=4)
declare -A TIME=([stored]=04:00:00 [stored_post]=02:00:00 [verify_stored]=02:00:00 [layout]=04:00:00 [camp]=03:00:00
                 [finalize]=08:00:00 [twins]=01:00:00 [hf]=01:00:00 [hf_exc]=01:00:00 [we]=01:00:00 [we_post]=00:20:00
                 [rr]=01:00:00 [hs]=01:30:00 [post_std]=01:00:00 [wr]=00:40:00 [w4]=01:30:00 [validate]=08:00:00
                 [cms]=00:20:00 [cms_exc]=00:20:00 [materialize]=06:00:00 [freeze]=00:10:00 [manifest]=02:00:00)
declare -A MEM=([stored]=32G [stored_post]=16G [verify_stored]=16G [layout]=8G [camp]=32G [finalize]=64G [twins]=8G
                [hf]=32G [hf_exc]=32G [we]=32G [we_post]=16G [rr]=8G [hs]=32G [post_std]=64G [wr]=16G [w4]=16G
                [validate]=64G [cms]=16G [cms_exc]=16G [materialize]=8G [freeze]=2G [manifest]=8G)
STORED_PER_TASK=2          # catalog entries per array task of stage stored (1501 -> 751 tasks; array limit 1001)
L="$ROOT/repro_lists"

# ---------------------------------------------------------------- setup (copies and list filtering, seconds)
if [[ -z "$FROM" && -z "$ONLY" ]]; then
  RR="$(realpath -m "$ROOT")"
  for P in "$REPO" ${STORED_DIR:+"$STORED_DIR"} ${LLM4LHC_DIR:+"$LLM4LHC_DIR"} "$MG5_DIR"; do
    P="$(realpath -m "$P")"
    case "$RR/" in "$P"/*) echo "ROOT must not lie inside $P" >&2; exit 2 ;; esac
    case "$P/" in "$RR"/*) echo "ROOT must not contain $P" >&2; exit 2 ;; esac
  done
  [[ ! -e "$ROOT" || -z "$(ls -A "$ROOT")" ]] || { echo "$ROOT exists and is not empty" >&2; exit 2; }
  if [[ $REGEN -eq 0 && ! -d "${STORED_DIR:-}" ]]; then
    echo "mode a needs STORED_DIR (the server file's madgraph_default_store) to hold the stored dataset; or use --regenerate-stored (mode b)" >&2; exit 2
  fi
  for T in gs convert; do   # linked below; checked here, before ROOT is made
    [[ -x "$DIAGRAM_TOOLS_ENV/bin/$T" ]] || { echo "no $T in $DIAGRAM_TOOLS_ENV/bin (diagram_tools of the server file)" >&2; exit 2; }
  done
  mkdir -p "$ROOT"/{jobs/logs,design,repro_jobs,repro_lists}
  ROOT="$(cd "$ROOT" && pwd)"; L="$ROOT/repro_lists"
  cp -a "$REPO/scripts" "$REPO/diag" "$REPO/repro" "$REPO/docs" "$ROOT/"
  find "$ROOT" -name __pycache__ -prune -exec rm -rf {} +
  # the code the stages import, frozen for this run (CV_PARTON, CV_AMPGEN of repro/site_env.sh): data/parton without
  # data and caches, and the two madgraph_default scripts, which find it as ../../parton. Times are kept: the validator
  # flags CV_PARTON files newer than repro_start.txt
  mkdir -p "$ROOT/pipeline/amplitude/madgraph_default"
  tar -C "$CHECKOUT/data" --exclude=parton/processes --exclude=__pycache__ -cf - parton | tar -C "$ROOT/pipeline" -xf -
  cp -p "$CHECKOUT/data/amplitude/madgraph_default/generate_amplitudes.py" \
        "$CHECKOUT/data/amplitude/madgraph_default/patch_amplitude_metadata.py" "$ROOT/pipeline/amplitude/madgraph_default/"
  mkdir -p "$ROOT/manifests" "$ROOT/jobs/diagram_tools_bin"
  cp "$CHECKOUT/data/amplitude/madgraph_default/stored.sha256" "$ROOT/manifests/stored.sha256"
  # gs and convert alone, put first on PATH by repro/site_env.sh (data/parton/generate_processes.py finds them on PATH)
  ln -s "$DIAGRAM_TOOLS_ENV/bin/gs" "$DIAGRAM_TOOLS_ENV/bin/convert" "$ROOT/jobs/diagram_tools_bin/"
  printf '%s\n' "$SETTINGS" > "$ROOT/config.sh"
  if [[ $REGEN -eq 1 ]]; then
    echo "STORED_DIR=\"$ROOT/stored/processes\"   # mode b (make_dataset.sh --regenerate-stored)" >> "$ROOT/config.sh"
    mkdir -p "$ROOT/stored/processes"; echo b > "$ROOT/repro_mode.txt"
  else
    echo a > "$ROOT/repro_mode.txt"
  fi
  cp "$REPO/repro/inputs/families_stepA.json" "$ROOT/design/families_stepA.json"
  date +%Y-%m-%dT%H:%M:%S > "$ROOT/repro_start.txt"
  python3 - "$REPO/repro/inputs" "$L" "$SUBSET" "$ROOT/pipeline/parton/process_catalog_sm.json" "$REGEN" <<'PY'
import os, sys, json
inp, out, subset, catalog, regen = sys.argv[1:6]
cat = [e["folder"] for e in json.load(open(catalog))]
keep = None
if subset:
    keep = {l.split()[0] for l in open(subset) if l.strip()}
    if keep - set(cat):
        sys.exit(f"subset names that are not stored processes: {sorted(keep - set(cat))}")
    open(os.path.join(out, "subset.txt"), "w").write("\n".join(sorted(keep)) + "\n")
    open(os.path.join(out, "layout_only.txt"), "w").write(" ".join(sorted(keep)) + "\n")
base = lambda f: f.split("__")[0]
exc = {}
for l in open(os.path.join(inp, "exceptions.tsv")):
    st, f, args, why = l.rstrip("\n").split("\t")
    exc.setdefault(st, {})[f] = args
for st in ("camp", "hf", "we", "rr", "hs", "wr", "cms"):
    lines = [l for l in open(os.path.join(inp, f"{st}.txt")) if l.strip()]
    allnames = {l.split()[0] for l in lines}
    if set(exc.get(st, {})) - allnames:
        sys.exit(f"exceptions for {st} name folders not in its list: {sorted(set(exc[st]) - allnames)}")
    lines = [l for l in lines if keep is None or base(l.split()[0]) in keep]
    main = [l for l in lines if l.split()[0] not in exc.get(st, {})]
    xs = [l for l in lines if l.split()[0] in exc.get(st, {})]
    open(os.path.join(out, f"{st}.txt"), "w").write("".join(main))
    if xs:
        args = {exc[st][l.split()[0]] for l in xs}
        assert len(args) == 1, f"one argument set per exception stage: {args}"
        open(os.path.join(out, f"{st}_exc.txt"), "w").write("".join(xs))
        open(os.path.join(out, f"{st}_exc.args"), "w").write(args.pop() + "\n")
    print(f"{st}: {len(main)} tasks" + (f" + {len(xs)} exceptions" if xs else ""))
w = ["ud_ud", "bbx_ttx", "uux_gttx", "bb_btwm", "bbx_ttxz", "bbx_btxwp", "uux_ttxa", "ud_udz"]   # for width_check.py
open(os.path.join(out, "width_check.txt"), "w").write("".join(f + "\n" for f in w if keep is None or f in keep))
# stored processes to regenerate (mode b): all, or the subset plus the byte-identical twins of its held-out members
# (the twin scan needs both sides)
need = set(cat) if keep is None else set(keep)
if keep is not None:
    for l in open(os.path.join(inp, "twin_groups.txt")):
        g = l.split()
        if need & set(g):
            need |= set(g)
idx = [i for i, f in enumerate(cat) if f in need]
open(os.path.join(out, "stored.txt"), "w").write("".join(f"{i}\n" for i in idx))
if regen == "1":
    print(f"stored: {len(idx)} processes")
PY
  echo "setup done: $ROOT (mode $(cat "$ROOT/repro_mode.txt"))"
fi
ROOT="$(cd "$ROOT" && pwd)"; L="$ROOT/repro_lists"
MODE="$(cat "$ROOT/repro_mode.txt")"

# ---------------------------------------------------------------- job files
ntask() { local n; n=$(grep -c . "$1" 2>/dev/null || true); echo "${n:-0}"; }
array_spec() {   # stage -> "list task_script task_root task_arg|extra args|number of array tasks"
  local st="$1" n
  case "$st" in
    stored)  n=$(ntask "$L/stored.txt"); echo "$L/stored.txt ../repro/stored/b_task.sh $ROOT/stored/processes $STORED_PER_TASK||$(( (n + STORED_PER_TASK - 1) / STORED_PER_TASK ))" ;;
    camp)    echo "$L/camp.txt cv_task.sh $ROOT 210000|--hel-rows 120000 --rot-check 200 --seed-offset 0|$(ntask "$L/camp.txt")" ;;
    hf)      echo "$L/hf.txt hf_task.sh $ROOT/heldout_fresh 210000||$(ntask "$L/hf.txt")" ;;
    hf_exc)  echo "$L/hf_exc.txt hf_task.sh $ROOT/heldout_fresh 210000|$(cat "$L/hf_exc.args" 2>/dev/null)|$(ntask "$L/hf_exc.txt")" ;;
    we)      echo "$L/we.txt we_task.sh $ROOT 0||$(ntask "$L/we.txt")" ;;
    rr)      n=$(ntask "$L/rr.txt"); echo "$L/rr.txt rr_task.sh $ROOT 0|--index \${SLURM_ARRAY_TASK_ID} --count 30|$(( (n + 29) / 30 ))" ;;
    hs)      echo "$L/hs.txt hs_task.sh $ROOT/heldout_std 210000||$(ntask "$L/hs.txt")" ;;
    wr)      echo "$L/wr.txt wr_task.sh $ROOT/heldout_std 0||$(ntask "$L/wr.txt")" ;;
    cms)     echo "$L/cms.txt cms_task.sh $ROOT/cms_compare 0||$(ntask "$L/cms.txt")" ;;
    cms_exc) echo "$L/cms_exc.txt cms_task.sh $ROOT/cms_compare 0|$(cat "$L/cms_exc.args" 2>/dev/null)|$(ntask "$L/cms_exc.txt")" ;;
    *) echo "" ;;
  esac
}
header() {   # name cores time mem [array]
  echo "#!/usr/bin/env bash"
  echo "#SBATCH --job-name=$PFX$1"
  echo "#SBATCH --partition=$PARTITION"
  echo "#SBATCH --cpus-per-task=$2"
  echo "#SBATCH --time=$3"
  echo "#SBATCH --mem=$4"
  if [[ -n "${5:-}" ]]; then echo "#SBATCH --array=$5"; echo "#SBATCH --output=$ROOT/jobs/logs/cx-$1-%A_%a.out"
  else echo "#SBATCH --output=$ROOT/jobs/logs/cx-$1-%j.out"; fi
  if [[ -n "$ACCOUNT" ]]; then echo "#SBATCH --account=$ACCOUNT"; fi
  echo "#SBATCH --kill-on-invalid-dep=yes"
  echo "set -euo pipefail"
  echo "unset CV_STORED CV_PARTON CV_AMPGEN CV_FAMILIES CV_SURVEY PYTHONPATH   # inputs come from config.sh only"
  echo "export COMPLETE_LO_ROOT=$ROOT"
}
if [[ "$MODE" == b ]]; then STAGES="${ALL_STAGES/verify_stored /}"; else STAGES="${ALL_STAGES/stored stored_post /}"; fi
[[ -z "$FROM$ONLY" ]] && echo "$KEEPLINKS" > "$ROOT/repro_keeplinks.txt"
[[ "$(cat "$ROOT/repro_keeplinks.txt" 2>/dev/null || echo 0)" == 1 ]] && STAGES="${STAGES/materialize /}"
[[ -s "$L/subset.txt" ]] && STAGES="$(for s in $STAGES; do [[ " $GLOBAL_STAGES " == *" $s "* ]] || echo -n "$s "; done)"
for s in $FROM $ONLY; do [[ " $ALL_STAGES " == *" $s "* ]] || { echo "unknown stage $s (stages: $ALL_STAGES)" >&2; exit 2; }; done
if [[ -n "$ONLY" && -s "$L/subset.txt" && " $GLOBAL_STAGES " == *" $ONLY "* ]]; then
  echo "stage $ONLY needs the full set; this ROOT is a subset run" >&2; exit 2; fi
[[ -z "$TASKS" || -n "$FROM$ONLY" ]] || { echo "--tasks needs --from or --only" >&2; exit 2; }
if [[ -n "$ONLY" ]]; then STAGES="$ONLY"
elif [[ -n "$FROM" ]]; then STAGES="$(echo "$STAGES" | tr ' ' '\n' | sed -n "/^$FROM\$/,\$p" | tr '\n' ' ')"; fi
[[ -n "${STAGES// }" ]] || { echo "no stage selected" >&2; exit 2; }

i=$(ls "$ROOT/repro_jobs" | grep -c '^[0-9][0-9]_' || true); PLAN=()
for st in $STAGES; do
  i=$((i + 1)); nn=$(printf %02d $i); f="$ROOT/repro_jobs/${nn}_${st}.sbatch"
  spec="$(array_spec "$st")"
  if [[ -n "$spec" ]]; then
    IFS='|' read -r head args n <<< "$spec"
    [[ "$n" -gt 0 ]] || { echo "skip $st (no tasks)"; continue; }
    arr="0-$((n - 1))%$THR"; [[ -n "$TASKS" && ( "$st" == "$FROM" || "$st" == "$ONLY" ) ]] && arr="$TASKS"
    read -r lst task troot targ <<< "$head"
    { header "$st" "${CORES[$st]}" "${TIME[$st]}" "${MEM[$st]}" "$arr"
      echo "bash $ROOT/scripts/$task $lst $troot $targ $args"; } > "$f"
    { header "${st}_gate" 1 00:10:00 2G
      echo "bash $ROOT/repro/run_stage.sh gate $ROOT \"\$1\" $st \"\$2\""; } > "$ROOT/repro_jobs/${nn}_${st}_gate.sbatch"
    echo "$arr" > "$ROOT/repro_jobs/${nn}_${st}.array"
    PLAN+=("$st:array:$f")
  else
    { header "$st" "${CORES[$st]}" "${TIME[$st]}" "${MEM[$st]}"
      echo "bash $ROOT/repro/run_stage.sh $st $ROOT"; } > "$f"
    PLAN+=("$st:job:$f")
  fi
  echo "job file $f"
done
[[ $EMIT -eq 1 ]] && { echo "emit only: nothing run"; exit 0; }

# ---------------------------------------------------------------- local: run the stages here, one after the other
expand() {   # array spec "0-9%125" or "3,17" -> task ids
  local s="${1%%%*}" p
  for p in ${s//,/ }; do if [[ "$p" == *-* ]]; then seq "${p%-*}" "${p#*-}"; else echo "$p"; fi; done
}
if [[ "$SCHEDULER" == local ]]; then
  for p in "${PLAN[@]}"; do
    IFS=: read -r st kind f <<< "$p"
    log="$ROOT/jobs/logs/cx-$st-local.out"; echo "$(date -Iseconds) stage $st -> $log"
    if [[ "$kind" == array ]]; then
      if ! expand "$(cat "${f%.sbatch}.array")" | xargs -P "${LOCAL_JOBS:-1}" -I{} \
           env SLURM_ARRAY_TASK_ID={} SLURM_CPUS_PER_TASK="${LOCAL_CORES:-1}" bash -c "bash '$f' >> '$log.{}' 2>&1"; then
        echo "stage $st: a task failed (logs $log.*); fix it, then: $ROOT/repro/make_dataset.sh $ROOT --from $st"; exit 1
      fi
    else
      if ! SLURM_CPUS_PER_TASK="${LOCAL_CORES:-1}" bash "$f" > "$log" 2>&1; then
        echo "stage $st failed (log $log); fix it, then: $ROOT/repro/make_dataset.sh $ROOT --from $st"; exit 1
      fi
    fi
  done
  echo "all stages done: $ROOT"; exit 0
fi

# ---------------------------------------------------------------- slurm: submit the chain
prev=""; ALLJ=""
for p in "${PLAN[@]}"; do
  IFS=: read -r st kind f <<< "$p"
  dep=""; [[ -n "$prev" ]] && dep="--dependency=afterok:$prev"
  jid=$(sbatch --parsable $dep "$f"); jid="${jid%%;*}"
  if [[ "$kind" == array ]]; then
    gid=$(sbatch --parsable --dependency=afterany:$jid "${f%.sbatch}_gate.sbatch" "$jid" "$(cat "${f%.sbatch}.array")")
    gid="${gid%%;*}"
    echo "$st: array $jid, gate $gid"; prev=$gid; ALLJ+=" $jid $gid"
  else
    echo "$st: job $jid"; prev=$jid; ALLJ+=" $jid"
  fi
done
echo "$ALLJ" > "$ROOT/repro_jobs/submitted_$(date +%Y%m%dT%H%M%S).txt"
echo "a failed stage cancels the rest of the chain (--kill-on-invalid-dep); job ids in $ROOT/repro_jobs/submitted_*.txt"
echo "chain submitted; follow with: squeue -u \$USER   logs: $ROOT/jobs/logs/"
