import os
import json
import re
import yaml
import glob
import math
import torch
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tqdm import tqdm

# =============================================================================
# 1. Imports & ExperimentResult
# =============================================================================



@dataclass
class ExperimentResult:
    """Bundled results from one experiment run."""
    name: str
    run_dir: str = ''
    eval_dir: str = ''
    run_config_path: str = ''

    val_loss_steps: np.ndarray = field(default_factory=lambda: np.array([]))
    val_loss_values: np.ndarray = field(default_factory=lambda: np.array([]))
    train_loss_steps: np.ndarray = field(default_factory=lambda: np.array([]))
    train_loss_values: np.ndarray = field(default_factory=lambda: np.array([]))

    training_batch_size: int | None = None
    training_gradient_accumulation_steps: int | None = None
    world_size: int | None = None
    train_steps_per_epoch: int | None = None
    effective_batch_size: int | None = None
    train_examples_per_epoch: int | None = None

    process_metrics: dict = field(default_factory=dict)

    def get_auc_by_category(self, category):
        return {f: m['auc'] for f, m in self.process_metrics.items()
                if m.get('category') == category and 'auc' in m}

    def get_auc_by_group(self, group_name):
        return {f: m['auc'] for f, m in self.process_metrics.items()
                if m.get('group_name') == group_name and 'auc' in m}

    def get_mean_auc(self, category=None):
        aucs = self.get_auc_by_category(category) if category else {
            f: m['auc'] for f, m in self.process_metrics.items() if 'auc' in m}
        vals = list(aucs.values())
        return float(np.mean(vals)) if vals else float('nan')

    def get_group_mean_aucs(self, category=None):
        group_aucs = defaultdict(list)
        for folder, m in self.process_metrics.items():
            if 'auc' not in m:
                continue
            if category is not None and m.get('category') != category:
                continue
            group_aucs[m.get('group_name', 'unknown')].append(m['auc'])
        return {g: float(np.mean(v)) for g, v in group_aucs.items()}

    def list_groups(self, category=None):
        groups = set()
        for m in self.process_metrics.values():
            if category is None or m.get('category') == category:
                groups.add(m.get('group_name', 'unknown'))
        return sorted(groups)


# =============================================================================
# 2. Data Loading Logic (TensorBoard & JetLLM .pt files)
# =============================================================================

def _is_finite_auc(x):
    """Reject None / non-numeric / NaN / inf so they don't poison downstream stats."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v)


# Regexes used to parse the JetLLM training log (out_{run_idx}.log).
# We partition the log at DDP-init lines (each invocation's first
# JetLLM log line, when DDP is enabled) and within each block check for
# a Phase header to decide whether that invocation performed real
# training.
_PHASE_LOG_RE = re.compile(
    r"=== Phase \d+ \([^)]+\):\s+(\d+)\s+epochs\s+"
    r"\((\d+)\s+steps,\s+(\d+)\s+steps/epoch\)"
)
_WORLD_SIZE_LOG_RE = re.compile(r"DDP initialized: rank=\d+, world_size=(\d+)")


def _resolve_run_config_path(run_dir: str) -> str:
    """Pick the most recent saved config: prefer config.yaml, else the
    config_*.yaml with the largest numeric suffix. The two forms are
    written with identical content at save time; the suffix fallback
    handles directories where config.yaml is missing."""
    config_path = os.path.join(run_dir, "config.yaml")
    if os.path.exists(config_path):
        return config_path

    candidates = glob.glob(os.path.join(run_dir, "config_*.yaml"))
    if not candidates:
        raise FileNotFoundError(
            f"Could not find config.yaml or config_*.yaml in {run_dir}; "
            "cannot reconstruct epoch metadata."
        )

    def _config_suffix(path: str) -> int:
        match = re.search(r"config_(\d+)\.yaml$", os.path.basename(path))
        return int(match.group(1)) if match else -1

    return max(candidates, key=_config_suffix)


def _resolve_training_log_path(run_dir: str, run_idx: int) -> str:
    preferred = os.path.join(run_dir, f"out_{run_idx}.log")
    if os.path.exists(preferred):
        return preferred

    raise FileNotFoundError(
        f"Could not find training log {preferred}; cannot reconstruct epoch axis."
    )


def _split_log_by_invocation(log_text: str) -> list[str]:
    """Split the log at DDP-init boundaries.

    Each JetLLM process invocation that performs DDP init emits exactly
    one `DDP initialized: rank=..., world_size=...` line, and it is the
    FIRST JetLLM log line of that invocation (logged before
    `### Starting experiment`). Splitting at DDP-init lines therefore
    groups all subsequent lines of that invocation — including
    `### Starting experiment` and any `=== Phase N (...) ===` headers —
    into the same block.

    Splitting at `### Starting experiment` instead (an earlier attempt)
    is wrong: it cuts every invocation in two, putting the DDP-init line
    in one block and the Phase header in the next. With them in
    different blocks, no block ever contains both, and
    `_extract_training_world_sizes` returns an empty training-ws list.

    Lines preceding the first DDP-init (typically none, possibly SLURM
    or shell preamble) form a leading block that contributes no ws and
    is later skipped because it has no DDP-init line to match.

    For non-DDP runs (no DDP-init lines at all), this returns the whole
    log as a single block; the caller falls through to the
    world_size=1 default.
    """
    boundaries = [m.start() for m in _WORLD_SIZE_LOG_RE.finditer(log_text)]
    if not boundaries:
        return [log_text]
    if boundaries[0] != 0:
        boundaries = [0] + boundaries
    return [log_text[a:b] for a, b in zip(boundaries, boundaries[1:] + [len(log_text)])]


def _extract_training_world_sizes(log_text: str) -> tuple[list[int], list[int]]:
    """Return (training_ws_values, all_ws_values) from the log.

    An invocation block is treated as a *training* invocation iff it
    contains at least one `=== Phase N (...) ===` header. Resume runs
    that immediately observe Phase completion still emit the header,
    which is correct — those resumes are valid training entry points
    whose world size must match the original (and typically does, since
    they use the same SLURM submission). Pure post-training evaluation
    runs never emit a Phase header and are skipped.
    """
    training_ws: list[int] = []
    all_ws: list[int] = []
    for block in _split_log_by_invocation(log_text):
        ws_in_block = [int(m.group(1)) for m in _WORLD_SIZE_LOG_RE.finditer(block)]
        if not ws_in_block:
            continue
        all_ws.extend(ws_in_block)
        is_training = bool(_PHASE_LOG_RE.search(block))
        if is_training:
            training_ws.extend(ws_in_block)
    return training_ws, all_ws


def _load_training_axis_metadata(
    run_dir: str,
    steps_per_epoch_override: int | None = None,
    world_size_override: int | None = None,
) -> dict[str, int | str]:
    """Reconstruct the per-experiment epoch-axis metadata from saved
    config + training log.

    Overrides
    ---------
    steps_per_epoch_override : int | None
        When set, bypasses log-based extraction. Use this for runs whose
        out_{run_idx}.log no longer contains a `=== Phase N (...) ===`
        header (e.g. older format, log rotated, or partially overwritten
        by a later non-training invocation). If a Phase header is also
        present, the override wins but we log a mismatch warning.
    world_size_override : int | None
        When set, bypasses log-based extraction of the DDP world size.
        Useful for the same recovery scenarios as above.
    """
    config_path = _resolve_run_config_path(run_dir)
    with open(config_path, "r") as f:
        config = yaml.safe_load(f) or {}

    training_cfg = config.get("training", {}) or {}
    backend_cfg = config.get("backend", {}) or {}
    run_idx = int(config.get("run_idx", 0))

    batch_size = training_cfg.get("batch_size")
    if batch_size is None:
        raise ValueError(
            f"{config_path} is missing training.batch_size; cannot use an epoch axis."
        )

    grad_accum = int(training_cfg.get("gradient_accumulation_steps", 1))
    log_path = _resolve_training_log_path(run_dir, run_idx)
    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        log_text = f.read()

    # -----------------------------------------------------------------
    # World size resolution.
    # -----------------------------------------------------------------
    # out_{run_idx}.log is append-only, so it can contain DDP-init lines
    # from any process re-entry into the same run_dir: resumes (training
    # continues at the same ws), or post-training evaluation runs
    # (often a single GPU). The epoch axis only depends on the world
    # size during training; eval-only inits must not poison the
    # metadata.
    #
    # An invocation that trained always emits at least one
    # `=== Phase N (... steps/epoch) ===` header. An eval-only
    # invocation never does. We use Phase headers to disambiguate
    # *only when* there's actually something to disambiguate.
    #
    # Decision rules (in order):
    #   1. Explicit override                       -> use it
    #   2. All logged ws values agree              -> use that value (no ambiguity)
    #   3. ws values disagree, training subset agrees -> use training value, info log
    #   4. ws values disagree, training subset disagrees -> error (real ambiguity)
    #   5. ws values disagree, no training subset detected -> error (need override)
    #   6. No DDP init logged, backend.ddp=true    -> error
    #   7. No DDP init logged, backend.ddp=false   -> world_size=1
    training_ws, all_ws = _extract_training_world_sizes(log_text)
    ddp_enabled = bool(backend_cfg.get("ddp", False))

    if world_size_override is not None:
        world_size = int(world_size_override)
        if all_ws and len(set(all_ws)) == 1 and all_ws[0] != world_size:
            print(
                f"  [Warning] world_size override ({world_size}) differs from "
                f"the log's logged value ({all_ws[0]}). Using override."
            )
    elif not all_ws and ddp_enabled:
        raise ValueError(
            f"{log_path} does not record a DDP world_size, but backend.ddp=true. "
            "Cannot compute the effective batch size needed for epoch-axis plotting. "
            "If the log was rotated or overwritten, supply `world_size: <N>` for "
            "this experiment in the YAML config to override."
        )
    elif all_ws and len(set(all_ws)) == 1:
        # All logged invocations agree on world size. No training/eval
        # ambiguity to resolve — the value is unambiguous regardless of
        # whether a Phase header is present.
        world_size = all_ws[0]
    elif training_ws:
        # Multiple distinct ws values but we can isolate the training ones.
        unique_training_ws = sorted(set(training_ws))
        if len(unique_training_ws) > 1:
            raise ValueError(
                f"{log_path} records multiple distinct DDP world sizes during "
                f"training invocations: {unique_training_ws} (in order: {training_ws}). "
                "This run was likely resumed on a different node count. The "
                "TensorBoard step axis is continuous across resumes but the "
                "effective batch size is not, so an epoch axis would silently "
                "misalign across the resume boundary. Supply `world_size: <N>` "
                "for this experiment in the YAML config to force a value."
            )
        world_size = unique_training_ws[0]
        non_training_ws = sorted(set(all_ws) - {world_size})
        if non_training_ws:
            print(
                f"  -> Ignoring world sizes from non-training invocations "
                f"(post-training eval-only runs): {non_training_ws}. "
                f"Using main-training world_size={world_size}."
            )
    elif all_ws:
        # ws values disagree and we couldn't isolate a training invocation
        # (no Phase header anywhere). Genuine ambiguity — require override.
        raise ValueError(
            f"{log_path} contains multiple distinct DDP world sizes "
            f"{sorted(set(all_ws))} but no `=== Phase N (...) ===` header, so we "
            "cannot determine which invocation produced the training steps. "
            "Supply `world_size: <N>` for this experiment in the YAML config "
            "to force a value."
        )
    else:
        # No DDP init at all, no override, ddp not enabled.
        world_size = 1

    # -----------------------------------------------------------------
    # steps/epoch resolution.
    # -----------------------------------------------------------------
    # On phased runs, head / replacement / full phases have different steps/epoch
    # (head iterates a cached subset, full iterates the whole dataset).
    # max() picks the full-training phase, which is what the displayed
    # val curve mostly reflects after _trim_to_main_training cuts the
    # embed-finetune tail.
    #
    # On resume, Phase header lines get re-logged; `set()` collapses
    # duplicates from same-config resumes. A genuine multi-phase config
    # with different values is what `ignored_phase_steps` reports.
    phase_steps = [int(m[2]) for m in _PHASE_LOG_RE.findall(log_text)]

    if steps_per_epoch_override is not None:
        steps_per_epoch = int(steps_per_epoch_override)
        if phase_steps:
            unique_phase_steps = sorted(set(phase_steps))
            log_dominant = max(unique_phase_steps)
            if steps_per_epoch != log_dominant:
                print(
                    f"  [Warning] steps_per_epoch override ({steps_per_epoch}) "
                    f"differs from log's dominant phase value ({log_dominant}). "
                    f"Using override."
                )
    elif phase_steps:
        unique_phase_steps = sorted(set(phase_steps))
        steps_per_epoch = max(unique_phase_steps)
        ignored_phase_steps = [s for s in unique_phase_steps if s != steps_per_epoch]
        if ignored_phase_steps:
            # NOTE: these are earlier-phase values (head / replacement), not
            # embed-finetuning. Embed-FT runs in a separate Trainer that
            # does not emit the `=== Phase N (...) ===` header.
            print(
                f"  -> Ignoring earlier-phase steps/epoch values: {ignored_phase_steps}; "
                f"using dominant phase steps/epoch={steps_per_epoch}."
            )
    else:
        # Defensive: try the runtime field (in practice it's never on disk
        # since it's set at Trainer init, after _save_config has already
        # written config.yaml — but check it anyway in case that changes).
        spe = training_cfg.get("iterations_per_epoch")
        if spe is None:
            raise ValueError(
                f"{log_path} contains no `=== Phase N (...) ===` header. This "
                "can happen if the log was rotated or partially overwritten by "
                "a later non-training invocation (post-training eval, "
                "post-hoc plotting, etc.). Supply `steps_per_epoch: <N>` for "
                "this experiment in the YAML config to override.\n"
                f"  Run dir: {run_dir}\n"
                f"  Compute steps/epoch as: ceil(n_train_events / "
                f"(batch_size * gradient_accumulation_steps * world_size)) "
                f"with batch_size={int(batch_size)}, grad_accum={grad_accum}, "
                f"world_size={world_size}."
            )
        steps_per_epoch = int(spe)

    batch_size = int(batch_size)
    effective_batch_size = batch_size * grad_accum * world_size
    train_examples_per_epoch = steps_per_epoch * effective_batch_size

    return {
        "config_path": config_path,
        "run_idx": run_idx,
        "batch_size": batch_size,
        "gradient_accumulation_steps": grad_accum,
        "world_size": world_size,
        "steps_per_epoch": int(steps_per_epoch),
        "effective_batch_size": effective_batch_size,
        "train_examples_per_epoch": train_examples_per_epoch,
    }


def load_experiment(
    name: str,
    run_dir: str,
    eval_dir: str,
    test_split_path: str,
    process_catalog_path: str = '',
    exclude_2to1: bool = True,
    use_post_json: bool = False,
    steps_per_epoch_override: int | None = None,
    world_size_override: int | None = None,
) -> ExperimentResult:

    eval_dir = eval_dir or run_dir
    axis_meta = _load_training_axis_metadata(
        run_dir,
        steps_per_epoch_override=steps_per_epoch_override,
        world_size_override=world_size_override,
    )

    print(f"\n[{name}]")
    print(f"  -> Training logs directory: {run_dir}")
    print(f"  -> Classifier results directory: {eval_dir}")
    classifier_source = (
        os.path.join(eval_dir, "classifier_results_post.json")
        if use_post_json
        else os.path.join(eval_dir, "classifier_results", "classifier_*.pt")
    )
    print(f"  -> Classifier source: {classifier_source}")
    print(
        "  -> Epoch axis metadata (main training only): "
        f"batch_size={axis_meta['batch_size']}, "
        f"grad_accum={axis_meta['gradient_accumulation_steps']}, "
        f"world_size={axis_meta['world_size']}, "
        f"steps/epoch={axis_meta['steps_per_epoch']}, "
        f"effective_batch={axis_meta['effective_batch_size']}, "
        f"examples/epoch={axis_meta['train_examples_per_epoch']}"
    )

    # -----------------------------
    # CATEGORY LOOKUP
    # -----------------------------
    cat_lookup = {}
    if os.path.exists(test_split_path):
        with open(test_split_path, 'r') as f:
            test_split = json.load(f)
        for i, group in enumerate(test_split.get('interpolation', []), start=1):
            for folder in group['folders']:
                cat_lookup[folder] = ('interpolation', f'I{i}')
        for i, group in enumerate(test_split.get('extrapolation', []), start=1):
            for folder in group['folders']:
                cat_lookup[folder] = ('extrapolation', f'E{i}')

        # Validate: if the file claims to define hold-out groups but
        # cat_lookup came out empty, the schema is wrong (e.g. `folder`
        # vs `folders`). Silent fall-through would silently bucket every
        # process as 'training' and zero out interp/extrap rows.
        has_groups = bool(test_split.get('interpolation') or test_split.get('extrapolation'))
        if has_groups and not cat_lookup:
            raise ValueError(
                f"{test_split_path} contains interpolation/extrapolation entries "
                f"but produced an empty category lookup. Check that each group "
                f"has a 'folders' key (plural) holding a list of folder names."
            )
    else:
        print(f"  [Warning] Could not find {test_split_path}. Defaulting to 'training'.")

    # -----------------------------
    # TOPOLOGY LOOKUP
    # -----------------------------
    topo_lookup = {}
    if process_catalog_path and os.path.exists(process_catalog_path):
        with open(process_catalog_path, 'r') as f:
            catalog = json.load(f)
        for entry in catalog:
            topo_lookup[entry['folder']] = len(entry.get('outgoing', []))
    elif exclude_2to1:
        # Fail loud rather than silently include 2->1 processes when the
        # user asked to exclude them. 2->1 AUCs can differ materially
        # from 2->N>=2 and would shift the displayed means without
        # anyone noticing.
        raise ValueError(
            f"exclude_2to1=True requires a valid process_catalog_path "
            f"(got process_catalog_path={process_catalog_path!r}, "
            f"exists={bool(process_catalog_path) and os.path.exists(process_catalog_path)}). "
            f"Either set the path correctly in the YAML, or set "
            f"exclude_2to1: false to keep all processes."
        )

    # -----------------------------
    # TENSORBOARD LOSS
    # -----------------------------
    tb_dir = os.path.join(run_dir, "tensorboard")
    train_steps, train_vals, val_steps, val_vals = [], [], [], []

    if os.path.exists(tb_dir):
        try:
            ea = EventAccumulator(
                tb_dir,
                size_guidance={'scalars': 0},
                purge_orphaned_data=False,
            )
            ea.Reload()

            if 'global/train/loss' in ea.Tags()['scalars']:
                e = ea.Scalars('global/train/loss')
                train_steps = np.array([x.step for x in e])
                train_vals = np.array([x.value for x in e])

            if 'global/val/loss' in ea.Tags()['scalars']:
                e = ea.Scalars('global/val/loss')
                val_steps = np.array([x.step for x in e])
                val_vals = np.array([x.value for x in e])

        except Exception as e:
            print(f"  [Error] TensorBoard read failed: {e}")
    else:
        print(f"  [Warning] Missing TensorBoard dir: {tb_dir}")

    # -----------------------------
    # PROCESS METRICS
    # -----------------------------
    process_metrics = {}
    n_loaded = 0
    n_nan_auc = 0
    n_no_auc_key = 0
    n_load_err = 0

    # ============================================================
    # OPTION A: NEW JSON FORMAT (classifier_results_post.json)
    # ============================================================
    if use_post_json:
        json_path = os.path.join(eval_dir, "classifier_results_post.json")

        if not os.path.exists(json_path):
            print(f"  [Warning] post-json not found: {json_path}")
        else:
            print(f"  -> Loading post-json: {json_path}")
            with open(json_path, 'r') as f:
                data = json.load(f)

            for proc_name, results in data.items():
                if 'auc' not in results:
                    n_no_auc_key += 1
                    continue

                # Drop NaN AUCs (post_hoc_eval writes NaN for
                # never-improved or degenerate-split lanes). They should
                # not contribute to means.
                if not _is_finite_auc(results['auc']):
                    n_nan_auc += 1
                    continue

                cat, grp = cat_lookup.get(proc_name, ('training', 'training'))

                process_metrics[proc_name] = {
                    'auc': float(results['auc']),
                    'category': cat,
                    'group_name': grp,
                    'n_outgoing': topo_lookup.get(proc_name),
                }
                n_loaded += 1

    # ============================================================
    # OPTION B: OLD .pt FORMAT
    # ============================================================
    else:
        pt_files = glob.glob(os.path.join(eval_dir, "classifier_results", "classifier_*.pt"))

        if not pt_files:
            print(f"  [Warning] No .pt files found.")

        for pt_file in tqdm(pt_files, desc="  -> Loading .pt files", leave=False):
            proc_name = os.path.basename(pt_file).replace("classifier_", "").replace(".pt", "")

            try:
                state = torch.load(pt_file, map_location="cpu", weights_only=False)
                results = state.get("results", {})

                if "auc" not in results:
                    n_no_auc_key += 1
                    continue

                if not _is_finite_auc(results['auc']):
                    n_nan_auc += 1
                    continue

                cat, grp = cat_lookup.get(proc_name, ('training', 'training'))

                process_metrics[proc_name] = {
                    'auc': float(results['auc']),
                    'category': cat,
                    'group_name': grp,
                    'n_outgoing': topo_lookup.get(proc_name),
                }
                n_loaded += 1

            except Exception as e:
                n_load_err += 1
                print(f"\n  [Error] Could not load {pt_file}: {e}")

    # -----------------------------
    # FILTER 2->1
    # -----------------------------
    n_dropped_2to1 = 0
    if exclude_2to1:
        # By construction, topo_lookup is non-empty whenever
        # exclude_2to1=True (the earlier guard would have raised
        # otherwise). Still defensive.
        if topo_lookup:
            dropped = [p for p, m in process_metrics.items() if m.get('n_outgoing') == 1]
            for p in dropped:
                del process_metrics[p]
            n_dropped_2to1 = len(dropped)

    # -----------------------------
    # COVERAGE / DIAGNOSTICS
    # -----------------------------
    print(f"  -> Loaded {len(process_metrics)} process AUCs "
          f"(skipped: NaN={n_nan_auc}, no_auc_key={n_no_auc_key}, "
          f"load_err={n_load_err}, dropped 2->1={n_dropped_2to1})")

    # If we have a category lookup, also report how many of the expected
    # hold-out processes actually made it into process_metrics.
    if cat_lookup:
        expected_holdout = {p for p, (cat, _) in cat_lookup.items()
                            if cat in ('interpolation', 'extrapolation')}
        loaded_holdout = {p for p, m in process_metrics.items()
                          if m.get('category') in ('interpolation', 'extrapolation')}
        missing = expected_holdout - loaded_holdout
        if missing:
            preview = sorted(missing)[:5]
            preview_str = ", ".join(preview)
            if len(missing) > 5:
                preview_str += ", ..."
            print(f"  [Warning] {len(missing)}/{len(expected_holdout)} hold-out "
                  f"processes have no AUC result. First few: [{preview_str}]")

    return ExperimentResult(
        name=name,
        run_dir=run_dir,
        eval_dir=eval_dir,
        run_config_path=axis_meta["config_path"],
        train_loss_steps=train_steps,
        train_loss_values=train_vals,
        val_loss_steps=val_steps,
        val_loss_values=val_vals,
        training_batch_size=int(axis_meta["batch_size"]),
        training_gradient_accumulation_steps=int(axis_meta["gradient_accumulation_steps"]),
        world_size=int(axis_meta["world_size"]),
        train_steps_per_epoch=int(axis_meta["steps_per_epoch"]),
        effective_batch_size=int(axis_meta["effective_batch_size"]),
        train_examples_per_epoch=int(axis_meta["train_examples_per_epoch"]),
        process_metrics=process_metrics
    )

# =============================================================================
# 3. Plotting Functions
# =============================================================================

# Okabe-Ito: colorblind-safe, standard for physics/ML papers.
# Extended with two additional distinct colors (brown, deep purple) so
# comparisons of up to 10 curves don't wrap around and produce visually
# identical entries (e.g. two dark blues). The first 8 entries are
# unchanged, so any plot with <= 8 experiments looks identical to before.
OKABE_ITO = ['#0072B2', '#D55E00', '#009E73', '#CC79A7',
             '#E69F00', '#56B4E9', '#F0E442', '#000000',
             '#A65628', '#5E3C99']


def _trim_to_main_training(steps, vals):
    """Cut the curve at the first step regression — that's where embed
    finetuning starts (fresh Trainer, step counter resets to 0).

    Multi-phase main training keeps a continuous global step axis via the
    trainer's `phase_step_offset`, so phase boundaries do NOT produce a
    regression. Only the embed-finetune `finetune()` call (separate
    Trainer instance) resets `global_step` to 0, which is exactly what
    we cut at.
    """
    if len(steps) == 0:
        return np.asarray(steps), np.asarray(vals)
    steps = np.asarray(steps)
    vals = np.asarray(vals)
    diff = np.diff(steps)
    regress = np.where(diff < 0)[0]
    cut = (regress[0] + 1) if len(regress) else len(steps)
    return steps[:cut], vals[:cut]
