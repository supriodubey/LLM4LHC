#!/usr/bin/env python
"""Loader dry run: checks that the amplitude training code (src/experiments/amplitude/) reads a new Complete-LO
dataset folder. It runs that code itself, read-only and on CPU; any exception gives a non-zero exit.

main does four steps:
  1. composes the training config with Hydra as run.py does (config/<--config-name>, default
     amplitude_qwen2_in_interm_out), plus data.amplitude_dir=<ROOT>, data.parton_dir=<ROOT>/parton and the event
     settings;
  2. runs AmplitudeExperiment.init_physics() and reports the number of processes, training and held out, plus the
     registry checks of registry_findings;
  3. loads about --n-folders folders (random, with at least one held-out folder) through
     AmplitudeData.load_and_preprocess / AmplitudeDataset.load, the training data classes, and runs the experiment's
     own _check_event_counts();
  4. builds the user prompt of each sampled folder with PartonData.init_static_data (the real prompt assembly) for
     the three text encodings
        in-out          use_usr_prompt, proc_str_format=in_out        (madgraph_process)
        in-interm-out   use_usr_prompt, proc_str_format=in_interm_out (proc_str)
        edge-list       in-interm-out + use_diagram_text, diagram_source=edgelists
     by intercepting the user_prompt handed to PartonDataset.init_static_data. Tokenisation and the static tensors
     are skipped: they need the model's EventProcessor. With --llm-dir it also prints the Qwen2 chat-template
     wrapping that StaticDataQwen2.gen_static_inputs applies, using the backbone's tokenizer (CPU, tokenizer only).

Nothing is written into the checkout or the dataset: Python bytecode writing is disabled, cfg.save=false, and
run_dir, where the training code keeps files such as normalization.pt, is a fresh temporary folder below --scratch,
removed at the end.

Stage validate of data/amplitude/complete_lo/generation/README.md runs it (repro/run_stage.sh) when LOADER_PYTHON
and LLM4LHC_DIR are set:
  $LOADER_PYTHON -B loader_dryrun.py --repo $LLM4LHC_DIR --amplitude-dir ROOT --parton-dir ROOT/parton \
      --exclude-file ROOT/parton/test_split_eval.json --dynamic-subsample 100000 --max-events 120000 \
      --amplitude-file data_running_alpha.npy --n-folders 2 --skip-event-count-check --scratch ROOT/tmp
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
import tempfile
import time
import traceback

sys.dont_write_bytecode = True  # never write __pycache__ into the checkout (--repo)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--amplitude-dir", required=True, help="data.amplitude_dir (holds processes/)")
    p.add_argument("--parton-dir", required=True, help="data.parton_dir (holds metadata/, test_split.json)")
    p.add_argument("--repo", required=True, help="the checkout with the amplitude training code (read only)")
    p.add_argument("--config-name", default="amplitude_qwen2_in_interm_out",
                   help="Hydra config in <repo>/config to compose (any amplitude_* config)")
    p.add_argument("--dynamic-subsample", type=int, default=None, help="data.dynamic_subsample")
    p.add_argument("--max-events", type=int, default=None, help="data.max_events_per_process")
    p.add_argument("--amplitude-file", default=None, help="data.amplitude_file")
    p.add_argument("--exclude-file", default=None,
                   help="data.exclude_from_training_file (default: the config's <parton_dir>/test_split.json)")
    p.add_argument("--n-folders", type=int, default=10, help="random folders to load")
    p.add_argument("--folders", nargs="*", default=None, help="load these folders (in addition to the random ones)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--override", action="append", default=[],
                   help="extra Hydra override KEY=VALUE (repeatable), e.g. training.val_batch_size=400")
    p.add_argument("--skip-event-count-check", action="store_true",
                   help="do not run AmplitudeExperiment._check_event_counts (batch-size divisibility)")
    p.add_argument("--llm-dir", default=None,
                   help="backbone dir for rendering the chat template (e.g. <repo>/models/qwen2.5-0.5b); "
                        "omitted: print the bare user prompts only")
    p.add_argument("--scratch", required=True, help="parent of the temporary run_dir")
    p.add_argument("--max-prompt-chars", type=int, default=0,
                   help="truncate printed prompts to this many characters (0: print in full)")
    return p.parse_args()


def banner(title):
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100, flush=True)


def show(label, text, limit):
    body = text if not limit or len(text) <= limit else text[:limit] + f"... [{len(text) - limit} more chars]"
    print(f"--- {label} ({len(text)} chars) ---\n{body}", flush=True)


def main():
    a = parse_args()
    t0 = time.time()
    repo = os.path.abspath(a.repo)
    amp_dir, parton_dir = os.path.abspath(a.amplitude_dir), os.path.abspath(a.parton_dir)
    os.chdir(repo)                      # run.py runs from the repo root
    sys.path.insert(0, repo)            # the code imports itself as src.*

    import logging
    import numpy as np
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    import src.utils.logger as jlog
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("[LOGGER] %(message)s"))
    jlog.LOGGER.addHandler(handler)

    from src.experiments.amplitude.experiment import AmplitudeExperiment
    from src.experiments.amplitude.data import AmplitudeData

    os.makedirs(a.scratch, exist_ok=True)
    run_dir = tempfile.mkdtemp(prefix="loader_dryrun_", dir=a.scratch)
    try:
        overrides = [f"data.amplitude_dir={amp_dir}", f"data.parton_dir={parton_dir}",
                     f"base_dir={repo}", f"run_dir={run_dir}", f"eval_dir={run_dir}", "save=false",
                     "diagram_source=edgelists", "+use_diagram_text=false"]
        if a.dynamic_subsample is not None:
            overrides.append(f"data.dynamic_subsample={a.dynamic_subsample}")
        if a.max_events is not None:
            overrides.append(f"data.max_events_per_process={a.max_events}")
        if a.amplitude_file is not None:
            overrides.append(f"data.amplitude_file={a.amplitude_file}")
        if a.exclude_file is not None:
            overrides.append(f"data.exclude_from_training_file={a.exclude_file}")
        overrides = _fix_overrides(repo, a.config_name, overrides + a.override)
        with initialize_config_dir(config_dir=os.path.join(repo, "config"), version_base=None):
            cfg = compose(config_name=a.config_name, overrides=overrides)
        print("hydra overrides: " + " ".join(overrides))

        banner("CONFIG (data block, prompt keys)")
        print(f"config_name={a.config_name}  run_dir(temp)={run_dir}")
        for k in ("amplitude_dir", "parton_dir", "amplitude_file", "dynamic_subsample", "subsample",
                  "max_events_per_process", "train_events_per_epoch", "train_test_val",
                  "max_val_events_per_process", "max_test_events_per_process", "exclude_from_training_file"):
            print(f"  data.{k} = {OmegaConf.select(cfg, 'data.' + k)}")
        print(f"  use_usr_prompt={cfg.use_usr_prompt} proc_str_format={cfg.get('proc_str_format', '(default in_interm_out)')}"
              f" use_diagram_text={cfg.get('use_diagram_text')} diagram_source={cfg.get('diagram_source')}")
        print(f"  training.batch_size={cfg.training.batch_size} val_batch_size={cfg.training.val_batch_size}")

        # ---------------------------------------------------------------- init_physics
        exp = AmplitudeExperiment(cfg)      # runs the experiment's config checks
        banner("init_physics")
        exp.init_physics()
        procs = dict(cfg.data.procs)
        held = list(cfg.data.exclude_from_training)
        print(f"processes loaded by init_physics : {len(procs)}")
        print(f"  training                       : {len(procs) - len(held)}")
        print(f"  held out                       : {len(held)}")
        print(f"num_processes (processes.json)   : {exp.num_total_processes}")
        print(f"num_particles (particles.json)   : {exp.num_particle_types}")
        print(f"max particles per event          : {exp.n_particles}")
        registry_findings(exp, cfg, procs, held, parton_dir, amp_dir)

        # ---------------------------------------------------------------- sample folders
        rng = random.Random(a.seed)
        folders = sorted(procs)
        chosen = [f for f in (a.folders or [])]
        for f in chosen:
            if f not in procs:
                raise ValueError(f"--folders {f}: not among the folders init_physics found")
        pool = [f for f in folders if f not in chosen]
        rng.shuffle(pool)
        held_set = set(held)
        # at least one held-out folder (if any), the rest random
        if held_set and not any(f in held_set for f in chosen):
            first_held = next(f for f in pool if f in held_set)
            chosen.append(first_held)
            pool.remove(first_held)
        while len(chosen) < max(a.n_folders, len(a.folders or [])) and pool:
            chosen.append(pool.pop())
        # the target standardisation needs training processes of >= 2 multiplicities
        n_out = lambda f: len(exp.processes_meta[f]["outgoing_names"])
        train_ns = {n_out(f) for f in chosen if f not in held_set}
        while len(train_ns) < 2 and pool:
            f = pool.pop()
            if f not in held_set and n_out(f) not in train_ns:
                chosen.append(f)
                train_ns.add(n_out(f))
        sub = {f: procs[f] for f in chosen}
        with open_dict(cfg):
            cfg.data.procs = sub
            cfg.data.exclude_from_training = [f for f in held if f in sub]
        print(f"\nsampled {len(sub)} folders (seed {a.seed}): "
              + ", ".join(f + (" [held out]" if f in held_set else "") for f in sub))

        # ---------------------------------------------------------------- data classes
        banner("AmplitudeData.load_and_preprocess (training data classes, CPU)")
        exp.init_coordinates()
        exp.dtype = getattr(torch, str(cfg.backend.dtype))
        # = AmplitudeExperiment.init_data without _check_code_on_resume (run_dir is a temp dir)
        exp.data = AmplitudeData(cfg=cfg, coordinates=exp.coordinates, dtype=exp.dtype)
        exp.data.load_and_preprocess(processes_meta=exp.processes_meta,
                                     exclude_from_training=list(cfg.data.exclude_from_training),
                                     finetune_split=None)
        exp.n_particles = max(ds.n_momenta for ds in exp.data.datasets)
        for f, ds in zip(sub, exp.data.datasets):
            print(f"{f:28s} proc_id={ds.proc_id:5d} n_part={ds.n_momenta} n_final={ds.n_final} "
                  f"train={len(ds.train_events)} val={len(ds.val_events)} test={len(ds.test_events)} "
                  f"events-shape={tuple(ds.test_events.shape if len(ds.test_events) else ds.train_events.shape)} "
                  f"type_idx={ds.type_idx}")
            for split in ("train", "val", "test"):
                lm, al = getattr(ds, f"{split}_log_me2"), getattr(ds, f"{split}_alpha_s")
                if len(lm):
                    if not (np.all(np.isfinite(lm)) and np.all(np.isfinite(al))):
                        raise ValueError(f"{f}: non-finite log|M|^2 or alpha_s in {split}")
                    print(f"    {split:5s} log|M|^2 [{lm.min():.3f}, {lm.max():.3f}]  "
                          f"alpha_s [{al.min():.5f}, {al.max():.5f}]  "
                          f"target mean {((lm - ds.mu_n) / ds.sigma).mean():+.3f}")
        print(f"target standardisation (fitted on the {len(sub) - len(cfg.data.exclude_from_training)} "
              f"sampled training folders only): {exp.data.target_standardisation}")
        if a.skip_event_count_check:
            print("_check_event_counts: SKIPPED (--skip-event-count-check)")
        else:
            exp._check_event_counts()
            print("_check_event_counts: OK (per-process counts divide the batch sizes)")

        # ---------------------------------------------------------------- prompts
        banner("PROMPTS (PartonData.init_static_data; user_prompt intercepted before tokenisation)")
        prompts = {}
        encodings = (("in-out", dict(use_usr_prompt=True, proc_str_format="in_out", use_diagram_text=False)),
                     ("in-interm-out", dict(use_usr_prompt=True, proc_str_format="in_interm_out", use_diagram_text=False)),
                     ("edge-list", dict(use_usr_prompt=True, proc_str_format="in_interm_out", use_diagram_text=True)))
        for enc, keys in encodings:
            with open_dict(cfg):
                for k, v in keys.items():
                    cfg[k] = v
            captured = {}
            for f, ds in zip(sub, exp.data.datasets):
                def _capture(*args, _f=f, **kw):
                    captured[_f] = kw["user_prompt"]
                ds.init_static_data = _capture          # instance attribute: the class is untouched
            exp.data.init_static_data(processor=None, special_tokens_id={}, vector_embd_config=None,
                                      llm_dir=None, diagram_count_per_proc=None)
            for f in sub:
                prompts.setdefault(f, {})[enc] = captured[f]
        for ds in exp.data.datasets:
            ds.__dict__.pop("init_static_data", None)

        render = None
        if a.llm_dir:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(a.llm_dir)

            def render(user_prompt):            # = StaticDataQwen2.gen_static_inputs, minimalistic_chat_template=false
                msg = [{"role": "system", "content": ""}, {"role": "user", "content": user_prompt}]
                return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) \
                    + "<|event_start|><|event|>"

        for f, ds in zip(sub, exp.data.datasets):
            meta = exp.processes_meta[f]
            n_txt = len(procs[f].get("diagram_text_paths", []))
            img_dir = os.path.join(amp_dir, "processes", f, "diagrams", "without_couplings_adaptive")
            n_img = len([x for x in os.listdir(img_dir) if x.lower().endswith((".png", ".jpg", ".jpeg"))]) \
                if os.path.isdir(img_dir) else 0
            print(f"\n##### {f}  (proc_id {meta['proc_id']}{', held out' if f in held_set else ''}; "
                  f"{n_txt} edge-list files, {n_img} images in without_couplings_adaptive)")
            for enc in ("in-out", "in-interm-out", "edge-list"):
                show(enc, prompts[f][enc], a.max_prompt_chars)
            if render is not None:
                show("edge-list, chat-wrapped (Qwen2 template)", render(prompts[f]["edge-list"]), a.max_prompt_chars)
        print("\nskipped: tokenisation / static tensors (need the model's EventProcessor and special tokens), "
              "image preprocessing (Qwen3-VL processor), one-hot encoding (no text; its table is sized by "
              f"num_processes={exp.num_total_processes})" + ("" if render else ", chat-template wrapping (--llm-dir not given)"))
        print(f"\nDRY RUN OK in {time.time() - t0:.1f} s")
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def _fix_overrides(repo, config_name, overrides):
    """'+key=value' only for keys the composed config lacks, 'key=value' otherwise
    (Hydra refuses '+' on an existing key and a bare override on a missing one)."""
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(config_dir=os.path.join(repo, "config"), version_base=None):
        base = compose(config_name=config_name)
    from omegaconf import OmegaConf
    out = []
    for o in overrides:
        key = o.split("=", 1)[0].lstrip("+")
        exists = OmegaConf.select(base, key, default="__absent__", throw_on_missing=False) != "__absent__"
        out.append((key if exists else "+" + key) + "=" + o.split("=", 1)[1])
    return out


def registry_findings(exp, cfg, procs, held, parton_dir, amp_dir):
    """What init_physics accepts silently: listed-but-missing folders, held-out
    names that are not loaded, ID range."""
    with open(os.path.join(parton_dir, "metadata", "processes.json")) as f:
        pj = json.load(f)
    ids = [p["id"] for p in pj["processes"]]
    names = [p["folder"] for p in pj["processes"]]
    print("registry checks:")
    print(f"  processes.json entries {len(ids)}, ids unique {len(set(ids)) == len(ids)}, "
          f"folders unique {len(set(names)) == len(names)}, "
          f"ids == 0..{pj['num_processes'] - 1}: {sorted(ids) == list(range(pj['num_processes']))}")
    no_file = sorted(set(names) - set(procs))
    print(f"  listed in processes.json but without {cfg.data.amplitude_file} (silently not loaded): "
          f"{len(no_file)}" + (f" e.g. {no_file[:10]}" if no_file else ""))
    excl_file = cfg.data.get("exclude_from_training_file", None)
    if excl_file:
        with open(excl_file) as f:
            split = json.load(f)
        groups = split.get("interpolation", []) + split.get("extrapolation", [])
        named = [g for grp in groups for g in grp.get("folders", [])]
        missing = sorted(set(named) - set(procs))
        print(f"  {excl_file}: {len(groups)} groups ({len(split.get('interpolation', []))} interpolation, "
              f"{len(split.get('extrapolation', []))} extrapolation), {len(set(named))} folders named; "
              f"not loaded (silently dropped from the held-out list): {len(missing)}"
              + (f" e.g. {missing[:10]}" if missing else ""))
        other = sorted(set(split) - {"interpolation", "extrapolation"})
        if other:
            print(f"  NOTE: top-level keys ignored by init_physics: {other}")
    by_n = {}
    for f, m in exp.processes_meta.items():
        if f not in held:
            by_n[len(m["outgoing_names"])] = by_n.get(len(m["outgoing_names"]), 0) + 1
    print(f"  training processes per final-state multiplicity: {dict(sorted(by_n.items()))}")
    no_edges = sorted(f for f in procs if not procs[f].get("diagram_text_paths"))
    print(f"  folders without diagrams/edgelists/*.txt (edge-list encoding would assert): {len(no_edges)}"
          + (f" e.g. {no_edges[:10]}" if no_edges else ""))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        print("\nDRY RUN FAILED", flush=True)
        sys.exit(1)
