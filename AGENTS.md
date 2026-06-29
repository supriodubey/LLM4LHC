# AGENTS.md

Quick operational map for AI agents (and humans) working in this repo. Read
`README.md` for the full picture; this file is the short version plus the
conventions to respect.

## What this is

JetLLM: a hybrid pretrained-LLM + conditional-flow-matching (CFM) generative model
for LHC parton-level event simulation. A frozen Qwen2 / Qwen3-VL backbone embeds
particle momenta (not text); an adaptive-LayerNorm CFM head generates particles
autoregressively. The paper studies how the physics *process* is conditioned into
the model.

## Entry point

Everything runs through the single Hydra entry point:

```bash
python run.py --config-name <config>        # train + evaluate (+ optional plotting)
python run.py --config-name <config> training.phases.0.epochs=10   # any field is a CLI override
```

Configs live in `config/` and compose small bases (`base_*.yaml`) with short
per-run override files. Paths resolve from `$JETLLM_ROOT`, `$JETLLM_DATA`,
`$JETLLM_RUNS` (each falls back to a repo-relative default).

## The four studies (and their configs)

- **Process-encoding comparison** — `config/encoding_qwen2_*`, `encoding_qwen3_*`
  (one-hot / in-out / in-interm-out / edge-list / image).
- **Drell–Yan m_Z parameter conditioning** — `config/dy_*`.
- **Finetune-on-holdout data efficiency** — `config/finetune_common` + `finetune_*`.
- **Feynman-diagram graph encoding** — `config/base_graph` + `config/graph_*`.

## Where things live

- `src/experiments/` — experiment lifecycle (`experiment.py`, `partonlevel/`, `trainer.py`).
- `src/models/LLM/<Backbone>/` — per-backbone model code (Qwen2, Qwen3VL).
- `src/networks/` — CFM head (`adacfm.py`), `replacement.py`, prefix-KV cache, classifier, diagram encoder.
- `src/configs/` — typed dataclasses documenting the config surface (training / eval / backend / plotting fields, types, and defaults).
- `evaluation_scripts/` — paper-figure scripts (see the README repro table).
- `data/parton/` — dataset generation (drives MadGraph) + the vendored diagram tools.

## Conventions to respect

- **Fail-loud on config**: a config key that is written but never read must raise,
  naming the offending key and the valid set. No silent defaults, drops, or
  best-effort fallbacks; validate where config meets code.
- **Config-driven**: every tunable lives in YAML; a run reproduces from its config
  plus git hash. Defaults in code are fallbacks, never the source of truth for a run.
- **Per-backbone implementation**: backbone-internal logic (freeze/forward routing,
  which submodule is the ViT or the final norm) lives as a method on that
  `EventGenerator` subclass, not in a shared helper. Duplication across the few
  backbones is preferred over a helper that silently misclassifies a new one.
- **Physics-first**: four-momenta `(E, px, py, pz)` are the ground truth; every
  coordinate system round-trips losslessly. On-shell / pT / ΔR constraints are
  correctness requirements, not style.
- **No unsolicited additions**: never add data series, comparison/baseline curves,
  plot titles/legends/text boxes, or features the user did not ask for. Ask first.
- **Clean code**: remove dead code; type public signatures; no wildcard imports or
  silent exception swallowing; name things after the physics they represent.
