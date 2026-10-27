# Amplitude regression (`exp_type: amplitude`)

The pretrained LLM learns log|M|² of an event. The frozen backbone reads the process prompt once per process (its
keys and values are cached). Trained copies of its layers read the event token `<|event_start|>` and one token per
particle, incoming partons included. A small head reads the last particle token and predicts the standardised
log|M|² of the event. The CFM experiment (`partonlevel/`, the cfm_head) is unchanged: a config selects one or the
other through `exp_type`.

Run a config with `run_scripts/amplitude/train.slurm <dataset> <config> seed=<s> run_name=<name>`
(`run_scripts/amplitude/README.md`). The draft's runs use the dataset `madgraph_default`.

## Files

| file | does |
|---|---|
| `experiment.py` | `AmplitudeExperiment` (a `PartonExperiment`): checks the `amplitude:` block, discovers the amplitude files, builds the model with the `AmplitudeHead`, runs train / fine-tune / evaluation |
| `data.py` | `AmplitudeData` (a `PartonData`): loading, momentum normalisation, target standardisation, loaders, collate |
| `dataset.py` | `AmplitudeDataset`: the train / validation / test rows of one process, the partonic frame |
| `evaluation.py` | `AmplitudeEvaluation`: per-process errors on the test events, seen and held-out processes; `HeldOutMonitor`: the held-out error after every validation |
| `trainer.py` | `AmplitudeTrainer`: the cfm_head trainer plus a call after every validation (the held-out monitor) |

Model side: `src/networks/amplitude_head.py` (the head), `src/models/LLM/particle_adapter.py` (quantum numbers per
particle token, optional), `AlphaSTokenEmbedding` in `src/models/LLM/embedding.py`, the amplitude branch of both
`modeling.py`, and `src/models/LLM/Qwen3VL/static_shape_attention.py` (static-shape text attention for Qwen3-VL,
applied only in amplitude runs).

## Configs

`config/base_amplitude.yaml` holds the shared settings, equal to those of the draft's runs. Each encoding config
composes it and sets only the prompt keys.

| config | encoding |
|---|---|
| `amplitude_qwen2_in_out` | in-out text |
| `amplitude_qwen2_in_interm_out` | in-interm-out text |
| `amplitude_qwen2_edge_list` | edge list (in-interm-out text, then every diagram's edge list) |
| `amplitude_qwen2_onehot` | one-hot + pID emb.; afterwards each held-out process vector is fitted on its own events (`embed_finetuning`) |
| `amplitude_qwen2_onehot_zeroshot` | test only: trained one-hot weights (`finetune.pretrained_ckpt=<run>/models/model_run0.pt`) with the held-out process vectors untrained |
| `amplitude_qwen2_in_out_pid`, `_in_interm_out_pid`, `_edge_list_pid` | the text encoding + pID emb. |
| `amplitude_qwen2_onehot_label_only` | one-hot, the process vector alone (control) |
| `amplitude_qwen2_pid_only` | pID embedding (baseline): no prompt, no process vector |
| `amplitude_qwen3_image` | Qwen3-VL-2B: in-interm-out text, then one picture per diagram with its coupling-order label |

## The `amplitude:` block

| key | draft value | meaning |
|---|---|---|
| `momentum_scaling` | `partonic_frame` | each event in its partonic rest frame, momenta / sqrt(ŝ), plus log ŝ per particle token; also `per_component`, `global_scale`, `global_median` |
| `incoming_slots` | `true` | the incoming partons are particle tokens |
| `alpha_s_input` | `event_token` | log αs of the event at `<|event_start|>`, e = b + w z; also `none`, `particles` |
| `readout` | `last` | the head reads the last particle token; `sum` / `mean` need `incoming_slots: false` |
| `rotation_augmentation` | `true` | one random azimuthal rotation per training event |
| `type_vectors` | `false` | pID embedding for a text / image encoding |
| `onehot_type_vectors` | `true` | one-hot: the particle-type vectors (pID embedding) |
| `onehot_process_vector` | `true` | one-hot: the process vector at `<|event_start|>` |
| `particle_adapter`, `log_alpha_s_into_adapter`, `adapter_gate` | `false` | quantum numbers per particle token |
| `target_standardisation` | `null` | null: μₙ = a + b n and σ fitted on the training processes |
| `allow_one_process_per_batch` | `true` | accept the cfm_head batching, one process per batch |
| `allow_resume_after_code_change` | `false` | a resumed run stops when `src/` changed since it started |

The experiment checks the block when a run starts: an unknown key, a value outside its set or a combination it
cannot honour stops the run with a message.

## Differences from the CFM experiment

- Data: `data.amplitude_dir/processes/<folder>/<data.amplitude_file>`, the four-momenta of every particle, αs and
  |M|² per event. The process and particle registries come from `data.parton_dir/metadata`, as for the cfm_head.
- Sequence: the incoming partons are particle tokens, and no token is stripped.
- Target: log|M|² standardised with μₙ = a + b n for n final-state particles and one σ, fitted on the training
  processes only. The held-out processes enter no fitted statistic.
- Output: one prediction per event and an MSE loss, no CFM sampling. The evaluation writes
  `amplitude_predictions.npz` and `amplitude_metrics.json` into the run folder.
