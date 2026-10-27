# Amplitude-regression figures

Figures of the amplitude regression (`exp_type: amplitude`, `src/experiments/amplitude/`), one script per plot type.
Each script reads the result files of the runs and writes PNG + PDF in the paper's look: every text prints at 9 pt,
ticks inward, no titles (a legend title says what a plot shows).

| script | draws | reads per run |
|---|---|---|
| `plot_amplitude_val_loss.py` | validation loss: the MSE of log\|M\|² at every epoch end, seen processes (validation split) and held-out processes (zero-shot); `curves/mse` every run, `curves/mse_seeds` the three text encodings without the pID embedding over seeds 0–2 (mean and range) | `held_out_curve.json` |
| `plot_amplitude_distributions.py` | distributions over processes of the per-process MSE and median \|Δ\|: rows = encodings, columns = seen / held-out or held-out interpolation / extrapolation; grey without, colour with the pID embedding | `amplitude_metrics.json` |
| `plot_amplitude_per_process.py` | the MSE and median \|Δ\| of every held-out process, in two rows (interpolation, extrapolation) | `amplitude_metrics.json` |
| `plot_amplitude_scatter.py` | predicted vs true log\|M\|² of the test events of three processes (seen, held-out interpolation, held-out extrapolation), one plot per run and process | `amplitude_predictions.npz` |
| `plot_amplitude_channels.py` | the 2 → 2 processes by the channels of their target's Feynman diagrams, s-channel only and t/u-channel only: `channels/mse_grid_channels_{s,tu}` the per-process MSE as `distributions/mse_grid`, columns seen / held-out; `channels/per_process_mse` every process and run, one row per class; `channels/per_process_mse_edge` the same rows with the baseline and edge-list without (mean over seeds 0–2 with the seed range) and with the pID embedding | `amplitude_metrics.json`; from the dataset, per process `metadata.json` and the diagram edge lists |
| `plot_amplitude_nearest_relative.py` | a held-out process next to its nearest training process (one boson exchanged): over the test events of edge-list without the pID embedding, seed 0, the true and the predicted log\|M\|² of the held-out process and the true log\|M\|² of the training process; `nearest_relative/zhh` (d d̄ → Z H H vs d d̄ → Z Z H), `nearest_relative/www` (u d̄ → W⁺ W⁺ W⁻ vs u d̄ → W⁺ Z Z) | `amplitude_predictions.npz` |

`amplitude_plotting.py` holds what the scripts share: the runs and their names, labels and colours, the held-out
groups, and the style (`paper.mplstyle`).

## Runs

The scripts read the runs under `--runs` (default `$JETLLM_RUNS`) as `<experiment>/<run name>`. Train them with
`run_scripts/amplitude/train.slurm madgraph_default <config> seed=<s> run_name=<run name>`:

| encoding | without the pID embedding | with the pID embedding |
|---|---|---|
| in-out | `amplitude_qwen2_in_out`, `inout_pf_last_as_rot_seed{0,1,2}` | `amplitude_qwen2_in_out_pid`, `inout_pf_last_as_rot_tv_seed0` |
| in-interm-out | `amplitude_qwen2_in_interm_out`, `iio_pf_last_as_rot_seed{0,1,2}` | `amplitude_qwen2_in_interm_out_pid`, `iio_pf_last_as_rot_tv_seed0` |
| edge-list | `amplitude_qwen2_edge_list`, `edge_pf_last_as_rot_seed{0,1,2}` | `amplitude_qwen2_edge_list_pid`, `edge_pf_last_as_rot_tv_seed0` |
| one-hot | `amplitude_qwen2_onehot_label_only`, `onehot_pf_last_as_rot_notv_noft_seed0` | `amplitude_qwen2_onehot`, `onehot_pf_last_as_rot_seed{0,1,2}` (training curve); `amplitude_qwen2_onehot_zeroshot`, `onehot_pf_last_as_rot_seed{0,1,2}_zeroshot` (test, with `finetune.pretrained_ckpt=<the trained run>/models/model_run0.pt`) |
| pID embedding (baseline) | | `amplitude_qwen2_pid_only`, `onehot_pf_last_as_rot_species_seed0` |

The one-hot test results come from the zero-shot runs, which test the held-out processes on the same events as the
text encodings. Held-out processes and their types come from `data/parton/test_split.json`; the same-sign
charm-bottom processes count as interpolation (with m_c = 0 in the data each is a relabeling of a training process).

## Running

```bash
export JETLLM_RUNS=<folder of the runs>
python evaluation_scripts/amplitude/plot_amplitude_val_loss.py      --output-base plots/amplitude
python evaluation_scripts/amplitude/plot_amplitude_distributions.py --output-base plots/amplitude
python evaluation_scripts/amplitude/plot_amplitude_per_process.py   --output-base plots/amplitude
python evaluation_scripts/amplitude/plot_amplitude_scatter.py       --output-base plots/amplitude
python evaluation_scripts/amplitude/plot_amplitude_nearest_relative.py --output-base plots/amplitude
export JETLLM_AMPLITUDES=<amplitude data folder, holds processes/<process>/>
python evaluation_scripts/amplitude/plot_amplitude_channels.py      --output-base plots/amplitude
```

`plot_amplitude_channels.py` reads the process folders of the dataset under `--amplitudes` (default
`$JETLLM_AMPLITUDES`, the variable of the training configs).

The style uses LaTeX for every text (`text.usetex`), with the `mathdesign` package (Bitstream Charter). Other
matplotlib versions than 3.10 may draw text by single pixels differently. With the packages of
`run_scripts/amplitude/requirements.txt` the figures equal the draft's, except that cell borders of the scatter plots
can lie one pixel apart: the draft drew them with another build of the same matplotlib version.
