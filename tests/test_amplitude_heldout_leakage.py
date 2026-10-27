"""
Held-out processes never enter training, not even a normalisation. CPU check of the real data path
(AmplitudeData.load_and_preprocess, the trainer's set builders) on 5 real processes, gg -> ttH held out, in
the two settings the runs use:

  A. text encoding (in-out), zero-shot: the held-out process has test events only
  B. one-hot with embed_finetuning (the draft's one-hot runs): the held-out process also carries a train / val pool
     for the fine-tune of its process row after the main training (is_finetune_excluded)

In both: (1) the main training and validation sets hold no held-out event; (2) the momentum normalisation
(momentum_scaling=partonic_frame: one global scale and the log shat mean / std, normalization.pt) and (3) the target
standardisation (mu_n = a + b n, sigma, log alpha_s mean / sd; target_standardisation.json) equal an independent
recomputation from the training processes' train events alone -- and (sensitivity) differ from the same
recomputation with the held-out process's events added, so the check would see a leak.

    python tests/test_amplitude_heldout_leakage.py      (CPU only)
"""
import sys
from pathlib import Path

sys.argv = [sys.argv[0]]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

import test_amplitude_type_vectors as T                  # compose / make_experiment of the type-vector tests
from src.experiments.amplitude.data import SCALE_EVENTS_PER_PROCESS, fit_target_standardisation, global_momentum_scale

HELD = T.SMALL["data.exclude_from_training"]              # ["gg_ttxh"]
FAILS = T.FAILS


def folder(ds):
    return Path(ds.data_path).parent.name


def run(label, config, extra):
    print(f"== {label}")
    exp = T.make_experiment(config, {**T.NEW, **T.SMALL, **extra})
    data = exp.data
    held = [ds for ds in data.datasets if folder(ds) in HELD]
    train = [ds for ds in data.datasets if folder(ds) not in HELD]
    T.check(len(held) == 1 and len(train) == 4, f"{len(train)} training processes, held out: {[folder(d) for d in held]}")
    h = held[0]
    finetune = "embed_finetuning.enabled" in extra
    print(f"     held-out {folder(h)}: train {h.train_events.shape[0]:,}, val {h.val_events.shape[0]:,}, "
          f"test {h.test_events.shape[0]:,} events, is_finetune_excluded={h.is_finetune_excluded}")
    if finetune:
        T.check(h.is_finetune_excluded and h.train_events.shape[0] > 0,
                "held-out process carries a fine-tune pool, flagged is_finetune_excluded")
    else:
        T.check(h.train_events.shape[0] == 0 and h.val_events.shape[0] == 0 and h.test_events.shape[0] > 0,
                "held-out process: test events only")

    # (1) main training / validation sets: exactly the training processes' events
    for split, concat in (("train", data._get_concat_train_dataset()), ("val", data._get_concat_val_dataset())):
        want = sum(len(getattr(ds, f"get_{split}_dataset")()) for ds in train)
        T.check(len(concat) == want, f"main {split} set: {len(concat):,} events = the 4 training processes' "
                                     f"{want:,} (held-out {split} events: none)")

    # (2) momentum normalisation, recomputed from the raw training events
    mean, std = data.means[0][0].clone(), data.stds[0][0].clone()
    data.revert_normalization()

    def norm_stats(sets):
        scale = global_momentum_scale(sets, "rms")
        log_shat = torch.cat([ev[:SCALE_EVENTS_PER_PROCESS, 0, 4] for ev in sets])
        return scale, float(log_shat.mean()), float(log_shat.std())

    mine = norm_stats([ds.train_events for ds in train])
    used = (float(std[0]), float(mean[4]), float(std[4]))
    T.check(np.allclose(used, mine, rtol=1e-6, atol=0), f"normalization = training processes only: scale "
            f"{used[0]:.6f}, log shat {used[1]:.4f} +- {used[2]:.4f} (recomputed {mine[0]:.6f}, {mine[1]:.4f} +- {mine[2]:.4f})")
    leak_pool = h.train_events if finetune else h.test_events
    leaky = norm_stats([ds.train_events for ds in train] + [leak_pool])
    T.check(not np.allclose(used, leaky, rtol=1e-6, atol=0),
            f"sensitivity: with the held-out {'fine-tune pool' if finetune else 'test events'} added it would read "
            f"scale {leaky[0]:.6f}, log shat {leaky[1]:.4f} +- {leaky[2]:.4f}")
    data.normalize()

    # (3) target standardisation, recomputed from the training processes' train events
    ts = data.target_standardisation

    def target_stats(dsets, extra_me2=None, extra_as=None):
        by_n = {}
        for ds in dsets:
            by_n.setdefault(ds.n_final, []).append(ds.train_log_me2)
        if extra_me2 is not None:
            by_n.setdefault(h.n_final, []).append(extra_me2)
        a, b, s = fit_target_standardisation(by_n)
        la = np.log(np.concatenate([ds.train_alpha_s for ds in dsets] + ([extra_as] if extra_as is not None else [])))
        return a, b, s, float(la.mean()), float(la.std())

    mine = target_stats(train)
    used = tuple(ts[k] for k in ("a", "b", "sigma", "log_alpha_mean", "log_alpha_sd"))
    T.check(np.allclose(used, mine, rtol=1e-9, atol=0), f"target standardisation = training processes only: "
            f"mu_n = {used[0]:.4f} + {used[1]:.4f} n, sigma {used[2]:.4f}, log alpha_s {used[3]:.4f} +- {used[4]:.4f}")
    me2, als = (h.train_log_me2, h.train_alpha_s) if finetune else (h.test_log_me2, h.test_alpha_s)
    leaky = target_stats(train, me2, als)
    T.check(not np.allclose(used[:3], leaky[:3], rtol=1e-6, atol=0),
            f"sensitivity: with the held-out events added it would read mu_n = {leaky[0]:.4f} + {leaky[1]:.4f} n, "
            f"sigma {leaky[2]:.4f}")


if __name__ == "__main__":
    run("A. in-out, zero-shot (the text runs)", T.CONFIGS["in-out"], {})
    run("B. one-hot with embed_finetuning (the draft's one-hot runs)", T.CONFIGS["one-hot"],
        {"embed_finetuning.enabled": True, "use_usr_prompt": False})
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    sys.exit(1 if FAILS else 0)
