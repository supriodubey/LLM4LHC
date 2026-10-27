"""
Amplitude experiment, data side (CPU):

1. partition: AmplitudeDataset splits events exactly as the parton
   experiment's PartonDataset.load (dynamic_subsample, subsample, held out),
   compared row for row on a synthetic process.
2. static data: for real processes, the amplitude sequence is
   [the chat template of the MadGraph process string] <|event_start|> [one slot
   per particle, incoming first], nothing stripped, particle types from the registry.

    python tests/test_amplitude_data.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from amplitude_paths import AMPLITUDE_DIR, MODELS, ROOT

from src.experiments.amplitude.dataset import AmplitudeDataset  # noqa: E402
from src.experiments.partonlevel.dataset import PartonDataset  # noqa: E402
from src.models.base_config import VectorEmbeddingConfig  # noqa: E402
from src.models.LLM.Qwen2.gen_static_data import StaticDataQwen2  # noqa: E402
from src.models.LLM.Qwen2.processing import EventProcessor  # noqa: E402
from src.utils.coordinates import COORDINATES  # noqa: E402

AMP_DIR = AMPLITUDE_DIR / "processes"
LLM_DIR = MODELS / "qwen2.5-0.5b"
FAILS: list[str] = []


def check(ok: bool, label: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {label}")
    if not ok:
        FAILS.append(label)


def test_partition() -> None:
    print("== partition vs PartonDataset.load")
    rng = np.random.default_rng(0)
    n, n_in, n_out = 5000, 2, 3
    mom = rng.normal(size=(n, n_in + n_out, 4)) * 50
    rows = np.concatenate([mom.reshape(n, -1), rng.uniform(0.08, 0.12, (n, 1)),
                           rng.uniform(1e-8, 1e-4, (n, 1))], axis=1)
    coords = COORDINATES["Fourmomenta"]()
    with tempfile.TemporaryDirectory() as tmp:
        parton_path, amp_path = Path(tmp) / "p" / "momenta.npy", Path(tmp) / "a" / "amp.npy"
        parton_path.parent.mkdir(); amp_path.parent.mkdir()
        np.save(parton_path, mom[:, n_in:])            # CFM files: outgoing only
        np.save(amp_path, rows)
        cases = {
            "dynamic_subsample": {"subsample": None, "dynamic_subsample": 1000,
                                  "train_test_val": [0.6, 0.2, 0.2]},
            "subsample": {"subsample": 2500, "dynamic_subsample": None,
                          "train_test_val": [0.8, 0.0, 0.2]},
        }
        for label, data in cases.items():
            for excluded in (False, True):
                # raw (E, p) of every slot, no extra column: the rows compare with the CFM files
                cfg = OmegaConf.create({"data": data, "amplitude": {
                    "momentum_scaling": "per_component", "incoming_slots": True, "alpha_s_input": "none"}})
                pd = PartonDataset(coords, str(parton_path), [0.0] * n_out, 0, list(range(n_out)),
                                   "x", "x")
                pd.load(cfg, exclude_from_training=excluded)
                ad = AmplitudeDataset(coords, str(amp_path), [0.0] * (n_in + n_out), 0,
                                      list(range(n_in + n_out)), "x", "x", n_incoming=2)
                ad.load(cfg, exclude_from_training=excluded)
                for split in ("train", "val", "test"):
                    a = getattr(ad, f"{split}_events")[:, n_in:]
                    b = getattr(pd, f"{split}_events")
                    same = a.shape == b.shape and torch.equal(a.to(b.dtype), b)
                    # targets ride with their events: log|M|^2 of the same rows
                    rows_used = np.log(rows[:, -1])
                    tgt_ok = np.isin(getattr(ad, f"{split}_log_me2"), rows_used).all()
                    check(same and tgt_ok, f"{label}, held out={excluded}, {split}: "
                                           f"{tuple(a.shape)} rows identical to PartonDataset")


def tokenizer_and_processor():
    from transformers import AutoTokenizer
    tok_plain = AutoTokenizer.from_pretrained(str(LLM_DIR))           # the plain chat template
    tok = AutoTokenizer.from_pretrained(str(LLM_DIR))                 # as construct_model
    tok.add_special_tokens({"additional_special_tokens": ["<|event_start|>"]})
    return tok_plain, EventProcessor(tok), tok.convert_tokens_to_ids("<|event_start|>")


def test_static_data() -> None:
    print("== static data (real processes)")
    tok_plain, processor, ev_id = tokenizer_and_processor()
    particles = {p["name"]: p["id"] for p in
                 json.loads((ROOT / "data/parton/metadata/particles.json").read_text())["particles"]}
    for folder in ("uux_ttxh", "bbx_h", "gg_ttxh"):
        meta = json.loads((AMP_DIR / folder / "metadata.json").read_text())
        names = meta["incoming"] + meta["outgoing"]
        type_idx = [particles[n] for n in names]
        sd = StaticDataQwen2.gen_static_inputs(
            processor=processor, special_tokens_id={"event_start": ev_id},
            event_length=len(names), vector_embd_config=VectorEmbeddingConfig(),
            proc_id=7, type_idx=type_idx, user_prompt=meta["madgraph_process"],
            strip_last_event_token=False)
        ids = sd["input_ids"]
        es = int(sd["event_start_pos_1"][0])
        slots = sd["momenta_pos_1"]
        tag = f"{folder} ({meta['madgraph_process']})"
        check(slots.numel() == len(names), f"{tag}: {len(names)} momentum slots (incoming + outgoing)")
        check(torch.equal(slots, torch.arange(es + 1, es + 1 + len(names))),
              f"{tag}: slots contiguous right after <|event_start|>")
        check(int(slots[-1]) == ids.numel() - 1, f"{tag}: last slot ends the sequence (nothing stripped)")
        check(sd["type_idx"].tolist() == type_idx and torch.equal(sd["type_pos_1"], slots),
              f"{tag}: slot types {names} from the registry, in order")
        chat = tok_plain.apply_chat_template(
            [{"role": "system", "content": ""}, {"role": "user", "content": meta["madgraph_process"]}],
            tokenize=False, add_generation_prompt=True)
        plain = tok_plain(chat, add_special_tokens=False)["input_ids"]
        check(ids[:es].tolist() == plain, f"{tag}: prompt tokens = the chat template of the process ({es} tokens)")
        phys = torch.nonzero(sd["physics_position_mask"]).flatten()
        check(torch.equal(phys, torch.arange(es, es + 1 + len(names))),
              f"{tag}: trained copies fire at <|event_start|> + momentum slots only")


if __name__ == "__main__":
    test_partition()
    test_static_data()
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)
