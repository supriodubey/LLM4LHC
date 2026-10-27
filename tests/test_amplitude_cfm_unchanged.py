"""
CPU check that the amplitude branch leaves the CFM path of the cfm_head unchanged, bit for bit: the working tree
against the cfm_head commit the branch starts from (amplitude_paths.CFM_HEAD_COMMIT, its src/ taken from git into
a temporary folder). One worker process per tree (this file with --worker <tree>, CPU, float32) builds the CFM
model with a fixed seed through that tree's own get_llm, for the prompt and the one-hot encoding, and records

1. the parameters after construction;
2. the CFM loss and the gradient of every parameter on a fixed batch;
3. the CFM collate output of the same static data (PartonData._get_collate_fct with rotation, seeded).

The parent compares the two records bit for bit (dtype, shape and sha256 of the bytes of every tensor).
Qwen2.5-0.5B by default; --qwen3vl: Qwen3-VL-2B with the prompt, the prompt with diagram images and one-hot.
The temporary folder holds the extracted tree, the records and the model copies get_llm saves; it is removed
at the end.

    python tests/test_amplitude_cfm_unchanged.py
    python tests/test_amplitude_cfm_unchanged.py --qwen3vl     # Qwen3-VL-2B: more memory and time
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

AP = argparse.ArgumentParser()
AP.add_argument("--qwen3vl", action="store_true", help="Qwen3-VL-2B instead of Qwen2.5-0.5B")
AP.add_argument("--worker", metavar="TREE", help="worker: the repo tree whose src/ it runs")
AP.add_argument("--out", help="worker: the record file it writes")
AP.add_argument("--tmp", help="worker: the folder for the model copies get_llm saves")
AP.add_argument("--models", help="worker: the folder of the pretrained models")
AP.add_argument("--amplitude-dir", dest="amplitude_dir", help="worker: the amplitude dataset (diagram images)")
ARGS = AP.parse_args()
if ARGS.worker is not None and None in (ARGS.out, ARGS.tmp, ARGS.models, ARGS.amplitude_dir):
    AP.error("--worker needs --out, --tmp, --models and --amplitude-dir")

CASES = ("prompt", "prompt + images", "one-hot") if ARGS.qwen3vl else ("prompt", "one-hot")
FAILS: list[str] = []


def check(ok: bool, label: str) -> None:
    print(f"  {'ok  ' if ok else 'FAIL'} {label}", flush=True)
    if not ok:
        FAILS.append(label)


# ---------------------------------------------------------------- worker: one tree
def worker() -> None:
    """The CFM model, loss, gradients and collate output of the tree ARGS.worker, as digests in ARGS.out."""
    root = Path(ARGS.worker).resolve()
    sys.path.insert(0, str(root))
    import torch
    from src.experiments.partonlevel.data import PartonData
    from src.networks.adacfm import AdaLNCFMHead
    from src.utils.coordinates import COORDINATES
    if ARGS.qwen3vl:
        from src.models.LLM.Qwen3VL.construct_model import get_llm
        from src.models.LLM.Qwen3VL.gen_static_data import StaticDataQwen3VL as StaticData
        llm_dir, cond_dim, n_layers = Path(ARGS.models) / "qwen3-vl-2b", 2048, 2
    else:
        from src.models.LLM.Qwen2.construct_model import get_llm
        from src.models.LLM.Qwen2.gen_static_data import StaticDataQwen2 as StaticData
        llm_dir, cond_dim, n_layers = Path(ARGS.models) / "qwen2.5-0.5b", 896, 6

    def digest(t: torch.Tensor) -> str:
        """dtype, shape and sha256 of the bytes: equal digests = bit-identical tensors."""
        t = t.detach().cpu().contiguous()
        return (f"{t.dtype}|{tuple(t.shape)}|"
                + hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest())

    coords = COORDINATES["LogPtPhiEtaLogM2"]()
    head_kw = dict(sampling_config={"rtol": 1e-5, "atol": 1e-7, "method": "dopri5"},
                   hidden_dim=128, cond_dim=cond_dim, time_embed_dim=64, n_layers=n_layers,
                   zero_init_output=False, initializer_range=0.1, dropout=0.0,
                   coordinates_num_angles=coords.num_angles, angles_to_trigonometry=True)
    images = None
    if ARGS.qwen3vl:
        image_dir = Path(ARGS.amplitude_dir) / "processes" / "uux_ttxh" / "diagrams" / "without_couplings_adaptive"
        paths = sorted(str(p) for p in image_dir.glob("*.png"))
        if not paths:
            raise FileNotFoundError(f"no diagram images in {image_dir}")
        images = PartonData._load_images(None, paths, str(llm_dir), logging.getLogger("cfm"))
    record: dict[str, dict[str, dict[str, str]]] = {}
    for prompt in (True, False):
        tag = "prompt" if prompt else "one-hot"
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory(dir=ARGS.tmp) as save_dir:     # get_llm saves a model copy there
            model, processor = get_llm(
                LLM_DIR=str(llm_dir), SAVE_DIR=save_dir, head=AdaLNCFMHead(**head_kw),
                model_config={"from_scratch": False, "num_process_tokens": 1501, "num_type_tokens": 30,
                              "use_usr_prompt": prompt, "angles_to_trigonometry": True,
                              "coordinates_num_angles": coords.num_angles},
                attn_implementation="sdpa", dtype=torch.float32, device="cpu", logger=None)
        model.set_coordinates(coords)
        model.set_multi_dtype(momentum_embedding_dtype=torch.float32, base_dtype=torch.float32,
                              head_dtype=torch.float32)
        model.set_attn_implementation("sdpa")
        record[tag] = {"param": {name: digest(p) for name, p in model.state_dict().items()}}
        ev_id = model.special_token_id["event_start"]
        vec = model.exp_config.vector_embedding_config
        for with_images in ((False, True) if images is not None and prompt else (False,)):
            case = tag + (" + images" if with_images else "")
            sd = StaticData.gen_static_inputs(
                processor=processor, special_tokens_id={"event_start": ev_id}, event_length=3,
                vector_embd_config=vec, proc_id=5, type_idx=[3, 4, 5],
                user_prompt="u u~ > t t~ h" if prompt else "", strip_last_event_token=True,
                **(dict(image=images[0], image_grid=images[1]) if with_images else {}))
            # loss and gradients: B events of the process as B rows, fixed momenta and CFM draws
            B, L = 2, sd["input_ids"].numel()
            g = torch.Generator().manual_seed(0)
            n_in, n_pred = sd["momenta_pos_1"].numel(), sd["pred_pos_1"].numel()
            rows = torch.arange(B)
            kw = {"input_ids": sd["input_ids"].expand(B, L).clone(),
                  "momenta": torch.randn(1, B * n_in, 4, generator=g),
                  "momenta_pos_0": rows.repeat_interleave(n_in), "momenta_pos_1": sd["momenta_pos_1"].repeat(B),
                  "event_start_pos_0": rows, "event_start_pos_1": sd["event_start_pos_1"].repeat(B),
                  "pred_pos_0": rows.repeat_interleave(n_pred), "pred_pos_1": sd["pred_pos_1"].repeat(B),
                  "xt": torch.randn(B * n_pred, 4, generator=g), "t": torch.rand(B * n_pred, 1, generator=g),
                  "cfm_labels": torch.randn(B * n_pred, 4, generator=g)}
            if not ARGS.qwen3vl:                    # Qwen3-VL builds its 3D (mRoPE) positions itself
                kw["position_ids"] = sd["position_ids"].expand(B, L).clone()
            for name in ("proc", "type"):           # one-hot: the process and particle-type vectors
                if sd.get(name + "_pos_1") is not None and sd[name + "_pos_1"].numel():
                    n = sd[name + "_pos_1"].numel()
                    kw[name + "_pos_0"] = rows.repeat_interleave(n)
                    kw[name + "_pos_1"] = sd[name + "_pos_1"].repeat(B)
                    kw[name + "_idx"] = sd[name + "_idx"].repeat(B).long()
            if with_images:
                kw.update(pixel_values=images[0].repeat(B, 1), image_grid_thw=images[1].repeat(B, 1))
            model.zero_grad(set_to_none=True)
            loss = model(**kw)["loss"]
            loss.mean().backward()
            record[case] = {**record.get(case, {}),
                            "loss": {"loss": digest(loss), "mean": f"{loss.mean().item():.6f}"},
                            "grad": {name: digest(p.grad) for name, p in model.named_parameters()
                                     if p.grad is not None}}
            # collate: six events of the same static data, rotation on, seeded as a training batch
            data = PartonData.__new__(PartonData)
            data.coordinates = COORDINATES["LogPtPhiEtaLogM2"]()
            data.strip_last_event_token, data.predict_3vector = True, False
            collate = data._get_collate_fct(pad_token_id=0, special_tokens_id={"event_start": ev_id},
                                            vector_embd_config=vec, rotation_augmentation=True, pad_sequence=False)
            samples = [{"event": torch.randn(3, 4, generator=torch.Generator().manual_seed(i)), "proc_id": 5, **sd}
                       for i in range(6)]
            torch.manual_seed(123)
            batch = collate(samples)
            record[case]["collate"] = {k: digest(v) if torch.is_tensor(v) else repr(v) for k, v in batch.items()}
        del model
        gc.collect()
    # every src module this worker ran comes from its own tree (namespace packages: every path entry)
    outside = []
    for name, mod in list(sys.modules.items()):
        if name == "src" or name.startswith("src."):
            files = [mod.__file__] if getattr(mod, "__file__", None) else list(mod.__path__)
            if not all(Path(f).resolve().is_relative_to(root) for f in files):
                outside.append(name)
    if outside:
        raise RuntimeError(f"modules loaded from outside {root}: {sorted(outside)}")
    Path(ARGS.out).write_text(json.dumps(record))


# ---------------------------------------------------------------- parent: both trees, compared
def compare(label: str, old: dict, new: dict, needed: bool = True) -> None:
    """ok: the records are non-empty and equal entry by entry, and the entries the check relies on are there
    (needed)."""
    differ = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
    check(needed and bool(new) and not differ, label + (f"; differ: {differ[:5]}" if differ else ""))


def main() -> None:
    # imported here: a worker imports src from its own tree only
    from amplitude_paths import AMPLITUDE_DIR, CFM_HEAD_COMMIT, MODELS, ROOT
    backbone = "Qwen3-VL-2B" if ARGS.qwen3vl else "Qwen2.5-0.5B"
    print(f"== CFM path, {backbone}: the cfm_head commit {CFM_HEAD_COMMIT[:7]} vs the working tree", flush=True)
    records = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        archive = subprocess.run(["git", "archive", "--format=tar", CFM_HEAD_COMMIT, "src"], cwd=ROOT,
                                 capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
            tar.extractall(tmp / "cfm_head", filter="data")
        for label, tree in (("cfm_head", tmp / "cfm_head"), ("working tree", ROOT)):
            print(f"  worker: {label} ({tree})", flush=True)
            out = tmp / f"record_{label.replace(' ', '_')}.json"
            cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--worker", str(tree), "--out", str(out),
                   "--tmp", str(tmp), "--models", str(MODELS), "--amplitude-dir", str(AMPLITUDE_DIR)]
            subprocess.run(cmd + (["--qwen3vl"] if ARGS.qwen3vl else []),
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True)
            records[label] = json.loads(out.read_text())
    old, new = records["cfm_head"], records["working tree"]
    check(set(old) == set(new) == set(CASES), f"both trees ran {list(CASES)}")

    def part(record: dict, case: str, kind: str) -> dict:
        return record.get(case, {}).get(kind, {})

    print("== 1. parameters after construction")
    for case in ("prompt", "one-hot"):
        compare(f"{case}: {len(part(new, case, 'param'))} tensors identical",
                part(old, case, "param"), part(new, case, "param"))
    print("== 2. CFM loss and gradients on a fixed batch")
    for case in CASES:
        loss = part(new, case, "loss")
        compare(f"{case}: loss identical ({loss.get('mean')})", part(old, case, "loss"), loss)
        grad = part(new, case, "grad")
        rows = all(any(n.startswith(m) for n in grad) for m in ("process_embedding.", "type_embedding."))
        compare(f"{case}: gradients of {len(grad)} parameters identical"
                + (", the process and particle-type rows among them" if case == "one-hot" else ""),
                part(old, case, "grad"), grad, needed=rows or case != "one-hot")
    print("== 3. CFM collate output (PartonData, rotation, seeded)")
    for case in CASES:
        batch = part(new, case, "collate")
        want = {"cfm_labels", "xt", "t", "proc_idx", "type_idx"}
        if case.endswith("images"):
            want.add("pixel_values")
        compare(f"{case}: {len(batch)} keys identical, {' / '.join(sorted(want))} among them",
                part(old, case, "collate"), batch, needed=want <= set(batch))
    print("ALL OK" if not FAILS else f"{len(FAILS)} FAILED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    if ARGS.worker is not None:
        worker()
    else:
        main()
