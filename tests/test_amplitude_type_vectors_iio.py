"""Type vectors (amplitude.type_vectors): parts 2 (data) and 3 (model) of tests/test_amplitude_type_vectors.py on
the in-interm-out config, which that file does not cover (it runs in-out and edge-list). In-out stays in, since
part 3 uses it for the gradient / optimizer / prefix checks. CPU only.

    python tests/test_amplitude_type_vectors_iio.py
"""
import sys
sys.argv = [sys.argv[0]]
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_amplitude_type_vectors as T
T.CONFIGS["in-interm-out"] = "amplitude_qwen2_in_interm_out"
exps = {label: T.make_experiment(T.CONFIGS[label], {**T.NEW, **T.SMALL, "amplitude.type_vectors": True})
        for label in ("in-out", "in-interm-out")}
sd = T.dataset(exps["in-interm-out"], "gg_ttxh").static_data.data
print("in-interm-out prompt check: event_start at", int(sd["event_start_pos_1"][0]), "| momentum slots",
      sd["momenta_pos_1"].tolist(), "| type ids", sd["type_idx"].tolist())
T.test_data(exps)
T.test_model(exps)
print("ALL OK" if not T.FAILS else f"{len(T.FAILS)} FAILED: {T.FAILS}")
sys.exit(1 if T.FAILS else 0)
