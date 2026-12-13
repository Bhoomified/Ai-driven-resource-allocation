"""E5: sequence models on real Azure data (global over the 5 apps). Writes results/phase2/gru_variants.csv
and saves validation/test forecasts (npz) for the ensemble step."""
import sys
from common import *
import torch
from gru_model import SeqForecaster
from gru_v2 import SeqForecasterV2
torch.set_num_threads(2)

data = {n: get(n) for n in APPS}
tr = [(y, ts, sp["train"]) for y, ts, sp in data.values()]
va = [(y, ts, sp["val"]) for y, ts, sp in data.values()]
VARIANTS = {
    "G0_phase1_gru":        lambda: SeqForecaster("gru", window=120, epochs=10, patience=3),
    "G1_v2_noyday":         lambda: SeqForecasterV2("gru", window=120, use_yday=False),
    "G2_v2_gru":            lambda: SeqForecasterV2("gru", window=120, epochs=10),
    "G3_v2_gru_w240":       lambda: SeqForecasterV2("gru", window=240),
    "G4_v2_gru_h128_d02":   lambda: SeqForecasterV2("gru", window=120, hidden=128, dropout=0.2),
    "G5_v2_lstm":           lambda: SeqForecasterV2("lstm", window=120, epochs=8),
    "G6_v2_transformer":    lambda: SeqForecasterV2("transformer", window=120, epochs=5, lr=1e-3),
}
only = sys.argv[1:] or list(VARIANTS)
path = OUT / "gru_variants.csv"
rows = pd.read_csv(path).to_dict("records") if path.exists() else []
(OUT / "fc").mkdir(exist_ok=True)
for name in only:
    rows = [r for r in rows if r["model"] != name]
    m = VARIANTS[name]().fit(tr, va, verbose=True)
    store = {}
    for n, (y, ts, sp) in data.items():
        r, (Qv, Qt, Yv, Yt) = evaluate(m, n, y, ts, sp, name)
        for x in r:
            x.update(train_s=m.train_seconds, params=m.n_params(), infer_ms=m.infer_ms(y, ts, sp["test"][0] + 100))
        rows += r
        store[f"{n}_val"], store[f"{n}_test"] = Qv.astype("float32"), Qt.astype("float32")
    np.savez_compressed(OUT / "fc" / f"{name}.npz", **store)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(name, "done in", round(m.train_seconds), "s", flush=True)
df = pd.DataFrame(rows)
print(df.groupby(["model", "calib"])[["wql", "wape", "coverage80", "under_p90", "params", "train_s"]].mean().round(4).to_string())
