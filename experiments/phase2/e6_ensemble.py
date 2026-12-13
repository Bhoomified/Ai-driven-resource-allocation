"""E7: ensemble of the final LightGBM v2 and the best sequence model (weight chosen on validation days)."""
from common import *
import glob
gv = pd.read_csv(OUT / "gru_variants.csv"); best = gv[gv.calib == "split"].groupby("model")["wql"].mean().idxmin()
S = np.load(OUT / "fc" / f"{best}.npz"); rows = []
for n in APPS:
    y, ts, sp = get(n); L = np.load(OUT / "fc" / f"final_{n}.npz")
    vo, to = origins(sp["val"]), origins(sp["test"]); Yv, Yt = actuals(y, vo, H), actuals(y, to, H)
    Lv, Lt, Sv, St = L["Qv"], L["Qt"], S[f"{n}_val"], S[f"{n}_test"]
    w = min((0, .25, .5, .75, 1), key=lambda w: scores(Yv, w * Lv + (1 - w) * Sv)["wql"])
    Ev, Et = w * Lv + (1 - w) * Sv, w * Lt + (1 - w) * St
    rows.append({"model": f"ensemble_lgbm+{best}", "trace": n, "calib": "split", "w_lgbm": w, **scores(Yt, OneSidedConformal().fit(Ev, Yv).apply(Et))})
df = pd.DataFrame(rows); save(df, "ensemble.csv"); print(df.round(4).to_string()); print(df[["wql", "coverage80"]].mean())
