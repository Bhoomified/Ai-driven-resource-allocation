"""E4: hyper-parameter search for the global LightGBM v2 model (Optuna TPE).
Objective (on a 35% sample of training rows): mean validation pinball loss of the q50 and q90 boosters (test days never touched).
Writes results/phase2/lgbm_optuna.csv and best_params.json"""
import json, sys
from common import *
import optuna, lightgbm as lgb
from kubecast.features_v2 import long_format_v2
optuna.logging.set_verbosity(optuna.logging.WARNING)
N_TRIALS = int(sys.argv[1]) if len(sys.argv) > 1 else 25

def rows(names, part):
    Xs, ts_ = [], []
    for n in names:
        y, ts, sp = get(n)
        o = origins(sp[part]) if part != "train" else np.arange(60, sp["train"][1] - H)
        X, t, *_ = long_format_v2(y, ts, o, H, "v2", "log")
        ok = ~np.isnan(t); Xs.append(X[ok]); ts_.append(t[ok])
    return pd.concat(Xs, ignore_index=True), np.concatenate(ts_)

X, t = rows(APPS, "train"); Xv, tv = rows(APPS, "val")
# 35% row sample of the training rows keeps each trial ~1 minute on 2 CPU cores; the final model uses all rows
_rs = np.random.default_rng(0).random(len(X)) < 0.35
X, t = X[_rs].reset_index(drop=True), t[_rs]
print("rows", len(X), len(Xv), flush=True)

def objective(trial):
    p = {"num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
         "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
         "min_child_samples": trial.suggest_int("min_child_samples", 10, 400, log=True),
         "subsample": trial.suggest_float("subsample", 0.5, 1.0), "subsample_freq": 1,
         "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
         "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
         "n_estimators": 1500, "verbose": -1, "n_jobs": 2}
    losses, iters = [], []
    for tau in (0.5, 0.9):
        m = lgb.LGBMRegressor(objective="quantile", alpha=tau, **p)
        m.fit(X, t, eval_set=[(Xv, tv)], eval_metric="quantile", callbacks=[lgb.early_stopping(50, verbose=False)])
        losses.append(m.best_score_["valid_0"]["quantile"]); iters.append(m.best_iteration_)
    trial.set_user_attr("iters", iters)
    return float(np.mean(losses))

study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
study.enqueue_trial({"num_leaves": 31, "learning_rate": 0.05, "min_child_samples": 50, "subsample": 0.8,
                     "colsample_bytree": 0.8, "reg_lambda": 0.001})          # trial 0 = Phase 1 defaults
for i in range(N_TRIALS):
    study.optimize(objective, n_trials=1)
    tr = study.trials[-1]; print(f"trial {i}: {tr.value:.5f} best {study.best_value:.5f}", flush=True)
df = study.trials_dataframe(); save(df, "lgbm_optuna.csv")
best = {**study.best_params, "subsample_freq": 1, "n_estimators": 2000}
(OUT / "best_params.json").write_text(json.dumps(best, indent=2))
print("best", study.best_value, best)
