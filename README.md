# KubeCast: calibrated, cost-aware predictive autoscaling for Kubernetes

Cloud Computing course project · Bhoomi B (110) 01fe24bci044 · Sneha S (131) 01fe24bci061· Sanket U (103) 01fe24bci037 · Guide: Dheeraj Kumar Sir

KubeCast forecasts each service's request rate 10 minutes ahead as calibrated quantiles, picks the
risk level from costs (newsvendor, τ* = r / (1 + r)), and starts pods before the load arrives.
When traffic changes it recalibrates online (ACI) and retrains in the background (Page-Hinkley alarm).

```
MONITOR (Prometheus) → FORECAST (LightGBM v2) → CALIBRATE (ACI) → PLAN (newsvendor) → ACT (scale API)
```

## See it in 1 minute
```bash
docker compose up --build        # open http://localhost:8000
```
or open `KubeCast_Dashboard.html` (stand-alone, replay embedded), or run `colab/phase2/P2_4_Team_Live_Demo.ipynb`.

## Layout
```
colab/phase1/          stand-alone Colab notebooks used in Phase 1 (no git needed)
colab/phase2/          Phase 2 notebooks: tuning, deep + Chronos fine-tuning, policies, live demo
configs/experiment.yaml   all shared settings
kubecast/              library: features (v1, v2), conformal (split, ACI), drift, simulator, policies, metrics, stats
models/lightgbm/src    LGBMQuantile (Phase 1), LGBMQuantileV2 (global, tuned), RQ1 stream
models/gru/src         SeqForecaster (Phase 1), SeqForecasterV2 (yesterday channel, known-future head)
models/chronos/src     Chronos-Bolt wrapper, cold-start evaluation
models/qlearning/src   tabular Q-learning agent
experiments/phase2/    e1..e6: the scripts that produced results/phase2
results/phase2/        every CSV behind the handbook; final model in models/lightgbm_v2_global
system/brain/          decision engine + FastAPI service + replay mode (serves the dashboard)
system/operator/       loop: Prometheus → brain → patch Deployment scale
system/dashboard/      cyberpunk dashboard (live or embedded replay)
system/demo-app/       service that gets autoscaled
system/loadgen/        replays an Azure trace against the demo app
deploy/                Kubernetes manifests (kind), HPA baseline
scripts/               prep_azure.py (data), run_cluster_demo.sh (kind)
data/processed/        azure_app0..4 (main apps), azure_extra00..19 (global / cold start)
tests/                 pytest
```

## Reproduce the Phase 2 results (CPU, ~2 h)
```bash
pip install -r requirements.txt optuna fastapi "uvicorn[standard]" prometheus-client
cd experiments/phase2
python e1_lightgbm.py          # feature / target / global ablation
python e3_optuna.py 16         # hyper-parameter search
python e4_system.py            # final model, calibration, RQ1, Q-learning tuning, policies, dashboard export
python e2_gru.py               # sequence models
python e5_coldstart.py         # RQ2 on CPU
python e6_ensemble.py
```

## Real cluster (kind)
```bash
bash scripts/run_cluster_demo.sh
```

## Data
Azure Functions 2019 (Shahrad et al., USENIX ATC 2020, CC-BY):
https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md ·
NASA-HTTP 1995: https://ita.ee.lbl.gov/html/contrib/NASA-HTTP.html
