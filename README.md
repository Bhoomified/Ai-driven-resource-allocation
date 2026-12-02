# KubeCast: lightweight, SLO-aware predictive autoscaling for Kubernetes

Cloud Computing course project. Team: Bhoomi B (110), Sneha S (131), Sanket U (103). Guide: Dheeraj Kumar Sir.

Phase 1 (this state of the repo): data, forecasting models, simulator and decision policies.
Phase 2 adds the Kubernetes Operator and live runs.

## Layout
```
configs/experiment.yaml   shared settings (change only through a PR to main)
kubecast/                 shared package
  io.py features.py metrics.py conformal.py drift.py interfaces.py   (Sanket)
  sim.py experiments.py stats.py baselines_fc.py policies/           (Bhoomi)
models/lightgbm/          Approach A, Sanket   (branch model/lightgbm)
models/gru/ models/chronos/   Approach B, Sneha (branch model/gru)
models/qlearning/         Approach C, Bhoomi  (branch model/qlearning)
notebooks/00_data_prep.ipynb   builds data/processed/*.csv (committed, a few MB)
scripts/prepare_data.py   same as the notebook, from the command line
tests/                    pytest
```

## Quick start
```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
python scripts/prepare_data.py            # downloads Azure Functions 2019 + NASA-HTTP
```
Set `KUBECAST_QUICK=1` to run any notebook with tiny settings (and synthetic data in 00_data_prep).

## Data
- Azure Functions 2019 trace (Shahrad et al., USENIX ATC 2020), CC-BY:
  https://github.com/Azure/AzurePublicDataset/blob/master/AzureFunctionsDataset2019.md
- NASA-HTTP logs, July and August 1995: https://ita.ee.lbl.gov/html/contrib/NASA-HTTP.html
