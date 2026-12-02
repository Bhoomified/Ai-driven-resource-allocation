# Approach B: GRU / LSTM / Transformer + Chronos-Bolt (Sneha S, 131)

Branch: `model/gru` (owns `models/gru/` and `models/chronos/`). Research question: **RQ2, can a calibrated
zero-shot model scale a brand-new service safely?**

## What it does
- `models/gru/train_gru.ipynb`: global quantile GRU (main), LSTM and Transformer of similar size, trained on all Azure apps.
- `models/chronos/zero_shot_chronos.ipynb`: Chronos-Bolt zero-shot forecasts, split-conformal and ACI calibration,
  and the cold-start test (naive vs Chronos-Bolt vs GRU trained on the other apps).

## How to reproduce
Kaggle notebook with GPU and Internet on. Run `train_gru.ipynb`, then `zero_shot_chronos.ipynb`.

## Results (fill in)
| model | params | MAE | coverage80 | train s | infer ms |
|---|---|---|---|---|---|
