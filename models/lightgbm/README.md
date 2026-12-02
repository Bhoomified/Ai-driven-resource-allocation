# Approach A: LightGBM quantile forecaster (Sanket U, 103)

Branch: `model/lightgbm`. Research question: **RQ1, does retraining add value beyond online recalibration?**

## What it does
Six LightGBM boosters (quantiles 0.1, 0.5, 0.75, 0.9, 0.95, 0.98) predict load 1 to 10 minutes ahead,
relative to the last hour's level. Split conformal calibration on the validation days; ACI and a
Page-Hinkley retrain trigger for RQ1.

## How to reproduce
Open `train_lightgbm.ipynb` in Colab (CPU), set `REPO`, run all.

## Final hyperparameters
See `config.yaml`.

## Results (fill in)
| trace | MAE | coverage80 | under_p90 | train s | infer ms |
|---|---|---|---|---|---|

RQ1 summary: `results/rq1.csv` and `results/plots/rq1_coverage.png`.

## Notes
What was tried, what did not work.
