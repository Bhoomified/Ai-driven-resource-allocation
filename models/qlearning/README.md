# Approach C: simulator, decision rules and Q-learning (Bhoomi B, 110)

Branch: `model/qlearning` (owns `kubecast/sim.py`, `kubecast/policies/`, `kubecast/baselines_fc.py`,
`kubecast/experiments.py`, `kubecast/stats.py`, `models/qlearning/`). Research question: **RQ3, does choosing
the quantile from costs beat a fixed level, and can Q-learning beat the newsvendor rule?**

## What it does
- Minute-level cluster simulator with pod start-up delay and an M/M/1 latency model.
- Policies: HPA, newsvendor planner, BACC-lite (our simplified reimplementation), oracle, Q-learning.
- Paired statistics (Wilcoxon, bootstrap) across traces, seeds, days and cost ratios.

## How to reproduce
Open `train_qlearning.ipynb` in Colab (CPU), set `REPO`, run all.

## Results (fill in)
| cost ratio | policy | SLO viol % | avg pods | total cost |
|---|---|---|---|---|
