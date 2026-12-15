# Optimization results

The standard CPU profile used 160 completed Optuna trials across ten domain and horizon pairs. Four trials per tuned family used normalized validation MAE. The trees searched depth 3–7, 30–90 estimators and learning rate 0.03–0.18. The neural search used widths 16, 32 and 64, learning rate 0.001–0.02, AdamW, dropout 0.1, gradient clipping at 1, plateau scheduling and four-epoch patience within 20 epochs. All trials used seed 42. This budget is small and does not establish an optimum.

Fit on every sixth eligible origin. Evaluate every eligible minute. Training time includes the search and final fit. Inference timing uses batched execution per observation and includes recalibration in few-shot runs. Peak RSS is process-wide. See trials.csv, curves.csv and models.csv. Ten-minute 2021 neural WAPE was 59.27% zero-shot, 58.48% with residual adaptation and 55.31% after local fitting. Central 80% interval coverage was 14.32%, 76.64% and 81.48%, respectively. The zero-shot interval failure matters even when point errors look comparable.

The optional GRU notebook resumed a CPU checkpoint successfully from epoch one to two. Its validation-only results are excluded from these tables.
