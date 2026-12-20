# CPU training

Use Python 3.11 and install requirements.txt and requirements-dev.txt together. On macOS install libomp for LightGBM if absent. Run `OMP_NUM_THREADS=2 python -m phase3.run`. The full reference CPU run took about 65 seconds on the cloud machine. See results/phase3/manifest.json for package versions. New outputs are written under results/runs.

Each application directory contains LightGBM boosters, validation residual offsets and timestamped Parquet predictions. The first application directory also stores shared neural weights and validation losses. State tables are q.npy and plain.npy. The shared networks use the previous 30 observations divided by their mean and a relative time coordinate. Each model trains for five epochs, retaining the lowest validation pinball loss. These are small comparison models.

The eleven notebooks under colab/phase3 use the feature branch or an existing checkout. Notebook 04 requires chronos-forecasting and access to the public pretrained model. It evaluates zero-shot forecasts only. The separate GRU notebook completed 20 epochs on a T4. Its normalized validation loss is not a held-out ranking. See the current paper for the Chronos-Bolt evaluation.
