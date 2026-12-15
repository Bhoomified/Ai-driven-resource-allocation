# Forecasting registry

The extension uses phase3/forecasting/Model. Its common methods fit, predict, predict_quantiles, model_metadata, save and load cover last value, previous day, 30-minute mean, random forest, LightGBM, CatBoost, XGBoost and a regularized single-hidden-layer neural network. Every new interval uses empirical validation residuals in normalized space. Earlier direct quantile and recurrent results remain in results/phase3 and use a different protocol.

The ninth method blends all eight forecasts by inverse recent absolute median error. Every 30 minutes it recalculates weights from up to 120 resolved errors, delaying feedback by the lead. It starts with equal weights. The timing for this row counts blending only. The model does not independently infer drift or use switching penalties.

Chronos-Bolt configuration and model metadata were reachable, but the pinned weight redirect to us.aws.cdn.hf.co returned 403. To retry, allow the official download host and use the Hugging Face client to fetch amazon/chronos-bolt-small revision 772f3d25d38aec6d914c8949dab4462e2d46f5d8 in an isolated environment. Review model terms and hashes first. Use the existing zero-shot notebook for a probe. No model weights were loaded from that host. ETS, SARIMA, other neural architectures and additional foundation models remain unevaluated in the extension.
