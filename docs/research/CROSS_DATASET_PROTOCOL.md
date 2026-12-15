# Transfer design

Use nine days of training, two of validation and three of historical evaluation. A training origin plus its lead must lie inside the training partition. Apply the same rule to validation and test. Context can include earlier history. Each origin uses the last 30 minutes divided by their mean floored at one, the corresponding minute yesterday and recent variability. Predictions are converted back to invocation counts with that origin's scale.

|Setting|Fit|Evaluation|
|---|---|---|
|Within|Pool five 2019 apps or fit one 2021 aggregate|Same source, all eligible origins in the last three days|
|Held-out|Only five original 2019 apps|20 extras excluded from optimizer, preprocessing fit and residual calibration|
|Zero-shot|Only original 2019 apps|2021 aggregate with source residual quantiles and no target fitting|
|Few-shot|Same 2019 fit|Re-estimate residual offsets using only the final 24 hours before testing on 2021|

Online adaptive blends use past target errors and are excluded from strict zero-shot reporting. The few-shot blend also receives newly settled errors after deployment. Base models stay frozen. Original dates were previously explored. Even the extra applications have historical exposure elsewhere in the repository. No confirmatory independence is claimed.

MASE uses mean absolute one-step differences from the target training period for reporting only. Relative MAE uses raw persistence at the same test origins. WQL is twice mean pinball loss divided by mean actual demand. The named persistence row includes residual correction, so its median can differ from raw persistence. WAPE is reported as a fraction and averaged over applications with equal weights.
