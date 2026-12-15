# What the evidence supports

[Liu, Farkiani, Li and Crowley, BACC, arXiv:2606.20575](https://arxiv.org/abs/2606.20575) describe online calibration and a proportional-integral controller for fixed-period compliance budgets. Their abstract reports CPU-threshold experiments on five Azure Functions traces and Kubernetes replay. This prior work rules out treating the general combination of forecasting, online correction and scaling as a novelty claim here. This comparison is based on the abstract.

KubeCast examines transfer across two trace years, local heterogeneous service profiles and delayed correction of the maximum error at two forecast leads. The empirical correction does not implement the BACC controller. Shortage is different from CPU-threshold compliance. No head-to-head performance claim follows.

In 2,100 matched simulations the fixed-model variant performed about as well as the combined controller. Removing capacity adaptation or residual correction increased mean shortage, but no comparison survived Holm correction. A stronger test requires independently profiled services, a genuinely new family of traces, resource-matched controls and isolated cluster runs. The literature review is selective and does not establish priority.
