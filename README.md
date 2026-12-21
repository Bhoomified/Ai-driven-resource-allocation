# KubeCast research extension

Open [KubeCast_Dashboard.html](KubeCast_Dashboard.html) from your local checkout to start the offline demo. On macOS, run `open KubeCast_Dashboard.html`. The dashboard uses the [ui/bhoomi design](https://github.com/Bhoomified/Ai-driven-resource-allocation/tree/502cadd9d337d4e47ef021d58cbcab45d8d7352d/system/dashboard) with Phase 3 results and direct quantile selection. Run `python -m phase3.export` to rebuild both the root file and the copy served by Docker.

[Independent AWS validation and Docker evidence](docs/research/FOLLOWUP.md) · [Measurement tables](results/followup/)

[Paper PDF](docs/research/draft/KubeCast.pdf) · [Editable paper](docs/research/draft/KubeCast.docx) · [Presentation](docs/research/draft/KubeCast.pptx) · [Reproduction](docs/research/RESEARCH_REPRODUCIBILITY_GUIDE.md) · [Reference evidence](results/extension/) · [Offline dashboard](results/phase3/dashboard.html)

The extension compares two Azure trace years, five original and twenty held-out 2019 applications, five service types and five telemetry stores. The seventeen Research Lab views distinguish historical experiments, local measurements and simulations. See [open validation](PENDING_EXPERIMENTS.md) before interpreting the results.

![KubeCast dashboard overview](docs/evidence/dashboard-overview.png)

# KubeCast
### Uncertainty-aware and readiness-adaptive predictive autoscaling for Kubernetes under service-level constraints

Open **Overview** for the embedded LightGBM replay, **Kubernetes Results** for measured HPA and Ridge sessions and **Research Lab** for the Phase 3 analyses and live telemetry. The sizing selector uses Q75, Q90 and Q95 directly. The [offline console](results/phase3/dashboard.html) replays real Azure trace observations alongside simulated allocation. Download the HTML to run locally. Live cluster measurements require a separate deployment.

[Quick start](QUICK_START.md) · [Demo](DEMO_GUIDE.md) · [Training](TRAINING_GUIDE.md) · [Reproduction](RESEARCH_REPRODUCTION_GUIDE.md) · [Report](PHASE3_COMPLETION_REPORT.md) · [Paper draft](docs/research/draft/KubeCast.md)

The research code lives in phase3. The active FastAPI application is phase3.api. The historical [Phase 2 README and dashboard](docs/legacy/phase2/) describe the earlier workflow at commit 86134d5. The dashboard template in system/dashboard feeds the standalone export. Historical reports and original baselines remain available for provenance. Use the baseline commit to rebuild those services.

Data attribution follows the [original README](docs/legacy/phase2/README.md). The historical test period has already been inspected. No production reliability guarantee is claimed.
