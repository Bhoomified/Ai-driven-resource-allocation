# KubeCast research extension

[Independent AWS validation and Docker evidence](docs/research/FOLLOWUP.md) · [Measurement tables](results/followup/)

[Updated paper](docs/research/UPDATED_PAPER.md) · [Reproduction](docs/research/RESEARCH_REPRODUCIBILITY_GUIDE.md) · [Reference evidence](results/extension/) · [Offline dashboard](results/phase3/dashboard.html)

The extension compares two Azure trace years, 25 original and additional 2019 applications, five service types and five telemetry stores. The seventeen dashboard views distinguish historical experiments, local measurements and simulations. See [open validation](PENDING_EXPERIMENTS.md) before interpreting the results.

# KubeCast
### Uncertainty-aware and readiness-adaptive predictive autoscaling for Kubernetes under service-level constraints

Phase 3 research prototype. The [offline console](results/phase3/dashboard.html) replays real Azure trace observations alongside simulated allocation. Download the HTML to run locally. Live cluster measurements require a separate deployment.

[Quick start](QUICK_START.md) · [Demo](DEMO_GUIDE.md) · [Training](TRAINING_GUIDE.md) · [Reproduction](RESEARCH_REPRODUCTION_GUIDE.md) · [Report](PHASE3_COMPLETION_REPORT.md) · [Paper draft](docs/research/PAPER.md)

The research code lives in phase3. The active FastAPI application is phase3.api. The historical [Phase 2 README and dashboard](docs/legacy/phase2/) describe the earlier workflow at commit 86134d5. Historical experiments, results, system/brain Python modules, system/dashboard and docs/papers stay in their original paths for provenance. Use the baseline commit to rebuild those services.

Data attribution follows the [original README](docs/legacy/phase2/README.md). The historical test period has already been inspected. No production reliability guarantee is claimed.
