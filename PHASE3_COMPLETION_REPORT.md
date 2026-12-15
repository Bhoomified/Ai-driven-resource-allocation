# Phase 3 completion report

**Partial research prototype.** The baseline is 86134d5. The reference experiment uses 40edb53. See [metrics](docs/phase3/METRICS_REFERENCE.md), [methodology](docs/research/METHODOLOGY.md), [evidence](docs/research/CLAIM_EVIDENCE_MATRIX.md) and [draft manuscript](docs/research/PAPER.md).

- Five trace checksums, 150 direct quantile models, three neural models, delayed adaptive selection, guarded and plain tabular policies, 12 policy variants and 900 matched simulations. Tables, figures, environment manifest and replay are in results/phase3.
- A versioned FastAPI service separates historical replay from live observations. A non-root brain image was built and its health function and dashboard file access verified. No real cluster result was obtained.
- Lint and 17 pytest tests passed with dependency deprecation warnings. Chromium checked playback and all 11 views served over HTTP and from offline document contents. Direct file navigation was blocked by managed browser policy. Eight of nine notebook code paths executed locally. Chronos access returned HTTP 403.
- Model training and simulation are reproducible via phase3.run. Figures rendered despite font cache warnings. Reference results have exploratory scope. Review the [limitations](KNOWN_LIMITATIONS.md) and [pending experiments](PENDING_EXPERIMENTS.md) before drawing conclusions.

Start with [Quick start](QUICK_START.md) and the [demonstration guide](DEMO_GUIDE.md).
