# Current evidence

The [research draft](docs/research/draft/KubeCast.pdf) covers the separate-session live comparison, transferred uncertainty and external checks. The [dashboard](results/phase3/dashboard.html) uses the supplied UI for replay and adds Kubernetes Results and Research Lab. Research Lab includes the 17 views from the earlier console. For remaining questions see [pending experiments](PENDING_EXPERIMENTS.md).

## Historical milestones

The snapshots below reflect the results available at each milestone.

### AWS follow-up

See [independent AWS validation, overload and Docker integration](docs/research/FOLLOWUP.md). All 32 tests passed with 21 dependency warnings. The current dashboard has 17 browser-tested views. A Docker-only integration verified 641 successful HTTP requests, 17 Prometheus observation frames and six advisory predictions. This is not a completed cluster trial. See [outstanding requirements](PENDING_EXPERIMENTS.md). Earlier milestones follow.

### Extension status

The extension adds 160 completed tuning trials, 1,255 forecast score rows, 2,100 matched simulations, 12,000 successful local HTTP requests, five storage benchmarks and five dashboard views. All 27 tests passed. The HTTP and disconnected browser checks passed. The two new notebooks ran locally, including a CPU checkpoint restart. The standalone smoke workflow completed. The [extension manuscript](docs/research/UPDATED_PAPER.md) supersedes the earlier draft for these experiments. The remaining sections describe the original Phase 3 baseline.

### Initial Phase 3 report

**Partial research prototype.** The baseline is 86134d5. The reference experiment uses 40edb53. See [metrics](docs/phase3/METRICS_REFERENCE.md), [methodology](docs/research/METHODOLOGY.md), [evidence](docs/research/CLAIM_EVIDENCE_MATRIX.md) and [draft manuscript](docs/research/PAPER.md).

- Five trace checksums, 150 direct quantile models, three neural models, delayed adaptive selection, guarded and plain tabular policies, 12 policy variants and 900 matched simulations. Tables, figures, environment manifest and replay are in results/phase3.
- A versioned FastAPI service separates historical replay from live observations. A non-root brain image was built and its health function and dashboard file access verified. No real cluster result was obtained.
- Lint and 17 pytest tests passed with dependency deprecation warnings. Chromium checked playback and all 11 views served over HTTP and from offline document contents. Direct file navigation was blocked by managed browser policy. Eight of nine notebook code paths executed locally. Chronos access returned HTTP 403.
- Model training and simulation are reproducible via phase3.run. Figures rendered despite font cache warnings. Reference results have exploratory scope. Review the [limitations](KNOWN_LIMITATIONS.md) and [pending experiments](PENDING_EXPERIMENTS.md) before drawing conclusions.

Start with [Quick start](QUICK_START.md) and the [demonstration guide](DEMO_GUIDE.md).
