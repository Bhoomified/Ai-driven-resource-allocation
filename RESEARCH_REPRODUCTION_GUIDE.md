# Reproduction

1. Follow TRAINING_GUIDE.md. Run `flake8 kubecast tests phase3` and `pytest -q`.
2. Use `python -m phase3.run` for an isolated run. Read manifest.json and each stage log. Keep the generated directory. Individual stage modules write to KC_RUN or the reference output directory when unset. Prefer the isolated runner.
3. Check data.json hashes, 75 forecast rows, 29 sequence rows, 900 unique application/scenario/seed/policy records and 36 scenario means. Compare floating-point metrics with tolerances appropriate to the platform. Check lead times and prediction ordering in the Parquet files.
4. Compare summary.csv with the reference. effects.csv uses paired application differences after averaging seeds. Open the run's dashboard.html. The checked-in dashboard remains a fixed export until explicitly replaced.
5. For browser checks install Playwright and Chromium on PATH and start the API on port 8010. Run `python scripts/check_dashboard.py`. The test injects the exported document into a disconnected browser context to avoid depending on browser file URL permissions.

Processed Azure traces are inputs. Raw traces and large checkpoints are excluded from new Git commits. Archive the whole run directory externally only after reviewing its contents and permissions.
