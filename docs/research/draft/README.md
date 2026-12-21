# KubeCast research draft

[Paper](KubeCast.pdf) · [Editable manuscript](KubeCast.docx) · [19-slide presentation](KubeCast.pptx) · [Source](KubeCast.md)

The paper builds on the [team survey](../../papers/Literature_Survey.docx), the [earlier draft](../../papers/Research_Paper.docx), and the [extension study](../UPDATED_PAPER.md). The authors and guide are those of the KubeCast team. The manuscript is a technical draft, with a focused review across NeurIPS, AAAI, USENIX ATC, ICLR, TMLR and related sources. No venue acceptance or comprehensive literature search is implied.

## Audit trail

| Section | Repository evidence |
|---|---|
| Phase 2 | [Calibration by application](../../../results/phase2/final_calibration.csv) |
| Transfer | [Azure scores](../../../results/extension/transfer.csv), [AWS scores](../../../results/followup/elb.csv), [block sensitivity](../../../results/followup/blocks.csv) |
| Component study | [All simulations](../../../results/extension/policies.csv), [paired effects](../../../results/extension/paired.csv) |
| Deployment | [Recorded comparison](../../evidence/mac-comparison.json), [experiment protocol](../../../MAC_VALIDATION.md) |
| Additional checks | [Chronos predictions](../../evidence/chronos-app1.csv), [derived metrics](../../evidence/paper-checks.json), [storage](../../../results/extension/database_benchmarks.csv) |

For the deployment windows, group request rows by zero-based step ranges 0–12, 13–20 and 21–23. Sort HTTP 200 latency values within each group and take rank ceil(0.95 n), counting from one. The comparison file records the SHA-256 of the original ZIP.

From the repository root, use Python with pandas and NumPy to run `python scripts/paper_checks.py NASA/minutes.csv Alibaba/minutes.csv` with the two local aggregate paths in that order. Verify the returned aggregate hashes against the derived metrics. The source archives and the GRU checkpoint are excluded from Git.

To rebuild the manuscript in this directory, use Python with Matplotlib and pandas, Pandoc, XeLaTeX and Liberation Serif.

```sh
python figure.py
pandoc KubeCast.md -o KubeCast.docx
pandoc KubeCast.md --pdf-engine=xelatex -V mainfont='Liberation Serif' -o KubeCast.pdf
```
