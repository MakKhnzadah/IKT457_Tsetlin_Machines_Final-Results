| Metric | Vanilla TM | Hierarchical TM |
|---|---|---|
| Test accuracy (%) | 57.6 ± 0.1 | 58.1 ± 0.1 |
| Test precision (%) | 60.4 ± 1.7 | 58.9 ± 0.6 |
| Test recall / same-pair accuracy (%) | 44.6 ± 6.7 | 53.5 ± 3.2 |
| Test specificity / different-pair accuracy (%) | 70.6 ± 6.7 | 62.6 ± 3.1 |
| Test F1 (%) | 51.1 ± 3.6 | 56.1 ± 1.5 |
| Test accuracy, threshold 0 (%) | 57.4 ± 0.5 | 55.5 ± 1.5 |
| Validation accuracy (%) | 58.9 ± 0.5 | 59.0 ± 0.1 |
| Training accuracy (%) | 72.4 ± 1.2 | 67.8 ± 6.4 |
| Mean validation accuracy, last 10 epochs (%) | 58.2 ± 0.3 | 56.6 ± 0.5 |
| Best validation epoch | 5.3 ± 1.2 | 4.7 ± 3.5 |
| Active clauses | 1000.0 ± 0.0 | 995.0 ± 8.7 |
| Constant (always-true) clauses | 0.0 ± 0.0 | 5.0 ± 8.7 |
| Inactive clauses (never true in train/validation) | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Logically impossible clauses | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Effective positive literals / active clause | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Effective negated literals / active clause | 1212.0 ± 84.0 | 5646.4 ± 60.6 |
| Median effective literals / active clause | 1497.2 ± 62.3 | 5937.0 ± 11.3 |
| Discriminative clauses (disc. > 0.05) | 497.3 ± 2.1 | 481.0 ± 12.1 |
| Share of discrimination in top 50 clauses | 0.12 ± 0.00 | 0.12 ± 0.00 |
| Supporting clauses per prediction | 263.7 ± 1.9 | 296.8 ± 7.2 |
| Literals in a prediction's supporting clauses | 337049 ± 23070 | 1645062 ± 50388 |
| Training time per epoch (s) | 20.7 ± 0.1 | 14.7 ± 0.3 |

Exact McNemar test on the shared test pairs (calibrated threshold):

| Seed | Only Vanilla correct | Only Hierarchical correct | p-value |
|---|---|---|---|
| 1 | 536 | 565 | 0.4 |
| 2 | 540 | 558 | 0.61 |
| 3 | 714 | 728 | 0.73 |
