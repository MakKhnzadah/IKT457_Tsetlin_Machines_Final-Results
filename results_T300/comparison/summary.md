| Metric | Vanilla TM | Hierarchical TM |
|---|---|---|
| Test accuracy (%) | 58.5 ± 1.1 | 55.6 ± 3.6 |
| Test precision (%) | 61.1 ± 0.4 | 56.1 ± 3.1 |
| Test recall / same-pair accuracy (%) | 46.8 ± 4.9 | 47.2 ± 16.3 |
| Test specificity / different-pair accuracy (%) | 70.3 ± 2.7 | 64.0 ± 9.1 |
| Test F1 (%) | 52.9 ± 3.3 | 50.4 ± 11.8 |
| Test accuracy, threshold 0 (%) | 58.1 ± 2.1 | 52.7 ± 1.2 |
| Validation accuracy (%) | 59.8 ± 0.7 | 56.4 ± 4.0 |
| Training accuracy (%) | 74.4 ± 0.9 | 64.3 ± 6.0 |
| Mean validation accuracy, last 10 epochs (%) | 59.0 ± 1.1 | 54.0 ± 2.4 |
| Best validation epoch | 4.0 ± 1.0 | 9.3 ± 1.2 |
| Active clauses | 1000.0 ± 0.0 | 900.3 ± 172.6 |
| Constant (always-true) clauses | 0.0 ± 0.0 | 99.7 ± 172.6 |
| Inactive clauses (never true in train/validation) | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Logically impossible clauses | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Effective positive literals / active clause | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Effective negated literals / active clause | 982.6 ± 106.3 | 5431.1 ± 362.1 |
| Median effective literals / active clause | 1088.3 ± 402.5 | 5627.0 ± 571.6 |
| Discriminative clauses (disc. > 0.05) | 475.7 ± 6.0 | 382.3 ± 162.3 |
| Share of discrimination in top 50 clauses | 0.13 ± 0.00 | 0.17 ± 0.09 |
| Supporting clauses per prediction | 260.6 ± 10.8 | 258.1 ± 56.0 |
| Literals in a prediction's supporting clauses | 266326 ± 22473 | 1391759 ± 355375 |
| Training time per epoch (s) | 22.4 ± 4.1 | 14.1 ± 0.4 |

Exact McNemar test on the shared test pairs (calibrated threshold):

| Seed | Only Vanilla correct | Only Hierarchical correct | p-value |
|---|---|---|---|
| 1 | 636 | 600 | 0.32 |
| 2 | 715 | 732 | 0.67 |
| 3 | 1003 | 666 | 1.6e-16 |
