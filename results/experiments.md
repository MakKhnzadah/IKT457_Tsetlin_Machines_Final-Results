# Hyperparameter experiments

All numbers are validation accuracy (%), except the test table in the last section.
The first table uses T = 1000, 1000 clauses and 20,000 training pairs in every experiment. V = Vanilla TM, H = Hierarchical TM.

| Experiment | s | Negated literals | Epochs | Seeds | V best, seed 1 | H best, seed 1 | V best, mean | H best, mean | V last 5 epochs, mean | H last 5 epochs, mean |
|---|---|---|---|---|---|---|---|---|---|---|
| Final results | 1.0 | yes | 10 | 3 | 58.53 | 58.83 | 58.90 | 58.97 | 58.28 | 57.00 |
| More epochs | 1.0 | yes | 20 | 3 | 58.53 | 58.83 | 58.90 | 59.13 | 57.75 | 57.14 |
| A: higher s, no negated literals | 5.0 | no | 10 | 1 | 51.05 | 51.95 | 51.05 | 51.95 | 50.56 | 51.45 |
| B: higher s | 5.0 | yes | 10 | 1 | 53.50 | 52.80 | 53.50 | 52.80 | 52.91 | 51.38 |

"Best" is the best epoch of a run. "Mean" is over the seeds of that experiment, so only the seed 1 columns
compare all four experiments on the same seed.

## Conclusions

- **More epochs:** 20 epochs gave at most 0.2 percentage points more than 10 (mean of 3 seeds). The limit for
  switching, set before the run, was 1 point, so 10 epochs were kept.
- **s = 5.0 (A and B):** clearly lower validation accuracy than s = 1.0 for both models.
- **Limitations:** A changes two settings at once, and A and B were run with one seed only. This was a small manual
  exploration, not a systematic search. The systematic search over `s` and `T` is described below.

## Search over s and T (`tune.py`)

Validation accuracy (%), averaged over the last 5 of 10 epochs. Seed 1, 1000 clauses, 20,000 training pairs,
negated literals. The selection rule was fixed before the search: the highest mean of the two models.

| s | T | Vanilla | Hierarchical | Mean |
|---|---|---|---|---|
| **1.0** | **300** | **59.96** | 56.21 | **58.08** |
| 1.0 | 1000 | 58.07 | **56.92** | 57.49 |
| 1.0 | 100 | 58.98 | 53.76 | 56.37 |
| 1.5 | 1000 | 55.20 | 54.81 | 55.01 |
| 1.5 | 300 | 55.34 | 52.52 | 53.93 |
| 2.0 | 300 | 54.49 | 50.70 | 52.59 |
| 2.0 | 1000 | 54.13 | 51.00 | 52.57 |
| 3.0 | 1000 | 53.76 | 51.12 | 52.44 |
| 1.5 | 100 | 53.77 | 50.89 | 52.33 |
| 3.0 | 300 | 53.41 | 50.61 | 52.01 |
| 3.0 | 100 | 52.50 | 51.26 | 51.88 |
| 2.0 | 100 | 51.85 | 51.02 | 51.43 |

- **Selected by the search: s = 1.0, T = 300.** The gain over T = 1000 comes from Vanilla (+1.9 points).
  Hierarchical was 0.7 points better with T = 1000.
- **s:** s = 1.0 was best for both models at every T.
- **Limitations:** one seed per setting. The number of clauses and the vocabulary size were not searched. They were
  inherited from the initial experiments, where alternatives were compared on test accuracy.

## Full run with T = 300, and why T = 1000 was kept

The selected setting was trained with 3 seeds for both models. The same selection rule on all 3 seeds
(validation accuracy, %, mean of the last 5 epochs) reverses the result of the one-seed search:

| T | Vanilla | Hierarchical | Mean |
|---|---|---|---|
| 300 | **59.17** | 54.53 | 56.85 |
| 1000 | 58.28 | **57.00** | **57.64** |

With T = 300, Hierarchical seed 3 stayed between 51.0 and 51.7% validation accuracy in all 10 epochs. With
T = 1000, all three Hierarchical seeds averaged about 57%. T = 1000 was therefore kept for the main results.

**Disclosure:** the 3-seed check uses validation accuracy only, but it was made after the test results of both
runs had been seen. Both runs are therefore reported in full. The other settings in the search have one seed only.

Test results (%, mean and standard deviation of 3 seeds):

| T | Vanilla accuracy | Hierarchical accuracy | Vanilla F1 | Hierarchical F1 | McNemar p, seeds 1 / 2 / 3 |
|---|---|---|---|---|---|
| 300 | 58.5 ± 1.1 | 55.6 ± 3.6 | 52.9 ± 3.3 | 50.4 ± 11.8 | 0.32 / 0.67 / 1.6e-16 |
| 1000 (main results) | 57.6 ± 0.1 | 58.1 ± 0.1 | 51.1 ± 3.6 | 56.1 ± 1.5 | 0.40 / 0.61 / 0.73 |

- With T = 1000 there is no significant difference between the models on any seed.
- With T = 300 the only significant difference is on seed 3, where Hierarchical failed to learn.
- Hierarchical was more sensitive to T and to the seed than Vanilla in these runs.

Files: `results_tuning/tuning.csv` (the search) and `results_T300/comparison/` (tables and figures for T = 300).
