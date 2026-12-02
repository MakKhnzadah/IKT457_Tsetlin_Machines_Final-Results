# Hyperparameter experiments

All numbers are validation accuracy (%). Test accuracy is left out on purpose: the choices between these experiments were made on validation only.
T = 1000, 1000 clauses and 20,000 training pairs in every experiment. V = Vanilla TM, H = Hierarchical TM.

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
  exploration, not a systematic search. `s`, `T` and the number of clauses were inherited from the initial
  experiments. A systematic search over `s` and `T` on validation pairs (`tune.py`) has not been run yet.
