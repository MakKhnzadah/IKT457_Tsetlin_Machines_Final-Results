# IKT457_Tsetlin_Machines_Final-Results
Final project for IKT457 – Tsetlin Machines at the University of Agder (UiA). Comparison of Vanilla and Hierarchical Tsetlin Machines using the 20 Newsgroups dataset, focusing on classification accuracy, clause visualization, and interpretability.

## Project Overview

This project compares the classification accuracy and
interpretability of Vanilla and Hierarchical Tsetlin
Machines using the 20 Newsgroups dataset.

## Assignment Requirements

1. Dataset: 20 Newsgroups (20 categories).

2. Data Preparation:
   - Feature vector: two sets of words representing
     two documents.
   - Target:
     - Y = 1: Two randomly selected documents from
       the same category.
     - Y = 0: Two randomly selected documents from
       different categories.

3. Compare classification accuracy and visualize
   learned clauses (interpretability).

4. Rules for the final report:
   - Test data and test labels are not used in any part
     of training or preprocessing.
   - The 20 newsgroup labels are not used. Only the
     derived pair label Y (1 = same, 0 = different) is.
   - Hyperparameters and preprocessing may be explored
     freely within these rules.

### Deadlines

- Final results: December 3, 2026, 23:59
- Final report: December 18, 2026, 23:59

### How the rules are followed

- The vocabulary is fitted on the training documents only,
  after the validation documents have been held out.
- The newsgroup labels are used only to draw the pairs and
  derive Y (`make_pairs` in `data.py`). They are not stored.
- The best epoch and the decision threshold are chosen on
  validation pairs. Test pairs are scored after training.
- Clause simplification uses training and validation pairs only.

## Code Structure

| File | Purpose |
|---|---|
| `config.json` | Settings shared by both models |
| `data.py` | 20 Newsgroups loading, document pairs and features |
| `train.py` | Model, training, metrics and export |
| `tune.py` | Chooses `s` and `T` on validation pairs only |
| `clauses.py` | Clause extraction (also from saved models) |
| `compare.py` | Comparison tables and figures |
| `tests/` | Unit tests |

## How to Run

The training scripts require a CUDA-capable system with the CUDA Toolkit and PyCUDA installed.
On Windows, install Visual Studio Build Tools with the C++ build tools; `run.bat` sets up the
MSVC compiler required by PyCUDA.

From a Windows command prompt in the project directory, create the environment and install
dependencies:

```bat
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Train both models with seeds 1, 2 and 3, then generate comparison tables and figures:

```bat
run.bat train.py
run.bat compare.py
```

To train one model or run the optional hyperparameter search:

```bat
run.bat train.py --model vanilla --seeds 1
run.bat tune.py
```

Results are written to `results/`. To run the pipeline tests:

```bat
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Hyperparameter Search

The search (`tune.py`, seed 1) selected `s = 1.0`, `T = 300`.
A full run with 3 seeds showed that Hierarchical is unstable
with that setting: one seed did not learn. The same validation
rule on all 3 seeds favours `T = 1000`, which is used for the
main results in `results/`. This check was made after the test
results of both runs had been seen, so both are reported.
See `results/experiments.md`, `results_tuning/tuning.csv` and
`results_T300/comparison/`.

## Initial Results (history only)

`initial_results/` contains the code and reports from the
first phase of the project. They are kept as history and are
not part of the final results. That code was written before
the rules above were announced and does not follow all of
them: the Vanilla script stratifies its split on the newsgroup
labels, and the Hierarchical script reports the best test
accuracy over the epochs. The final results are in `results/`
and come only from the code in the repository root.

## Project Progress

### Completed

- [x] Vanilla TM implementation
- [x] Vanilla TM initial experiments
- [x] Vanilla TM initial report
- [x] Hierarchical TM implementation
- [x] Hierarchical TM initial experiments
- [x] Hierarchical TM initial report
- [x] Final report structure
- [x] GitHub repository setup
- [x] Unify the data preparation pipeline
- [x] Standardize experimental configurations
- [x] Implement a common training pipeline
- [x] Implement automatic metrics export
- [x] Implement clause extraction
- [x] Run final Vanilla TM experiments (3 seeds)
- [x] Run final Hierarchical TM experiments (3 seeds)
- [x] Compare classification accuracy
- [x] Visualize learned clauses
- [x] Search over `s` and `T` on validation pairs (`tune.py`)

### Remaining Tasks

- [ ] Compare model interpretability
- [ ] Complete the final report
- [ ] Final testing and submission
