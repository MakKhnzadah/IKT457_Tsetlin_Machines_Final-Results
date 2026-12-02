"""Common training pipeline used for both models.

Per epoch: train on all training pairs in mini-batches (shuffled with the run seed), score the
validation pairs and choose the decision threshold on them. Every time the validation accuracy
improves, the model is saved to model_state.pkl. The test pairs are scored once per run, after the
last epoch, with the best-validation model. Clauses are extracted from that same model.

    run.bat train.py                                 (both models, seeds 1 2 3)
    run.bat train.py --model vanilla --seeds 1

All settings are in config.json and are shared by both models; only --model differs.
Results are written to results/<model>/seed<k>/.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import platform
import time
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from clauses import ClauseExtractor, clause_firing
from data import PairDataset, PairSplit, load_pair_dataset

try:
    import PyHierarchicalTsetlinMachineCUDA.tm as htm
    from PyHierarchicalTsetlinMachineCUDA.tm import TsetlinMachine
except ModuleNotFoundError as error:  # pragma: no cover - depends on the CUDA machine
    if error.name != "PyHierarchicalTsetlinMachineCUDA":
        raise
    raise SystemExit(
        "PyHierarchicalTsetlinMachineCUDA is unavailable. It needs an NVIDIA GPU, the CUDA Toolkit, "
        "PyCUDA and (on Windows) the MSVC compiler. Run the experiments through run.bat."
    ) from error


# ---------------- configuration
@dataclass(frozen=True)
class ExperimentConfig:
    """All values come from config.json; there are deliberately no defaults here."""
    model: str                     # "vanilla" or "hierarchical", chosen with --model

    # --- data preparation ---
    remove: tuple[str, ...]  # headers would reveal the newsgroup
    vocabulary_size: int    # V, words per document
    min_df: int
    max_df: float
    min_words_per_document: int
    validation_fraction: float
    feature_blocks: tuple[str, ...]  # pair vector = [A | B | A AND B]
    train_pairs: int
    validation_pairs: int
    test_pairs: int
    pair_seed: int            # identical documents and pairs for every run

    # --- Tsetlin machine ---
    clauses: int
    T: int
    s: float
    alternatives: int          # OR-alternatives per block (hierarchical only)
    append_negated: bool

    # --- training ---
    epochs: int
    batch_size: int
    train_eval_pairs: int   # training pairs scored each epoch (diagnosis only)

    def __post_init__(self) -> None:
        if self.model not in ("vanilla", "hierarchical"):
            raise ValueError(f"model must be 'vanilla' or 'hierarchical', got {self.model!r}")
        if self.feature_blocks not in (("A", "B"), ("A", "B", "shared")):
            raise ValueError("feature_blocks must be [A, B] or [A, B, shared]")
        for name in ("vocabulary_size", "train_pairs", "validation_pairs", "test_pairs",
                     "clauses", "epochs", "batch_size", "alternatives"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @classmethod
    def from_json(cls, path: Path | str, model: str) -> "ExperimentConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)} - {"model"}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        missing = known - set(raw)
        if missing:
            raise ValueError(f"Missing config keys in {path}: {sorted(missing)}")
        for key in ("remove", "feature_blocks"):
            if key in raw:
                raw[key] = tuple(raw[key])
        return cls(model=model, **raw)

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------- model
def hierarchy_structure(config: ExperimentConfig, V: int) -> tuple:
    n_blocks = len(config.feature_blocks)
    if config.model == "vanilla":
        # One conjunction over the whole input vector: a standard (flat) Tsetlin machine clause.
        return ((htm.AND_GROUP, n_blocks * V), (htm.AND_GROUP, 1))
    # (A_alt1 OR A_alt2 OR ...) AND (B_alt1 OR ...) AND (shared_alt1 OR ...)
    # Each alternative is a conjunction over the V words of one block.
    return ((htm.AND_GROUP, V), (htm.OR_ALTERNATIVES, config.alternatives), (htm.AND_GROUP, n_blocks))


def build_model(config: ExperimentConfig, V: int, seed: int) -> TsetlinMachine:
    # no_clipping=True: score() returns the raw vote sum instead of clipping it to [-T, T]. Training is
    # unchanged, but the calibrated threshold can then separate pairs that would be clipped to the same value.
    return TsetlinMachine(
        config.clauses, config.T, config.s,
        hierarchy_structure=hierarchy_structure(config, V),
        append_negated=config.append_negated,
        no_clipping=True,
        seed=seed,
    )


# ---------------- metrics
def binary_metrics(predictions: np.ndarray, targets: np.ndarray) -> dict:
    predictions = np.asarray(predictions).astype(bool)
    targets = np.asarray(targets).astype(bool)
    tp = int((predictions & targets).sum())
    tn = int((~predictions & ~targets).sum())
    fp = int((predictions & ~targets).sum())
    fn = int((~predictions & targets).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "accuracy": (tp + tn) / len(targets),
        "precision": precision,
        "recall": recall,                                     # accuracy on same-category pairs
        "specificity": tn / (tn + fp) if tn + fp else 0.0,    # accuracy on different-category pairs
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def best_threshold(scores: np.ndarray, targets: np.ndarray) -> tuple[float, float]:
    """Threshold on the vote sum that maximises accuracy on the given (validation) pairs.

    Predict 'same' when score >= threshold. Candidates are the observed scores plus one value above
    the maximum (predict 'different' for every pair), so the search is exact.
    """
    order = np.argsort(scores)
    sorted_scores = scores[order]
    sorted_targets = np.asarray(targets)[order].astype(np.int64)
    n = len(scores)
    positives = sorted_targets.sum()
    # Threshold at sorted_scores[i]: everything from i upward is predicted positive.
    positives_below = np.concatenate(([0], np.cumsum(sorted_targets)))[:-1]
    negatives_below = np.arange(n) - positives_below
    correct = negatives_below + (positives - positives_below)
    # Only the first occurrence of each distinct score is a valid cut point.
    first = np.concatenate(([True], sorted_scores[1:] != sorted_scores[:-1]))
    correct = np.where(first, correct, -1)
    best = int(np.argmax(correct))
    if n - positives > correct[best]:
        return float(sorted_scores[-1]) + 1.0, float((n - positives) / n)
    return float(sorted_scores[best]), float(correct[best] / n)


# ---------------- training
def score(model, split: PairSplit, batch_size: int) -> np.ndarray:
    scores = np.empty(len(split), dtype=np.float32)
    for index, X, _ in split.batches(batch_size):
        scores[index] = model.score(X)
    return scores


def evaluate(model, dataset: PairDataset, config: ExperimentConfig, train_subset: PairSplit) -> dict:
    """Validation and training metrics. Deliberately does not touch the test pairs."""
    val_scores = score(model, dataset.validation, config.batch_size)
    threshold, _ = best_threshold(val_scores, dataset.validation.Y)
    train_scores = score(model, train_subset, config.batch_size)
    return {
        "threshold": threshold,
        "validation": binary_metrics(val_scores >= threshold, dataset.validation.Y),
        "train": binary_metrics(train_scores >= threshold, train_subset.Y),
    }


def run_experiment(config: ExperimentConfig, seed: int, results_root: Path,
                   dataset: PairDataset | None = None) -> dict:
    out_dir = results_root / config.model / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = dataset or load_pair_dataset(config)
    fingerprint = dataset.fingerprint()
    for stale in ("final_metrics.json", "model_state.pkl"):  # never mix files from an earlier run
        (out_dir / stale).unlink(missing_ok=True)
    train_subset = dataset.train.subset(config.train_eval_pairs)
    model = build_model(config, dataset.V, seed)
    order_rng = np.random.default_rng(seed)

    print(f"[{config.model} seed={seed}] V={dataset.V} pairs train/val/test="
          f"{len(dataset.train)}/{len(dataset.validation)}/{len(dataset.test)}", flush=True)

    history: list[dict] = []
    best = {"validation_accuracy": -1.0}
    started = time.time()
    for epoch in range(1, config.epochs + 1):
        t0 = time.time()
        order = order_rng.permutation(len(dataset.train))
        for _, X, Y in dataset.train.batches(config.batch_size, order):
            model.fit(X, Y)
        train_time = time.time() - t0

        t1 = time.time()
        result = evaluate(model, dataset, config, train_subset)
        eval_time = time.time() - t1
        row = {
            "epoch": epoch,
            "train_accuracy": result["train"]["accuracy"],
            "validation_accuracy": result["validation"]["accuracy"],
            "threshold": result["threshold"],
            "train_time_s": round(train_time, 2),
            "eval_time_s": round(eval_time, 2),
        }
        history.append(row)
        if result["validation"]["accuracy"] > best["validation_accuracy"]:
            best = {"epoch": epoch, "validation_accuracy": result["validation"]["accuracy"],
                    "threshold": result["threshold"], "validation": result["validation"], "train": result["train"]}
            _save_checkpoint(out_dir / "model_state.pkl", {
                "state": model.save(), "threshold": best["threshold"], "epoch": epoch,
                "validation_accuracy": best["validation_accuracy"], "seed": seed,
                "config": config.to_dict(), "fingerprint": fingerprint,
            })
        print(f"[{config.model} seed={seed}] epoch {epoch:2d}: train {100 * row['train_accuracy']:.2f}%  "
              f"val {100 * row['validation_accuracy']:.2f}%  "
              f"[{train_time:.0f}s train, {eval_time:.0f}s eval]", flush=True)
        _write_history(out_dir / "epoch_metrics.csv", history)

    total_time = time.time() - started

    # Reload the best-validation model from disk and check that it reproduces its validation accuracy.
    model, saved = load_trained_model(config, dataset, out_dir)
    val_scores = score(model, dataset.validation, config.batch_size)
    restored = binary_metrics(val_scores >= saved["threshold"], dataset.validation.Y)["accuracy"]
    if restored != best["validation_accuracy"]:
        raise RuntimeError(f"Restored model gives validation accuracy {restored} "
                           f"but {best['validation_accuracy']} was recorded")

    # Model selection is finished: this is the only time the test pairs are scored.
    test_scores = score(model, dataset.test, config.batch_size)
    test_metrics = binary_metrics(test_scores >= best["threshold"], dataset.test.Y)
    np.savez_compressed(out_dir / "test_predictions.npz", scores=test_scores, threshold=best["threshold"],
                        targets=dataset.test.Y)

    last = history[-10:]
    final = {
        "config": config.to_dict(),
        "seed": seed,
        "dataset": dataset.describe(),
        "best_validation_epoch": best["epoch"],
        "best_validation_accuracy": best["validation_accuracy"],
        "threshold": best["threshold"],
        "validation": best["validation"],
        "test": test_metrics,
        "test_threshold0": binary_metrics(test_scores >= 0, dataset.test.Y),
        "train": best["train"],
        "last10_mean_validation_accuracy": float(np.mean([r["validation_accuracy"] for r in last])),
        "last10_std_validation_accuracy": float(np.std([r["validation_accuracy"] for r in last])),
        "runtime": {
            "total_s": round(total_time, 1),
            "mean_train_epoch_s": float(np.mean([r["train_time_s"] for r in history])),
            "python": platform.python_version(),
            "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    }
    # Saved before clause extraction, so clauses.py can redo a failed extraction without retraining.
    (out_dir / "final_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")

    print(f"[{config.model} seed={seed}] extracting clauses from epoch {best['epoch']} ...", flush=True)
    final["interpretability"] = extract_clauses(model, config, dataset, best["threshold"], out_dir, test_scores)
    (out_dir / "final_metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(f"[{config.model} seed={seed}] best epoch {best['epoch']}: test accuracy "
          f"{100 * test_metrics['accuracy']:.2f}% -> {out_dir}", flush=True)
    return final


def extract_clauses(model, config: ExperimentConfig, dataset: PairDataset, threshold: float, out_dir: Path,
                    test_scores: np.ndarray | None = None) -> dict:
    """Clause extraction for a trained (or reloaded) model; writes the clause files into out_dir."""
    if test_scores is None:
        test_scores = score(model, dataset.test, config.batch_size)
    fires_val = clause_firing(model, dataset.validation, config.batch_size)
    fires_test = clause_firing(model, dataset.test, config.batch_size)
    extractor = ClauseExtractor(model, config, dataset)
    return extractor.extract(fires_val, dataset.validation.Y, fires_test, test_scores, threshold,
                             dataset.test.Y, out_dir)


def load_trained_model(config: ExperimentConfig, dataset: PairDataset, run_dir: Path):
    with (run_dir / "model_state.pkl").open("rb") as f:
        saved = pickle.load(f)
    if saved["config"] != config.to_dict():
        raise ValueError(f"{run_dir}: the saved model was trained with a different configuration")
    if saved["fingerprint"] != dataset.fingerprint():
        raise ValueError(f"{run_dir}: the saved model was trained on different documents or pairs")
    model = build_model(config, dataset.V, seed=0)
    model.load(saved["state"])
    return model, saved


def _save_checkpoint(path: Path, checkpoint: dict) -> None:
    """Write to a temporary file first, so an interruption cannot destroy the previous checkpoint."""
    temporary = path.with_suffix(".tmp.pkl")
    with temporary.open("wb") as f:
        pickle.dump(checkpoint, f)
    temporary.replace(path)


def _write_history(path: Path, history: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", choices=["vanilla", "hierarchical"], default=["vanilla", "hierarchical"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    configs = [ExperimentConfig.from_json(args.config, model) for model in args.model]
    dataset = load_pair_dataset(configs[0])  # the data settings are the same for both models
    for seed in args.seeds:
        for config in configs:
            run_experiment(config, seed, args.results, dataset)


if __name__ == "__main__":
    main()
