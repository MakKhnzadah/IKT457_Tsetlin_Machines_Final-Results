"""Choose s and T on the validation pairs. The test pairs are never scored here.

    run.bat tune.py                                  (full grid, both models, seed 1)
    run.bat tune.py --s 1 2 --T 300 1000             (smaller grid)

All other settings come from config.json. Both models get the same s and T, so that they stay comparable.
Selection rule, fixed in advance: the highest validation accuracy averaged over the last 5 epochs and over
both models. The average is used because the best single epoch is partly luck when the accuracy fluctuates.

Every finished run is added to results_tuning/tuning.csv at once. If the search is interrupted, start it
again with the same command: finished runs are skipped.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

from data import load_pair_dataset
from train import ExperimentConfig, build_model, evaluate

MODELS = ("vanilla", "hierarchical")
LAST_EPOCHS = 5


def settings_id(config: ExperimentConfig) -> str:
    """Identifies every setting that is not searched over, so old rows are not reused after a config change."""
    fixed = {k: v for k, v in config.to_dict().items() if k not in ("model", "s", "T")}
    return hashlib.sha256(json.dumps(fixed, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def validation_run(config: ExperimentConfig, seed: int, dataset) -> dict:
    """Train as in train.py, but use only training and validation pairs."""
    model = build_model(config, dataset.V, seed)
    order_rng = np.random.default_rng(seed)
    train_subset = dataset.train.subset(config.train_eval_pairs)
    validation, training = [], []
    for _ in range(config.epochs):
        for _, X, Y in dataset.train.batches(config.batch_size, order_rng.permutation(len(dataset.train))):
            model.fit(X, Y)
        result = evaluate(model, dataset, config, train_subset)
        validation.append(result["validation"]["accuracy"])
        training.append(result["train"]["accuracy"])
    return {
        "val_last5_mean": float(np.mean(validation[-LAST_EPOCHS:])),
        "val_best": float(max(validation)),
        "best_epoch": int(np.argmax(validation)) + 1,
        "train_last5_mean": float(np.mean(training[-LAST_EPOCHS:])),
    }


def rank(rows: list[dict]) -> list[tuple[float, float, float]]:
    """(mean validation accuracy, s, T), best first; only settings finished for both models."""
    scores = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scores[(float(row["s"]), int(row["T"]))][row["model"]].append(float(row["val_last5_mean"]))
    return sorted(((float(np.mean([np.mean(by_model[m]) for m in MODELS])), s, T)
                   for (s, T), by_model in scores.items() if all(m in by_model for m in MODELS)), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--s", type=float, nargs="+", default=[1.0, 1.5, 2.0, 3.0])
    parser.add_argument("--T", type=int, nargs="+", default=[100, 300, 1000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--results", type=Path, default=Path("results_tuning"))
    args = parser.parse_args()

    base = {model: ExperimentConfig.from_json(args.config, model) for model in MODELS}
    fixed = settings_id(base["vanilla"])
    dataset = load_pair_dataset(base["vanilla"])
    args.results.mkdir(parents=True, exist_ok=True)
    path = args.results / "tuning.csv"
    rows = []
    if path.exists():
        with path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    done = {(r["settings"], r["model"], float(r["s"]), int(r["T"]), int(r["seed"])) for r in rows}

    runs = [(s, T, seed, model) for s in args.s for T in args.T for seed in args.seeds for model in MODELS]
    for number, (s, T, seed, model) in enumerate(runs, 1):
        if (fixed, model, s, T, seed) in done:
            continue
        result = validation_run(replace(base[model], s=s, T=T), seed, dataset)
        row = {"settings": fixed, "model": model, "s": s, "T": T, "seed": seed, "epochs": base[model].epochs, **result}
        new_file = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if new_file:
                writer.writeheader()
            writer.writerow(row)
        rows.append(row)
        print(f"[{number}/{len(runs)}] {model:12s} s={s} T={T} seed={seed}: "
              f"val last 5 {100 * result['val_last5_mean']:.2f}%  best {100 * result['val_best']:.2f}% "
              f"(epoch {result['best_epoch']})  train {100 * result['train_last5_mean']:.2f}%", flush=True)

    # Rank exactly the runs that were asked for, so every setting is judged on the same seeds.
    requested = {(s, T, seed, model) for s, T, seed, model in runs}
    ranking = rank([r for r in rows if r["settings"] == fixed
                    and (float(r["s"]), int(r["T"]), int(r["seed"]), r["model"]) in requested])
    print("\nValidation accuracy (last 5 epochs, mean of both models):")
    for accuracy, s, T in ranking:
        print(f"  s={s:<5} T={T:<6} {100 * accuracy:.2f}%")
    _, s, T = ranking[0]
    print(f'\nChosen on validation: "s": {s}, "T": {T}. Put these in config.json, then run train.py.')


if __name__ == "__main__":
    main()
