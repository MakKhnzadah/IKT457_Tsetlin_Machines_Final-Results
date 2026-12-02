"""Clause extraction and interpretability statistics.

train.py extracts clauses automatically. To redo it from saved models without retraining:
    run.bat clauses.py                               (all runs in results/)
    run.bat clauses.py --runs results/hierarchical/seed1

For every clause we record which literals it includes (as words, e.g. ``shared:hockey`` or
``NOT A:windows``), its vote polarity, and how often it fires on same- versus different-category
validation pairs. Clause structure is read from the trained Tsetlin automata, so this works for
both the flat (vanilla) and the hierarchical model.

Clause structure: AND over groups of (OR over alternatives), where each alternative is one conjunction
("leaf"). The vanilla model has one group with one leaf that spans the A, B and shared blocks. The
hierarchical model has one group per block. An empty conjunction is TRUE (as in the CUDA kernel).

Every clause gets exactly one status:
* constant:   always true by its structure (every group has an empty alternative); a pure bias term.
* impossible: can never be true for any document pair, because every alternative of some group
              contradicts itself (e.g. A:x AND NOT A:x, or shared:x AND NOT A:x).
* inactive:   not proven impossible, but not true for any training or validation pair.
* active:     everything else.
The effective literals of an active clause are those in alternatives that were true for at least one
training or validation pair, in groups without an empty alternative. Test pairs are not used for this.
The logic is checked against the GPU model: both must agree for every clause on every validation pair.
"""
from __future__ import annotations

import argparse
import csv
import json
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from data import PairDataset, PairSplit, load_pair_dataset

if TYPE_CHECKING:
    from train import ExperimentConfig

MAX_LISTED = 40  # literals listed per leaf in clauses.json


def clause_weights(model) -> np.ndarray:
    from pycuda import driver as cuda
    weights = np.empty(model.number_of_outputs * model.number_of_clauses, dtype=np.int32)
    cuda.memcpy_dtoh(weights, model.clause_weights_gpu)
    return weights[: model.number_of_clauses]


def clause_firing(model, split: PairSplit, batch_size: int) -> np.ndarray:
    """Boolean matrix (pairs, clauses): does the clause evaluate to true for the pair?"""
    outputs = []
    with warnings.catch_warnings():
        # transform() casts an uninitialised np.empty buffer to float32 before filling it
        warnings.simplefilter("ignore", RuntimeWarning)
        for _, X, _ in split.batches(batch_size):
            outputs.append(model.transform(X.reshape(X.shape[0], X.shape[1], 1)) > 0)
    return np.concatenate(outputs)


def leaf_truth(literals: np.ndarray, feature_of: np.ndarray, half: int, X: np.ndarray) -> np.ndarray:
    """Truth value of every leaf conjunction: (pairs, clauses, leaves).

    literals is (clauses, leaves, literals per leaf) with the positive literals in [:half] and the
    negated ones (if any) in [half:]. A leaf is true when none of its literals is violated.
    """
    n_clauses, n_leaves, n_literals = literals.shape
    X = X.astype(np.float32)
    truth = np.empty((len(X), n_clauses, n_leaves), dtype=bool)
    for leaf in range(n_leaves):
        x = X[:, feature_of[leaf, :half]]
        violated = (1 - x) @ literals[:, leaf, :half].T.astype(np.float32)
        if n_literals > half:
            violated += x @ literals[:, leaf, half:].T.astype(np.float32)
        truth[:, :, leaf] = violated == 0
    return truth


def impossible_leaves(literals: np.ndarray, feature_of: np.ndarray, half: int, V: int,
                      blocks: list[str]) -> np.ndarray:
    """(clauses, leaves): the conjunction contradicts itself, for any conceivable document pair."""
    n_clauses, n_leaves, n_literals = literals.shape
    impossible = np.zeros((n_clauses, n_leaves), dtype=bool)
    if n_literals == half:
        return impossible  # no negated literals, so no contradictions
    for leaf in range(n_leaves):
        required = np.zeros((n_clauses, 3, V), dtype=bool)  # axis 1: A, B, shared
        forbidden = np.zeros((n_clauses, 3, V), dtype=bool)
        features = feature_of[leaf, :half]
        block = np.array([("A", "B", "shared").index(b) for b in blocks])[features // V]
        required[:, block, features % V] = literals[:, leaf, :half]
        forbidden[:, block, features % V] = literals[:, leaf, half:]
        # shared:x is true exactly when A:x and B:x are both true.
        in_A = required[:, 0] | required[:, 2]
        in_B = required[:, 1] | required[:, 2]
        impossible[:, leaf] = ((in_A & forbidden[:, 0]) | (in_B & forbidden[:, 1])
                               | (in_A & in_B & forbidden[:, 2])).any(axis=1)
    return impossible


def clause_truth(leaves: np.ndarray, alternatives: int) -> np.ndarray:
    """AND over groups of (OR over alternatives). The last axis of ``leaves`` is the leaf index."""
    return leaves.reshape(*leaves.shape[:-1], -1, alternatives).any(axis=-1).all(axis=-1)


class ClauseExtractor:
    def __init__(self, model, config: ExperimentConfig, dataset: PairDataset):
        self.config = config
        self.V = dataset.V
        self.vocabulary = dataset.vocabulary
        self.blocks = list(config.feature_blocks)
        self.literals = model.get_literals().astype(bool)      # (clauses, leaves, literals per leaf)
        self.feature_of = model.map_ta_id_to_feature_id()      # (leaves, literals per leaf) -> feature
        self.half = self.literals.shape[2] // 2 if config.append_negated else self.literals.shape[2]
        self.weights = clause_weights(model)
        self.polarity = np.sign(self.weights)
        self.n_clauses, self.n_leaves = self.literals.shape[:2]
        self.alternatives = config.alternatives if config.model == "hierarchical" else 1

        self.leaf_pos = self.literals[:, :, :self.half].sum(axis=2)
        self.leaf_neg = self.literals[:, :, self.half:].sum(axis=2)
        self.leaf_impossible = impossible_leaves(self.literals, self.feature_of, self.half, self.V, self.blocks)
        self._observe(dataset)
        self._classify()

    def _observe(self, dataset: PairDataset) -> None:
        """Which leaves and clauses are true for at least one training or validation pair?"""
        self.leaf_observed = np.zeros((self.n_clauses, self.n_leaves), dtype=bool)
        self.clause_observed = np.zeros(self.n_clauses, dtype=bool)
        validation_truth = []
        feature_sum = 0
        # Training and validation pairs only: the test set is never used to shape the clause analysis.
        for split in (dataset.train, dataset.validation):
            for _, X, _ in split.batches(1000):
                leaves = leaf_truth(self.literals, self.feature_of, self.half, X)
                clauses = clause_truth(leaves, self.alternatives)
                self.leaf_observed |= leaves.any(axis=0)
                self.clause_observed |= clauses.any(axis=0)
                if split is dataset.validation:
                    validation_truth.append(clauses)
                    feature_sum = feature_sum + X.sum(axis=0)
        self.validation_truth = np.concatenate(validation_truth)
        self.feature_rate = feature_sum / len(dataset.validation)  # share of validation pairs with the feature

    def _classify(self) -> None:
        groups = (self.n_clauses, -1, self.alternatives)
        empty = (self.leaf_pos + self.leaf_neg) == 0
        group_true = empty.reshape(groups).any(axis=2)
        self.constant = group_true.all(axis=1)
        self.impossible = self.leaf_impossible.reshape(groups).all(axis=2).any(axis=1)
        self.active = self.clause_observed & ~self.constant
        self.inactive = ~self.constant & ~self.impossible & ~self.clause_observed
        self.effective = (self.leaf_observed & ~np.repeat(group_true, self.alternatives, axis=1)
                          & self.active[:, None])

    def status(self, clause: int) -> str:
        return next(s for s in ("constant", "impossible", "inactive", "active") if getattr(self, s)[clause])

    # ----- naming -----
    def feature_name(self, feature: int) -> tuple[str, str]:
        return self.blocks[feature // self.V], str(self.vocabulary[feature % self.V])

    def leaf_literals(self, clause: int, leaf: int) -> tuple[list[str], list[str]]:
        included = self.literals[clause, leaf]
        positive = [":".join(self.feature_name(self.feature_of[leaf, k])) for k in np.flatnonzero(included[:self.half])]
        negated = [":".join(self.feature_name(self.feature_of[leaf, k]))
                   for k in np.flatnonzero(included[self.half:]) + self.half]
        return positive, negated

    def clause_components(self, clause: int) -> list[dict]:
        components = []
        for leaf in range(self.n_leaves):
            positive, negated = self.leaf_literals(clause, leaf)
            component = {"leaf": leaf, "effective": bool(self.effective[clause, leaf]),
                         "logically_impossible": bool(self.leaf_impossible[clause, leaf]),
                         "true_for_some_train_or_validation_pair": bool(self.leaf_observed[clause, leaf]),
                         "positive_count": int(self.leaf_pos[clause, leaf]), "positive": positive[:MAX_LISTED],
                         "negated_count": int(self.leaf_neg[clause, leaf]), "negated": negated[:MAX_LISTED]}
            if self.config.model == "hierarchical":
                component["block"] = self.blocks[leaf // self.alternatives]
                component["alternative"] = leaf % self.alternatives
            components.append(component)
        return components

    def describe(self, clause: int, max_shown: int = 8) -> str:
        """Human-readable effective logical expression for one clause."""
        if self.constant[clause]:
            return "TRUE"
        if self.impossible[clause]:
            return "IMPOSSIBLE (contradicts itself)"
        if self.inactive[clause]:
            return "INACTIVE (not true for any training or validation pair)"

        def conjunction(leaf):
            positive, negated = self.leaf_literals(clause, leaf)
            parts = positive[:max_shown]
            if len(positive) > max_shown:
                parts.append(f"...(+{len(positive) - max_shown})")
            if negated:
                shown = ", ".join(negated[:max_shown])
                more = f", ...(+{len(negated) - max_shown})" if len(negated) > max_shown else ""
                parts.append(f"NOT{{{shown}{more}}}")
            return " AND ".join(parts) if parts else "TRUE"

        if self.config.model == "vanilla":
            return conjunction(0)
        groups = []
        for b, block in enumerate(self.blocks):
            leaves = [b * self.alternatives + a for a in range(self.alternatives)]
            shown = [leaf for leaf in leaves if self.effective[clause, leaf]]
            if not shown:
                continue  # block is always TRUE
            never = len(leaves) - len(shown)
            note = f" OR <{never} alternative(s) never true in train/validation>" if never else ""
            groups.append(f"[{block}: " + " OR ".join(f"({conjunction(leaf)})" for leaf in shown) + note + "]")
        return " AND ".join(groups)

    def diagram(self, clause: int, shown: int = 5) -> list[dict]:
        """Structure of one clause for drawing: one entry per block, each with its OR-alternatives.

        Clauses can have thousands of literals, so each alternative lists its literal counts and the
        literals that are violated by most validation pairs, i.e. those that most often stop the clause.
        """
        groups = []
        for b, block in enumerate(self.blocks):
            leaves = range(self.n_leaves) if self.config.model == "vanilla" else (
                range(b * self.alternatives, (b + 1) * self.alternatives))
            alternatives = []
            for leaf in leaves:
                if not self.effective[clause, leaf]:
                    continue
                included = np.flatnonzero(self.literals[clause, leaf])
                features = self.feature_of[leaf, included]
                included, features = included[features // self.V == b], features[features // self.V == b]
                negated = included >= self.half
                violated = np.where(negated, self.feature_rate[features], 1 - self.feature_rate[features])
                alternatives.append({
                    "required": int((~negated).sum()), "forbidden": int(negated.sum()),
                    "most_decisive": [{"word": self.feature_name(features[i])[1], "negated": bool(negated[i]),
                                       "violated_by": float(violated[i])} for i in np.argsort(-violated)[:shown]],
                })
            groups.append({"block": block, "alternatives": alternatives,
                           "never_true_alternatives": len(leaves) - len(alternatives)})
        return groups

    # ----- statistics -----
    def effective_counts(self) -> tuple[np.ndarray, np.ndarray]:
        positive = (self.leaf_pos * self.effective).sum(axis=1)
        negated = (self.leaf_neg * self.effective).sum(axis=1)
        return positive, negated

    def effective_literals_by_block(self) -> dict[str, dict[str, int]]:
        counts = {block: {"positive": 0, "negated": 0} for block in self.blocks}
        for leaf in range(self.n_leaves):
            mask = self.effective[:, leaf]
            per_ta = self.literals[mask, leaf, :].sum(axis=0)
            block_of_ta = self.feature_of[leaf] // self.V
            for b, block in enumerate(self.blocks):
                counts[block]["positive"] += int(per_ta[:self.half][block_of_ta[:self.half] == b].sum())
                counts[block]["negated"] += int(per_ta[self.half:][block_of_ta[self.half:] == b].sum())
        return counts

    def extract(self, fires_val: np.ndarray, Y_val: np.ndarray, fires_test: np.ndarray,
                test_scores: np.ndarray, threshold: float, Y_test: np.ndarray, out_dir: Path) -> dict:
        if not np.array_equal(self.validation_truth, fires_val):
            wrong = np.flatnonzero((self.validation_truth != fires_val).any(axis=0))
            raise RuntimeError(f"Extracted logic disagrees with the GPU model for {len(wrong)} clauses, "
                               f"e.g. {wrong[:10].tolist()}")
        out_dir.mkdir(parents=True, exist_ok=True)
        polarity = self.polarity
        fire_same = fires_val[Y_val == 1].mean(axis=0)
        fire_diff = fires_val[Y_val == 0].mean(axis=0)
        fire_any = fires_val.mean(axis=0)
        # Positive clauses should fire more on same pairs, negative clauses more on different pairs.
        discrimination = polarity * (fire_same - fire_diff)
        n_pos, n_neg = self.effective_counts()
        size = n_pos + n_neg
        active = self.active

        # ---- all clauses (JSON) ----
        clauses = []
        for c in range(self.n_clauses):
            clauses.append({
                "clause": c,
                "weight": int(self.weights[c]),
                "votes_for": "same" if self.weights[c] > 0 else "different",
                "status": self.status(c),
                "effective_positive_literals": int(n_pos[c]),
                "effective_negated_literals": int(n_neg[c]),
                "fire_rate_same": float(fire_same[c]),
                "fire_rate_different": float(fire_diff[c]),
                "discrimination": float(discrimination[c]),
                "expression": self.describe(c),
                "components": self.clause_components(c),
            })
        (out_dir / "clauses.json").write_text(json.dumps(clauses, indent=1), encoding="utf-8")

        # ---- top clauses (text) ----
        lines = [f"{self.config.model} TM: clauses ranked by discrimination on validation pairs",
                 "discrimination = polarity * (fire rate on same pairs - fire rate on different pairs)",
                 "Always-true blocks are left out; alternatives never true in train/validation are only counted.", ""]
        for sign, label in ((1, "same category"), (-1, "different category")):
            ranked = [c for c in np.argsort(-discrimination) if polarity[c] == sign][:15]
            lines.append(f"=== Top 15 clauses voting for '{label}' ===")
            for c in ranked:
                lines.append(f"Clause {c} (w={self.weights[c]}, +{n_pos[c]}/-{n_neg[c]} literals) "
                             f"fires on {100 * fire_same[c]:.1f}% same / {100 * fire_diff[c]:.1f}% different pairs, "
                             f"discrimination {discrimination[c]:.3f}")
                lines.append(f"    {self.describe(c)}")
            lines.append("")
        (out_dir / "clauses_top.txt").write_text("\n".join(lines), encoding="utf-8")

        # ---- strongest clauses for the diagrams in compare.py ----
        diagrams = []
        for sign, vote in ((1, "same"), (-1, "different")):
            ranked = [c for c in np.argsort(-discrimination) if polarity[c] == sign and active[c]][:2]
            diagrams += [{"clause": int(c), "votes_for": vote, "rank": rank,
                          "fire_rate_same": float(fire_same[c]), "fire_rate_different": float(fire_diff[c]),
                          "groups": self.diagram(int(c))} for rank, c in enumerate(ranked, 1)]
        (out_dir / "clause_diagrams.json").write_text(json.dumps(diagrams, indent=1), encoding="utf-8")

        # ---- word importance (CSV): discrimination of the clauses an effective literal appears in ----
        importance: dict[tuple[str, str, str], list[float]] = {}
        for c in np.flatnonzero(discrimination > 0):
            for leaf in np.flatnonzero(self.effective[c]):
                for k in np.flatnonzero(self.literals[c, leaf]):
                    block, word = self.feature_name(self.feature_of[leaf, k])
                    kind = "positive" if k < self.half else "negated"
                    entry = importance.setdefault((block, word, kind), [0.0, 0.0, 0])
                    entry[0] += polarity[c] * discrimination[c]  # > 0: evidence for 'same'
                    entry[1] += discrimination[c]
                    entry[2] += 1
        with (out_dir / "word_importance.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["block", "word", "literal", "signed_importance", "importance", "clauses"])
            for (block, word, kind), (signed, total, count) in sorted(importance.items(), key=lambda kv: -kv[1][1]):
                writer.writerow([block, word, kind, f"{signed:.5f}", f"{total:.5f}", count])

        # ---- local explanations: which active clauses support one prediction? ----
        predictions = test_scores >= threshold
        supporting = fires_test & active[None, :] & (polarity[None, :] == np.where(predictions, 1, -1)[:, None])
        literals_in_explanation = (supporting * size[None, :]).sum(axis=1)
        explanations = self.example_explanations(fires_test, test_scores, threshold, Y_test, discrimination)
        (out_dir / "example_explanations.json").write_text(json.dumps(explanations, indent=1), encoding="utf-8")

        # ---- summary statistics ----
        ranked = np.sort(np.clip(discrimination, 0, None))[::-1]
        total_disc = ranked.sum()
        summary = {
            "clauses": int(self.n_clauses),
            "active_clauses": int(active.sum()),
            "constant_clauses": int(self.constant.sum()),
            "inactive_clauses": int(self.inactive.sum()),
            "impossible_clauses": int(self.impossible.sum()),
            "impossible_leaves": int(self.leaf_impossible.sum()),
            "never_true_leaves": int((~self.leaf_observed).sum()),
            "mean_effective_positive_literals_active": float(n_pos[active].mean()) if active.any() else 0.0,
            "mean_effective_negated_literals_active": float(n_neg[active].mean()) if active.any() else 0.0,
            "median_effective_literals_active": float(np.median(size[active])) if active.any() else 0.0,
            "active_clauses_with_positive_literals": int((active & (n_pos > 0)).sum()),
            "effective_literals_by_block": self.effective_literals_by_block(),
            "always_firing_clauses": int((fire_any == 1).sum()),
            "never_firing_clauses": int((fire_any == 0).sum()),
            "discriminative_clauses": int((discrimination > 0.05).sum()),
            "mean_discrimination": float(discrimination.mean()),
            "max_discrimination": float(discrimination.max()),
            "discrimination_share_top50": float(ranked[:50].sum() / total_disc) if total_disc else 0.0,
            "mean_firing_clauses_per_test_pair": float(fires_test.sum(axis=1).mean()),
            "mean_supporting_clauses_per_prediction": float(supporting.sum(axis=1).mean()),
            "mean_literals_in_supporting_clauses": float(literals_in_explanation.mean()),
        }
        np.savez_compressed(out_dir / "clause_stats.npz", weights=self.weights, effective_positive=n_pos,
                            effective_negated=n_neg, active=active, constant=self.constant,
                            inactive=self.inactive, impossible=self.impossible,
                            fire_same=fire_same, fire_diff=fire_diff, discrimination=discrimination)
        return summary

    def example_explanations(self, fires_test, scores, threshold, Y_test, discrimination, k: int = 5) -> list[dict]:
        """Top supporting clauses for a few test pairs: correct same, correct different, and the two errors."""
        predictions = (scores >= threshold).astype(int)
        result = []
        for wanted_y, wanted_pred, label in ((1, 1, "correct same"), (0, 0, "correct different"),
                                             (0, 1, "false same"), (1, 0, "false different")):
            candidates = np.flatnonzero((Y_test == wanted_y) & (predictions == wanted_pred))
            if not len(candidates):
                continue
            index = int(candidates[0])
            sign = 1 if predictions[index] == 1 else -1
            supporting = np.flatnonzero(fires_test[index] & self.active & (self.polarity == sign))
            supporting = supporting[np.argsort(-discrimination[supporting])][:k]
            result.append({
                "test_pair": index, "case": label, "target": int(Y_test[index]),
                "prediction": int(predictions[index]), "score": float(scores[index]),
                "threshold": float(threshold),
                "supporting_clauses": [{"clause": int(c), "discrimination": float(discrimination[c]),
                                        "expression": self.describe(int(c))} for c in supporting],
            })
        return result


def main() -> None:
    from train import ExperimentConfig, binary_metrics, extract_clauses, load_trained_model, score

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="*")
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    run_dirs = args.runs or sorted(p.parent for p in args.results.glob("*/seed*/model_state.pkl"))
    if not run_dirs:
        raise SystemExit("No saved models found")

    datasets = {}  # one dataset per distinct configuration (the model does not affect the data)
    for run_dir in run_dirs:
        final_path = run_dir / "final_metrics.json"
        final = json.loads(final_path.read_text(encoding="utf-8"))
        raw = final["config"]
        config = ExperimentConfig(**{**raw, "remove": tuple(raw["remove"]),
                                     "feature_blocks": tuple(raw["feature_blocks"])})
        key = json.dumps({k: v for k, v in raw.items() if k != "model"}, sort_keys=True)
        if key not in datasets:
            datasets[key] = load_pair_dataset(config)
        dataset = datasets[key]
        model, saved = load_trained_model(config, dataset, run_dir)

        test_scores = score(model, dataset.test, config.batch_size)
        accuracy = binary_metrics(test_scores >= saved["threshold"], dataset.test.Y)["accuracy"]
        if accuracy != final["test"]["accuracy"]:
            raise SystemExit(f"{run_dir}: reloaded model gives {accuracy}, recorded {final['test']['accuracy']}")

        final["interpretability"] = extract_clauses(model, config, dataset, saved["threshold"], run_dir, test_scores)
        final_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
        print(f"{run_dir}: test accuracy reproduced ({100 * accuracy:.2f}%), clauses re-extracted")


if __name__ == "__main__":
    main()
