"""Tests for the shared pipeline. They train nothing, but PyCUDA and the TM package must be installed.

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
from __future__ import annotations

import inspect
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import data  # noqa: E402
import tune  # noqa: E402
from clauses import clause_truth, impossible_leaves, leaf_truth  # noqa: E402
from compare import check_comparable  # noqa: E402
from data import load_pair_dataset, make_pairs, pair_features  # noqa: E402
from train import ExperimentConfig, best_threshold, binary_metrics, evaluate  # noqa: E402


class ConfigTests(unittest.TestCase):
    def test_models_share_all_other_settings(self):
        vanilla = ExperimentConfig.from_json(ROOT / "config.json", "vanilla").to_dict()
        hierarchical = ExperimentConfig.from_json(ROOT / "config.json", "hierarchical").to_dict()
        self.assertEqual((vanilla.pop("model"), hierarchical.pop("model")), ("vanilla", "hierarchical"))
        self.assertEqual(vanilla, hierarchical)

    def test_invalid_model_is_rejected(self):
        with self.assertRaises(ValueError):
            ExperimentConfig.from_json(ROOT / "config.json", "flat")

    def test_missing_setting_is_rejected(self):
        settings = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
        del settings["epochs"]
        with mock.patch.object(Path, "read_text", return_value=json.dumps(settings)):
            with self.assertRaisesRegex(ValueError, "epochs"):
                ExperimentConfig.from_json("config.json", "vanilla")


class PairTests(unittest.TestCase):
    def setUp(self):
        self.labels = np.repeat(np.arange(20), 15)

    def test_pairs_are_balanced_and_correctly_labelled(self):
        A, B, Y = make_pairs(self.labels, 1000, np.random.default_rng(0))
        self.assertEqual(Y.sum(), 500)
        np.testing.assert_array_equal(self.labels[A] == self.labels[B], Y == 1)
        self.assertFalse(np.any((A == B) & (Y == 1)), "a document is never paired with itself")

    def test_pairs_are_reproducible(self):
        first = make_pairs(self.labels, 200, np.random.default_rng(42))
        second = make_pairs(self.labels, 200, np.random.default_rng(42))
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_pair_features_layout(self):
        docs = sparse.csr_matrix(np.array([[1, 1, 0], [0, 1, 1]]))
        X = pair_features(docs, np.array([0]), np.array([1]), ("A", "B", "shared"))
        np.testing.assert_array_equal(X, [[1, 1, 0, 0, 1, 1, 0, 1, 0]])
        X2 = pair_features(docs, np.array([0]), np.array([1]), ("A", "B"))
        self.assertEqual(X2.shape, (1, 6))
        self.assertEqual(X.dtype, np.uint32)


class MetricTests(unittest.TestCase):
    def test_binary_metrics(self):
        m = binary_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 0, 1]))
        self.assertEqual((m["tp"], m["fp"], m["tn"], m["fn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(m["f1"], 0.5)

    def test_best_threshold_matches_brute_force(self):
        rng = np.random.default_rng(1)
        for _ in range(50):
            scores = rng.integers(-20, 20, size=200).astype(np.float32)
            targets = (rng.random(200) < 1 / (1 + np.exp(-scores / 5))).astype(np.uint32)
            threshold, accuracy = best_threshold(scores, targets)
            brute = max(((scores >= t) == (targets == 1)).mean() for t in np.unique(scores))
            self.assertAlmostEqual(accuracy, brute)
            self.assertAlmostEqual(((scores >= threshold) == (targets == 1)).mean(), accuracy)


    def test_best_threshold_can_reject_every_pair(self):
        scores, targets = np.array([1, 2, 3], dtype=np.float32), np.array([0, 0, 0])
        threshold, accuracy = best_threshold(scores, targets)
        self.assertEqual(accuracy, 1.0)
        self.assertFalse((scores >= threshold).any())


class DatasetTests(unittest.TestCase):
    """load_pair_dataset on a small synthetic corpus."""

    def load(self, test_word="common", **settings):
        def fetch(subset, remove):
            n = 200 if subset == "train" else 80
            extra = f" {test_word}" if subset == "test" else ""
            letters = "abcdefghij"
            # every document has its own word, so the vocabulary shows which documents were used
            texts = [f"common topic{letters[i % 4]} unique{letters[i // 100]}{letters[i // 10 % 10]}{letters[i % 10]}{extra}"
                     for i in range(n)]
            return SimpleNamespace(data=texts, target=np.arange(n) % 4)

        base = ExperimentConfig.from_json(ROOT / "config.json", "vanilla")
        config = replace(base, **{**dict(
            vocabulary_size=1000, min_df=1, max_df=1.0, min_words_per_document=1,
            train_pairs=100, validation_pairs=40, test_pairs=40), **settings})
        with mock.patch.object(data, "fetch_20newsgroups", fetch):
            return load_pair_dataset(config)

    def test_vocabulary_comes_from_training_documents_only(self):
        dataset = self.load(test_word="onlyintest")
        self.assertNotIn("onlyintest", dataset.vocabulary)
        unique = [w for w in dataset.vocabulary if w.startswith("unique")]
        self.assertEqual(len(unique), 170)  # 200 documents minus 15% validation

    def test_splits_have_independent_pairs(self):
        small, large = self.load(train_pairs=100), self.load(train_pairs=60)
        for name in ("validation", "test"):
            np.testing.assert_array_equal(getattr(small, name).A, getattr(large, name).A)
            np.testing.assert_array_equal(getattr(small, name).B, getattr(large, name).B)

    def test_newsgroup_labels_are_not_kept(self):
        dataset = self.load()
        self.assertFalse(hasattr(dataset, "category_names"))
        self.assertFalse(hasattr(dataset.train, "labels"))

    def test_fingerprint_identifies_the_data(self):
        self.assertEqual(self.load().fingerprint(), self.load().fingerprint())
        self.assertNotEqual(self.load().fingerprint(), self.load(pair_seed=7).fingerprint())

    def test_epoch_evaluation_does_not_use_test_pairs(self):
        self.assertNotIn("dataset.test", inspect.getsource(evaluate))
        self.assertNotIn("dataset.test", inspect.getsource(tune))

    def test_tuning_ranks_on_the_mean_of_both_models(self):
        def row(model, s, accuracy):
            return {"model": model, "s": s, "T": 100, "val_last5_mean": accuracy}
        rows = [row("vanilla", 1.0, 0.60), row("hierarchical", 1.0, 0.50),
                row("vanilla", 2.0, 0.57), row("hierarchical", 2.0, 0.57), row("vanilla", 3.0, 0.99)]
        self.assertEqual([s for _, s, _ in tune.rank(rows)], [2.0, 1.0])  # s=3 is unfinished


class ClauseLogicTests(unittest.TestCase):
    """V = 2 words; a vanilla leaf has features [A0 A1 B0 B1 S0 S1] and their negations."""
    BLOCKS = ["A", "B", "shared"]

    def vanilla(self, positive=(), negated=()):
        literals = np.zeros((1, 1, 12), dtype=bool)
        literals[0, 0, list(positive)] = True
        literals[0, 0, [6 + k for k in negated]] = True
        return literals, np.tile(np.arange(6), 2)[None, :]

    def impossible(self, **kwargs):
        literals, feature_of = self.vanilla(**kwargs)
        return bool(impossible_leaves(literals, feature_of, 6, 2, self.BLOCKS)[0, 0])

    def test_words_in_different_documents_are_possible(self):
        # A:0 AND B:1 is true for a pair although no single document contains both words.
        literals, feature_of = self.vanilla(positive=[0, 3])
        X = np.array([[1, 0, 0, 1, 0, 0], [1, 0, 1, 0, 1, 0]])
        self.assertEqual(leaf_truth(literals, feature_of, 6, X)[:, 0, 0].tolist(), [True, False])
        self.assertFalse(self.impossible(positive=[0, 3]))

    def test_contradictions(self):
        self.assertTrue(self.impossible(positive=[0], negated=[0]))      # A:0 AND NOT A:0
        self.assertTrue(self.impossible(positive=[4], negated=[0]))      # shared:0 AND NOT A:0
        self.assertTrue(self.impossible(positive=[0, 2], negated=[4]))   # A:0 AND B:0 AND NOT shared:0
        self.assertFalse(self.impossible(positive=[0], negated=[4]))     # A:0 AND NOT shared:0
        self.assertFalse(self.impossible())

    def test_empty_leaf_is_true(self):
        literals, feature_of = self.vanilla()
        self.assertTrue(leaf_truth(literals, feature_of, 6, np.zeros((1, 6)))[0, 0, 0])

    def test_hierarchical_clause_is_and_of_ors(self):
        leaves = np.array([[1, 0, 0, 1], [1, 1, 0, 0]], dtype=bool)  # two groups of two alternatives
        self.assertEqual(clause_truth(leaves, 2).tolist(), [True, False])


class CompareTests(unittest.TestCase):
    def runs(self, fingerprint="x", T=1):
        def run(model, f, t):
            return {"seed": 1, "dir": model, "dataset": {"fingerprint": f}, "config": {"model": model, "T": t}}
        return {"vanilla": [run("vanilla", "x", 1)], "hierarchical": [run("hierarchical", fingerprint, T)]}

    def test_only_comparable_runs_are_accepted(self):
        check_comparable(self.runs())
        with self.assertRaises(SystemExit):
            check_comparable(self.runs(fingerprint="y"))
        with self.assertRaises(SystemExit):
            check_comparable(self.runs(T=2))


if __name__ == "__main__":
    unittest.main()
