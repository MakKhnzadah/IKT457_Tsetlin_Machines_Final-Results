"""Unified data preparation for the 20 Newsgroups document-pair task.

Y = 1 if two documents come from the same newsgroup, Y = 0 otherwise.

Pipeline (identical for every model):
1. Load the official 20 Newsgroups train/test split with headers, footers and quotes removed
   (the headers contain the newsgroup name and would leak the label).
2. Hold out a random validation split from the training documents. It is used for the decision
   threshold and for choosing the best epoch. The split does not use the newsgroup labels.
3. Binary bag-of-words over the V most frequent words, fitted on the remaining training documents only.
4. Drop documents with fewer than ``min_words_per_document`` vocabulary words.
5. Draw balanced pairs inside each document split, so no document appears in two splits. This is the
   only place where the newsgroup labels are used; afterwards only the pair label Y is kept.
6. A pair is encoded as [words in A | words in B | words in both A and B].
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split

if TYPE_CHECKING:
    from train import ExperimentConfig


@dataclass
class PairSplit:
    """Documents of one split and the pairs drawn from them. Features are built lazily per batch."""
    name: str
    documents: sparse.csr_matrix   # (documents, V) binary
    A: np.ndarray                  # first document of each pair
    B: np.ndarray                  # second document of each pair
    Y: np.ndarray                  # 1 = same newsgroup
    feature_blocks: tuple[str, ...]

    def __len__(self) -> int:
        return len(self.Y)

    def features(self, index: np.ndarray | slice | None = None) -> np.ndarray:
        A = self.A if index is None else self.A[index]
        B = self.B if index is None else self.B[index]
        return pair_features(self.documents, A, B, self.feature_blocks)

    def batches(self, batch_size: int, order: np.ndarray | None = None):
        """Yield (index, features, targets) batches, optionally in a given order."""
        order = np.arange(len(self)) if order is None else order
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            yield index, self.features(index), self.Y[index]

    def subset(self, n: int) -> "PairSplit":
        return PairSplit(self.name, self.documents, self.A[:n], self.B[:n], self.Y[:n],
                         self.feature_blocks)


@dataclass
class PairDataset:
    train: PairSplit
    validation: PairSplit
    test: PairSplit
    vocabulary: np.ndarray

    @property
    def V(self) -> int:
        return len(self.vocabulary)

    def fingerprint(self) -> str:
        """Hash of the vocabulary, documents and pairs: equal fingerprints mean identical data."""
        digest = hashlib.sha256("\n".join(self.vocabulary).encode("utf-8"))
        for split in (self.train, self.validation, self.test):
            digest.update("|".join((split.name, *split.feature_blocks)).encode("utf-8"))
            documents = split.documents.sorted_indices()
            for array in (documents.indptr, documents.indices, split.A, split.B, split.Y):
                digest.update(np.asarray(array, dtype=np.int64).tobytes())
        return digest.hexdigest()

    def describe(self) -> dict:
        return {
            "fingerprint": self.fingerprint(),
            "vocabulary_size": self.V,
            "documents": {s.name: int(s.documents.shape[0]) for s in (self.train, self.validation, self.test)},
            "pairs": {s.name: int(len(s)) for s in (self.train, self.validation, self.test)},
            "positive_fraction": {s.name: float(s.Y.mean()) for s in (self.train, self.validation, self.test)},
            "mean_words_per_document": {
                s.name: float(s.documents.sum(axis=1).mean()) for s in (self.train, self.validation, self.test)
            },
        }


def pair_features(documents: sparse.csr_matrix, A: np.ndarray, B: np.ndarray,
                  feature_blocks: tuple[str, ...]) -> np.ndarray:
    XA = documents[A].toarray().astype(np.uint32)
    XB = documents[B].toarray().astype(np.uint32)
    blocks = [XA, XB]
    if "shared" in feature_blocks:
        blocks.append(XA & XB)  # 1 only where the word occurs in both documents
    return np.ascontiguousarray(np.hstack(blocks), dtype=np.uint32)


def make_pairs(labels: np.ndarray, n_pairs: int, rng: np.random.Generator):
    """Balanced pairs: exactly half same-category, half different-category, in random order."""
    n_categories = int(labels.max()) + 1
    by_category = [np.flatnonzero(labels == c) for c in range(n_categories)]

    Y = np.zeros(n_pairs, dtype=np.uint32)
    Y[: n_pairs // 2] = 1
    rng.shuffle(Y)

    A = np.empty(n_pairs, dtype=np.int64)
    B = np.empty(n_pairs, dtype=np.int64)
    for p in range(n_pairs):
        c1 = int(rng.integers(n_categories))
        if Y[p] == 1:
            a, b = rng.choice(by_category[c1], size=2, replace=False)
        else:
            c2 = (c1 + int(rng.integers(1, n_categories))) % n_categories  # uniform over the other 19
            a = rng.choice(by_category[c1])
            b = rng.choice(by_category[c2])
        A[p], B[p] = a, b
    return A, B, Y


def load_pair_dataset(config: ExperimentConfig) -> PairDataset:
    remove = tuple(config.remove)
    train = fetch_20newsgroups(subset="train", remove=remove)
    test = fetch_20newsgroups(subset="test", remove=remove)

    # Split before fitting the vocabulary, and without stratifying on the newsgroup labels.
    train_docs, val_docs = train_test_split(
        np.arange(len(train.data)), test_size=config.validation_fraction, random_state=config.pair_seed,
    )
    texts = {
        "train": [train.data[i] for i in train_docs],
        "validation": [train.data[i] for i in val_docs],
        "test": test.data,
    }
    # Newsgroup labels: passed to make_pairs to derive Y, and not stored anywhere.
    labels = {"train": train.target[train_docs], "validation": train.target[val_docs], "test": test.target}

    vectorizer = CountVectorizer(
        binary=True,
        max_features=config.vocabulary_size,
        stop_words="english",
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
        min_df=config.min_df,
        max_df=config.max_df,
    )
    vectorizer.fit(texts["train"])

    n_pairs = {"train": config.train_pairs, "validation": config.validation_pairs, "test": config.test_pairs}
    splits = {}
    for stream, name in enumerate(("train", "validation", "test")):
        X = vectorizer.transform(texts[name]).tocsr()
        keep = np.asarray(X.sum(axis=1)).ravel() >= config.min_words_per_document
        # One independent random stream per split: changing one split never changes the others.
        rng = np.random.default_rng([config.pair_seed, stream])
        A, B, Y = make_pairs(labels[name][keep], n_pairs[name], rng)
        splits[name] = PairSplit(name, X[keep], A, B, Y, tuple(config.feature_blocks))

    return PairDataset(splits["train"], splits["validation"], splits["test"], vectorizer.get_feature_names_out())
