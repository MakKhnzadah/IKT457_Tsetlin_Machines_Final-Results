from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer
import numpy as np
import time
import PyHierarchicalTsetlinMachineCUDA.tm as htm
from PyHierarchicalTsetlinMachineCUDA.tm import TsetlinMachine
#-------------- import dataset------
remove = ("headers", "footers", "quotes")  # headers would reveal the newsgroup
train = fetch_20newsgroups(subset = "train", remove=remove)
test = fetch_20newsgroups(subset = "test", remove = remove)

#---------- convert to binary vectors -------------
WORDS = 2000  # vocabulary size per document (V)
vectorizer = CountVectorizer(
    binary=True,
    max_features=WORDS,
    stop_words="english",
    token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
    min_df=5,
    max_df=0.5,
)
X_train = vectorizer.fit_transform(train.data)
X_test= vectorizer.transform(test.data)
vocab = vectorizer.get_feature_names_out()
V = len(vocab)

#--------- remove documents with few words -------------
words_per_doc_train = np.asarray(X_train.sum(axis=1)).ravel()
words_per_doc_test = np.asarray(X_test.sum(axis=1)).ravel()

min_words = 5
keep_training = words_per_doc_train >= min_words
keep_testing = words_per_doc_test >= min_words

X_train, y_train = X_train[keep_training], train.target[keep_training]
X_test, y_test = X_test[keep_testing], test.target[keep_testing]

def make_pairs(y_docs, n_pairs, rng):
    n_categories = y_docs.max() + 1
    docs_by_category =  [np.where(y_docs == c)[0] for c in range (n_categories)]

    Y = np.zeros(n_pairs, dtype=np.uint32)
    Y[: n_pairs // 2] = 1 
    rng.shuffle(Y)

    A = np.empty(n_pairs, dtype=np.int64)
    B = np.empty(n_pairs, dtype=np.int64)

    for p in range(n_pairs):
        c1 = rng.integers(n_categories)
        if Y[p] == 1:
            a, b = rng.choice(docs_by_category[c1], size=2, replace=False)
        else:
            c2 = (c1 + rng.integers(1, n_categories)) % n_categories
            a = rng.choice(docs_by_category[c1])
            b = rng.choice(docs_by_category[c2])
        A[p], B[p] = a, b

    return A, B, Y
rng = np.random.default_rng(42)
A_train, B_train, Y_train = make_pairs(y_train, 20000, rng)
A_test, B_test, Y_test = make_pairs(y_test, 4000, rng)

#---------- build feature vector: [words in A | words in B | words in BOTH] -----------

def pair_features(X_docs, A, B):
    XA = X_docs[A].toarray()
    XB = X_docs[B].toarray()
    shared = XA & XB  # 1 only where the word is in both documents
    return np.hstack([XA, XB, shared]).astype(np.uint32)

#--------- hierarchical tsetlin maschine -----------
Clauses = 1000 
T = 1000
s = 1.0
Alternatives = 3
EPOCHS = 50
BATCH = 2000
FLAT = False  # True = vanilla (one AND over everything), False = hierarchical

if FLAT:
    hierarchy = (
        (htm.AND_GROUP, 3 * V),
        (htm.AND_GROUP, 1),
    )
else:
    # (A_alt1 OR ...) AND (B_alt1 OR ...) AND (shared_alt1 OR ...)
    hierarchy = (
        (htm.AND_GROUP, V),
        (htm.OR_ALTERNATIVES, Alternatives),
        (htm.AND_GROUP, 3),
    )
model = TsetlinMachine(Clauses, T,s, hierarchy_structure=hierarchy)

def predict_in_batches (model, X_docs, A, B):
    predictions = np.empty(len(A), dtype=np.int32)
    for i in range (0, len(A), BATCH):
        X_batch = pair_features(X_docs, A[i:i + BATCH], B[i:i + BATCH])
        predictions[i:i + BATCH] = model.predict(X_batch)
    return predictions

print(f"{'Flat' if FLAT else 'Hierarchical'} TM: clauses={Clauses}, T={T}, s={s}, "
      f"alternatives={Alternatives}, words={V}, remove={remove}")
best = 0.0
history = []
for epoch in range(1, EPOCHS + 1):
    start = time.time()
    order = rng.permutation(len(Y_train))
    for i in range(0, len(order), BATCH):
        idx = order[i:i + BATCH]
        model.fit(pair_features(X_train, A_train[idx], B_train[idx]), Y_train[idx])

    pred = predict_in_batches(model, X_test, A_test, B_test)
    test_acc = (pred == Y_test).mean()
    same = (pred[Y_test == 1] == 1).mean()
    different = (pred[Y_test == 0] == 0).mean()
    best = max(best, test_acc)
    history.append(test_acc)

    # Diagnosis: accuracy on (a sample of) the training pairs.
    # train >> test -> the model memorizes (more pairs helps)
    # train ~= test -> the model lacks capacity/information
    pred_train = predict_in_batches(model, X_train, A_train[:4000], B_train[:4000])
    train_acc = (pred_train == Y_train[:4000]).mean()

    print(f"Epoch {epoch:2d}: train {100 * train_acc:.2f}%  test {100 * test_acc:.2f}%  (best {100 * best:.2f}%)  "
          f"(same {100 * same:.1f}%, different {100 * different:.1f}%)  ({time.time() - start:.1f}s)")

last = history[-10:]
print()
print(f"Best test: {100 * best:.2f}%   Mean of last {len(last)} epochs: {100 * np.mean(last):.2f}%")