"""Reader 2 of docs/model_plan.md: the words of a document as inputs to a linear model.

A document becomes the counts of its words, damped and scaled to length 1 over a vocabulary;
a ridge fit gives each word a weight; a document's score is the weighted sum. The vocabulary
and the weights come only from the documents handed to ``fit``, which the caller cuts by
time, so a word list can never be chosen with later text.
"""
import re
from collections import Counter

import numpy as np

WORD = re.compile(r"[a-z]{3,}")
LEAST = 0.01        # a word must be in this share of the fitting documents...
MOST = 0.50         # ...and in no more than this share: rarer says too little, commoner says nothing
TOP = 3000          # at most this many words, the ones in most documents first


def tokens(text: str) -> list:
    """The document's words: runs of three or more letters, lower case. Figures are left out,
    so a release is read for what it says, not for the size of its numbers."""
    return WORD.findall(text.lower())


def vocabulary(documents: list, least: float = LEAST, most: float = MOST, top: int = TOP) -> list:
    """The words found in a share of ``documents`` (lists of tokens) from ``least`` to ``most``,
    those in most documents first, ties in alphabetical order, at most ``top``."""
    if not documents:
        raise ValueError("no document to choose words from")
    found = Counter(word for words in documents for word in set(words))
    low, high = least * len(documents), most * len(documents)
    kept = sorted((word for word, count in found.items() if low <= count <= high), key=lambda word: (-found[word], word))
    return kept[:top]


def matrix(documents: list, words: list) -> np.ndarray:
    """One row per document, one column per word: log(1 + count), the row scaled to length 1.
    A document with none of the words is a row of zeros."""
    column = {word: position for position, word in enumerate(words)}
    out = np.zeros((len(documents), len(words)), dtype=np.float32)
    for row, document in enumerate(documents):
        for word, count in Counter(document).items():
            if word in column:
                out[row, column[word]] = np.log1p(count)
    length = np.sqrt((out ** 2).sum(axis=1, keepdims=True))
    return np.divide(out, length, out=out, where=length > 0)


def fit(documents: list, target: np.ndarray, penalty: float, **choice) -> tuple:
    """(words, weights, middle): the vocabulary of ``documents`` and the ridge weights that best
    give ``target`` from their word rows. ``middle`` is each word's mean over the documents,
    taken off before the weights apply, so a score of 0 is a document like the average one.
    ``penalty`` is per document: the same value means the same pull at any number of documents.
    """
    target = np.asarray(target, dtype=float)
    if len(documents) != len(target) or np.isnan(target).any():
        raise ValueError("fit needs one known target per document")
    if penalty <= 0:
        raise ValueError("the penalty is positive: with more words than documents nothing else pins the weights")
    words = vocabulary(documents, **choice)
    if not words:
        raise ValueError("no word passes the vocabulary's limits")
    rows = matrix(documents, words).astype(float)
    middle = rows.mean(axis=0)
    rows -= middle
    weights = np.linalg.solve(rows.T @ rows + penalty * len(documents) * np.eye(len(words)),
                              rows.T @ (target - target.mean()))
    return words, weights, middle


def score(documents: list, reader: tuple) -> np.ndarray:
    """Each document's score under a reader from ``fit``."""
    words, weights, middle = reader
    return (matrix(documents, words).astype(float) - middle) @ weights
