"""Decision tree classifier (CART, Gini impurity) written from scratch.

The interesting part is the split search. For every candidate feature the
samples are sorted once by that feature's value; after that, the class
counts on the left of every possible threshold come from a single cumulative
sum, so all thresholds are scored in one pass. That is O(n log n) per feature
per node instead of the O(n^2) you get by re-partitioning the data for every
threshold (see `best_split_naive` and benchmark.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Node:
    """One node of the tree. Leaves have feature == -1."""

    value: np.ndarray          # class probabilities at this node
    n_samples: int
    impurity: float
    feature: int = -1
    threshold: float = 0.0
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.feature == -1


def gini(counts: np.ndarray) -> np.ndarray:
    """Gini impurity for one or many count vectors (last axis = classes)."""
    total = counts.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(total > 0, counts / total, 0.0)
    return 1.0 - (p ** 2).sum(axis=-1)


def best_split_sorted(x: np.ndarray, y: np.ndarray, n_classes: int,
                      min_leaf: int = 1) -> tuple[float, float]:
    """Best threshold on one feature using sort + cumulative counts.

    Returns (weighted_child_impurity, threshold). Impurity is +inf when no
    valid split exists (e.g. all values equal).
    """
    n = len(x)
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]

    one_hot = np.zeros((n, n_classes))
    one_hot[np.arange(n), ys] = 1.0
    left = np.cumsum(one_hot, axis=0)[:-1]          # left counts after i+1 samples
    right = left[-1] + one_hot[-1] - left            # remaining counts

    n_left = np.arange(1, n)
    n_right = n - n_left
    score = (n_left * gini(left) + n_right * gini(right)) / n

    # only split between two different values, and respect min_leaf
    valid = (xs[1:] != xs[:-1]) & (n_left >= min_leaf) & (n_right >= min_leaf)
    if not valid.any():
        return np.inf, 0.0
    score = np.where(valid, score, np.inf)
    i = int(np.argmin(score))
    return float(score[i]), float((xs[i] + xs[i + 1]) / 2)


def best_split_naive(x: np.ndarray, y: np.ndarray, n_classes: int,
                     min_leaf: int = 1) -> tuple[float, float]:
    """Reference O(n^2) version: re-partition for every candidate threshold.

    Kept for tests and the benchmark only.
    """
    values = np.unique(x)
    best = (np.inf, 0.0)
    n = len(x)
    for a, b in zip(values[:-1], values[1:]):
        t = (a + b) / 2
        mask = x <= t
        nl = int(mask.sum())
        if nl < min_leaf or n - nl < min_leaf:
            continue
        cl = np.bincount(y[mask], minlength=n_classes)
        cr = np.bincount(y[~mask], minlength=n_classes)
        s = (nl * gini(cl) + (n - nl) * gini(cr)) / n
        if s < best[0]:
            best = (float(s), float(t))
    return best


@dataclass
class DecisionTree:
    max_depth: int | None = None
    min_samples_split: int = 2
    min_samples_leaf: int = 1
    max_features: int | str | None = None   # None, "sqrt" or an int
    random_state: int | None = None

    root: Node | None = field(default=None, init=False)
    n_classes_: int = field(default=0, init=False)
    n_features_: int = field(default=0, init=False)
    feature_importances_: np.ndarray | None = field(default=None, init=False)

    # ---------------------------------------------------------------- fit
    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTree":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.n_classes_ = int(y.max()) + 1
        self.n_features_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        self._importance = np.zeros(self.n_features_)
        self.root = self._grow(X, y, depth=0)
        total = self._importance.sum()
        self.feature_importances_ = self._importance / total if total else self._importance
        return self

    def _n_try(self) -> int:
        if self.max_features is None:
            return self.n_features_
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(self.n_features_)))
        return int(self.max_features)

    def _grow(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        counts = np.bincount(y, minlength=self.n_classes_)
        node = Node(value=counts / counts.sum(), n_samples=len(y),
                    impurity=float(gini(counts)))

        if (node.impurity == 0.0
                or len(y) < self.min_samples_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return node

        features = self._rng.choice(self.n_features_, self._n_try(), replace=False)
        best_score, best_f, best_t = np.inf, -1, 0.0
        for f in features:
            score, t = best_split_sorted(X[:, f], y, self.n_classes_, self.min_samples_leaf)
            if score < best_score:
                best_score, best_f, best_t = score, int(f), t

        if best_f == -1 or best_score >= node.impurity:
            return node

        # impurity decrease, weighted by node size -> feature importance
        self._importance[best_f] += len(y) * (node.impurity - best_score)

        mask = X[:, best_f] <= best_t
        node.feature, node.threshold = best_f, best_t
        node.left = self._grow(X[mask], y[mask], depth + 1)
        node.right = self._grow(X[~mask], y[~mask], depth + 1)
        return node

    # ------------------------------------------------------------ predict
    def _leaf(self, x: np.ndarray) -> Node:
        node = self.root
        while not node.is_leaf:                       # O(depth) walk
            node = node.left if x[node.feature] <= node.threshold else node.right
        return node

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return np.array([self._leaf(x).value for x in X])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    def decision_path(self, x: np.ndarray, feature_names=None) -> list[str]:
        """Human-readable rules that led to the prediction for one sample."""
        names = feature_names or [f"x[{i}]" for i in range(self.n_features_)]
        steps, node = [], self.root
        while not node.is_leaf:
            go_left = x[node.feature] <= node.threshold
            op = "<=" if go_left else ">"
            steps.append(f"{names[node.feature]} = {x[node.feature]:.4g} {op} {node.threshold:.4g}")
            node = node.left if go_left else node.right
        return steps

    # -------------------------------------------------------------- stats
    def depth(self) -> int:
        def d(n): return 0 if n.is_leaf else 1 + max(d(n.left), d(n.right))
        return d(self.root)

    def n_leaves(self) -> int:
        def c(n): return 1 if n.is_leaf else c(n.left) + c(n.right)
        return c(self.root)
