"""Random forest built on top of the from-scratch DecisionTree.

Each tree sees a bootstrap sample of the rows and only sqrt(n_features)
candidate features per split. Averaging many decorrelated trees lowers the
variance of a single deep tree, which is where most of its errors come from.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .tree import DecisionTree


@dataclass
class RandomForest:
    n_estimators: int = 100
    max_depth: int | None = None
    min_samples_leaf: int = 1
    max_features: int | str | None = "sqrt"
    random_state: int | None = None

    trees: list[DecisionTree] = field(default_factory=list, init=False)
    feature_importances_: np.ndarray | None = field(default=None, init=False)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForest":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        rng = np.random.default_rng(self.random_state)
        n = len(y)
        self.n_classes_ = int(y.max()) + 1
        self.trees = []
        for _ in range(self.n_estimators):
            rows = rng.integers(0, n, n)              # bootstrap sample
            tree = DecisionTree(max_depth=self.max_depth,
                                min_samples_leaf=self.min_samples_leaf,
                                max_features=self.max_features,
                                random_state=int(rng.integers(1 << 31)))
            tree.fit(X[rows], y[rows])
            # a bootstrap sample can miss a class; pad probabilities later
            self.trees.append(tree)
        self.feature_importances_ = np.mean([t.feature_importances_ for t in self.trees], axis=0)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        out = np.zeros((len(X), self.n_classes_))
        for t in self.trees:
            p = t.predict_proba(X)
            out[:, : p.shape[1]] += p
        return out / len(self.trees)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
