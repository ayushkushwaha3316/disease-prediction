import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pytest

from diseasepred import DecisionTree, RandomForest, data
from diseasepred.tree import best_split_naive, best_split_sorted, gini


def test_gini_pure_and_mixed():
    assert gini(np.array([5, 0])) == 0.0
    assert gini(np.array([5, 5])) == pytest.approx(0.5)


@pytest.mark.parametrize("seed", range(5))
def test_sorted_split_matches_naive(seed):
    rng = np.random.default_rng(seed)
    x = np.round(rng.normal(size=300), 1)          # rounding creates ties
    y = rng.integers(0, 3, 300)
    s1, t1 = best_split_sorted(x, y, 3)
    s2, t2 = best_split_naive(x, y, 3)
    assert s1 == pytest.approx(s2)
    assert t1 == pytest.approx(t2)


def test_constant_feature_has_no_split():
    assert best_split_sorted(np.ones(10), np.array([0, 1] * 5), 2)[0] == np.inf


def test_tree_fits_separable_data_perfectly():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 1, 1])
    tree = DecisionTree().fit(X, y)
    assert (tree.predict(X) == y).all()
    assert tree.depth() == 1


def test_max_depth_and_decision_path():
    ds = data.load()
    tree = DecisionTree(max_depth=3, random_state=0).fit(ds.X_train, ds.y_train)
    assert tree.depth() <= 3
    assert len(tree.decision_path(ds.X_test[0])) <= 3


def test_accuracy_on_breast_cancer():
    ds = data.load()
    tree = DecisionTree(max_depth=5, random_state=0).fit(ds.X_train, ds.y_train)
    forest = RandomForest(n_estimators=30, random_state=0).fit(ds.X_train, ds.y_train)
    assert (tree.predict(ds.X_test) == ds.y_test).mean() > 0.88
    assert (forest.predict(ds.X_test) == ds.y_test).mean() > 0.92
    assert forest.feature_importances_.sum() == pytest.approx(1.0)
