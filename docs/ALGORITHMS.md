# Algorithms

Notes on how each part works, so the results can be checked and reproduced.

## 1. Gini impurity

For a node with class proportions p₁ … p_k:

    G = 1 − Σ pᵢ²

G = 0 means the node is pure (one class). For two classes the maximum is 0.5. A split is scored by the size-weighted impurity of its two children:

    score = (n_left · G_left + n_right · G_right) / n

and the split with the lowest score wins. A node becomes a leaf when it is pure, is too small to split, has hit `max_depth`, or when no split lowers the impurity.

## 2. Split search: sort once, then one pass

For one feature with values x and labels y at a node of n samples:

1. `order = argsort(x)`. The sort is stable (merge sort), which costs O(n log n).
2. One-hot encode the sorted labels into an n × k matrix and take a cumulative sum down the rows. Row i is then the class count of the first i+1 samples, i.e. the left child if the threshold falls after position i.
3. The right child counts are total − left.
4. Score all n−1 positions at once with the formula above.
5. Skip positions where xᵢ = xᵢ₊₁. A threshold there can't separate the samples.
6. The threshold is the midpoint between the two neighbouring values.

Cost per feature per node: O(n log n) for the sort plus O(n·k) for the pass. The naive alternative re-partitions and re-counts for each of up to n−1 thresholds, which is O(n²). `best_split_naive` keeps that version for tests and `benchmark.py`. `tests/test_tree.py` checks that both return the same score and threshold on data with ties.

## 3. Tree as a data structure

Each `Node` holds `feature`, `threshold`, `left`, `right`, `value` (class probabilities), `n_samples` and `impurity`. Leaves have `feature = -1`.

- **Prediction:** an iterative walk from the root, O(depth). There is no recursion, so deep trees can't overflow the call stack.
- **Explanation:** the same walk, recording each comparison (`decision_path`).
- **Feature importance:** every split adds `n_samples × (impurity − child score)` to its feature. The totals are then normalised to sum to 1.

## 4. Random forest

For each of `n_estimators` trees:

1. Draw n rows with replacement (bootstrap). About 63% of distinct rows end up in each sample.
2. Grow a full tree, but at every node only consider a random subset of √(n_features) features.

Prediction averages the trees' class probabilities. The bootstrap and the feature subsets make the trees disagree in different places, so averaging cancels much of the variance one deep tree has.

## 5. Evaluation

- Stratified 80/20 split with seed 42, so the class balance is the same in train and test.
- Accuracy, plus precision, recall and F1 for the disease-present class. For screening, recall (how many real cases are caught) matters more than accuracy.
- Every metric is reported next to scikit-learn's `DecisionTreeClassifier` / `RandomForestClassifier` with the same settings, as a correctness check.
