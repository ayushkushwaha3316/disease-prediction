# Disease prediction with tree-based models

I built this to answer one question: can a model that predicts a diagnosis also show *why* it made that call? Tree-based models can. Every prediction is a short path of plain rules, like "worst radius > 16.8", that a doctor can read and check.

The decision tree and random forest here are written from scratch in Python and NumPy. scikit-learn is only used to load data, split it and compute metrics, and as a reference to compare my results against.

> Educational project. Not a medical device and not for clinical use.

## Results

Dataset: Breast Cancer Wisconsin (Diagnostic), bundled with scikit-learn, so it runs offline. 569 patients, 30 features, malignant vs benign. Stratified 80/20 split, seed 42, 114 test patients. "Positive" means malignant.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| My decision tree (depth 5) | 91.2% | 84.8% | 92.9% | 88.6% |
| scikit-learn decision tree (depth 5) | 92.1% | 86.7% | 92.9% | 89.7% |
| My random forest (100 trees) | 95.6% | 95.1% | 92.9% | 94.0% |
| scikit-learn random forest (100 trees) | 95.6% | 95.1% | 92.9% | 94.0% |

The forest matches scikit-learn exactly on this split. The single tree is within one test patient of it. The most important feature by far is *worst radius* (72% of the tree's impurity reduction).

Full numbers, including confusion matrices: [`results/`](results/).

## The data-structure part

A decision tree is a binary tree. Each internal node stores one feature and one threshold, and each leaf stores class probabilities. Predicting means walking a single root-to-leaf path, so it costs O(depth) no matter how big the training set was. That same path is the explanation:

```
Patient 0: predicted malignant (100%), actual malignant
    worst radius = 25.05 > 16.8
    texture error = 1.199 > 0.4732
    worst concavity = 0.4251 > 0.1907
```

Training is where the cost is. At every node you need the best threshold for every feature. The obvious way tries each threshold and re-counts the classes on both sides, which is O(n²) per feature. Instead I sort the samples by the feature once. Then a running cumulative sum gives the class counts left of every threshold in a single pass, which is O(n log n). Both versions return the identical split (there's a test for that). Here is what that does to speed:

| Samples at node | Sorted search | Naive search | Speed-up |
|---|---|---|---|
| 250 | 0.04 ms | 2.9 ms | 68× |
| 1,000 | 0.09 ms | 12.5 ms | 141× |
| 4,000 | 0.18 ms | 71.3 ms | 407× |

Faster training means less compute for the same model, which is cheaper and uses less energy. The random forest on top averages 100 trees, each trained on a bootstrap sample with √30 ≈ 5 candidate features per split, to cut the variance of a single deep tree.

More detail: [`docs/ALGORITHMS.md`](docs/ALGORITHMS.md).

## Run it

```bash
pip install -r requirements.txt
python train.py --model forest              # train, evaluate, save to models/
python train.py --model tree --max-depth 5
python predict.py --model tree --n 3        # predictions with their rule paths
python benchmark.py                         # sorted vs naive split search
python -m pytest -q tests                   # 10 tests
```

Your own data: `python train.py --csv heart.csv --target target --positive 1` works with any tabular CSV of numeric features.

## Project structure

```
src/diseasepred/
  tree.py      decision tree: Node, Gini, sorted + naive split search, decision paths
  forest.py    random forest: bootstrap rows, random feature subsets, averaged votes
  data.py      bundled dataset or any CSV, stratified split
train.py       train + compare with scikit-learn, write results/ and models/
predict.py     explain individual predictions
benchmark.py   split-search timing
tests/         correctness tests
docs/          algorithm notes
```

## What I'd do next

- Cost-complexity pruning, so the tree depth is picked from data instead of set by hand.
- Grow the forest's trees in parallel. Each tree is independent, so this scales with CPU cores.
- Recall matters most for a screening tool. Tune the decision threshold so fewer malignant cases are missed, and report the trade-off.

Ayush Kushwaha · [LinkedIn](https://www.linkedin.com/in/ayush-kushwaha-3191b6206/) · [GitHub](https://github.com/ayushkushwaha3316)
