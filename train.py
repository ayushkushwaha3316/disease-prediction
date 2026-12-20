"""Train, evaluate and save a model.

    python train.py                       # random forest on the bundled dataset
    python train.py --model tree --max-depth 4
    python train.py --csv heart.csv --target target

Prints accuracy / precision / recall / F1 for the from-scratch model next to
scikit-learn's implementation with the same settings, writes the numbers to
results/metrics.json and pickles the model to models/.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.tree import DecisionTreeClassifier

from diseasepred import DecisionTree, RandomForest, data


def scores(y_true, y_pred, positive):
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[positive], average=None, zero_division=0)
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision": round(float(p[0]), 4),
            "recall": round(float(r[0]), 4),
            "f1": round(float(f[0]), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tree", "forest"], default="forest")
    ap.add_argument("--max-depth", type=int, default=None)
    ap.add_argument("--trees", type=int, default=100)
    ap.add_argument("--csv")
    ap.add_argument("--target")
    ap.add_argument("--positive", type=int, default=0,
                    help="class index treated as 'disease present' (0 = malignant)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = data.load(args.csv, args.target, seed=args.seed)

    if args.model == "tree":
        ours = DecisionTree(max_depth=args.max_depth, random_state=args.seed)
        ref = DecisionTreeClassifier(max_depth=args.max_depth, random_state=args.seed)
    else:
        ours = RandomForest(n_estimators=args.trees, max_depth=args.max_depth,
                            random_state=args.seed)
        ref = RandomForestClassifier(n_estimators=args.trees, max_depth=args.max_depth,
                                     random_state=args.seed)

    t0 = time.perf_counter(); ours.fit(ds.X_train, ds.y_train); t_ours = time.perf_counter() - t0
    t0 = time.perf_counter(); ref.fit(ds.X_train, ds.y_train); t_ref = time.perf_counter() - t0

    pred_ours, pred_ref = ours.predict(ds.X_test), ref.predict(ds.X_test)
    result = {
        "model": args.model,
        "dataset": args.csv or "breast_cancer_wisconsin (sklearn)",
        "n_train": int(len(ds.y_train)), "n_test": int(len(ds.y_test)),
        "positive_class": ds.class_names[args.positive],
        "from_scratch": {**scores(ds.y_test, pred_ours, args.positive),
                         "fit_seconds": round(t_ours, 3)},
        "sklearn": {**scores(ds.y_test, pred_ref, args.positive),
                    "fit_seconds": round(t_ref, 3)},
        "confusion_matrix_from_scratch": confusion_matrix(ds.y_test, pred_ours).tolist(),
    }
    if args.model == "tree":
        result["tree_depth"], result["tree_leaves"] = ours.depth(), ours.n_leaves()

    top = np.argsort(ours.feature_importances_)[::-1][:5]
    result["top_features"] = [[ds.feature_names[i], round(float(ours.feature_importances_[i]), 4)]
                              for i in top]

    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    Path(f"results/metrics_{args.model}.json").write_text(json.dumps(result, indent=2))
    with open(f"models/{args.model}.pkl", "wb") as fh:
        pickle.dump({"model": ours, "features": ds.feature_names,
                     "classes": ds.class_names}, fh)

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
