"""Predict for patients in the test set and explain each prediction.

    python predict.py --model tree --n 3

For a single tree the explanation is the exact list of rules on the
root-to-leaf path. For the forest it shows the vote share and the most
important features overall.
"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import numpy as np

from diseasepred import DecisionTree, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tree", "forest"], default="tree")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--csv")
    ap.add_argument("--target")
    args = ap.parse_args()

    path = Path(f"models/{args.model}.pkl")
    if not path.exists():
        sys.exit(f"{path} not found - run: python train.py --model {args.model}")
    bundle = pickle.loads(path.read_bytes())
    model, names, classes = bundle["model"], bundle["features"], bundle["classes"]

    ds = data.load(args.csv, args.target)
    for i in range(args.n):
        x, truth = ds.X_test[i], ds.y_test[i]
        proba = model.predict_proba(x[None])[0]
        pred = int(np.argmax(proba))
        print(f"\nPatient {i}: predicted {classes[pred]} ({proba[pred]:.0%}), actual {classes[truth]}")
        if isinstance(model, DecisionTree):
            for step in model.decision_path(x, names):
                print("   ", step)
        else:
            top = np.argsort(model.feature_importances_)[::-1][:3]
            print("    most influential features:", ", ".join(names[j] for j in top))


if __name__ == "__main__":
    main()
