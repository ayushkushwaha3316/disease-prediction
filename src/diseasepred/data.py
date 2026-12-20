"""Dataset loading.

Default: the Breast Cancer Wisconsin (Diagnostic) dataset that ships with
scikit-learn, so the project runs offline with no download. 569 patients,
30 numeric features computed from images of a fine-needle aspirate, and a
diagnosis of malignant or benign.

Any other tabular disease dataset works too: pass a CSV and the name of the
target column (e.g. the UCI heart-disease or Pima diabetes CSVs).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


@dataclass
class Dataset:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    class_names: list[str]


def load(csv: str | None = None, target: str | None = None,
         test_size: float = 0.2, seed: int = 42) -> Dataset:
    if csv is None:
        raw = load_breast_cancer()
        X, y = raw.data, raw.target
        features = list(raw.feature_names)
        classes = list(raw.target_names)            # ['malignant', 'benign']
    else:
        import pandas as pd
        df = pd.read_csv(csv).dropna()
        if target not in df.columns:
            raise ValueError(f"target column '{target}' not in {csv}")
        labels = df.pop(target).astype("category")
        X = df.select_dtypes("number").to_numpy(dtype=float)
        features = list(df.select_dtypes("number").columns)
        y = labels.cat.codes.to_numpy()
        classes = [str(c) for c in labels.cat.categories]

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y)
    return Dataset(X_tr, X_te, y_tr, y_te, features, classes)
