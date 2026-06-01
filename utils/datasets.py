"""
Dataset Loader Module
Provides multiple benchmark datasets for evaluation.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Tuple, List
from sklearn.datasets import (
    load_iris, load_breast_cancer, load_wine,
    make_classification
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


@dataclass
class Dataset:
    name: str
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: List[str]
    target_name: str = "target"
    description: str = ""

    @property
    def X_full(self) -> pd.DataFrame:
        return pd.concat([self.X_train, self.X_test], ignore_index=True)

    @property
    def y_full(self) -> pd.Series:
        return pd.concat([self.y_train, self.y_test], ignore_index=True)


def _split(X, y, test_size=0.25, seed=42):
    return train_test_split(X, y, test_size=test_size,
                            random_state=seed, stratify=y)


def load_iris_dataset() -> Dataset:
    data = load_iris(as_frame=True)
    X, y = data.data, data.target
    Xtr, Xte, ytr, yte = _split(X, y)
    return Dataset(
        name="Iris",
        X_train=Xtr.reset_index(drop=True),
        X_test=Xte.reset_index(drop=True),
        y_train=ytr.reset_index(drop=True),
        y_test=yte.reset_index(drop=True),
        feature_names=list(data.feature_names),
        description="Classic iris flower classification (3 classes, 150 samples)",
    )


def load_breast_cancer_dataset() -> Dataset:
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    Xtr, Xte, ytr, yte = _split(X, y)
    return Dataset(
        name="Breast Cancer",
        X_train=Xtr.reset_index(drop=True),
        X_test=Xte.reset_index(drop=True),
        y_train=ytr.reset_index(drop=True),
        y_test=yte.reset_index(drop=True),
        feature_names=list(data.feature_names),
        description="Binary cancer diagnosis (2 classes, 569 samples)",
    )


def load_wine_dataset() -> Dataset:
    data = load_wine(as_frame=True)
    X, y = data.data, data.target
    Xtr, Xte, ytr, yte = _split(X, y)
    return Dataset(
        name="Wine",
        X_train=Xtr.reset_index(drop=True),
        X_test=Xte.reset_index(drop=True),
        y_train=ytr.reset_index(drop=True),
        y_test=yte.reset_index(drop=True),
        feature_names=list(data.feature_names),
        description="Wine variety classification (3 classes, 178 samples)",
    )


def load_synthetic_dataset(n_samples: int = 1000,
                            n_features: int = 15,
                            n_informative: int = 8,
                            n_classes: int = 3,
                            seed: int = 42) -> Dataset:
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=3,
        n_classes=n_classes,
        random_state=seed,
    )
    feature_names = [f"feature_{i}" for i in range(n_features)]
    X_df = pd.DataFrame(X, columns=feature_names)
    y_s  = pd.Series(y, name="target")
    Xtr, Xte, ytr, yte = _split(X_df, y_s)
    return Dataset(
        name="Synthetic",
        X_train=Xtr.reset_index(drop=True),
        X_test=Xte.reset_index(drop=True),
        y_train=ytr.reset_index(drop=True),
        y_test=yte.reset_index(drop=True),
        feature_names=feature_names,
        description=f"Synthetic classification ({n_classes} classes, {n_samples} samples)",
    )


def get_all_datasets() -> List[Dataset]:
    return [
        load_iris_dataset(),
        load_breast_cancer_dataset(),
        load_wine_dataset(),
        load_synthetic_dataset(),
    ]
