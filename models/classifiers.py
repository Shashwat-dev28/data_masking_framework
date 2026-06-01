"""
ML Models Module
Wraps Logistic Regression, Random Forest, and SVM with a unified interface.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    precision_score, recall_score, classification_report
)


@dataclass
class EvaluationResult:
    model_name: str
    masker_name: str
    dataset_name: str
    accuracy: float
    f1: float
    precision: float
    recall: float
    roc_auc: Optional[float]
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model": self.model_name,
            "masker": self.masker_name,
            "dataset": self.dataset_name,
            "accuracy": round(self.accuracy, 4),
            "f1": round(self.f1, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "roc_auc": round(self.roc_auc, 4) if self.roc_auc is not None else None,
        }


class ModelWrapper:
    """Unified interface for all classifiers."""

    def __init__(self, name: str, pipeline: Pipeline):
        self.name = name
        self.pipeline = pipeline
        self._trained = False

    def fit(self, X, y) -> "ModelWrapper":
        self.pipeline.fit(X, y)
        self._trained = True
        return self

    def predict(self, X):
        return self.pipeline.predict(X)

    def predict_proba(self, X):
        if hasattr(self.pipeline, "predict_proba"):
            return self.pipeline.predict_proba(X)
        return None

    def evaluate(self, X_test, y_test,
                 masker_name: str = "", dataset_name: str = "") -> EvaluationResult:
        y_pred = self.predict(X_test)
        classes = np.unique(y_test)
        avg = "binary" if len(classes) == 2 else "weighted"

        roc_auc = None
        proba = self.predict_proba(X_test)
        if proba is not None:
            try:
                if len(classes) == 2:
                    roc_auc = roc_auc_score(y_test, proba[:, 1])
                else:
                    roc_auc = roc_auc_score(y_test, proba, multi_class="ovr",
                                            average="weighted")
            except Exception:
                pass

        return EvaluationResult(
            model_name=self.name,
            masker_name=masker_name,
            dataset_name=dataset_name,
            accuracy=accuracy_score(y_test, y_pred),
            f1=f1_score(y_test, y_pred, average=avg, zero_division=0),
            precision=precision_score(y_test, y_pred, average=avg, zero_division=0),
            recall=recall_score(y_test, y_pred, average=avg, zero_division=0),
            roc_auc=roc_auc,
        )

    def __repr__(self):
        return f"ModelWrapper(name='{self.name}')"


def build_logistic_regression(C: float = 1.0, max_iter: int = 1000) -> ModelWrapper:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=C, max_iter=max_iter,
                                   random_state=42, solver="lbfgs")),
    ])
    return ModelWrapper("Logistic Regression", pipeline)


def build_random_forest(n_estimators: int = 100,
                        max_depth: Optional[int] = None) -> ModelWrapper:
    pipeline = Pipeline([
        ("clf", RandomForestClassifier(n_estimators=n_estimators,
                                       max_depth=max_depth,
                                       random_state=42, n_jobs=-1)),
    ])
    return ModelWrapper("Random Forest", pipeline)


def build_svm(C: float = 1.0, kernel: str = "rbf",
              probability: bool = True) -> ModelWrapper:
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(C=C, kernel=kernel, probability=probability,
                    random_state=42)),
    ])
    return ModelWrapper("SVM", pipeline)


def get_default_models():
    return [
        build_logistic_regression(),
        build_random_forest(),
        build_svm(),
    ]
