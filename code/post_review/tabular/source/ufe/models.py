"""Frozen tabular model builders and evaluation metrics matching the accepted paper."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FROZEN_MODEL_CONFIGS = {
    "rf": {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_leaf": 1,
        "class_weight": None,
        "n_jobs": -1,
    },
    "lr": {
        "scaler": "StandardScaler",
        "C": 10.0,
        "class_weight": None,
        "solver": "liblinear",
        "max_iter": 5000,
    },
    "lightgbm": {
        "objective": "binary",
        "n_estimators": 300,
        "learning_rate": 0.01,
        "n_jobs": -1,
        "verbosity": -1,
    },
}


def build_tabular_model(model_key: str, seed: int):
    if model_key == "rf":
        cfg = FROZEN_MODEL_CONFIGS["rf"]
        return RandomForestClassifier(
            n_estimators=cfg["n_estimators"],
            max_depth=cfg["max_depth"],
            min_samples_leaf=cfg["min_samples_leaf"],
            class_weight=cfg["class_weight"],
            random_state=seed,
            n_jobs=cfg["n_jobs"],
        )
    if model_key == "lr":
        cfg = FROZEN_MODEL_CONFIGS["lr"]
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=cfg["C"],
                        class_weight=cfg["class_weight"],
                        solver=cfg["solver"],
                        max_iter=cfg["max_iter"],
                        random_state=seed,
                    ),
                ),
            ]
        )
    if model_key == "lightgbm":
        from lightgbm import LGBMClassifier

        cfg = FROZEN_MODEL_CONFIGS["lightgbm"]
        return LGBMClassifier(
            objective=cfg["objective"],
            n_estimators=cfg["n_estimators"],
            learning_rate=cfg["learning_rate"],
            random_state=seed,
            n_jobs=cfg["n_jobs"],
            verbosity=cfg["verbosity"],
        )
    raise ValueError(f"Unsupported tabular model key: {model_key}")


def predict_positive_proba(model, x: np.ndarray) -> np.ndarray:
    probs = model.predict_proba(x)
    pos_idx = int(np.where(model.classes_ == 1)[0][0])
    return np.asarray(probs[:, pos_idx], dtype=np.float64)


def metric_bundle(
    labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5
) -> Dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pred = (scores >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel()
    return {
        "macro_f1": float(f1_score(labels, pred, average="macro")),
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "pr_auc": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "binary_f1": float(f1_score(labels, pred, zero_division=0)),
        "micro_f1": float(f1_score(labels, pred, average="micro")),
        "mcc": float(matthews_corrcoef(labels, pred)),
    }
