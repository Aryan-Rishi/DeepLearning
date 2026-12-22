"""Classification metrics with a fixed label order (the task's `classes` list).

Every sklearn call passes all labels and zero_division=0. Without that, a class the model never
predicts would drop out of macro-F1 instead of counting as 0, which flatters models that ignore
affected_individuals.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def encode_labels(labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    index = {c: i for i, c in enumerate(classes)}
    unknown = sorted(set(labels) - set(index))
    if unknown:
        raise ValueError(f"Unknown labels {unknown}; expected one of {list(classes)}")
    return np.array([index[lab] for lab in labels], dtype=np.int64)


def _labels(n_classes: int) -> list[int]:
    return list(range(n_classes))


def macro_f1(y_true, y_pred, n_classes: int) -> float:
    return float(f1_score(y_true, y_pred, labels=_labels(n_classes), average="macro", zero_division=0))


def weighted_f1(y_true, y_pred, n_classes: int) -> float:
    return float(f1_score(y_true, y_pred, labels=_labels(n_classes), average="weighted", zero_division=0))


def accuracy(y_true, y_pred) -> float:
    return float(accuracy_score(y_true, y_pred))


def confusion(y_true, y_pred, n_classes: int) -> np.ndarray:
    """Confusion counts with gold classes as rows and predictions as columns."""
    return confusion_matrix(y_true, y_pred, labels=_labels(n_classes))


def per_class(y_true, y_pred, classes: Sequence[str]) -> pd.DataFrame:
    class_count = len(classes)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=_labels(class_count),
        zero_division=0,
    )
    confusion_counts = confusion(y_true, y_pred, class_count)

    return pd.DataFrame({
        "class": list(classes),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support.astype(int),
        "n_correct": np.diag(confusion_counts).astype(int),
    })


def compute_all(y_true, y_pred, classes: Sequence[str], positive_class: str | None = None) -> dict:
    class_count = len(classes)
    metrics = {
        "macro_f1": macro_f1(y_true, y_pred, class_count),
        "weighted_f1": weighted_f1(y_true, y_pred, class_count),
        "accuracy": accuracy(y_true, y_pred),
    }

    class_metrics = per_class(y_true, y_pred, classes)
    for _, class_row in class_metrics.iterrows():
        class_name = class_row["class"]
        metrics[f"precision_{class_name}"] = float(class_row["precision"])
        metrics[f"recall_{class_name}"] = float(class_row["recall"])
        metrics[f"f1_{class_name}"] = float(class_row["f1"])
        metrics[f"support_{class_name}"] = int(class_row["support"])
        metrics[f"correct_{class_name}"] = int(class_row["n_correct"])

    if positive_class:
        metrics["pos_precision"] = metrics[f"precision_{positive_class}"]
        metrics["pos_recall"] = metrics[f"recall_{positive_class}"]

    return metrics


def mean_std(values) -> tuple[float, float]:
    finite_values = np.asarray(
        [
            value
            for value in values
            if value is not None and not (isinstance(value, float) and np.isnan(value))
        ],
        dtype=float,
    )

    if len(finite_values) == 0:
        return float("nan"), float("nan")

    mean = float(finite_values.mean())
    standard_deviation = float(finite_values.std(ddof=1)) if len(finite_values) > 1 else 0.0
    return mean, standard_deviation


def fmt_mean_std(mean: float, std: float, digits: int = 4, scale: float = 1.0) -> str:
    if np.isnan(mean):
        return "n/a"
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"
