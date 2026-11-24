"""Metrics with a FIXED label order.

Label order = the task's ``classes`` list (configs/tasks/*.yaml); index = position in that list.
Every sklearn call passes ``labels=range(C)`` and ``zero_division=0``, so a class that is never
predicted contributes F1 = 0 to macro-F1 instead of being dropped.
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
    return np.array([index[l] for l in labels], dtype=np.int64)


def _labels(n_classes: int) -> list[int]:
    return list(range(n_classes))


def macro_f1(y_true, y_pred, n_classes: int) -> float:
    return float(f1_score(y_true, y_pred, labels=_labels(n_classes), average="macro", zero_division=0))


def weighted_f1(y_true, y_pred, n_classes: int) -> float:
    return float(f1_score(y_true, y_pred, labels=_labels(n_classes), average="weighted", zero_division=0))


def accuracy(y_true, y_pred) -> float:
    return float(accuracy_score(y_true, y_pred))


def confusion(y_true, y_pred, n_classes: int) -> np.ndarray:
    """C x C counts; rows = gold, columns = predicted, both in class order."""
    return confusion_matrix(y_true, y_pred, labels=_labels(n_classes))


def per_class(y_true, y_pred, classes: Sequence[str]) -> pd.DataFrame:
    C = len(classes)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=_labels(C), zero_division=0)
    cm = confusion(y_true, y_pred, C)
    return pd.DataFrame({"class": list(classes), "precision": p, "recall": r, "f1": f,
                         "support": s.astype(int), "n_correct": np.diag(cm).astype(int)})


def compute_all(y_true, y_pred, classes: Sequence[str], positive_class: str | None = None) -> dict:
    C = len(classes)
    out = {"macro_f1": macro_f1(y_true, y_pred, C), "weighted_f1": weighted_f1(y_true, y_pred, C),
           "accuracy": accuracy(y_true, y_pred)}
    pc = per_class(y_true, y_pred, classes)
    for _, row in pc.iterrows():
        c = row["class"]
        out[f"precision_{c}"] = float(row["precision"])
        out[f"recall_{c}"] = float(row["recall"])
        out[f"f1_{c}"] = float(row["f1"])
        out[f"support_{c}"] = int(row["support"])
        out[f"correct_{c}"] = int(row["n_correct"])
    if positive_class:
        out["pos_precision"] = out[f"precision_{positive_class}"]
        out["pos_recall"] = out[f"recall_{positive_class}"]
    return out


def mean_std(values) -> tuple[float, float]:
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and np.isnan(x))],
                   dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan")
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt_mean_std(mean: float, std: float, digits: int = 4, scale: float = 1.0) -> str:
    if np.isnan(mean):
        return "n/a"
    return f"{mean * scale:.{digits}f} ± {std * scale:.{digits}f}"


def frac_str(correct: int, support: int) -> str:
    return f"{int(correct)}/{int(support)}"
