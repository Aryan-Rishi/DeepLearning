"""Loss functions. Class weights are computed from TRAINING labels only.

weighted_ce: w_c = N_train / (C * n_c)   (n_c = training count of class c after exclusions)
A balanced dataset gives w_c = 1 for all classes; a class with 1% of 5-class data gets w ~= 20.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def class_weights(train_counts: np.ndarray) -> np.ndarray:
    counts = np.asarray(train_counts, dtype=np.float64)
    if (counts == 0).any():
        raise ValueError(f"A class has no training examples: counts={counts.tolist()}")
    return counts.sum() / (len(counts) * counts)


def build_criterion(cfg: dict, train_counts: np.ndarray, device) -> tuple[nn.Module, list[float] | None]:
    kind = cfg["loss"]["type"]
    if kind == "ce":
        return nn.CrossEntropyLoss(), None
    if kind == "weighted_ce":
        w = class_weights(train_counts)
        return nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32, device=device)), w.tolist()
    raise ValueError(f"Unknown loss.type {kind!r}")
