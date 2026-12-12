"""Plain and class-weighted cross-entropy.

Weights are w_c = N / (C * n_c) using training counts only. A balanced set gives every class weight 1;
for Task B, affected_individuals (71 of 6,126 training tweets) ends up with a weight of about 17.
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
