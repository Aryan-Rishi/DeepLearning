"""Image branch and MLP head, shared unchanged by every text encoder."""
from __future__ import annotations

from functools import lru_cache

import torch
from torch import nn


class ImageBranch(nn.Module):
    """Pass-through for the cached ResNet18 features (no trainable weights).

    It's a module rather than a bare tensor so Part C can mask or gate the image path here.
    """

    def __init__(self, feature_dim: int):
        super().__init__()
        self.out_dim = feature_dim

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image


class MLPHead(nn.Module):
    """Small MLP classifier: dropout, one hidden ReLU layer, dropout, output layer."""

    def __init__(self, in_dim: int, hidden_dim: int, n_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@lru_cache(maxsize=1)
def frozen_resnet18_params() -> int:
    """Size of the frozen ResNet18 (without fc). We report it but never train it."""
    from torchvision.models import resnet18
    m = resnet18(weights=None)
    m.fc = nn.Identity()
    return sum(p.numel() for p in m.parameters())
