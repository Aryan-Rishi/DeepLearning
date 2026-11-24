"""Image branch and classifier head (shared, identical across text encoders)."""
from __future__ import annotations

from functools import lru_cache

import torch
from torch import nn


class ImageBranch(nn.Module):
    """Cached, train-standardised 512-d frozen-ResNet18 features -> identity (no trainable params).

    Kept as a module so Part C (modality masking / gating) can hook in here.
    """

    def __init__(self, feature_dim: int):
        super().__init__()
        self.out_dim = feature_dim

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return image


class MLPHead(nn.Module):
    """Dropout -> Linear(in, hidden) -> ReLU -> Dropout -> Linear(hidden, C)."""

    def __init__(self, in_dim: int, hidden_dim: int, n_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_dim, hidden_dim), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden_dim, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@lru_cache(maxsize=1)
def frozen_resnet18_params() -> int:
    """Parameters of the frozen image encoder (ResNet18 without fc); reported, never trained."""
    from torchvision.models import resnet18
    m = resnet18(weights=None)
    m.fc = nn.Identity()
    return sum(p.numel() for p in m.parameters())
