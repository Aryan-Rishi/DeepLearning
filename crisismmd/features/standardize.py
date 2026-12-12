"""Per-dimension standardisation of image features, fitted on training rows only."""
from __future__ import annotations

import numpy as np


class Standardizer:
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)

    @classmethod
    def fit(cls, x: np.ndarray, eps: float = 1e-6) -> "Standardizer":
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or len(x) == 0:
            raise ValueError(f"Standardizer.fit needs a non-empty 2-D array, got shape {x.shape}")
        mean, std = x.mean(axis=0), x.std(axis=0)
        std = np.where(std < eps, 1.0, std)  # constant dimensions are only centred
        return cls(mean, std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict:
        # Plain lists so checkpoints stay loadable with torch.load(weights_only=True).
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Standardizer":
        return cls(np.array(d["mean"]), np.array(d["std"]))
