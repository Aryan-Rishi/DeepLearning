"""Fixed, shared missing-modality masks for the dev and test evaluation conditions.

For each split (dev, test) and modality (text, image) one permutation of the rows is drawn from
``partc.mask_seed``; the first round(r * N) rows of that permutation are "missing at rate r".
So masks are identical for every model and seed, and nested (25% missing is a subset of 50%).
Text and image masks are drawn independently; each condition removes only one modality.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

SPLITS = ("dev", "test")
MODALITIES = ("text", "image")


def rate_tag(rate: float) -> str:
    return f"{int(round(float(rate) * 100)):02d}"


def make_masks(data, cfg: dict) -> pd.DataFrame:
    seed = int(cfg["partc"]["mask_seed"])
    rates = sorted({float(c["rate"]) for c in cfg["partc"]["conditions"] if c.get("drop")})
    frames = []
    for si, split in enumerate(SPLITS):
        f = data.splits[split].frame
        n = len(f)
        df = pd.DataFrame({"split": split, "row_idx": f["row_idx"].astype(int).to_numpy(),
                           "tweet_id": f["tweet_id"].astype(str).to_numpy(),
                           "image_id": f["image_id"].astype(str).to_numpy()})
        for mi, mod in enumerate(MODALITIES):
            perm = np.random.default_rng([seed, si, mi]).permutation(n)
            rank = np.empty(n, dtype=np.int64)
            rank[perm] = np.arange(n)
            for r in rates:
                df[f"{mod}_missing_{rate_tag(r)}"] = rank < int(round(r * n))
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def mask_hash(masks: pd.DataFrame) -> str:
    h = hashlib.sha1()
    h.update(masks.to_csv(index=False).encode("utf-8"))
    return h.hexdigest()


def availability(masks: pd.DataFrame, data, split: str, condition: dict) -> np.ndarray:
    """N x 2 float32 array [text_available, image_available] aligned with data.splits[split]."""
    m = masks[masks["split"] == split]
    f = data.splits[split].frame
    if not (np.array_equal(m["row_idx"].to_numpy(dtype=np.int64), f["row_idx"].astype(int).to_numpy())
            and (m["tweet_id"].to_numpy() == f["tweet_id"].astype(str).to_numpy()).all()):
        raise AssertionError(f"Masks are not aligned with the {split} rows")
    a = np.ones((len(f), 2), dtype=np.float32)
    drop = condition.get("drop")
    if drop:
        col = f"{drop}_missing_{rate_tag(condition['rate'])}"
        a[m[col].to_numpy(dtype=bool), MODALITIES.index(drop)] = 0.0
    return a
