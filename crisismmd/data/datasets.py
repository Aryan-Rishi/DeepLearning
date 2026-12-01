"""In-memory task data: tokenised text, cached image features and labels for train/dev/test.

``TaskData(cfg, load_image)`` reads the task manifest (``prepare`` output), keeps non-excluded rows in
official order (split, row_idx) and fits everything that is learned from data on TRAIN only:
  * the vocabulary (min_freq, max_size, max_len from ``vocab.*``)
  * the per-dimension feature standardiser (``image.standardize``)
``data_hash`` fingerprints exactly which rows a run sees (split, row_idx, tweet_id, image_id).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import pandas as pd
import torch

from crisismmd.data.prepare import manifest_path
from crisismmd.data.tokenizer import TweetTokenizer
from crisismmd.data.vocab import PAD_ID, Vocab
from crisismmd.eval.metrics import encode_labels
from crisismmd.io_utils import data_hash, read_table

log = logging.getLogger("crisismmd")


@dataclass
class SplitData:
    name: str
    frame: pd.DataFrame          # manifest rows (row_idx int; tweet_id / image_id str)
    tokens: torch.Tensor         # N x max_len, right-padded with PAD_ID
    lengths: torch.Tensor        # N, each >= 1
    y: torch.Tensor              # N, class indices in task.classes order
    image: torch.Tensor | None   # N x 512 standardised features, or None for text-only data

    def __len__(self) -> int:
        return int(self.y.shape[0])


def iter_batches(sd: SplitData, batch_size: int, min_batch_len: int = 1, shuffle: bool = False,
                 generator: torch.Generator | None = None) -> Iterator[dict]:
    """Yield batches; token tensors are cut to the longest sequence in the batch (>= min_batch_len,
    so every CNN kernel fits). Shuffling uses the given seeded generator only."""
    n = len(sd)
    order = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        lens = sd.lengths[idx]
        width = max(int(lens.max()), int(min_batch_len))
        toks = sd.tokens[idx, : min(width, sd.tokens.shape[1])]
        if toks.shape[1] < width:
            toks = torch.cat([toks, torch.full((len(idx), width - toks.shape[1]), PAD_ID, dtype=torch.long)], 1)
        yield {"idx": idx, "tokens": toks, "lengths": lens, "y": sd.y[idx],
               "image": sd.image[idx] if sd.image is not None else None}


class TaskData:
    def __init__(self, cfg: dict, load_image: bool = True):
        self.cfg = cfg
        self.classes = list(cfg["task"]["classes"])
        mp = manifest_path(cfg)
        if not mp.exists():
            raise FileNotFoundError(f"{mp} not found: run `python -m crisismmd prepare` first")
        m = read_table(mp)
        m = m[m["excluded"].str.lower().isin(["false", "0"])].copy()
        m["row_idx"] = m["row_idx"].astype(int)
        split_order = {s: i for i, s in enumerate(cfg["data"]["splits"])}
        m["_s"] = m["split"].map(split_order)
        m = m.sort_values(["_s", "row_idx"], kind="mergesort").drop(columns="_s").reset_index(drop=True)
        self.frame = m
        self.data_hash = data_hash(m)

        y = encode_labels(m["label"].tolist(), self.classes)
        tok = TweetTokenizer.from_config(cfg)
        token_lists = [tok(t) for t in m["tweet_text"]]
        is_train = (m["split"] == "train").to_numpy()
        v = cfg["vocab"]
        self.vocab = Vocab.build([t for t, tr in zip(token_lists, is_train) if tr], min_freq=v["min_freq"],
                                 max_len=v["max_len"], max_size=v.get("max_size"))
        tokens, lengths = self.vocab.encode_batch(token_lists, min_len=v["max_len"])

        feats, self.standardizer = None, None
        if load_image:
            from crisismmd.features.cache import features_for_manifest
            from crisismmd.features.standardize import Standardizer
            raw = features_for_manifest(cfg, m)
            if cfg["image"].get("standardize", True):
                self.standardizer = Standardizer.fit(raw[is_train])
                raw = self.standardizer.transform(raw)
            feats = torch.from_numpy(np.ascontiguousarray(raw, dtype=np.float32))

        self.splits: dict[str, SplitData] = {}
        for s in cfg["data"]["splits"]:
            sel = np.flatnonzero((m["split"] == s).to_numpy())
            ti = torch.from_numpy(sel)
            self.splits[s] = SplitData(
                name=s, frame=m.iloc[sel].reset_index(drop=True), tokens=tokens[ti], lengths=lengths[ti],
                y=torch.from_numpy(y[sel]), image=feats[ti] if feats is not None else None)
        log.debug("TaskData %s: %s vocab=%d", cfg["task"]["name"], self.sizes(), len(self.vocab))

    def class_counts(self, split: str) -> np.ndarray:
        return np.bincount(self.splits[split].y.numpy(), minlength=len(self.classes))

    def sizes(self) -> dict[str, int]:
        return {s: len(sd) for s, sd in self.splits.items()}
