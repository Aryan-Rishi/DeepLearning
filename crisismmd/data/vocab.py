"""Training-only vocabulary.

* ``<pad>`` = 0, ``<unk>`` = 1, then tokens with count >= ``min_freq`` ordered by (-frequency, token),
  optionally capped at ``max_size`` (specials excluded from the cap).
* ``encode`` truncates to the first ``max_len`` tokens; an empty token list encodes to ``[<unk>]`` so
  every sequence has length >= 1 (packed BiLSTM sequences require it).
* ``encode_batch`` right-pads to the longest sequence in the batch (at least ``min_len``).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

import torch

PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1


class Vocab:
    def __init__(self, itos: Sequence[str], max_len: int, min_freq: int = 1, max_size: int | None = None):
        if list(itos[:2]) != [PAD, UNK]:
            raise ValueError("Vocab must start with <pad>, <unk>")
        self.itos = list(itos)
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.max_len = int(max_len)
        self.min_freq = int(min_freq)
        self.max_size = max_size

    @classmethod
    def build(cls, token_lists: Iterable[Sequence[str]], min_freq: int = 2, max_len: int = 64,
              max_size: int | None = None) -> "Vocab":
        counts = Counter(t for toks in token_lists for t in toks)
        for special in (PAD, UNK):
            counts.pop(special, None)
        kept = sorted((t for t, c in counts.items() if c >= min_freq), key=lambda t: (-counts[t], t))
        if max_size is not None:
            kept = kept[: int(max_size)]
        return cls([PAD, UNK] + kept, max_len=max_len, min_freq=min_freq, max_size=max_size)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str]) -> list[int]:
        ids = [self.stoi.get(t, UNK_ID) for t in list(tokens)[: self.max_len]]
        return ids or [UNK_ID]

    def encode_batch(self, token_lists: Sequence[Sequence[str]], min_len: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        enc = [self.encode(t) for t in token_lists]
        lengths = torch.tensor([len(e) for e in enc], dtype=torch.long)
        width = max([min_len] + [len(e) for e in enc])
        out = torch.full((len(enc), width), PAD_ID, dtype=torch.long)
        for i, e in enumerate(enc):
            out[i, : len(e)] = torch.tensor(e, dtype=torch.long)
        return out, lengths

    def to_dict(self) -> dict:
        return {"itos": list(self.itos), "max_len": self.max_len, "min_freq": self.min_freq,
                "max_size": self.max_size}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        return cls(d["itos"], max_len=d["max_len"], min_freq=d.get("min_freq", 1), max_size=d.get("max_size"))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
