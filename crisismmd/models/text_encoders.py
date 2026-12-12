"""Text branch: embedding followed by a TextCNN or a one-layer BiLSTM.

Both encoders output 256 dimensions so either can be dropped into the fusion model without touching
the head.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from crisismmd.data.vocab import PAD_ID


class TextCNN(nn.Module):
    """Kim (2014) style CNN: parallel convolutions of several widths, ReLU, max over time, concatenated."""

    def __init__(self, embed_dim: int, kernel_sizes: list[int], num_filters: int):
        super().__init__()
        self.kernel_sizes = list(kernel_sizes)
        self.convs = nn.ModuleList([nn.Conv1d(embed_dim, num_filters, k) for k in self.kernel_sizes])
        self.out_dim = num_filters * len(self.kernel_sizes)

    def forward(self, emb: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = emb.transpose(1, 2)  # B x E x L
        lengths = lengths.to(emb.device)
        outs = []
        for conv, k in zip(self.convs, self.kernel_sizes):
            h = F.relu(conv(x))  # B x F x (L-k+1)
            pos = torch.arange(h.shape[2], device=h.device)
            # Ignore windows that only cover padding. A tweet shorter than k still keeps one window
            # so it gets a real max instead of -inf.
            n_valid = lengths.clamp(min=k) - k + 1
            mask = pos.unsqueeze(0) < n_valid.unsqueeze(1)
            h = h.masked_fill(~mask.unsqueeze(1), float("-inf"))
            outs.append(h.max(dim=2).values)
        return torch.cat(outs, dim=1)


class BiLSTMEncoder(nn.Module):
    """One-layer BiLSTM over packed sequences, returning the final forward and backward states."""

    def __init__(self, embed_dim: int, hidden_size: int, num_layers: int = 1):
        super().__init__()
        self.lstm = nn.LSTM(embed_dim, hidden_size, num_layers=num_layers, batch_first=True,
                            bidirectional=True)
        self.out_dim = 2 * hidden_size

    def forward(self, emb: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h_n, _) = self.lstm(packed)  # packing with enforce_sorted=False keeps the input order
        return torch.cat([h_n[-2], h_n[-1]], dim=1)


class TextBranch(nn.Module):
    """Embedding (padding index 0), dropout, then the encoder."""

    def __init__(self, embedding: nn.Embedding, embed_dropout: float, encoder: nn.Module):
        super().__init__()
        self.embedding = embedding
        self.dropout = nn.Dropout(embed_dropout)
        self.encoder = encoder
        self.out_dim = encoder.out_dim

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.dropout(self.embedding(tokens)), lengths)


def build_embedding(vocab_size: int, embed_dim: int) -> nn.Embedding:
    return nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)


def build_encoder(kind: str, cfg: dict) -> nn.Module:
    t = cfg["text"]
    if kind == "cnn":
        enc = TextCNN(t["embed_dim"], t["cnn"]["kernel_sizes"], t["cnn"]["num_filters"])
    elif kind == "bilstm":
        enc = BiLSTMEncoder(t["embed_dim"], t["bilstm"]["hidden_size"], t["bilstm"]["num_layers"])
    else:
        raise ValueError(f"Unknown text encoder {kind!r}")
    if enc.out_dim != t["out_dim"]:
        raise ValueError(f"{kind} encoder outputs {enc.out_dim}-d but text.out_dim={t['out_dim']}: both "
                         f"encoders must match so the image branch and head stay identical")
    return enc
