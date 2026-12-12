"""Fusion models that know when a modality is missing (Part C, C1).

These reuse the Part A fusion_cnn parts and seeding. As the brief requires, a missing modality's
features are zeroed (for the standardised image features, zero is the training mean) and the model is
given availability indicators a = [a_text, a_image].

Two fusion types:
- concat: the Part A concatenation, i.e. the simple-fusion baseline.
- gated: a Gated Multimodal Unit (Arevalo et al., 2017). It learns a gate from both features and the
  indicators, z = g * tanh(W_t t) + (1 - g) * tanh(W_v v), so it can lean on the modality that is
  present.

The indicators are concatenated after the head's input dropout. Otherwise dropout could zero an
indicator and tell the model a present modality was missing.
"""
from __future__ import annotations

import torch
from torch import nn

from crisismmd.models.classifier import _EMBED, _ENCODER, _HEAD, _seeded
from crisismmd.models.text_encoders import TextBranch, build_embedding, build_encoder

_GATE = 5  # the GMU gets its own RNG stream too


class GatedMultimodalUnit(nn.Module):
    def __init__(self, text_dim: int, image_dim: int, n_avail: int, out_dim: int):
        super().__init__()
        self.proj_t = nn.Linear(text_dim, out_dim)
        self.proj_v = nn.Linear(image_dim, out_dim)
        self.gate = nn.Linear(text_dim + image_dim + n_avail, out_dim)
        self.out_dim = out_dim

    def forward(self, t: torch.Tensor, v: torch.Tensor, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.gate(torch.cat([t, v, a], dim=1)))
        return g * torch.tanh(self.proj_t(t)) + (1 - g) * torch.tanh(self.proj_v(v)), g


class IndicatorHead(nn.Module):
    def __init__(self, in_dim: int, n_avail: int, hidden_dim: int, n_classes: int, dropout: float):
        super().__init__()
        self.in_drop = nn.Dropout(dropout)
        self.net = nn.Sequential(nn.Linear(in_dim + n_avail, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden_dim, n_classes))

    def forward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([self.in_drop(z), a], dim=1))


class MissingAwareFusion(nn.Module):
    N_AVAIL = 2

    def __init__(self, text_branch: TextBranch, image_dim: int, fusion: str, head: IndicatorHead,
                 gmu: GatedMultimodalUnit | None = None):
        super().__init__()
        if fusion not in ("concat", "gated"):
            raise ValueError(f"Unknown fusion {fusion!r}")
        if (fusion == "gated") != (gmu is not None):
            raise ValueError("gated fusion needs a GMU; concat must not have one")
        self.text_branch = text_branch
        self.image_dim = image_dim
        self.fusion = fusion
        self.gmu = gmu
        self.head = head
        self.last_gate: torch.Tensor | None = None

    def forward(self, tokens, lengths, image, avail) -> torch.Tensor:
        avail = avail.to(image.dtype)
        t = self.text_branch(tokens, lengths) * avail[:, :1]
        v = image * avail[:, 1:]
        if self.fusion == "concat":
            z = torch.cat([t, v], dim=1)
        else:
            z, g = self.gmu(t, v, avail)
            self.last_gate = g.detach()
        return self.head(z, avail)


def build_c1_model(cfg: dict, vocab_size: int, n_classes: int, seed: int) -> MissingAwareFusion:
    exp, h = cfg["experiment"], cfg["head"]
    if exp["text_encoder"] != "cnn" or not exp["use_image"]:
        raise ValueError("C1 models are TextCNN + image fusion models")
    emb = _seeded(seed, _EMBED, lambda: build_embedding(vocab_size, cfg["text"]["embed_dim"]))
    enc = _seeded(seed, _ENCODER, lambda: build_encoder("cnn", cfg))
    text = TextBranch(emb, cfg["text"]["embed_dropout"], enc)
    img_dim = int(cfg["image"]["feature_dim"])
    gmu = None
    if exp["fusion"] == "gated":
        d = int(cfg["partc"]["gate_dim"])
        gmu = _seeded(seed, _GATE, lambda: GatedMultimodalUnit(text.out_dim, img_dim, MissingAwareFusion.N_AVAIL, d))
        z_dim = d
    else:
        z_dim = text.out_dim + img_dim
    head = _seeded(seed, _HEAD, lambda: IndicatorHead(z_dim, MissingAwareFusion.N_AVAIL, h["hidden_dim"], n_classes,
                                                       h["dropout"]))
    return MissingAwareFusion(text, img_dim, exp["fusion"], head, gmu)
