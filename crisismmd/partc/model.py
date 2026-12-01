"""Missing-modality-aware fusion models for Part C (C1).

All variants share the Part A fusion_cnn components (same embedding, TextCNN, frozen-ResNet18
features and head sizes, same per-component seeded initialisation) and add:

* availability indicators ``a = [a_text, a_image]`` in {0, 1};
* zero missing representations: ``t <- t * a_text`` (256-d TextCNN output) and
  ``v <- v * a_image`` (512-d standardised image feature; 0 = the training mean);
* fusion:
    concat : z = [t ; v]                                              (simple fusion, 768-d)
    gated  : Gated Multimodal Unit (Arevalo et al., 2017)
             h_t = tanh(W_t t), h_v = tanh(W_v v), g = sigmoid(W_g [t ; v ; a])
             z = g * h_t + (1 - g) * h_v                             (256-d)
* head: Dropout(z) -> concat a -> Linear -> ReLU -> Dropout -> Linear.
  The indicators skip the input dropout so the model is never told a present modality is missing.
"""
from __future__ import annotations

import torch
from torch import nn

from crisismmd.models.classifier import _EMBED, _ENCODER, _HEAD, _seeded
from crisismmd.models.text_encoders import TextBranch, build_embedding, build_encoder

_GATE = 5  # extra component id for the GMU's own RNG stream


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
