"""A single classifier class covering text-only, image-only and fusion models.

Each model is head(concat(text features, image features)), with whichever branches the experiment
uses. Keeping one class means the Part A comparisons differ only in which branches are switched on.
"""
from __future__ import annotations

import torch
from torch import nn

from crisismmd.models.components import ImageBranch, MLPHead, frozen_resnet18_params
from crisismmd.models.text_encoders import TextBranch, build_embedding, build_encoder

# Each component gets its own RNG stream, keyed by these ids.
_EMBED, _ENCODER, _IMAGE, _HEAD = 1, 2, 3, 4


class MultimodalClassifier(nn.Module):
    def __init__(self, text_branch: TextBranch | None, image_branch: ImageBranch | None, head: MLPHead):
        super().__init__()
        if text_branch is None and image_branch is None:
            raise ValueError("Need at least one modality")
        self.text_branch = text_branch
        self.image_branch = image_branch
        self.head = head

    @property
    def uses_text(self) -> bool:
        return self.text_branch is not None

    @property
    def uses_image(self) -> bool:
        return self.image_branch is not None

    def encode_text(self, tokens: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.text_branch(tokens, lengths)

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        return self.image_branch(image)

    def fuse(self, feats: list[torch.Tensor]) -> torch.Tensor:
        return torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]

    def forward(self, tokens=None, lengths=None, image=None) -> torch.Tensor:
        feats = []
        if self.uses_text:
            feats.append(self.encode_text(tokens, lengths))
        if self.uses_image:
            feats.append(self.encode_image(image))
        return self.head(self.fuse(feats))


def _seeded(seed: int, component: int, factory):
    """Build a module under its own RNG stream.

    This is what makes the TextCNN-vs-BiLSTM swap fair: for a given seed the image branch and head
    start from the same weights whichever text encoder is built first.
    """
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed * 1000 + component)
        return factory()


def build_model(cfg: dict, vocab_size: int, n_classes: int, seed: int) -> MultimodalClassifier:
    exp = cfg["experiment"]
    text_branch = None
    in_dim = 0
    if exp["text_encoder"]:
        emb = _seeded(seed, _EMBED, lambda: build_embedding(vocab_size, cfg["text"]["embed_dim"]))
        enc = _seeded(seed, _ENCODER, lambda: build_encoder(exp["text_encoder"], cfg))
        text_branch = TextBranch(emb, cfg["text"]["embed_dropout"], enc)
        in_dim += text_branch.out_dim
    image_branch = None
    if exp["use_image"]:
        image_branch = _seeded(seed, _IMAGE, lambda: ImageBranch(cfg["image"]["feature_dim"]))
        in_dim += image_branch.out_dim
    h = cfg["head"]
    head = _seeded(seed, _HEAD, lambda: MLPHead(in_dim, h["hidden_dim"], n_classes, h["dropout"]))
    return MultimodalClassifier(text_branch, image_branch, head)


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_frozen(cfg: dict) -> int:
    return frozen_resnet18_params() if cfg["experiment"]["use_image"] else 0


def load_checkpoint(path, device: str = "cpu") -> tuple[MultimodalClassifier, dict]:
    """Rebuild a model from a checkpoint, which also stores its config, vocab, classes and standardiser."""
    ck = torch.load(path, map_location=device, weights_only=True)
    model = build_model(ck["config"], len(ck["vocab"]["itos"]), len(ck["classes"]), ck["seed"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck
