"""Frozen ImageNet ResNet18 feature extraction (512-d, one pass per unique image).

* ``resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)``, ``fc = Identity``, ``requires_grad_(False)``,
  ``eval()`` and ``torch.no_grad()``: the encoder is never trained.
* Preprocessing is the weights' own ``transforms()`` (resize 256, centre-crop 224, ImageNet norm).
* Images = union of non-excluded rows over all task manifests, so both tasks share one cache.
* ``image.pretrained: false`` (smoke tests only) uses a seeded random init and no download.
"""
from __future__ import annotations

import logging
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from crisismmd.data.prepare import manifest_path, resolve_image_path
from crisismmd.features.cache import meta_path, save_id_keyed
from crisismmd.io_utils import read_table
from crisismmd.repro import resolve_device

log = logging.getLogger("crisismmd")


class _ImageFiles(Dataset):
    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> torch.Tensor:
        from PIL import Image
        with Image.open(self.paths[i]) as im:
            return self.transform(im.convert("RGB"))


def build_encoder(pretrained: bool) -> tuple[nn.Module, object, str]:
    from torchvision.models import ResNet18_Weights, resnet18
    weights = ResNet18_Weights.IMAGENET1K_V1
    if pretrained:
        model = resnet18(weights=weights)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = resnet18(weights=None)
    model.fc = nn.Identity()
    model.requires_grad_(False)
    model.eval()
    return model, weights.transforms(), "IMAGENET1K_V1" if pretrained else "random_init(seed=0)"


def images_to_extract(cfgs: list[dict]) -> tuple[list[str], list[Path]]:
    found: dict[str, str] = {}
    for cfg in cfgs:
        mp = manifest_path(cfg)
        if not mp.exists():
            raise FileNotFoundError(f"{mp} not found: run `python -m crisismmd prepare` first")
        m = read_table(mp)
        m = m[m["excluded"] == "False"]
        for iid, rel in zip(m["image_id"], m["image"]):
            found.setdefault(iid, rel)
    ids = sorted(found)
    root = cfgs[0]["paths"]["image_root"]
    return ids, [resolve_image_path(root, found[i]) for i in ids]


def extract_features(cfgs: list[dict], force: bool = False) -> Path:
    cfg0 = cfgs[0]
    cache = Path(cfg0["paths"]["feature_cache"])
    if cache.exists() and not force:
        log.info("Feature cache %s exists; skipping extraction (use --force to rebuild)", cache)
        return cache
    if cfg0["features"].get("keying", "image_id") != "image_id":
        raise ValueError("extract-features writes an image_id-keyed cache; set features.keying=image_id")
    ids, paths = images_to_extract(cfgs)
    device = resolve_device(cfg0["device"])
    icfg = cfg0["image"]
    model, transform, weights_name = build_encoder(bool(icfg.get("pretrained", True)))
    model.to(device)
    loader = DataLoader(_ImageFiles(paths, transform), batch_size=int(icfg["extract_batch_size"]),
                        num_workers=int(icfg.get("extract_num_workers", 0)), shuffle=False,
                        pin_memory=device.type == "cuda")
    log.info("Extracting %d images with frozen ResNet18 (%s) on %s", len(ids), weights_name, device)
    t0 = time.perf_counter()
    out, done, last_log = [], 0, t0
    with torch.no_grad():
        for batch in loader:
            out.append(model(batch.to(device, non_blocking=True)).float().cpu().numpy())
            done += len(batch)
            if time.perf_counter() - last_log > 30:
                log.info("  %d/%d images (%.0f img/s)", done, len(ids), done / (time.perf_counter() - t0))
                last_log = time.perf_counter()
    feats = np.concatenate(out) if out else np.zeros((0, icfg["feature_dim"]), np.float32)
    if feats.shape[1] != icfg["feature_dim"]:
        raise ValueError(f"Expected {icfg['feature_dim']}-d features, got {feats.shape}")
    elapsed = time.perf_counter() - t0
    import torchvision
    meta = {"n_images": len(ids), "feature_dim": int(feats.shape[1]), "model": "resnet18", "weights": weights_name,
            "transforms": str(transform), "device": device.type,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "",
            "cpu": platform.processor() or platform.machine(), "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__, "extract_time_s": round(elapsed, 2),
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    save_id_keyed(cache, ids, feats, cfg0, meta)
    log.info("Wrote %s: %s float32 in %.1fs (%s)", cache, feats.shape, elapsed, meta_path(cache).name)
    return cache
