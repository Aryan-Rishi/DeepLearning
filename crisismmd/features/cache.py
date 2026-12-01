"""Feature-cache formats.

id-keyed (``features.keying: image_id``, default)
  .npz : arrays ``features.id_key`` (image ids, strings) and ``features.feat_key`` (N x 512)
  .pt  : {id_key: [ids], feat_key: tensor N x 512}  or  {image_id: tensor(512)}
row-keyed (``features.keying: row``)
  .npz / .pt : one N_split x 512 array per split named ``{stem}_{split}``, rows in official TSV order
               (indexed by the manifest's ``row_idx``)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def meta_path(cache_path: str | Path) -> Path:
    p = Path(cache_path)
    return p.with_name(p.stem + ".meta.json")


def save_id_keyed(path: str | Path, ids: list[str], feats: np.ndarray, cfg: dict, meta: dict | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fk = cfg["features"]
    arrays = {fk["id_key"]: np.array([str(i) for i in ids], dtype=str), fk["feat_key"]: feats.astype(np.float32)}
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(p)
    if meta is not None:
        meta_path(p).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return p


def _load_any(path: Path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    if path.suffix.lower() in (".pt", ".pth"):
        import torch
        return torch.load(path, map_location="cpu", weights_only=True)
    raise ValueError(f"Unsupported feature cache format: {path}")


def _to_numpy(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def load_id_keyed(path: str | Path, cfg: dict) -> tuple[list[str], np.ndarray]:
    obj = _load_any(Path(path))
    fk = cfg["features"]
    if isinstance(obj, dict) and fk["id_key"] in obj and fk["feat_key"] in obj:
        raw_ids = obj[fk["id_key"]]
        ids = [str(i) for i in (raw_ids if isinstance(raw_ids, (list, tuple)) else _to_numpy(raw_ids).tolist())]
        feats = _to_numpy(obj[fk["feat_key"]]).astype(np.float32)
    elif isinstance(obj, dict) and obj:
        ids = [str(k) for k in obj]
        feats = np.stack([_to_numpy(v).reshape(-1) for v in obj.values()]).astype(np.float32)
    else:
        raise ValueError(f"{path}: expected keys {fk['id_key']!r}/{fk['feat_key']!r} or an {{image_id: vector}} dict")
    if len(ids) != len(feats):
        raise ValueError(f"{path}: {len(ids)} ids but {len(feats)} feature rows")
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate image ids in the cache")
    return ids, feats


def features_for_manifest(cfg: dict, m: pd.DataFrame) -> np.ndarray:
    """Feature matrix aligned row by row with manifest rows ``m`` (needs image_id, split, row_idx)."""
    path = Path(cfg["paths"]["feature_cache"])
    if not path.exists():
        raise FileNotFoundError(f"Feature cache {path} not found: run `python -m crisismmd extract-features`")
    keying = cfg["features"].get("keying", "image_id")
    if keying == "image_id":
        ids, feats = load_id_keyed(path, cfg)
        index = {i: k for k, i in enumerate(ids)}
        missing = [i for i in m["image_id"] if i not in index]
        if missing:
            raise KeyError(f"{len(missing)} manifest image_ids are missing from {path.name} (e.g. {missing[:3]}). "
                           "Re-run `prepare` with the cache in place so they are excluded consistently.")
        return feats[np.array([index[i] for i in m["image_id"]], dtype=np.int64)]
    if keying == "row":
        obj = _load_any(path)
        stem = cfg["task"]["stem"]
        out = np.empty((len(m), cfg["image"]["feature_dim"]), dtype=np.float32)
        for k, (split, ridx) in enumerate(zip(m["split"], m["row_idx"])):
            out[k] = _to_numpy(obj[f"{stem}_{split}"])[int(ridx)]
        return out
    raise ValueError(f"Unknown features.keying {keying!r}")
