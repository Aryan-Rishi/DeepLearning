"""Load the YAML configs.

Merge order: parents listed under `defaults:` (deep merge, child wins), then the file itself, then an
optional profile such as `configs/profiles/quick.yaml`, then `--set a.b=value` overrides. Path values
can refer to each other (`{data_root}`) and relative paths resolve against the repo root, so the
commands work from any directory.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_ROOT / "configs"


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_with_defaults(path: Path) -> dict:
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    merged: dict = {}
    for parent in raw.pop("defaults", []) or []:
        merged = deep_merge(merged, _load_with_defaults(path.parent / parent))
    return deep_merge(merged, raw)


def parse_override(item: str) -> tuple[list[str], Any]:
    if "=" not in item:
        raise ValueError(f"Override must look like key.sub=value, got {item!r}")
    key, value = item.split("=", 1)
    return key.strip().split("."), yaml.safe_load(value)


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        keys, value = parse_override(item)
        node = cfg
        for k in keys[:-1]:
            node = node.setdefault(k, {})
        node[keys[-1]] = value
    return cfg


def resolve_paths(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    paths = cfg.get("paths", {})
    raw = {k: v for k, v in paths.items()}
    resolved: dict = {}

    def _resolve(key: str, depth: int = 0) -> Any:
        if key in resolved:
            return resolved[key]
        if depth > 10:
            raise ValueError("Circular reference in paths")
        val = raw[key]
        if val is None:
            resolved[key] = None
            return None
        s = str(val)
        for other in raw:
            token = "{" + other + "}"
            if token in s:
                s = s.replace(token, str(_resolve(other, depth + 1)))
        p = Path(s)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        resolved[key] = str(p.resolve())
        return resolved[key]

    for k in raw:
        _resolve(k)
    cfg["paths"] = resolved
    return cfg


def load_config(path: str | Path, profile: str | Path | None = None,
                overrides: Iterable[str] | None = None) -> dict:
    cfg = _load_with_defaults(Path(path))
    if profile:
        cfg = deep_merge(cfg, _load_with_defaults(Path(profile)))
    cfg = apply_overrides(cfg, overrides)
    cfg = resolve_paths(cfg)
    cfg["_meta"] = {
        "config_path": str(Path(path).resolve()),
        "profile": str(Path(profile).resolve()) if profile else None,
        "overrides": list(overrides or []),
    }
    return cfg


def task_config_path(task: str) -> Path:
    return CONFIG_DIR / "tasks" / f"{task}.yaml"


def experiment_config_path(task: str, model: str) -> Path:
    return CONFIG_DIR / "experiments" / f"{task}_{model}.yaml"


def load_experiment(task: str, model: str, profile=None, overrides=None) -> dict:
    p = experiment_config_path(task, model)
    if not p.exists():
        raise FileNotFoundError(f"No experiment config for task={task} model={model}: {p}")
    return load_config(p, profile, overrides)


def load_task(task: str, profile=None, overrides=None) -> dict:
    return load_config(task_config_path(task), profile, overrides)


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
