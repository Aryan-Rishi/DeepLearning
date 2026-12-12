"""Read the official agreed-label TSVs, apply ONE shared exclusion set, write manifests + a data report.

For every row the FIRST matching exclusion reason is recorded:
  exclusion_file  : image_id or image path listed in ``paths.exclusion_file`` (.txt or .csv)
  missing_image   : file does not exist under ``paths.image_root``
  invalid_image   : PIL cannot decode it as RGB            (only with data.check_images = decode)
  missing_feature : a feature cache exists but has no entry for this image_id
                    (only with data.exclude_missing_features and an id-keyed cache)
Image checks are cached per image path, so an image shared by both tasks gets the same verdict.

Outputs (in ``paths.processed_dir``):
  {task}_manifest.csv     every TSV row + split, row_idx, excluded, exclude_reason (IDs as strings)
  exclusions_applied.txt  image_id <TAB> reason, one line per excluded image
  data_report.json        expected / loaded / excluded / final counts per task and split
"""
from __future__ import annotations

import csv
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from crisismmd.io_utils import read_json, read_table, write_csv, write_json, write_text

log = logging.getLogger("crisismmd")

REQUIRED_COLS = ["event_name", "tweet_id", "image_id", "tweet_text", "image", "label"]
_QUOTING = {"none": csv.QUOTE_NONE, "minimal": csv.QUOTE_MINIMAL}


# ----------------------------------------------------------------------------- paths
def data_task(cfg: dict) -> str:
    """Name of the task whose manifest a config reads (Part C reuses Part A's manifest)."""
    return cfg["task"].get("data_task") or cfg["task"]["name"]


def manifest_path(cfg: dict) -> Path:
    return Path(cfg["paths"]["processed_dir"]) / f"{data_task(cfg)}_manifest.csv"


def tsv_path(cfg: dict, split: str) -> Path:
    name = cfg["data"]["tsv_template"].format(stem=cfg["task"]["stem"], split=split)
    return Path(cfg["paths"]["splits_dir"]) / name


def resolve_image_path(image_root: str | Path, rel: str) -> Path:
    """``image_root / <TSV image column>`` (the column uses forward slashes)."""
    return Path(image_root).joinpath(*str(rel).replace("\\", "/").split("/"))


# ----------------------------------------------------------------------------- exclusion inputs
def load_exclusion_list(path: str | Path | None) -> set[str]:
    """Teaching-team exclusions: .txt (one image_id or path per line, # comments) or .csv
    (an ``image_id`` and/or ``image`` column). Returns the set of listed ids/paths."""
    if not path:
        return set()
    p = Path(path)
    if not p.exists():
        log.warning("exclusion_file %s does not exist; no listed exclusions applied", p)
        return set()
    if p.suffix.lower() == ".csv":
        df = read_table(p)
        cols = [c for c in ("image_id", "image") if c in df.columns]
        if not cols:
            raise ValueError(f"{p}: exclusion CSV needs an image_id or image column")
        return {str(v).strip() for c in cols for v in df[c] if str(v).strip()}
    out = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.add(line.replace("\\", "/"))
    return out


def _check_image(path: Path, mode: str) -> str | None:
    """Return an exclusion reason or None."""
    if mode == "none":
        return None
    if not path.is_file():
        return "missing_image"
    if mode == "exists":
        return None
    try:
        from PIL import Image
        with Image.open(path) as im:
            im.convert("RGB").load()
    except Exception:  # noqa: BLE001 - any decode failure means unusable
        return "invalid_image"
    return None


def _cached_feature_ids(cfg: dict) -> set[str] | None:
    if not cfg["data"].get("exclude_missing_features", True):
        return None
    cache = Path(cfg["paths"]["feature_cache"])
    if not cache.exists() or cfg["features"].get("keying", "image_id") != "image_id":
        return None
    from crisismmd.features.cache import load_id_keyed
    ids, _ = load_id_keyed(cache, cfg)
    log.info("Feature cache %s present: %d image_ids (rows without one are excluded)", cache.name, len(ids))
    return set(ids)


# ----------------------------------------------------------------------------- per task
def read_split(cfg: dict, split: str) -> pd.DataFrame:
    p = tsv_path(cfg, split)
    if not p.exists():
        raise FileNotFoundError(f"Missing TSV {p}. See README section 2 (data preparation).")
    quoting = _QUOTING[str(cfg["data"].get("quoting", "none")).lower()]
    df = read_table(p, sep="\t", quoting=quoting)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{p} lacks columns {missing}; has {list(df.columns)}")
    df.insert(0, "row_idx", range(len(df)))
    df.insert(0, "split", split)
    return df


def prepare_task(cfg: dict, excl_list: set[str], image_verdicts: dict[str, str | None],
                 feature_ids: set[str] | None) -> tuple[pd.DataFrame, dict]:
    task = cfg["task"]["name"]
    classes = list(cfg["task"]["classes"])
    mode = str(cfg["data"].get("check_images", "decode")).lower()
    frames = [read_split(cfg, s) for s in cfg["data"]["splits"]]
    m = pd.concat(frames, ignore_index=True)

    bad = sorted(set(m["label"]) - set(classes))
    if bad:
        raise ValueError(f"{task}: labels {bad} are not in task.classes {classes}")

    # Image checks (cached across tasks; threaded because decoding is I/O + C code)
    unchecked = sorted({p for p in m["image"] if p not in image_verdicts})
    root = cfg["paths"]["image_root"]
    if unchecked:
        workers = int(cfg["data"].get("check_workers", 8))
        log.info("%s: checking %d images (mode=%s, %d threads)", task, len(unchecked), mode, workers)
        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            verdicts = ex.map(lambda r: _check_image(resolve_image_path(root, r), mode), unchecked)
            for rel, verdict in zip(unchecked, verdicts):
                image_verdicts[rel] = verdict

    reasons = []
    for iid, rel in zip(m["image_id"], m["image"]):
        if iid in excl_list or rel.replace("\\", "/") in excl_list:
            reasons.append("exclusion_file")
        elif image_verdicts.get(rel):
            reasons.append(image_verdicts[rel])
        elif feature_ids is not None and iid not in feature_ids:
            reasons.append("missing_feature")
        else:
            reasons.append("")
    m["exclude_reason"] = reasons
    m["excluded"] = m["exclude_reason"] != ""

    expected = cfg["task"].get("expected_counts") or {}
    splits = {}
    for s in cfg["data"]["splits"]:
        g = m[m["split"] == s]
        n_ex = int(g["excluded"].sum())
        exp = expected.get(s)
        splits[s] = {
            "expected": exp, "loaded": len(g), "excluded": n_ex, "final": len(g) - n_ex,
            "loaded_minus_expected": None if exp is None else len(g) - int(exp),
            "final_minus_expected": None if exp is None else len(g) - n_ex - int(exp),
            "by_reason": {k: int(v) for k, v in g.loc[g["excluded"], "exclude_reason"].value_counts().items()},
            "class_counts_final": {c: int(((g["label"] == c) & ~g["excluded"]).sum()) for c in classes},
        }
    report = {"task": task, "tsv_stem": cfg["task"]["stem"], "check_images": mode, "splits": splits}
    return m, report


def _log_report(task: str, report: dict) -> None:
    log.info("%s | split | expected | loaded | excluded | final", task)
    for s, r in report["splits"].items():
        log.info("%s | %-5s | %8s | %6d | %8d | %5d  %s", task, s, r["expected"], r["loaded"], r["excluded"],
                 r["final"], r["by_reason"] or "")
        if r["expected"] is not None and (r["loaded"] != r["expected"] or r["final"] != r["expected"]):
            log.warning("!!! %s %s: %d rows loaded, %d after exclusions, but the brief expects %d. "
                        "Check the TSV version and the exclusion list.", task, s, r["loaded"], r["final"],
                        r["expected"])


def run_prepare(cfgs: list[dict]) -> dict:
    """Prepare every task config; returns {task: report}. Exclusions are shared across tasks."""
    if not cfgs:
        return {}
    cfg0 = cfgs[0]
    processed = Path(cfg0["paths"]["processed_dir"])
    excl_list = load_exclusion_list(cfg0["paths"].get("exclusion_file"))
    feature_ids = _cached_feature_ids(cfg0)
    verdicts: dict[str, str | None] = {}
    reports = {}
    for cfg in cfgs:
        if cfg["task"].get("data_task"):
            log.info("%s reuses the %s manifest; nothing to prepare", cfg["task"]["name"], cfg["task"]["data_task"])
            continue
        m, rep = prepare_task(cfg, excl_list, verdicts, feature_ids)
        write_csv(m, manifest_path(cfg))
        reports[cfg["task"]["name"]] = rep
        _log_report(cfg["task"]["name"], rep)

    # Merge with reports of tasks prepared earlier (e.g. `prepare --tasks taskA` keeps taskB's entry).
    rp = processed / "data_report.json"
    merged = read_json(rp) if rp.exists() else {}
    merged.update(reports)
    write_json(merged, rp)
    # The applied-exclusions list is rebuilt from every manifest currently on disk.
    excluded: dict[str, str] = {}
    for mp in sorted(processed.glob("*_manifest.csv")):
        m = read_table(mp)
        for iid, why in zip(m.loc[m["excluded"] == "True", "image_id"], m.loc[m["excluded"] == "True", "exclude_reason"]):
            excluded.setdefault(iid, why)
    ep = processed / "exclusions_applied.txt"
    write_text("image_id\treason\n" + "".join(f"{k}\t{v}\n" for k, v in sorted(excluded.items())), ep)
    log.info("Wrote manifests, %s and %s (%d excluded images)", rp.name, ep.name, len(excluded))
    return reports
