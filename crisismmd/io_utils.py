"""String-safe I/O helpers.

Every table produced or consumed by the pipeline goes through :func:`read_table`, which reads ALL
columns as strings (``dtype=str``) so ``tweet_id``/``image_id`` can never be cast to int/float
(18-19 digit IDs exceed float precision and leading zeros would be lost). Callers convert numeric
columns explicitly with :func:`to_numeric`.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ID_COLS = ["tweet_id", "image_id"]
log = logging.getLogger("crisismmd")


def setup_logging(level=logging.INFO) -> None:
    if not logging.getLogger().handlers:
        logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s",
                            datefmt="%H:%M:%S")


def read_table(path: str | Path, sep: str = ",", quoting: int = csv.QUOTE_MINIMAL) -> pd.DataFrame:
    """Read a CSV/TSV with every column as ``str`` (IDs stay exact)."""
    df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False, na_filter=False,
                     quoting=quoting, encoding="utf-8")
    for c in ID_COLS:
        if c in df.columns:
            df[c] = df[c].astype(str)
    return df


def to_numeric(df: pd.DataFrame, cols: Iterable[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c])
    return df


def write_csv(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    for c in ID_COLS:
        if c in df.columns:
            assert df[c].map(lambda v: isinstance(v, str)).all(), f"{c} must be str before writing"
    df.to_csv(path, index=False, encoding="utf-8")


def read_predictions(path: str | Path) -> pd.DataFrame:
    df = read_table(path)
    num = ["row_idx", "gold_idx", "pred_idx"] + [c for c in df.columns if c.startswith("prob_")]
    df = to_numeric(df, num)
    if "correct" in df.columns:
        df["correct"] = df["correct"].map({"True": True, "False": False, "1": True, "0": False})
    return df


class _NpEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_NpEncoder, ensure_ascii=False)


def read_json(path: str | Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_text(text: str, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def data_hash(df: pd.DataFrame) -> str:
    """sha1 over the ordered (split, row_idx, tweet_id, image_id) of the rows a run sees."""
    h = hashlib.sha1()
    for s, r, t, i in zip(df["split"], df["row_idx"], df["tweet_id"], df["image_id"]):
        h.update(f"{s}|{r}|{t}|{i}\n".encode("utf-8"))
    return h.hexdigest()


def run_tag(task: str, model: str, seed) -> str:
    if seed is None or seed == "" or (isinstance(seed, float) and np.isnan(seed)):
        return f"{task}_{model}"
    return f"{task}_{model}_seed{int(seed)}"


def df_to_markdown(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Minimal markdown table writer (no tabulate dependency)."""
    def fmt(v):
        if isinstance(v, float):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(fmt(v).replace("|", "\\|") for v in row.tolist()) + " |")
    return "\n".join(lines) + "\n"


def required_outputs(results_dir: str | Path, task_models: dict[str, list[str]],
                     seeds: list[int], selection: dict) -> list[Path]:
    """Every deliverable file the full pipeline must produce."""
    r = Path(results_dir)
    out = [r / "runs.csv", r / "summary.csv", r / "summary.json", r / "selection.json",
           r / "tables" / "published_comparison.csv", r / "tables" / "published_comparison.md"]
    if "taskB" in task_models:
        out += [r / "tables" / "taskB_affected_individuals.csv", r / "tables" / "taskB_tradeoff.csv",
                r / "tables" / "taskB_tradeoff.md"]
    for task, models in task_models.items():
        out += [r / "error_analysis" / f"{task}_errors.{ext}" for ext in ("md", "html", "csv")]
        out += [r / "tables" / f"{task}_main.csv", r / "tables" / f"{task}_main.md"]
        for model in models:
            if model == "majority":
                out.append(r / "predictions" / f"{run_tag(task, model, None)}.csv")
                sel_seed = None
            else:
                for s in seeds:
                    tag = run_tag(task, model, s)
                    out += [r / "predictions" / f"{tag}.csv", r / "curves" / f"{tag}.csv",
                            r / "curves" / f"{tag}.png"]
                sel_seed = selection["median_seed"][task][model]["seed"]
            tag = run_tag(task, model, sel_seed)
            out += [r / "confusion" / f"{tag}.csv", r / "confusion" / f"{tag}.png"]
        ck = r / "checkpoints" / task
        out += [ck / "model_best.pt", ck / "vocab.json", ck / "config.yaml", ck / "selection.json"]
    return out
