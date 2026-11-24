"""Aggregate run.json files into the deliverable result tables.

Order matters (no test data in any selection):
1. ``select_median_seeds`` sees ONLY (task, model, seed, val_macro_f1) and refuses test columns.
   Median rule: sort seeds by (val_macro_f1, seed) ascending and take element (n-1)//2.
   The selected model per task = highest mean val macro-F1 among learned models, at its median seed.
   Written to results/selection.json BEFORE any test metric is loaded.
2. runs.csv (one row per task/model/seed, including test metrics).
3. summary.csv / summary.json (mean ± std over seeds, sample std ddof=1).
4. Copy the selected checkpoint + vocab + config to results/checkpoints/{task}/.
"""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from crisismmd.eval.metrics import fmt_mean_std
from crisismmd.io_utils import read_json, write_csv, write_json

log = logging.getLogger("crisismmd")

VAL_ONLY_COLS = ["task", "model", "seed", "val_macro_f1"]
LEAD_COLS = ["task", "model", "text_encoder", "modalities", "loss", "seed", "val_macro_f1", "val_accuracy",
             "selected_epoch", "epochs_run", "test_macro_f1", "test_weighted_f1", "test_accuracy",
             "test_pos_precision", "test_pos_recall", "trainable_params", "frozen_params", "vocab_size",
             "train_time_s", "device", "cpu", "n_threads", "ram_gb", "gpu", "torch_version", "python_version",
             "n_train", "n_dev", "n_test"]
SUMMARY_METRICS = ["val_macro_f1", "test_macro_f1", "test_weighted_f1", "test_accuracy", "test_pos_precision",
                   "test_pos_recall", "selected_epoch", "train_time_s", "trainable_params"]


def run_json_paths(outputs_dir: str | Path, tasks: list[str]) -> list[Path]:
    paths = []
    for t in tasks:
        paths += sorted((Path(outputs_dir) / "runs" / t).rglob("run.json"))
    return paths


def load_val_only(paths: list[Path], task_models: dict[str, list[str]]) -> pd.DataFrame:
    rows = []
    for p in paths:
        r = read_json(p)
        if r["model"] in task_models.get(r["task"], []):
            rows.append({k: r.get(k) for k in VAL_ONLY_COLS} | {"_path": str(p)})
    return pd.DataFrame(rows)


def select_median_seeds(df_val: pd.DataFrame) -> dict:
    """Median-validation seed per (task, model) from validation scores ONLY."""
    leaked = [c for c in df_val.columns if c.startswith("test")]
    if leaked:
        raise AssertionError(f"select_median_seeds must not see test metrics: {leaked}")
    out: dict = {}
    for (task, model), g in df_val.groupby(["task", "model"], sort=True):
        if g["seed"].isna().all():  # deterministic baseline
            out.setdefault(task, {})[model] = {"seed": None, "val_macro_f1": float(g["val_macro_f1"].iloc[0]),
                                               "all_seeds": {}}
            continue
        g = g.assign(seed=g["seed"].astype(int)).sort_values(["val_macro_f1", "seed"], kind="mergesort")
        pick = g.iloc[(len(g) - 1) // 2]
        out.setdefault(task, {})[model] = {
            "seed": int(pick["seed"]), "val_macro_f1": float(pick["val_macro_f1"]),
            "all_seeds": {str(int(s)): float(v) for s, v in zip(g["seed"], g["val_macro_f1"])},
        }
    return out


def select_best_models(df_val: pd.DataFrame, median: dict, exclude=("majority",)) -> dict:
    leaked = [c for c in df_val.columns if c.startswith("test")]
    if leaked:
        raise AssertionError(f"select_best_models must not see test metrics: {leaked}")
    out = {}
    learned = df_val[~df_val["model"].isin(exclude)]
    for task, g in learned.groupby("task"):
        means = g.groupby("model")["val_macro_f1"].mean().sort_index()
        best = means.idxmax()  # ties -> alphabetical first (sorted index)
        out[task] = {"model": best, "seed": median[task][best]["seed"],
                     "mean_val_macro_f1": float(means[best]),
                     "mean_val_macro_f1_all": {m: float(v) for m, v in means.items()}}
    return out


def _flatten(r: dict) -> dict:
    flat = {}
    for k, v in r.items():
        flat[k] = json.dumps(v) if isinstance(v, (list, dict)) else v
    return flat


def build_runs_frame(paths: list[Path], task_models: dict[str, list[str]]) -> pd.DataFrame:
    recs = [read_json(p) for p in paths]
    recs = [r for r in recs if r["model"] in task_models.get(r["task"], [])]
    df = pd.DataFrame([_flatten(r) for r in recs])
    lead = [c for c in LEAD_COLS if c in df.columns]
    rest = sorted(c for c in df.columns if c not in lead)
    df = df[lead + rest]
    order = {t: i for i, t in enumerate(task_models)}
    morder = {(t, m): i for t, ms in task_models.items() for i, m in enumerate(ms)}
    df["_o"] = [(order[t], morder[(t, m)], -1 if pd.isna(s) else s) for t, m, s in
                zip(df["task"], df["model"], df["seed"])]
    df = df.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    df["seed"] = df["seed"].astype("Int64")
    return df


def build_summary(runs: pd.DataFrame) -> pd.DataFrame:
    metrics = [c for c in runs.columns if c in SUMMARY_METRICS or
               (c.startswith("test_") and pd.api.types.is_numeric_dtype(runs[c]))]
    metrics = list(dict.fromkeys(metrics))
    rows = []
    for (task, model), g in runs.groupby(["task", "model"], sort=False):
        row = {"task": task, "model": model, "text_encoder": g["text_encoder"].iloc[0],
               "modalities": g["modalities"].iloc[0], "loss": g["loss"].iloc[0], "n_seeds": int(g["seed"].notna().sum())}
        for m in metrics:
            v = pd.to_numeric(g[m], errors="coerce").dropna().to_numpy(dtype=float)
            mean = float(v.mean()) if len(v) else np.nan
            std = float(v.std(ddof=1)) if len(v) > 1 else (0.0 if len(v) == 1 else np.nan)
            row[f"{m}_mean"], row[f"{m}_std"] = mean, std
            row[f"{m}_fmt"] = fmt_mean_std(mean, std)
        rows.append(row)
    return pd.DataFrame(rows)


def summary_to_json(summary: pd.DataFrame) -> dict:
    out: dict = {}
    for _, r in summary.iterrows():
        d = {"text_encoder": r["text_encoder"], "modalities": r["modalities"], "loss": r["loss"],
             "n_seeds": int(r["n_seeds"]), "metrics": {}}
        for c in summary.columns:
            if c.endswith("_mean"):
                m = c[: -len("_mean")]
                mean, std = r[c], r[f"{m}_std"]
                d["metrics"][m] = {"mean": None if pd.isna(mean) else float(mean),
                                   "std": None if pd.isna(std) else float(std)}
        out.setdefault(r["task"], {})[r["model"]] = d
    return out


def copy_selected_checkpoints(selection: dict, outputs_dir: Path, results_dir: Path) -> None:
    for task, sel in selection["selected_model"].items():
        src = Path(outputs_dir) / "runs" / task / sel["model"] / f"seed{sel['seed']}"
        dst = Path(results_dir) / "checkpoints" / task
        dst.mkdir(parents=True, exist_ok=True)
        for name in ("model_best.pt", "vocab.json", "config.yaml"):
            shutil.copy2(src / name, dst / name)
        write_json({"task": task, **sel, "source_run_dir": str(src),
                    "rule": "best mean val macro-F1 across seeds; median-val seed of that model"},
                   dst / "selection.json")


def aggregate(task_cfgs: dict[str, dict]) -> dict:
    """task_cfgs: {task_name: resolved task config}. Returns selection dict."""
    any_cfg = next(iter(task_cfgs.values()))
    outputs_dir = Path(any_cfg["paths"]["outputs_dir"])
    results_dir = Path(any_cfg["paths"]["results_dir"])
    task_models = {t: list(c["task"]["experiments"]) for t, c in task_cfgs.items()}
    paths = run_json_paths(outputs_dir, list(task_cfgs))
    if not paths:
        raise FileNotFoundError(f"No run.json under {outputs_dir}/runs")

    # ---- 1. validation-only selection
    df_val = load_val_only(paths, task_models)
    median = select_median_seeds(df_val[VAL_ONLY_COLS])
    best = select_best_models(df_val[VAL_ONLY_COLS], median)
    selection = {
        "rule_median": "per (task, model): sort seeds by (val_macro_f1, seed) ascending, take index (n-1)//2",
        "rule_selected_model": "per task: learned model with the highest mean val macro-F1; its median seed",
        "median_seed": median,
        "selected_model": best,
    }
    write_json(selection, results_dir / "selection.json")
    log.info("Wrote selection.json (validation scores only)")

    # ---- 2. runs.csv (test metrics loaded only now)
    runs = build_runs_frame(paths, task_models)
    for task, g in runs.groupby("task"):
        hashes = set(g["data_hash"])
        if len(hashes) != 1:
            raise AssertionError(f"{task}: runs saw different data (data_hash {hashes}). Re-run stale runs.")
    missing = [(t, m) for t, ms in task_models.items() for m in ms if m not in median.get(t, {})]
    if missing:
        log.warning("Missing runs for %s", missing)
    write_csv(runs, results_dir / "runs.csv")

    # ---- 3. summary
    summary = build_summary(runs)
    write_csv(summary, results_dir / "summary.csv")
    write_json(summary_to_json(summary), results_dir / "summary.json")

    # ---- 4. selected checkpoints
    copy_selected_checkpoints(selection, outputs_dir, results_dir)
    log.info("Aggregated %d runs -> %s", len(runs), results_dir)
    return selection
