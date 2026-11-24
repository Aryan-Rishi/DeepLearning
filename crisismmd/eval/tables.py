"""Report tables (CSV + Markdown) built from results/runs.csv."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from crisismmd.eval.metrics import fmt_mean_std, mean_std
from crisismmd.io_utils import df_to_markdown, read_json, read_table, write_csv, write_text

log = logging.getLogger("crisismmd")

STRING_COLS = {"task", "model", "text_encoder", "modalities", "loss", "device", "cpu", "gpu", "platform",
               "torch_version", "python_version", "data_hash", "class_weights", "train_class_counts",
               "eval_log", "timestamp", "run_dir", "predictions_file", "majority_class", "stopped_early"}


def load_runs(results_dir: str | Path) -> pd.DataFrame:
    df = read_table(Path(results_dir) / "runs.csv")
    for c in df.columns:
        if c not in STRING_COLS:
            df[c] = pd.to_numeric(df[c].replace("", np.nan), errors="coerce")
    return df


def _ms(values, digits=4, scale=1.0) -> str:
    m, s = mean_std(list(values))
    return fmt_mean_std(m, s, digits, scale)


def _write(df: pd.DataFrame, path_stem: Path, title: str, notes: str = "", md_df: pd.DataFrame | None = None):
    write_csv(df, path_stem.with_suffix(".csv"))
    md = f"# {title}\n\n" + (notes + "\n\n" if notes else "") + df_to_markdown(md_df if md_df is not None else df)
    write_text(md, path_stem.with_suffix(".md"))


# ----------------------------------------------------------------------------- main tables
def main_table(runs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    task = cfg["task"]["name"]
    r = runs[runs["task"] == task]
    pos = cfg["task"].get("positive_class")
    rows = []
    for model in cfg["task"]["experiments"]:
        g = r[r["model"] == model]
        if g.empty:
            continue
        row = {"model": model, "modalities": g["modalities"].iloc[0], "text_encoder": g["text_encoder"].iloc[0],
               "loss": g["loss"].iloc[0], "n_seeds": int(g["seed"].notna().sum()),
               "val_macro_f1": _ms(g["val_macro_f1"]), "test_macro_f1": _ms(g["test_macro_f1"]),
               "test_accuracy": _ms(g["test_accuracy"])}
        if pos:
            row[f"test_{pos}_precision"] = _ms(g["test_pos_precision"])
            row[f"test_{pos}_recall"] = _ms(g["test_pos_recall"])
        else:
            row["test_weighted_f1"] = _ms(g["test_weighted_f1"])
        row["trainable_params"] = int(g["trainable_params"].iloc[0])
        row["train_time_s"] = _ms(g["train_time_s"], 1)
        row["selected_epoch"] = _ms(g["selected_epoch"], 1)
        rows.append(row)
    return pd.DataFrame(rows)


def per_class_table(runs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    task = cfg["task"]["name"]
    r = runs[runs["task"] == task]
    rows = []
    for model in cfg["task"]["experiments"]:
        g = r[r["model"] == model]
        if g.empty:
            continue
        for c in cfg["task"]["classes"]:
            rows.append({"model": model, "class": c, "precision": _ms(g[f"test_precision_{c}"]),
                         "recall": _ms(g[f"test_recall_{c}"]), "f1": _ms(g[f"test_f1_{c}"]),
                         "support": int(g[f"test_support_{c}"].iloc[0])})
    return pd.DataFrame(rows)


def focus_class_table(runs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Raw k/n correct next to F1 for a tiny class, per seed and as a mean."""
    task, c = cfg["task"]["name"], cfg["report"]["focus_class"]
    r = runs[runs["task"] == task]
    rows = []
    for model in cfg["task"]["experiments"]:
        g = r[r["model"] == model]
        if g.empty:
            continue
        n = int(g[f"test_support_{c}"].iloc[0])
        for _, x in g.iterrows():
            seed = "" if pd.isna(x["seed"]) else str(int(x["seed"]))
            rows.append({"model": model, "seed": seed, "correct": f"{int(x[f'test_correct_{c}'])}/{n}",
                         "f1": f"{x[f'test_f1_{c}']:.4f}", "recall": f"{x[f'test_recall_{c}']:.4f}",
                         "precision": f"{x[f'test_precision_{c}']:.4f}"})
        km, ks = mean_std(g[f"test_correct_{c}"])
        rows.append({"model": model, "seed": "mean ± std", "correct": f"{km:.2f} ± {ks:.2f} / {n}",
                     "f1": _ms(g[f"test_f1_{c}"]), "recall": _ms(g[f"test_recall_{c}"]),
                     "precision": _ms(g[f"test_precision_{c}"])})
    return pd.DataFrame(rows)


def tradeoff_table(runs: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-class F1 of plain CE (a) vs the imbalance intervention (b), common vs rare classes."""
    task = cfg["task"]["name"]
    a_name, b_name = cfg["report"]["imbalance_pair"]
    r = runs[runs["task"] == task]
    a = r[r["model"] == a_name].set_index("seed").sort_index()
    b = r[r["model"] == b_name].set_index("seed").sort_index()
    common_seeds = a.index.intersection(b.index)
    classes = cfg["task"]["classes"]
    counts = json.loads(a["train_class_counts"].iloc[0])
    total = sum(counts)
    rows = []

    def _row(kind, name, col, train_count=None):
        am, asd = mean_std(a[col])
        bm, bsd = mean_std(b[col])
        paired = (b.loc[common_seeds, col] - a.loc[common_seeds, col]).to_numpy()
        pm, psd = mean_std(paired)
        row = {"row_type": kind, "class": name}
        if train_count is not None:
            share = train_count / total
            row |= {"train_count": train_count, "train_share": round(share, 4),
                    "group": "common" if share >= 1 / len(classes) else "rare"}
        else:
            row |= {"train_count": np.nan, "train_share": np.nan, "group": ""}
        row |= {"f1_a_mean": am, "f1_a_std": asd, "f1_b_mean": bm, "f1_b_std": bsd,
                "delta_of_means": bm - am, "paired_delta_mean": pm, "paired_delta_std": psd}
        return row

    for i, c in enumerate(classes):
        row = _row("class", c, f"test_f1_{c}", counts[i])
        row["delta_recall"] = mean_std(b[f"test_recall_{c}"])[0] - mean_std(a[f"test_recall_{c}"])[0]
        row["delta_precision"] = mean_std(b[f"test_precision_{c}"])[0] - mean_std(a[f"test_precision_{c}"])[0]
        rows.append(row)
    rows.sort(key=lambda x: -x["train_count"])
    for metric in ("test_macro_f1", "test_weighted_f1", "test_accuracy"):
        rows.append(_row("overall", metric.replace("test_", ""), metric))
    out = pd.DataFrame(rows)
    out.attrs["labels"] = (a_name, b_name)
    return out


def _tradeoff_md(t: pd.DataFrame) -> pd.DataFrame:
    a, b = t.attrs.get("labels", ("a", "b"))
    md = pd.DataFrame({
        "class / metric": t["class"], "group": t["group"],
        "train n (share)": [("" if pd.isna(n) else f"{int(n)} ({s:.1%})") for n, s in zip(t["train_count"], t["train_share"])],
        f"F1 {a}": [fmt_mean_std(m, s) for m, s in zip(t["f1_a_mean"], t["f1_a_std"])],
        f"F1 {b}": [fmt_mean_std(m, s) for m, s in zip(t["f1_b_mean"], t["f1_b_std"])],
        "Δ (b−a) of means": [f"{d:+.4f}" for d in t["delta_of_means"]],
        "paired Δ ± std": [f"{m:+.4f} ± {s:.4f}" for m, s in zip(t["paired_delta_mean"], t["paired_delta_std"])],
        "Δ recall": [("" if pd.isna(d) else f"{d:+.4f}") for d in t.get("delta_recall", pd.Series([np.nan] * len(t)))],
    })
    return md


# ----------------------------------------------------------------------------- published comparison
def _exclusion_note(processed_dir: Path, task: str) -> str:
    p = Path(processed_dir) / "data_report.json"
    if not p.exists():
        return ""
    rep = read_json(p).get(task, {}).get("splits", {})
    parts = [f"{s}: {v['final']}/{v['expected']}" for s, v in rep.items()]
    return f"Our {task} rows after exclusions (final/official): " + ", ".join(parts) + "."


def published_tables(runs: pd.DataFrame, task_cfgs: dict, published_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    pub = yaml.safe_load(Path(published_path).read_text(encoding="utf-8"))
    rows, f1_rows = [], []
    for task, cfg in task_cfgs.items():
        r = runs[runs["task"] == task]
        excl = _exclusion_note(Path(cfg["paths"]["processed_dir"]), task)
        for p in pub["rows"]:
            if task not in p["accuracy"]:
                continue
            g = r[r["model"] == p["our_model"]]
            m, s = mean_std(g["test_accuracy"] * 100) if not g.empty else (np.nan, np.nan)
            rows.append({"task": task, "modality": p["modality"], "published_model": p["published_model"],
                         "published_accuracy_pct": p["accuracy"][task], "our_model": p["our_model"],
                         "our_accuracy_pct": fmt_mean_std(m, s, 1), "our_accuracy_mean": m,
                         "gap_pp": None if np.isnan(m) else round(m - p["accuracy"][task], 2),
                         "differences": " ".join(p["differences"].split()) + (" " + excl if excl else "")})
            f1_rows.append({"task": task, "our_model": p["our_model"],
                            "test_macro_f1": _ms(g["test_macro_f1"]) if not g.empty else "n/a"})
    return pd.DataFrame(rows), pd.DataFrame(f1_rows)


# ----------------------------------------------------------------------------- driver
def make_tables(task_cfgs: dict[str, dict], published_path: Path) -> None:
    any_cfg = next(iter(task_cfgs.values()))
    rd = Path(any_cfg["paths"]["results_dir"])
    td = rd / "tables"
    runs = load_runs(rd)
    for task, cfg in task_cfgs.items():
        _write(main_table(runs, cfg), td / f"{task}_main", f"{task}: {cfg['task']['description']} (test, mean ± std over seeds)",
               "Majority baseline is deterministic (no seed). Validation macro-F1 is the selection criterion.")
        _write(per_class_table(runs, cfg), td / f"{task}_per_class", f"{task}: per-class test scores (mean ± std)")
        rep = cfg.get("report", {})
        if rep.get("focus_class"):
            _write(focus_class_table(runs, cfg), td / f"{task}_{rep['focus_class']}",
                   f"{task}: {rep['focus_class']} — test examples classified correctly and F1")
        if rep.get("imbalance_pair"):
            t = tradeoff_table(runs, cfg)
            a, b = rep["imbalance_pair"]
            _write(t, td / f"{task}_tradeoff", f"{task}: common vs rare classes, {a} (a) vs {b} (b)",
                   "Group: common if train share >= 1/C else rare. Δ = b − a. Paired Δ matches seeds.",
                   md_df=_tradeoff_md(t))
    pub, f1 = published_tables(runs, task_cfgs, published_path)
    write_csv(pub, td / "published_comparison.csv")
    write_csv(f1, td / "published_comparison_ours_macro_f1.csv")
    md_pub = pub.drop(columns=["our_accuracy_mean"])
    text = ("# Published baselines (Ofli et al. 2020) vs our runs — test ACCURACY only\n\n"
            "Literature values are reported numbers, not re-runs; they are compared on accuracy only.\n\n"
            + df_to_markdown(md_pub, floatfmt="{:.1f}") + "\n## Our test macro-F1 (reported separately)\n\n" + df_to_markdown(f1))
    write_text(text, td / "published_comparison.md")
    log.info("Wrote tables to %s", td)
