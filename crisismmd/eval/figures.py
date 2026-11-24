"""Static figures (PNG) for the report: learning curves, confusion matrices, summary bars.

Colours come from a validated reference palette: categorical hues are assigned to models in a FIXED
order (colour follows the model, never its rank); confusion matrices use a single-hue (blue)
sequential ramp; gridlines are hairlines; losses and macro-F1 live on separate panels (no dual axes).
"""
from __future__ import annotations

import logging
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

log = logging.getLogger("crisismmd")

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MODEL_COLOR = {  # fixed entity -> hue mapping
    "text_cnn": SERIES[0], "image_mlp": SERIES[1], "fusion_cnn": SERIES[2], "fusion_bilstm": SERIES[3],
    "text_bilstm": SERIES[4], "fusion_cnn_wce": SERIES[6], "majority": MUTED,
}
BLUE_RAMP = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)


def _style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.titlecolor": INK, "axes.titlesize": 11, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
        "font.family": "DejaVu Sans",
    })


def _save(fig, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _pretty(cls: str) -> str:
    return cls.replace("_", " ")


# ----------------------------------------------------------------------------- learning curves
def plot_learning_curve(curve: pd.DataFrame, title: str, path: str | Path) -> None:
    _style()
    curve = curve.copy()
    for c in ("epoch", "train_loss", "val_loss", "val_macro_f1"):
        curve[c] = pd.to_numeric(curve[c])
    best = curve.loc[curve["is_best"].astype(str).isin(["True", "true", "1"]), "epoch"]
    best_ep = int(best.iloc[0]) if len(best) else int(curve.loc[curve["val_macro_f1"].idxmax(), "epoch"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2))
    ax1.plot(curve["epoch"], curve["train_loss"], color=SERIES[0], marker="o", ms=4, label="train loss")
    ax1.plot(curve["epoch"], curve["val_loss"], color=SERIES[1], marker="o", ms=4, label="val loss")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("loss")
    ax1.set_title("Loss")
    ax1.legend(loc="best")
    ax2.plot(curve["epoch"], curve["val_macro_f1"], color=SERIES[0], marker="o", ms=4)
    ax2.axvline(best_ep, color=MUTED, lw=1, ls="--")
    bf = float(curve.loc[curve["epoch"] == best_ep, "val_macro_f1"].iloc[0])
    ax2.annotate(f"selected epoch {best_ep}\nmacro-F1 {bf:.3f}", (best_ep, bf), textcoords="offset points",
                 xytext=(6, -24), fontsize=8, color=INK_2)
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("val macro-F1")
    ax2.set_title("Validation macro-F1")
    for ax in (ax1, ax2):
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.suptitle(title, fontsize=11, color=INK)
    _save(fig, path)


# ----------------------------------------------------------------------------- confusion matrix
def plot_confusion(cm: np.ndarray, classes: list[str], title: str, path: str | Path) -> None:
    _style()
    cm = np.asarray(cm, dtype=float)
    row = cm.sum(axis=1, keepdims=True)
    frac = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
    n = len(classes)
    size = 3.2 + 0.9 * n
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    ax.grid(False)
    im = ax.imshow(frac, cmap=SEQ_CMAP, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{int(cm[i, j])}\n{frac[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8,
                    color="#ffffff" if frac[i, j] > 0.55 else INK)
    labels = [_pretty(c).replace(" ", "\n", 2) if len(c) > 14 else _pretty(c) for c in classes]
    ax.set_xticks(range(n), labels, rotation=0 if n <= 2 else 30, ha="center" if n <= 2 else "right")
    ax.set_yticks(range(n), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("gold")
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("row share (recall)", color=INK_2, fontsize=8)
    cb.outline.set_visible(False)
    _save(fig, path)


# ----------------------------------------------------------------------------- summaries
def plot_summary_bars(summary: pd.DataFrame, task: str, metric: str, path: str | Path) -> None:
    """Horizontal bars of mean ± std for one metric (single measure -> single hue; majority muted)."""
    _style()
    s = summary[summary["task"] == task].copy()
    if s.empty:
        return
    mcol, scol = f"{metric}_mean", f"{metric}_std"
    s = s.sort_values(mcol)
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(s) + 1.2))
    colors = [MUTED if m == "majority" else SERIES[0] for m in s["model"]]
    y = np.arange(len(s))
    ax.barh(y, s[mcol], xerr=s[scol].fillna(0), color=colors, height=0.6,
            error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 3})
    for yi, (m, sd) in enumerate(zip(s[mcol], s[scol].fillna(0))):
        ax.text(m + sd + 0.01, yi, f"{m:.3f}", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, s["model"])
    ax.set_xlim(0, min(1.0, float((s[mcol] + s[scol].fillna(0)).max()) + 0.12))
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(f"test {metric.replace('test_', '').replace('_', '-')} (mean ± std over seeds)")
    ax.set_title(f"{task}: {metric.replace('test_', '')}")
    _save(fig, path)


def plot_ce_vs_wce(tradeoff: pd.DataFrame, path: str | Path, labels=("CE", "weighted CE")) -> None:
    """Grouped bars of per-class test F1 (mean ± std) for plain vs weighted CE."""
    _style()
    t = tradeoff[tradeoff["row_type"] == "class"]
    if t.empty:
        return
    x = np.arange(len(t))
    w = 0.38
    fig, ax = plt.subplots(figsize=(1.4 * len(t) + 2, 3.6))
    ax.bar(x - w / 2 - 0.01, t["f1_a_mean"], w, yerr=t["f1_a_std"], color=SERIES[0], label=labels[0],
           error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 2})
    ax.bar(x + w / 2 + 0.01, t["f1_b_mean"], w, yerr=t["f1_b_std"], color=SERIES[1], label=labels[1],
           error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 2})
    ax.set_xticks(x, [textwrap.fill(_pretty(c), 16) + f"\n(train n={int(n)})"
                      for c, n in zip(t["class"], t["train_count"])], fontsize=7)
    top = np.nanmax(np.r_[t["f1_a_mean"] + t["f1_a_std"].fillna(0), t["f1_b_mean"] + t["f1_b_std"].fillna(0)])
    ax.set_ylim(0, max(1.05, float(top) + 0.05))
    ax.set_ylabel("test F1 (mean ± std)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_title("Per-class F1: plain vs class-weighted cross-entropy (fusion)")
    _save(fig, path)


# ----------------------------------------------------------------------------- driver
def make_figures(task_cfgs: dict[str, dict]) -> None:
    """Confusion matrices (median-val seed, test split), learning curves, summary bars."""
    from crisismmd.eval.metrics import confusion, encode_labels
    from crisismmd.io_utils import read_json, read_predictions, read_table, run_tag, write_csv

    any_cfg = next(iter(task_cfgs.values()))
    rd = Path(any_cfg["paths"]["results_dir"])
    selection = read_json(rd / "selection.json")
    split = any_cfg["analysis"]["split"]
    for task, cfg in task_cfgs.items():
        classes = cfg["task"]["classes"]
        for model in cfg["task"]["experiments"]:
            sel = selection["median_seed"].get(task, {}).get(model)
            if sel is None:
                log.warning("No selection for %s/%s; skipping confusion matrix", task, model)
                continue
            tag = run_tag(task, model, sel["seed"])
            p = read_predictions(rd / "predictions" / f"{tag}.csv")
            p = p[p["split"] == split]
            cm = confusion(encode_labels(p["gold"].tolist(), classes), encode_labels(p["pred"].tolist(), classes),
                           len(classes))
            cm_df = pd.DataFrame(cm, columns=[f"pred_{c}" for c in classes])
            cm_df.insert(0, "gold", classes)
            write_csv(cm_df, rd / "confusion" / f"{tag}.csv")
            seed_txt = "deterministic" if sel["seed"] is None else f"median-val seed {sel['seed']}"
            plot_confusion(cm, classes, f"{task} {model} ({seed_txt}, {split})", rd / "confusion" / f"{tag}.png")
    for csv_path in sorted((rd / "curves").glob("*.csv")):
        plot_learning_curve(read_table(csv_path), csv_path.stem.replace("_", " "), csv_path.with_suffix(".png"))
    summary = read_table(rd / "summary.csv")
    for c in summary.columns:
        if c.endswith(("_mean", "_std")):
            summary[c] = pd.to_numeric(summary[c].replace("", np.nan), errors="coerce")
    for task in task_cfgs:
        plot_summary_bars(summary, task, "test_macro_f1", rd / "figures" / f"{task}_macro_f1.png")
        plot_summary_bars(summary, task, "test_accuracy", rd / "figures" / f"{task}_accuracy.png")
    for task, cfg in task_cfgs.items():
        pair = cfg.get("report", {}).get("imbalance_pair")
        tp = rd / "tables" / f"{task}_tradeoff.csv"
        if pair and tp.exists():
            t = read_table(tp)
            for c in t.columns:
                if c not in ("row_type", "class", "group"):
                    t[c] = pd.to_numeric(t[c].replace("", np.nan), errors="coerce")
            plot_ce_vs_wce(t, rd / "figures" / f"{task}_per_class_f1_{pair[0]}_vs_{pair[1]}.png", labels=tuple(pair))
    log.info("Wrote figures under %s", rd)
