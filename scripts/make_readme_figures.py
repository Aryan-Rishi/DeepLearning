"""Draw the README figures (media/*.webp) from the committed result files. No data or training needed.

    python scripts/make_readme_figures.py                 # writes media/*.webp
    python scripts/make_readme_figures.py --out DIR --ext png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from crisismmd.eval.figures import AXIS, GRID, INK, INK_2, MUTED, SEQ_CMAP  # noqa: E402

BLUE, ORANGE = "#2a78d6", "#eb6834"
RES = ROOT / "results"
CLASSES = {
    "not_humanitarian": "Not humanitarian",
    "other_relevant_information": "Other relevant",
    "rescue_volunteering_or_donation_effort": "Rescue, volunteering\nor donation",
    "infrastructure_and_utility_damage": "Infrastructure\ndamage",
    "affected_individuals": "Affected\nindividuals",
}


def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "text.color": INK, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10.5, "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "legend.frameon": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
        "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.size": 0, "ytick.major.size": 0, "font.family": "DejaVu Sans",
    })


def missing_modalities():
    """Part C: hue is the fusion type, dashes mean no modality dropout."""
    d = pd.read_csv(RES / "partC/main_numeric.csv").set_index("model")
    models = [("c1_concat_md", BLUE, "-", "Concatenation + modality dropout"),
              ("c1_concat", BLUE, (0, (4, 2.5)), "Concatenation (baseline)"),
              ("c1_gated_md", ORANGE, "-", "Gated + modality dropout"),
              ("c1_gated", ORANGE, (0, (4, 2.5)), "Gated")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
    for ax, side, title in zip(axes, ("image", "text"), ("Photo missing", "Text missing")):
        cols = ["complete", f"{side}_missing_25", f"{side}_missing_50"]
        for k, (m, colour, dash, _) in enumerate(models):
            y = [d.loc[m, c + "_mean"] for c in cols]
            e = [d.loc[m, c + "_std"] for c in cols]
            x = np.arange(3) + (k - 1.5) * 0.045
            ax.errorbar(x, y, yerr=e, fmt="none", ecolor=colour, elinewidth=1.2, alpha=0.55)
            ax.plot(x, y, color=colour, linestyle=dash, linewidth=2, marker="o", markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.set_title(title)
        ax.set_xticks(range(3), ["None", "25% of pairs", "50% of pairs"])
        ax.set_xlim(-0.25, 2.25)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test macro-F1 (mean ± std, 3 seeds)")
    handles = [Line2D([], [], color=c, linestyle=s, linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                      label=n) for _, c, s, n in models]
    fig.legend(handles=handles, loc="lower center", ncol=2, handlelength=3.2)
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2.5)
    return fig


def scores_by_model():
    """Parts A and B: test macro-F1 per model."""
    s = pd.read_csv(RES / "summary.csv")
    names = {"majority": "Majority class", "text_cnn": "Text (TextCNN)", "text_bilstm": "Text (BiLSTM)",
             "image_mlp": "Image (ResNet18)", "fusion_cnn": "Fusion (TextCNN)",
             "fusion_bilstm": "Fusion (BiLSTM)", "fusion_cnn_wce": "Fusion, weighted loss"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for ax, task, title in zip(axes, ("taskA", "taskB"),
                               ("Is the tweet informative? (2 classes)", "Which humanitarian need? (5 classes)")):
        t = s[s.task == task].sort_values("test_macro_f1_mean")
        colours = [MUTED if m == "majority" else BLUE for m in t.model]
        ax.barh([names[m] for m in t.model], t.test_macro_f1_mean, height=0.6, color=colours,
                xerr=t.test_macro_f1_std, error_kw={"ecolor": INK_2, "elinewidth": 1.2, "capsize": 3})
        for i, (v, e) in enumerate(zip(t.test_macro_f1_mean, t.test_macro_f1_std)):
            ax.text(v + e + 0.015, i, f"{v:.3f}", va="center", fontsize=10)
        ax.set_title(title)
        ax.set_xlabel("Test macro-F1 (mean ± std, 3 seeds)")
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=2.5)
    return fig


def per_class_f1():
    """Part B: plain against class-weighted cross-entropy, most common class first."""
    d = pd.read_csv(RES / "tables/taskB_per_class.csv")
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(CLASSES))
    for k, (m, colour, name) in enumerate([("fusion_cnn", BLUE, "Plain cross-entropy"),
                                           ("fusion_cnn_wce", ORANGE, "Class-weighted")]):
        f = d[d.model == m].set_index("class").f1.str.split(" ± ", expand=True).astype(float).loc[list(CLASSES)]
        ax.bar(x + (k - 0.5) * 0.36, f[0], width=0.34, color=colour, label=name, yerr=f[1],
               error_kw={"ecolor": INK_2, "elinewidth": 1.2, "capsize": 3})
    support = d[d.model == "fusion_cnn"].set_index("class").support
    ax.set_xticks(x, [f"{n}\n({support[c]} test pairs)" for c, n in CLASSES.items()])
    ax.set_ylabel("Test F1 (mean ± std, 3 seeds)")
    ax.set_ylim(0, 1)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2, bbox_to_anchor=(1, 1.1))
    fig.tight_layout()
    return fig


def confusion_humanitarian():
    """Part B fusion with the plain loss, median-validation seed."""
    c = pd.read_csv(RES / "confusion/taskB_fusion_cnn_seed0.csv", index_col=0)
    c = c.loc[list(CLASSES), ["pred_" + k for k in CLASSES]].to_numpy()
    share = c / c.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(8, 6.2))
    ax.imshow(share, cmap=SEQ_CMAP, vmin=0, vmax=1, aspect="auto")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{c[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=10,
                    color="white" if share[i, j] > 0.5 else INK)
    ax.set_xticks(range(5), CLASSES.values(), fontsize=9)
    ax.set_yticks(range(5), CLASSES.values(), fontsize=9)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True label")
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, 5), minor=True)
    ax.set_yticks(np.arange(-0.5, 5), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    return fig


def energy_by_stage():
    """Estimated energy per workflow stage, with the low-high bound."""
    d = pd.read_csv(RES / "environment/stage_summary.csv").set_index("key")
    names = {"data_features": "Image check and feature extraction", "partc": "Missing-input study",
             "development": "Development and failed runs", "final_training": "Training the main models",
             "evaluation": "Evaluation", "artefacts": "Figures and orchestration"}
    d = d.loc[list(names)[::-1]]
    wh, lo, hi = (d[c] * 1000 for c in ("energy_kwh", "energy_kwh_low", "energy_kwh_high"))
    fig, ax = plt.subplots(figsize=(10, 3.9))
    ax.barh([names[k] for k in d.index], wh, height=0.6, color=BLUE, xerr=[wh - lo, hi - wh],
            error_kw={"ecolor": INK_2, "elinewidth": 1.2, "capsize": 3})
    for i, (v, h, share) in enumerate(zip(wh, hi, d.share)):
        ax.text(h + 0.25, i, f"{v:.1f} Wh · {share:.0%}", va="center", fontsize=10)
    ax.set_xlabel("Estimated energy in Wh (bar: central estimate, whisker: low to high bound)")
    ax.set_xlim(0, 17)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "media")
    ap.add_argument("--ext", choices=["webp", "png"], default="webp")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    for draw in (missing_modalities, scores_by_model, per_class_f1, confusion_humanitarian, energy_by_stage):
        fig = draw()
        path = args.out / f"{draw.__name__}.{args.ext}"
        fig.savefig(path, dpi=150, **({"pil_kwargs": {"quality": 90, "method": 6}} if args.ext == "webp" else {}))
        plt.close(fig)
        print(path)
