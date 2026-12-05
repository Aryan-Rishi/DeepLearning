"""Part C figures, in the same style as ``crisismmd.eval.figures``."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from crisismmd.eval.figures import INK_2, MUTED, SERIES, _save, _style, plt

C1_COLOR = {"c1_concat": MUTED, "c1_concat_md": SERIES[0], "c1_gated": SERIES[3], "c1_gated_md": SERIES[2]}
C1_LABEL = {"c1_concat": "concat (baseline)", "c1_concat_md": "concat + modality dropout",
            "c1_gated": "gated", "c1_gated_md": "gated + modality dropout (proposed)"}
COND_LABEL = {"complete": "complete", "image_missing_25": "image\n25% missing", "image_missing_50": "image\n50% missing",
              "text_missing_25": "text\n25% missing", "text_missing_50": "text\n50% missing"}


def plot_partc(main_numeric: pd.DataFrame, tuning: pd.DataFrame, conds: list[str], out_dir: Path) -> None:
    _style()
    out_dir = Path(out_dir)
    models = list(main_numeric["model"])
    x = np.arange(len(conds))
    w = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    lo, hi = 1.0, 0.0
    for k, m in enumerate(models):
        r = main_numeric[main_numeric["model"] == m].iloc[0]
        means = np.array([r[f"{c}_mean"] for c in conds], dtype=float)
        stds = np.nan_to_num(np.array([r[f"{c}_std"] for c in conds], dtype=float))
        lo = min(lo, float(np.nanmin(means - stds)))
        hi = max(hi, float(np.nanmax(means + stds)))
        # points, not bars: the axis does not start at 0, and a truncated bar exaggerates differences
        c = C1_COLOR.get(m, SERIES[k % len(SERIES)])
        ax.errorbar(x - 0.4 + w * (k + 0.5), means, yerr=stds, fmt="o", ms=8, color=c, mec="white", mew=2,
                    ecolor=c, elinewidth=1.5, capsize=3, label=C1_LABEL.get(m, m))
    for b in x[:-1] + 0.5:
        ax.axvline(b, color="#e5e5e5", lw=1)
    ax.set_xticks(x, [COND_LABEL.get(c, c) for c in conds], fontsize=8)
    ax.set_xlim(-0.5, len(conds) - 0.5)
    ax.set_ylim(lo - 0.01, hi + 0.01)
    ax.set_ylabel("test macro-F1 (mean ± std)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
    ax.set_title("C1: macro-F1 under missing modalities (identical fixed masks)")
    _save(fig, out_dir / "macro_f1_by_condition.png")

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    md = tuning[tuning["modality_dropout"] > 0]
    for m, g in md.groupby("model", sort=True):
        g = g.sort_values("modality_dropout")
        ax.errorbar(g["modality_dropout"], g["val_score_mean"], yerr=g["val_score_std"].fillna(0), marker="o",
                    ms=4, capsize=2, color=C1_COLOR.get(m, SERIES[0]), label=C1_LABEL.get(m, m))
    for m, g in tuning[tuning["modality_dropout"] == 0].groupby("model", sort=True):
        ax.axhline(float(g["val_score_mean"].iloc[0]), color=C1_COLOR.get(m, MUTED), lw=1, ls="--",
                   label=f"{C1_LABEL.get(m, m)} (p = 0)")
    ax.set_xlabel("modality-dropout rate p")
    ax.set_ylabel("val score (mean over conditions)")
    ax.set_title("C1: tuning on validation conditions")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7)
    _save(fig, out_dir / "tuning.png")
