"""Matplotlib figures for the environmental-impact section (guidance section 7).

Same visual system as ``crisismmd.eval.figures``: fixed model -> hue mapping, one hue for a single
measure, hairline grids, no dual axes, ranges drawn as whiskers. Each figure has a table twin in
``results/energy/*.md`` (the figures carry the overview, the tables carry the exact numbers).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from crisismmd.energy.estimate import SCALING, sig
from crisismmd.eval.figures import INK_2, MODEL_COLOR, MUTED, SERIES, SURFACE, _save, _style, plt
from crisismmd.partc.figures import C1_COLOR

COLOR = {**MODEL_COLOR, **C1_COLOR}
TASK_TITLE = {"taskA": "Task A: informative (binary)", "taskB": "Task B: humanitarian (5 classes)",
              "taskC": "Part C1: missing modalities"}
SCALING_COLOR = dict(zip(SCALING, (MUTED, SERIES[1], SERIES[0], SERIES[3])))
WHISKER = {"ecolor": INK_2, "elinewidth": 1, "capsize": 3}


def _fmt(v: float) -> str:
    return sig(float(v), 2 if abs(v) < 0.001 else 3)


def _xticks(ax, n=5):
    ax.xaxis.set_major_locator(plt.MaxNLocator(n))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: sig(v, 2) if v else "0"))


def _hbars(ax, labels, central, low, high, color, unit, shares=None):
    y = np.arange(len(labels))
    ax.barh(y, central, xerr=[central - low, high - central], color=color, height=0.6, error_kw=WHISKER)
    pad = float(np.max(high)) * 0.02
    for i, (c, h) in enumerate(zip(central, high)):
        txt = _fmt(c) + (f"  ({shares[i]:.0%})" if shares is not None else "")
        ax.text(h + pad, i, txt, va="center", fontsize=8, color=INK_2)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, float(np.max(high)) * 1.35)
    _xticks(ax)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(unit)


def plot_stages(stages: pd.DataFrame, path: Path) -> None:
    s = stages[stages["stage"] != "total"].sort_values("kwh_central")
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.5 * len(s) + 1.6), sharey=True)
    _hbars(axes[0], s["label"], s["kwh_central"].to_numpy(), s["kwh_low"].to_numpy(), s["kwh_high"].to_numpy(),
           SERIES[0], "energy (kWh)", shares=s["share"].to_numpy())
    axes[0].set_title("Energy by workflow stage")
    _hbars(axes[1], s["label"], s["kg_central"].to_numpy(), s["kg_low"].to_numpy(), s["kg_high"].to_numpy(),
           SERIES[0], "operational emissions (kgCO₂e)")
    axes[1].set_title("Emissions by workflow stage")
    fig.text(0.01, -0.02, "Bars: central estimate (share of total energy). Whiskers: low–high assumption range.",
             fontsize=8, color=MUTED)
    _save(fig, path)


def plot_families(fams: pd.DataFrame, path: Path) -> None:
    f = fams.sort_values("energy_kwh")
    _style()
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(f) + 1.3))
    _hbars(ax, f["family"], f["energy_kwh"].to_numpy(), f["energy_kwh_low"].to_numpy(),
           f["energy_kwh_high"].to_numpy(), SERIES[0], "energy (kWh)", shares=f["share"].to_numpy())
    ax.set_title("Energy by model family (all runs)")
    _save(fig, path)


def plot_cost_vs_f1(models: pd.DataFrame, path: Path) -> None:
    tasks = [t for t in ("taskA", "taskB", "taskC") if t in set(models["task"])]
    _style()
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.6 * len(tasks), 4.0), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        m = models[models["task"] == t].sort_values("energy_kwh")
        for _, r in m.iterrows():
            c = COLOR.get(r["model"], MUTED)
            ax.errorbar(r["energy_kwh"], r["test_macro_f1_mean"],
                        xerr=[[r["energy_kwh"] - r["energy_kwh_low"]], [r["energy_kwh_high"] - r["energy_kwh"]]],
                        yerr=0 if np.isnan(r["test_macro_f1_std"]) else r["test_macro_f1_std"],
                        fmt="o", ms=8, color=c, mec=SURFACE, mew=2, ecolor=c, elinewidth=1, capsize=2,
                        alpha=0.95, label=r["model"])
        ax.set_title(TASK_TITLE[t])
        ax.set_xlabel("energy of the final seeds (kWh)")
        ax.set_xlim(left=0)
        _xticks(ax, 4)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7)
    axes[0][0].set_ylabel("test macro-F1 (mean ± std over seeds)")
    fig.text(0.01, -0.16, "Up and to the left is better. Horizontal whiskers: energy assumption range. "
             "Part C: mean macro-F1 over the five test conditions.", fontsize=8, color=MUTED)
    _save(fig, path)


def plot_model_breakdown(models: pd.DataFrame, path: Path) -> None:
    tasks = [t for t in ("taskA", "taskB", "taskC") if t in set(models["task"])]
    _style()
    n = max(len(models[models["task"] == t]) for t in tasks)
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.8 * len(tasks), 0.42 * n + 1.8), squeeze=False,
                             gridspec_kw={"wspace": 0.55})
    parts = (("training loop", SERIES[0]), ("evaluation & job overhead", SERIES[1]),
             ("rate tuning (exploratory)", SERIES[3]))
    for ax, t in zip(axes[0], tasks):
        m = models[models["task"] == t].sort_values("energy_kwh")
        y = np.arange(len(m))
        vals = [m["energy_train_kwh"].to_numpy(), (m["energy_kwh"] - m["energy_train_kwh"]).to_numpy(),
                m["tuning_energy_kwh"].to_numpy()]
        left = np.zeros(len(m))
        for (label, c), v in zip(parts, vals):
            if t != "taskC" and label.startswith("rate"):
                continue
            ax.barh(y, v, left=left, color=c, height=0.6, edgecolor=SURFACE, linewidth=2, label=label)
            left += v
        for i, tot in enumerate(left):
            ax.text(tot * 1.02, i, _fmt(tot), va="center", fontsize=8, color=INK_2)
        ax.set_yticks(y, m["model"])
        ax.set_xlim(0, float(left.max()) * 1.4 if left.max() > 0 else 1)
        ax.grid(axis="y", visible=False)
        _xticks(ax, 4)
        ax.set_xlabel("energy, central estimate (kWh)")
        ax.set_title(TASK_TITLE[t])
    handles, labels = [], []
    for ax in axes[0]:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            if lab not in labels:
                handles.append(h)
                labels.append(lab)
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08), fontsize=8)
    _save(fig, path)


def plot_scaling(scal: pd.DataFrame, path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))
    x = np.arange(len(scal))
    names = [s.replace(" + search (", "\n+ search\n(").replace("x dataset", "× dataset").replace("100x", "100×")
             for s in scal["scenario"]]
    c, lo, hi = scal["kwh_central"].to_numpy(), scal["kwh_low"].to_numpy(), scal["kwh_high"].to_numpy()
    ax = axes[0]
    ax.bar(x, c, yerr=[c - lo, hi - c], color=SERIES[0], width=0.6, error_kw=WHISKER)
    for i, v in enumerate(c):
        ax.text(i + 0.08, v, _fmt(v), va="bottom", ha="left", fontsize=8, color=INK_2)
    ax.set_yscale("log")
    ax.set_xticks(x, names, fontsize=8, multialignment="center")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("total energy (kWh, log scale)")
    ax.set_title("Projected energy at larger dataset sizes")
    ax = axes[1]
    tot = sum(scal[f"kwh_{k}"] for k in SCALING).to_numpy()
    bottom = np.zeros(len(scal))
    for k, label in SCALING.items():
        share = scal[f"kwh_{k}"].to_numpy() / tot
        ax.bar(x, share, bottom=bottom, color=SCALING_COLOR[k], width=0.6, edgecolor=SURFACE, linewidth=2, label=label)
        for i, (b, sh) in enumerate(zip(bottom, share)):
            if sh >= 0.06:
                ax.text(i, b + sh / 2, f"{sh:.0%}", ha="center", va="center", fontsize=8, color="white")
        bottom += share
    ax.set_xticks(x, names, fontsize=8, multialignment="center")
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("share of energy (central)")
    ax.set_title("Which costs grow: composition by scaling class")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=8)
    _save(fig, path)


def plot_sensitivity(sens: pd.DataFrame, path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(sens) + 1.6), gridspec_kw={"wspace": 0.45})
    for ax, (unit, key) in zip(axes, (("energy (kWh)", "kwh"), ("emissions (kgCO₂e)", "kg"))):
        s = sens.assign(span=sens[f"{key}_high"] - sens[f"{key}_low"]).sort_values("span")
        s = s[s["span"] > 0]  # carbon intensity does not change energy
        y = np.arange(len(s))
        base = float(s[f"{key}_central"].iloc[0])
        ax.barh(y, s[f"{key}_high"] - base, left=base, color=SERIES[1], height=0.6, label="input at its high value")
        ax.barh(y, s[f"{key}_low"] - base, left=base, color=SERIES[0], height=0.6, label="input at its low value")
        ax.axvline(base, color=INK_2, lw=1)
        ax.set_yticks(y, s["label"])
        ax.grid(axis="y", visible=False)
        _xticks(ax, 5)
        ax.set_xlabel(f"total {unit}; line = central estimate {_fmt(base)}")
        ax.set_title(f"Sensitivity of total {unit.split(' ')[0]}")
    axes[1].legend(loc="lower right", fontsize=8)
    _save(fig, path)


def make_energy_figures(out: Path, stages, models, scal, sens, fams) -> None:
    out = Path(out)
    plot_stages(stages, out / "energy_by_stage.png")
    plot_families(fams, out / "energy_by_family.png")
    if len(models):
        plot_cost_vs_f1(models, out / "f1_vs_energy.png")
        plot_model_breakdown(models, out / "energy_by_model.png")
    plot_scaling(scal, out / "scaling.png")
    plot_sensitivity(sens, out / "sensitivity.png")
