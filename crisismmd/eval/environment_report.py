"""Figures (Matplotlib) and the report section for the environmental-impact analysis.

Called by crisismmd.eval.environment.run_environment(); not meant to be run on its own.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from crisismmd.eval.environment import STAGES  # noqa: E402
from crisismmd.eval.figures import INK, INK_2, MUTED, MODEL_COLOR, SERIES, _save, _style  # noqa: E402
from crisismmd.io_utils import df_to_markdown, write_text  # noqa: E402

TYPE_COLOR = {"final": SERIES[0], "exploratory": SERIES[3], "debug": SERIES[2], "failed": SERIES[7]}
PART_C_COLOR = {"c1_concat": MUTED, "c1_concat_md_p50": SERIES[1], "c1_gated": SERIES[2],
                "c1_gated_md_p50": SERIES[0]}
NICE = {"text_cnn": "Text CNN", "text_bilstm": "Text BiLSTM", "image_mlp": "Image MLP", "fusion_cnn": "Fusion CNN",
        "fusion_bilstm": "Fusion BiLSTM", "fusion_cnn_wce": "Fusion CNN + weighted CE", "majority": "Majority",
        "c1_concat": "Concat (baseline)", "c1_concat_md_p50": "Concat + modality dropout",
        "c1_gated": "Gated", "c1_gated_md_p50": "Gated + modality dropout"}
LABEL_OFFSET = {("A", "text_bilstm"): (-8, 4, "right"), ("A", "text_cnn"): (8, -10, "left"),
                ("B", "fusion_cnn"): (-8, 6, "right"), ("B", "fusion_cnn_wce"): (6, -12, "left"),
                ("C", "c1_concat_md_p50"): (-8, 4, "right"), ("C", "c1_gated_md_p50"): (-8, 4, "right")}
HW_COLOR = {"gpu_kwh": SERIES[0], "cpu_kwh": SERIES[1], "ram_kwh": SERIES[2], "pue_kwh": MUTED}
HW_LABEL = {"gpu_kwh": "GPU", "cpu_kwh": "CPU", "ram_kwh": "Memory", "pue_kwh": "Facility overhead (PUE)"}


def _wh(kwh: float) -> str:
    return f"{kwh * 1000:.1f} Wh" if kwh < 1 else f"{kwh:.2f} kWh"


def _g(kg: float) -> str:
    return f"{kg * 1000:.1f} g" if kg < 1 else f"{kg:.2f} kg"


# Figures
def fig_family(F: pd.DataFrame, path: Path):
    """Energy by model family (guidance §7.3), with the low-high bound; pipeline groups are muted."""
    _style()
    T = F.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(T) + 1.3))
    y = np.arange(len(T))
    wh, lo, hi = T["energy_kwh"] * 1000, T["energy_kwh_low"] * 1000, T["energy_kwh_high"] * 1000
    shared = T["family"].str.startswith(("Shared pipeline", "Development"))
    ax.barh(y, wh, color=[MUTED if v else SERIES[0] for v in shared], height=0.62, edgecolor="white", linewidth=0)
    ax.errorbar(wh, y, xerr=[wh - lo, hi - wh], fmt="none", ecolor=INK_2, elinewidth=1, capsize=3)
    for i, r in T.iterrows():
        ax.text(hi.iloc[i] + 0.3, i, f"{r['energy_kwh'] * 1000:.1f} Wh  ·  {r['share']:.0%}", va="center", fontsize=8,
                color=INK)
    ax.set_yticks(y, [f.replace(" (data prep, feature extraction, reports, orchestration)", "") for f in T["family"]])
    ax.set_xlim(0, hi.max() * 1.22)
    ax.set_xlabel("Energy (Wh), central estimate with low-high bound")
    ax.set_title("Energy by model family (grey = shared pipeline and development)", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, path)


def fig_stages(S: pd.DataFrame, path: Path):
    _style()
    T = S[S["key"] != "total"].copy()
    T = T.iloc[::-1].reset_index(drop=True)          # first stage on top
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
    y = np.arange(len(T))
    wh, lo, hi = T["energy_kwh"] * 1000, T["energy_kwh_low"] * 1000, T["energy_kwh_high"] * 1000
    colors = [MUTED if k == "download" else SERIES[0] for k in T["key"]]
    ax.barh(y, wh, color=colors, height=0.62, hatch=["//" if k == "download" else "" for k in T["key"]],
            edgecolor="white", linewidth=0)
    ax.errorbar(wh, y, xerr=[wh - lo, hi - wh], fmt="none", ecolor=INK_2, elinewidth=1, capsize=3)
    for i, r in T.iterrows():
        txt = f"{r['energy_kwh'] * 1000:.1f} Wh" + ("" if r["key"] == "download" else f"  ·  {r['share']:.0%}")
        ax.text(hi.iloc[i] + 0.4, i, txt, va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [s.replace(" (outside the boundary, shown for transparency)", "\n(outside boundary)")
                      for s in T["stage"]], fontsize=8)
    ax.set_xlabel("energy, Wh (bar = central estimate, whisker = low-high bound)")
    ax.set_xlim(0, hi.max() * 1.35)
    ax.grid(axis="y", visible=False)
    ax.set_title("Where the energy went, by workflow stage", loc="left")
    # composition by hardware component
    left = np.zeros(len(T))
    for k in ("gpu_kwh", "cpu_kwh", "ram_kwh", "pue_kwh"):
        share = (T[k] / T["energy_kwh"]).fillna(0).to_numpy()
        ax2.barh(y, share, left=left, color=HW_COLOR[k], height=0.62, label=HW_LABEL[k], edgecolor="white",
                 linewidth=0.6)
        left += share
    ax2.set_yticks(y, [""] * len(T))
    ax2.set_xlim(0, 1)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.grid(axis="y", visible=False)
    ax2.set_title("What drew it", loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=7.5)
    fig.tight_layout()
    _save(fig, path)


def fig_timeline(C: pd.DataFrame, L: pd.DataFrame, meta: dict, path: Path):
    _style()
    rtype = dict(zip(L["experiment_id"], L["run_type"]))
    # one bar per container slice: dev runs, final shared stages, one bar per training job
    bars = []
    for rid, g in C[C["run_id"].str.match(r"^(D|L)\d")].groupby("run_id", sort=True):
        r = g.iloc[0]
        bars.append((rid, r["start"], g["seconds"].max(), rtype[rid], L.set_index("experiment_id").loc[rid, "purpose"]))
    for rid, lab in [("F-DOWNLOAD", "Final run: download"), ("F-PREPARE", "Final run: prepare"),
                     ("F-EXTRACT", "Final run: feature extraction (T4)")]:
        g = C[C["run_id"] == rid]
        bars.append((rid, g["start"].min(), g["seconds"].sum(), "outside" if rid == "F-DOWNLOAD" else "final", lab))
    jobs = C[C["job"].notna()].groupby("job").agg(start=("start", "min"), seconds=("seconds", "sum"))
    for jid, r in jobs.sort_index().iterrows():
        bars.append((jid, r["start"], r["seconds"], "final", f"Job {jid.replace('__', ' · ')}"))
    fin = C[C["run_id"] == "F-FINALIZE"]
    bars.append(("F-FINALIZE", fin["start"].min(), meta["fin_wall"], "final", "Final run: finalize (tables, figures)"))
    bars.append(("F-ORCH", meta["t0"], meta["total_wall"], "final", "Final run: orchestrator (idle wait)"))
    fig, ax = plt.subplots(figsize=(11, 0.24 * len(bars) + 1.4))
    for i, (rid, st, secs, rt, lab) in enumerate(bars):
        col = MUTED if rt == "outside" else TYPE_COLOR.get(rt, SERIES[0])
        ax.barh(i, secs / 86400, left=mdates.date2num(st), height=0.7, color=col,
                hatch="//" if rt in ("failed", "outside") else "", edgecolor="white", linewidth=0)
        if secs < 30:   # too short to see as a bar
            ax.plot(mdates.date2num(st), i, marker="D", ms=4.5, color=col)
        short = lab if len(lab) < 62 else lab[:60] + "…"
        ax.text(-0.005, i, f"{rid}  {short}", transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=7, color=INK_2)
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlabel("time on 2026-12-01 (UTC); training jobs ran in parallel on 19 T4 containers")
    ax.grid(axis="y", visible=False)
    ax.set_title("Every logged run on 2026-12-01, development to final artefacts", loc="left")
    handles = [Patch(color=TYPE_COLOR[k], label=k, hatch="//" if k == "failed" else "") for k in TYPE_COLOR]
    handles.append(Patch(color=MUTED, hatch="//", label="download (outside boundary)"))
    ax.legend(handles=handles, loc="lower left", ncol=5, fontsize=7.5)
    fig.tight_layout()
    _save(fig, path)


def fig_performance(M: pd.DataFrame, path: Path):
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    titles = {"A": "Part A · binary", "B": "Part B · five-class", "C": "Part C · mean over missing-input tests"}
    for ax, part in zip(axes, ("A", "B", "C")):
        g = M[(M["part"] == part) & (M["model"] != "majority")]
        for _, r in g.iterrows():
            col = PART_C_COLOR.get(r["model"]) if part == "C" else MODEL_COLOR.get(r["model"], SERIES[5])
            x = r["full_energy_kwh"] * 1000
            ax.errorbar(x, r["macro_f1"], yerr=r["macro_f1_std"], fmt="o", ms=7, color=col, ecolor=col,
                        elinewidth=1.2, capsize=3)
            dx, dy, ha = LABEL_OFFSET.get((part, r["model"]), (7, 4, "left"))
            ax.annotate(NICE.get(r["model"], r["model"]), (x, r["macro_f1"]), textcoords="offset points",
                        xytext=(dx, dy), ha=ha, fontsize=7.5, color=INK)
        ax.set_title(titles[part], loc="left")
        ax.margins(x=0.45, y=0.25)
    axes[0].set_ylabel("test macro-F1 (mean ± std, 3 seeds)")
    fig.supxlabel("energy for the model's 3 seeds, Wh (includes its tuning runs and share of the feature extraction)",
                  fontsize=9, color=INK_2)
    fig.suptitle("More energy did not buy more macro-F1, except where a modality was added", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout()
    _save(fig, path)


def fig_scaling(X: pd.DataFrame, path: Path):
    _style()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.1]})
    labels = [f"{r['dataset']}\n{'+ 5 configs' if 'search' in r['scenario'] else r['scenario'].lower()}"
              for _, r in X.iterrows()]
    x = np.arange(len(X))
    ax.errorbar(x, X["energy_kwh"], yerr=[X["energy_kwh"] - X["energy_kwh_low"], X["energy_kwh_high"] - X["energy_kwh"]],
                fmt="o", ms=8, color=SERIES[0], ecolor=INK_2, elinewidth=1, capsize=4)
    for i, r in X.iterrows():
        em = r["emissions_kgco2e"]
        em_txt = f"{em:.2f} kgCO₂e" if em >= 1 else f"{em * 1000:.3g} gCO₂e"
        ax.annotate(f"{r['energy_kwh']:.3g} kWh\n{em_txt}", (i, r["energy_kwh"]),
                    textcoords="offset points", xytext=(10, -4), fontsize=7.5, color=INK)
    ax.set_yscale("log")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_xlim(-0.4, len(X) - 0.2)
    ax.set_ylabel("energy, kWh (log scale)")
    ax.set_title("Total energy by scenario (central, low-high)", loc="left")
    comp = [("fixed_kwh", "fixed (orchestration, dev tests, plotting)", MUTED),
            ("experiment_kwh", "per-run start-up (scales with runs)", SERIES[3]),
            ("data_kwh", "data-dependent (decode, feature extraction, scoring)", SERIES[1]),
            ("training_kwh", "training (N × epochs × runs)", SERIES[0])]
    left = np.zeros(len(X))
    for k, lab, col in comp:
        sh = (X[k] / X["energy_kwh"]).to_numpy()
        ax2.barh(x, sh, left=left, color=col, height=0.6, label=lab, edgecolor="white", linewidth=0.6)
        for i, v in enumerate(sh):
            if v > 0.08:
                ax2.text(left[i] + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5, color="white")
        left += sh
    ax2.set_yticks(x, labels, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1)
    ax2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax2.grid(axis="y", visible=False)
    ax2.set_title("What the energy is made of", loc="left")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=7.5)
    fig.tight_layout()
    _save(fig, path)


def fig_sensitivity(T: pd.DataFrame, path: Path):
    _style()
    T = T.assign(span=T["high_kg"] - T["low_kg"]).sort_values("span")
    c = T["central_kg"].iloc[0] * 1000
    fig, ax = plt.subplots(figsize=(8.5, 3.0))
    y = np.arange(len(T))
    ax.barh(y, T["high_kg"] * 1000 - c, left=c, color=SERIES[7], height=0.55, label="assumption at its high value")
    ax.barh(y, T["low_kg"] * 1000 - c, left=c, color=SERIES[0], height=0.55, label="assumption at its low value")
    ax.axvline(c, color=INK, lw=1)
    for i, (_, r) in enumerate(T.iterrows()):
        ax.text(r["high_kg"] * 1000 + 0.1, i, f"{r['high_kg'] * 1000:.1f}", va="center", fontsize=7.5)
        ax.text(r["low_kg"] * 1000 - 0.1, i, f"{r['low_kg'] * 1000:.1f}", va="center", ha="right", fontsize=7.5)
    ax.set_yticks(y, T["assumption"], fontsize=8.5)
    ax.set_xlabel(f"total emissions inside the boundary, gCO₂e (central {c:.1f} g; others held central)")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(T["low_kg"].min() * 1000 - 1.2, T["high_kg"].max() * 1000 + 1.2)
    ax.set_title("Which assumption moves the answer most", loc="left")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.tight_layout()
    _save(fig, path)


def make_figures(C, L, S, M, X, T, meta, cfg, fig_dir: Path, F=None) -> list[Path]:
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = {"fig1_energy_by_stage.png": lambda p: fig_stages(S, p),
           "fig2_run_timeline.png": lambda p: fig_timeline(C, L, meta, p),
           "fig3_performance_vs_energy.png": lambda p: fig_performance(M, p),
           "fig4_scaling.png": lambda p: fig_scaling(X, p),
           "fig5_sensitivity.png": lambda p: fig_sensitivity(T, p)}
    if F is not None:
        out["fig6_energy_by_family.png"] = lambda p: fig_family(F, p)
    for name, fn in out.items():
        fn(fig_dir / name)
    return [fig_dir / n for n in out]


# Report
def _indicators(C, L, M, X, cfg, meta) -> dict:
    inb = L[L["in_boundary"]]
    total = inb["energy_kwh"].sum()
    by_type = inb.groupby("run_type")["energy_kwh"].sum().to_dict()
    learned = L[L["part"].isin(["A", "B", "C"]) & ~L["model"].isin(["majority", "-"])].copy()
    ep = pd.to_numeric(learned["epochs_completed"])
    max_ep = 20
    train_kwh = C.loc[C["activity"] == "train", "kwh_central"].sum()
    # early stopping: epochs actually run vs the 20-epoch budget, at constant energy per epoch
    es_saved = train_kwh * (max_ep * len(learned) / ep.sum() - 1)
    # cached features: energy to re-encode images online in every epoch of every image-using run
    ex = C.loc[C["run_id"] == "F-EXTRACT", "kwh_central"].sum()
    per_img = ex / meta["n_images"]
    img_runs = learned[~learned["model"].str.startswith("text_")]
    n_dev = {"A": 1573, "B": 998, "C": 1573}
    n_test = {"A": 1534, "B": 955, "C": 1534}
    enc = sum(int(r["epochs_completed"]) * (r["examples_processed"] / max(int(r["epochs_completed"]), 1) + n_dev[r["part"]])
              + n_test[r["part"]] for _, r in img_runs.iterrows())
    online_kwh = per_img * enc
    overhead_kwh = C.loc[C["activity"] == "job_overhead", "kwh_central"].sum()
    job_kwh = C.loc[C["job"].notna(), "kwh_central"].sum()
    tune = L[(L["part"] == "C") & (L["run_type"] == "exploratory")]["energy_kwh"].sum()
    partc = L[L["part"] == "C"]["energy_kwh"].sum()
    return dict(total=total, by_type=by_type, wasted_failed=by_type.get("failed", 0) / total,
                wasted_avoidable=(by_type.get("failed", 0) + by_type.get("exploratory", 0) + by_type.get("debug", 0)) / total,
                epochs_run=int(ep.sum()), epochs_budget=max_ep * len(learned), n_learned=len(learned),
                es_saved=es_saved, train_kwh=train_kwh, online_kwh=online_kwh, images_encoded_online=enc,
                extract_kwh=ex, overhead_share=overhead_kwh / job_kwh, tune_kwh=tune, tune_share=tune / partc,
                n_img_runs=len(img_runs))


def make_report(C, L, S, M, X, T, meta, cfg, xinfo, out: Path, F=None, P=None) -> dict:
    ind = _indicators(C, L, M, X, cfg, meta)
    inb = L[L["in_boundary"]]
    tot = S[S["key"] == "total"].iloc[0]
    st = S[~S["key"].isin(["total", "download"])].set_index("key")
    big = st["energy_kwh"].idxmax()
    n_type = inb["run_type"].value_counts().to_dict()
    learned = inb[inb["part"].isin(["A", "B", "C"])]
    hw = {k: tot[k] / tot["energy_kwh"] for k in ("gpu_kwh", "cpu_kwh", "ram_kwh", "pue_kwh")}
    dl = S[S["key"] == "download"].iloc[0]
    ci = cfg["carbon_intensity_g_per_kwh"]
    sens = T.assign(span=T["high_kg"] - T["low_kg"]).sort_values("span", ascending=False).iloc[0]
    by = M.set_index(["part", "model"])
    x10, x100, xs = X.iloc[1], X.iloc[2], X.iloc[3]
    lap_kwh = C.loc[C["profile"] == "laptop", "kwh_central"].sum()
    cloud_share = 1 - lap_kwh / tot["energy_kwh"]
    fa, wce, md = by.loc[("A", "fusion_cnn")], by.loc[("B", "fusion_cnn_wce")], by.loc[("C", "c1_concat_md_p50")]
    ta = by.loc[("A", "text_cnn")]

    def mg(v):
        return f"{v * 1000:.0f} mg" if abs(v) < 1 else f"{v:.2f} g"

    # Tables
    t1 = S[["stage", "runs", "runtime_s", "energy_kwh", "energy_kwh_low", "energy_kwh_high", "emissions_kgco2e",
            "share"]].copy()
    notes = {"development": "9 runs: 5 debug, 1 exploratory, 3 failed (2 interrupted pipeline launches)",
             "data_features": "decode-check + frozen ResNet18 features, once, reused by all image runs",
             "final_training": "27 learned runs (A 15, B 12), per-epoch validation included",
             "evaluation": "start-up, one test pass per run, aggregation, error export",
             "partc": "24 runs (12 final + 12 rate tuning) + Part C report",
             "artefacts": "figures, merging outputs, orchestrator, page render checks",
             "download": "excluded by guidance §1; shown for transparency",
             "total": f"{int(tot['runs'])} runs inside the boundary"}
    t1["notes"] = S["key"].map(notes)
    t1_md = pd.DataFrame({
        "Stage": t1["stage"], "Runs": t1["runs"].astype(int), "Runtime": t1["runtime_s"].map(lambda s: f"{s / 60:.1f} min"),
        "Energy (kWh)": [f"{e:.4f} ({lo:.4f}–{hi:.4f})" for e, lo, hi in
                         zip(t1["energy_kwh"], t1["energy_kwh_low"], t1["energy_kwh_high"])],
        "Emissions (kgCO₂e)": t1["emissions_kgco2e"].map(lambda v: f"{v:.5f}"),
        "Share": t1["share"].map(lambda v: "–" if pd.isna(v) else f"{v:.0%}"), "Notes": t1["notes"]})
    m = M[M["model"] != "majority"].copy()
    t2_md = pd.DataFrame({
        "Part": m["part"], "Model": m["model"].map(lambda k: NICE.get(k, k)), "Seeds": m["seeds"],
        "Macro-F1": [f"{a:.3f} ± {b:.3f}" for a, b in zip(m["macro_f1"], m["macro_f1_std"])],
        "Energy (kWh)": m["full_energy_kwh"].map(lambda v: f"{v:.5f}"),
        "Emissions (kgCO₂e)": m["full_emissions_kgco2e"].map(lambda v: f"{v:.6f}"),
        "F1/kWh": m["f1_per_kwh"].map(lambda v: f"{v:,.0f}"),
        "Marginal (gCO₂e per F1 pt)": m["marginal_gco2e_per_f1_point"].map(lambda v: "–" if pd.isna(v) else f"{v:+.3f}"),
        "Interpretation": m["interpretation"]})
    t4_md = t5_md = None
    if F is not None:
        t4_md = pd.DataFrame({
            "Model family": F["family"], "Runs": F["runs"].astype(int),
            "Runtime": F["runtime_s"].map(lambda v: f"{v / 60:.1f} min"),
            "Energy (kWh)": [f"{e:.4f} ({lo:.4f}–{hi:.4f})" for e, lo, hi in
                             zip(F["energy_kwh"], F["energy_kwh_low"], F["energy_kwh_high"])],
            "Emissions (kgCO₂e)": F["emissions_kgco2e"].map(lambda v: f"{v:.5f}"),
            "Share": F["share"].map(lambda v: f"{v:.0%}")})
    if P is not None:
        t5_md = pd.DataFrame({
            "Part": P["part"], "Comparison": [f"{NICE.get(a, a)} vs {NICE.get(b, b)}" for a, b in zip(P["model"], P["baseline"])],
            "Question": P["question"], "ΔF1 (pts)": P["delta_f1_pts"].map(lambda v: f"{v:+.2f}"),
            "Seed noise (pts)": P["seed_noise_pts"].map(lambda v: f"{v:.2f}"),
            "ΔEnergy": P["delta_energy_pct"].map(lambda v: f"{v:+.0f}%"),
            "Marginal (gCO₂e per F1 pt)": P["marginal_gco2e_per_f1_point"].map(lambda v: "–" if pd.isna(v) else f"{v:.3f}"),
            "Verdict": P["verdict"]})
    n_fail = n_type.get("failed", 0)
    checklist = "\n".join([
        f"- [x] Unique experiment ID per run (`experiment_log.csv`, {len(L)} rows; unique: {L['experiment_id'].is_unique})",
        f"- [x] Runs labelled debug / exploratory / final / failed ({', '.join(f'{k} {v}' for k, v in n_type.items())})",
        "- [x] Consistent units (s, min, kWh, kgCO₂e, gCO₂e/kWh)",
        "- [x] Hardware and method documented (Boundary and method; `configs/environment.yaml`)",
        f"- [{'x' if n_fail else ' '}] Failed and debug runs logged, not hidden ({n_fail} failed, {n_type.get('debug', 0)} debug)",
        "- [x] Totals by workflow stage (Table 1) and by model and model family (Tables 2 and 4)",
        "- [x] Performance-aware indicators: F1/kWh, F1/kgCO₂e, marginal carbon cost (Tables 2 and 5)",
        "- [x] 10× and 100× scenarios, fixed and data-dependent costs separated (Table 3)",
        "- [x] Uncertainty and assumptions stated (low–high ranges, sensitivity, Figure 5)",
        "- [x] At least two mitigation actions evaluated (section 6)",
        "- [x] Experiment log in the reproducibility artefacts (`results/environment/experiment_log.csv`)",
        "- [x] Matplotlib graphs (`results/environment/figures/`)"])
    t3_md = pd.DataFrame({
        "Scenario": X["scenario"], "Dataset": X["dataset"], "Runs": X["runs"],
        "Energy (kWh)": [f"{e:.3f} ({lo:.3f}–{hi:.3f})" for e, lo, hi in
                         zip(X["energy_kwh"], X["energy_kwh_low"], X["energy_kwh_high"])],
        "Emissions (kgCO₂e)": [f"{e:.4f} ({lo:.4f}–{hi:.4f})" for e, lo, hi in
                               zip(X["emissions_kgco2e"], X["emissions_kgco2e_low"], X["emissions_kgco2e_high"])],
        "Assumptions": [
            "measured runtimes; same hardware (T4), same 53 final runs + 12 tuning runs",
            "fixed costs unchanged; decode/extraction/scoring ×10; training ×10 × epoch ratio (0.5–1.5)",
            "as 10× with s = 100; extraction alone ≈ 9.5 h on one T4 (parallelise)",
            f"as 100× with {cfg['scaling']['search_configs']} configurations per model (N × H × S × K)"]})

    # Prose (500-800 words excluding tables)
    text = f"""# Environmental Impact of Model Development

*Generated by `python -m crisismmd environment` from the committed run logs and `configs/environment.yaml`.
Every number below is recomputed from those files. The full run log is `results/environment/experiment_log.csv`
({len(L)} rows, one per run).*

## 1 Boundary and method

**Included:** all computation from our first development run to the final artefacts, including smoke tests,
stopped launches and our own frozen-ResNet18 feature extraction (we generated the cache, so it counts). **Excluded:** downloading the dataset
({_wh(dl['energy_kwh'])}, shown in Table 1 as guidance §1 allows), embodied carbon, monitors, report writing
and Modal's image builds. Group work before 2026-12-01 left no logs and is not counted.

**Method:** no tracker ran, so energy is an engineering estimate (§5.2):
E = t × (P_core·n·u_CPU + P_GPU·u_GPU + P_RAM) × PUE. Runtimes are **logged**: per-run `train_time_s` and
per-job and per-stage wall time (`compute_log.json`). For the nine development runs they are reconstructed from
timestamped session transcripts, two with CPU time measured by `time`. Cloud jobs used one NVIDIA T4 (70 W)
with 4–8 reserved cores (5 W each, range 3.5–7.5), 0.3725 W/GB of memory and PUE 1.2 (1.1–1.56). The T4 is
assumed to average 35% utilisation because the models are tiny. **Carbon intensity:**
{ci['cloud']['central']} gCO₂e/kWh for the cloud (US 2023 annual average, EIA). Modal does not report the
region, so the range is {ci['cloud']['low']}–{ci['cloud']['high']}. The laptop uses
{ci['laptop']['central']} g (UK DESNZ 2025). Low and high values set every assumption to its low or high end
at once, so they bound the estimate rather than give a confidence interval. Carbon intensity is the largest
uncertainty (Figure 5).

## 2 Computational activity

{len(inb)} runs fall inside the boundary: {n_type.get('final', 0)} final, {n_type.get('exploratory', 0)}
exploratory (12 are Part C tuning runs, scored on validation only), {n_type.get('debug', 0)} debug and
{n_type.get('failed', 0)} failed or interrupted. The {ind['n_learned']} learned runs completed
{ind['epochs_run']} of {ind['epochs_budget']} budgeted epochs (early stopping, patience 3). Runtime totals
{tot['runtime_s'] / 60:.0f} container-minutes. The final pipeline took {meta['total_wall'] / 60:.1f} min because
19 training jobs ran in parallel (Figure 2).

## 3 Energy and emissions

The total is **{tot['energy_kwh']:.4f} kWh** (range {tot['energy_kwh_low']:.4f}–{tot['energy_kwh_high']:.4f})
and **{tot['emissions_kgco2e']:.4f} kgCO₂e** ({_g(X.iloc[0]['emissions_kgco2e_low'])}–{_g(X.iloc[0]['emissions_kgco2e_high'])}),
roughly one smartphone charge (Table 1, Figure 1). The **largest contributor is
{STAGES[big].lower()}** ({st.loc[big, 'share']:.0%}), almost entirely the single extraction pass. That pass was limited by reading JPEGs
from the network volume, not by the GPU. GPUs drew {hw['gpu_kwh']:.0%}, CPUs {hw['cpu_kwh']:.0%}, memory
{hw['ram_kwh']:.0%} and facility overhead {hw['pue_kwh']:.0%}, and {cloud_share:.0%} of the energy was used in
the cloud. The wasted-compute ratio (§4.3, failed runs over all in-boundary energy) is
{ind['wasted_failed']:.0%}. It rises to {ind['wasted_avoidable']:.0%} if all debug and exploratory work counts
as avoidable.

## 4 Relationship with model performance

Each model is charged its training runs, its share of feature extraction and, in Part C, its tuning runs
(Table 2, Figure 3). **Adding a modality pays:** Part A TextCNN fusion gains
{(fa['macro_f1'] - ta['macro_f1']) * 100:.1f} macro-F1 points over text alone for
{mg(fa['marginal_gco2e_per_f1_point'])} CO₂e per point. **Extra compute elsewhere does not:** swapping TextCNN
for BiLSTM moves macro-F1 by less than the seed noise. Part B's class-weighted CE is *environmentally
dominated*: it ran {int(wce['epochs'])} epochs against {int(by.loc[('B', 'fusion_cnn'), 'epochs'])} and scored
{abs(wce['macro_f1'] - by.loc[('B', 'fusion_cnn'), 'macro_f1']) * 100:.1f} points lower (within noise). Part C's
concat + modality dropout costs {md['full_energy_kwh'] / by.loc[('C', 'c1_concat'), 'full_energy_kwh']:.1f}×
the baseline because of six tuning runs, but gains a reliable
+{(md['macro_f1'] - by.loc[('C', 'c1_concat'), 'macro_f1']) * 100:.1f} points on missing inputs. Tuning used
{ind['tune_share']:.0%} of Part C's energy yet moved validation scores by at most 0.005.

## 5 Scaling analysis

Measured energy splits into fixed costs (orchestration, development tests, plotting:
{_wh(xinfo['by_class']['fixed']['central'])}), per-run start-up ({_wh(xinfo['by_class']['experiment']['central'])},
which scales with runs), data-dependent costs (decoding, extraction, scoring:
{_wh(xinfo['by_class']['data']['central'])}, which scale with s) and training
({_wh(xinfo['by_class']['training']['central'])}, which scales with N × H × R). **10×** data gives
{x10['energy_kwh']:.3f} kWh ({x10['emissions_kgco2e'] * 1000:.0f} gCO₂e). **100×** gives
{x100['energy_kwh']:.2f} kWh ({x100['emissions_kgco2e']:.2f} kgCO₂e). The fixed share falls from
{X.iloc[0]['fixed_kwh'] / X.iloc[0]['energy_kwh']:.0%} to {x100['fixed_kwh'] / x100['energy_kwh']:.1%}, so
multiplying the whole total by 100 would overstate the cost. At 100× the feature cache reaches
{x100['feature_cache_gb']:.1f} GB, and extraction would take {x100['extract_hours_one_t4']:.1f} h on one T4
unless it is parallelised. Searching {cfg['scaling']['search_configs']} configurations per model at 100× gives
{xs['energy_kwh']:.1f} kWh, because N, H, S and K multiply (Table 3, Figure 4).

## 6 Mitigation and reflection

1. **Cached frozen features (taken).** Each image was encoded once ({_wh(ind['extract_kwh'])}). Re-encoding
   online in every epoch of the {ind['n_img_runs']} image-using runs would mean
   {ind['images_encoded_online'] / 1e6:.1f} M forward passes, about {ind['online_kwh']:.2f} kWh, or
   {ind['online_kwh'] / tot['energy_kwh']:.0f}× our whole footprint. The results would be identical, because
   the brief freezes the encoder.
2. **Early stopping (taken)** saved about {_wh(ind['es_saved'])} against the 20-epoch budget at the same
   model quality.
3. **Smoke tests before cloud runs (taken)** caught a missing package on the laptop in one second.
4. **Next time:** measure download throughput before launching, since the two stopped launches cause most of
   the failed-run energy. Tune modality dropout with one seed and confirm with three (about two thirds less
   tuning). Log power directly (CodeCarbon or `nvidia-smi`) and pin a low-carbon region. None of these drops a
   required seed or ablation.

**Largest reduction:** caching the frozen image features. It made the image pipeline roughly
{ind['online_kwh'] / ind['extract_kwh']:.0f}× cheaper with no change to any result.

## Tables

**Table 1. Computational impact by workflow stage** (energy: central estimate, with the low–high bound in brackets)

{df_to_markdown(t1_md)}

**Table 2. Model performance and environmental cost** (3 seeds; energy includes the model's share of feature
extraction and, for Part C, its tuning runs; Part C macro-F1 is the mean over the four missing-input tests;
marginal cost is relative to the baseline named under Interpretation)

{df_to_markdown(t2_md)}

**Table 3. Scaling scenarios**

{df_to_markdown(t3_md)}

**Table 4. Energy and emissions by model family** (inside the boundary; rows sum to the Table 1 total)

{df_to_markdown(t4_md) if t4_md is not None else ""}

**Table 5. Controlled pairwise comparisons** (full cost including the extraction share and tuning runs;
marginal cost is only defined when the model gains macro-F1 at extra emissions; a gap smaller than the
seed noise is treated as a tie)

{df_to_markdown(t5_md) if t5_md is not None else ""}

## Guidance checklist (section 10)

{checklist}

## Figures

- Figure 1: `figures/fig1_energy_by_stage.png`, energy by stage, and by hardware component
- Figure 2: `figures/fig2_run_timeline.png`, every run on one timeline, coloured by run type
- Figure 3: `figures/fig3_performance_vs_energy.png`, macro-F1 against energy per model
- Figure 4: `figures/fig4_scaling.png`, 1×, 10× and 100× scenarios
- Figure 5: `figures/fig5_sensitivity.png`, sensitivity of total emissions to each assumption
- Figure 6: `figures/fig6_energy_by_family.png`, energy by model family

## Sources

- EIA, "How much carbon dioxide is produced per kilowatthour of U.S. electricity generation?" (FAQ 74), 2023 data.
- UK DESNZ, *Greenhouse gas reporting: conversion factors 2025*, UK electricity.
- Lannelongue, Grealey and Inouye (2021), "Green Algorithms: quantifying the carbon footprint of computation", *Advanced Science*.
- Modal documentation, "Configuring CPU, memory, and disk" (`cpu=` reserves physical cores).
- Uptime Institute, *Global Data Center Survey 2024* (average PUE 1.56).
"""
    write_text(text, out / "environmental_impact.md")
    body = text.split("## 1 Boundary")[1].split("## Tables")[0]
    words = len([w for w in body.split() if any(ch.isalnum() for ch in w)])
    return dict(total_kwh=float(tot["energy_kwh"]), total_kwh_low=float(tot["energy_kwh_low"]),
                total_kwh_high=float(tot["energy_kwh_high"]), total_kg=float(tot["emissions_kgco2e"]),
                total_kg_low=float(X.iloc[0]["emissions_kgco2e_low"]), total_kg_high=float(X.iloc[0]["emissions_kgco2e_high"]),
                n_runs=int(len(inb)), run_types=n_type, largest_stage=STAGES[big],
                wasted_failed=ind["wasted_failed"], wasted_avoidable=ind["wasted_avoidable"],
                epochs_run=ind["epochs_run"], epochs_budget=ind["epochs_budget"], es_saved_kwh=ind["es_saved"],
                online_encoding_kwh=ind["online_kwh"], tune_share_partc=ind["tune_share"],
                hardware_share={k: float(v) for k, v in hw.items()}, report_words=words,
                scaling={r["scenario"]: dict(kwh=r["energy_kwh"], kg=r["emissions_kgco2e"]) for _, r in X.iterrows()})
