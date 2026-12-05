"""`python -m crisismmd energy`: experiment log, report tables, scaling and sensitivity (guidance sections 3-8).

Writes to ``results/energy/``:
  experiment_log.csv         one row per run, every compulsory field of guidance section 3
  segments.csv               the time segments behind the log (stage, phase, hardware, scaling class)
  stage_summary.{csv,md}     Table 1: impact by workflow stage
  family_summary.{csv,md}    impact by model family
  model_summary.{csv,md}     Table 2: model performance and environmental cost
  comparisons.{csv,md}       marginal carbon cost of each controlled comparison
  scaling.{csv,md}           1x / 10x / 100x (and search) scenarios, split by scaling class
  sensitivity.{csv,md}       one-at-a-time effect of each uncertain input on the totals
  indicators.json            totals, wasted-compute ratio, run counts, assumptions
  energy_report.md           everything above in one report-ready file
  figures/*.png              matplotlib figures for the report section
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from crisismmd.config import CONFIG_DIR, load_config
from crisismmd.energy.estimate import PARAMS, SCALING, SCENARIOS, Estimator, build_segments, sig
from crisismmd.io_utils import df_to_markdown, write_csv, write_json, write_text

log = logging.getLogger("crisismmd")
TRAINING_STAGES = ("development", "final_training", "evaluation", "partc")
PARAM_LABEL = {"cpu_w": "CPU power per core", "cpu_u": "CPU utilisation", "gpu_u": "GPU utilisation",
               "pue": "PUE", "carbon": "grid carbon intensity"}


def load_energy_config(profile=None, overrides=None) -> dict:
    return load_config(CONFIG_DIR / "energy.yaml", profile, overrides)


def rng(c: float, lo: float, hi: float) -> str:
    return f"{sig(c)} ({sig(lo)}–{sig(hi)})"


def _sum(df: pd.DataFrame) -> dict:
    return {k: float(df[k].sum()) for k in df.columns if k.startswith(("kwh_", "kg_"))} | {"seconds": float(df["seconds"].sum())}


# ----------------------------------------------------------------------------- tables
def experiment_log(seg: pd.DataFrame, meta: pd.DataFrame, est: Estimator, ecfg: dict) -> pd.DataFrame:
    e = seg.groupby("experiment_id")[[c for c in seg.columns if c.startswith(("kwh_", "kg_"))] + ["seconds"]].sum()
    hw = seg.groupby("experiment_id")["hardware"].first()
    e["energy_train_kwh"] = seg[seg["phase"] == "train"].groupby("experiment_id")["kwh_central"].sum()
    df = meta.merge(e, left_on="experiment_id", right_index=True, how="left").fillna({"seconds": 0.0})
    for c in [c for c in df.columns if c.startswith(("kwh_", "kg_", "energy_train"))]:
        df[c] = df[c].fillna(0.0)
    df["hardware"] = df["experiment_id"].map(hw)
    df["execution_device"] = df["hardware"].map(lambda h: ecfg["hardware"][h]["description"] if h in ecfg["hardware"] else "")
    loc = df["hardware"].map(lambda h: ecfg["locations"][ecfg["hardware"][h]["location"]] if h in ecfg["hardware"] else {})
    ix = SCENARIOS["central"]
    df["carbon_g_per_kwh"] = df["hardware"].map(lambda h: est.carbon(h, ix) if h in ecfg["hardware"] else np.nan)
    df["carbon_basis"] = loc.map(lambda d: d.get("carbon_basis", ""))
    df["carbon_source"] = loc.map(lambda d: d.get("carbon_source", ""))
    df["pue"] = df["hardware"].map(lambda h: est.pue(h, ix) if h in ecfg["hardware"] else np.nan)
    df["measurement"] = ecfg["measurement"]["method"]
    df = df.rename(columns={"seconds": "runtime_s", "kwh_central": "energy_kwh", "kwh_low": "energy_kwh_low",
                            "kwh_high": "energy_kwh_high", "kg_central": "emissions_kg", "kg_low": "emissions_kg_low",
                            "kg_high": "emissions_kg_high"})
    df["runtime_min"] = df["runtime_s"] / 60
    cols = ["experiment_id", "part", "task", "run_type", "stage", "purpose", "model", "variant", "family",
            "architecture", "seed", "n_train", "dataset_fraction", "epochs_completed", "stopping_point",
            "batch_size", "hardware", "execution_device", "runtime_s", "runtime_min", "train_s", "overhead_s",
            "energy_kwh", "energy_kwh_low", "energy_kwh_high", "energy_train_kwh", "pue", "carbon_g_per_kwh", "carbon_basis",
            "carbon_source", "emissions_kg", "emissions_kg_low", "emissions_kg_high", "val_macro_f1",
            "test_macro_f1", "status", "cache_used", "rerun_reason", "measurement", "notes", "task_id"]
    return df[cols]


def stage_summary(seg: pd.DataFrame, ecfg: dict) -> pd.DataFrame:
    total = seg["kwh_central"].sum()
    rows = []
    for key, label in ecfg["stages"].items():
        g = seg[seg["stage"] == key]
        if g.empty:
            continue
        s = _sum(g)
        rows.append({"stage": key, "label": label, "runs": g["experiment_id"].nunique(),
                     "runtime_min": s["seconds"] / 60, **s, "share": s["kwh_central"] / total if total else 0.0})
    df = pd.DataFrame(rows)
    tot = _sum(seg)
    df.loc[len(df)] = {"stage": "total", "label": "Total", "runs": seg["experiment_id"].nunique(),
                       "runtime_min": tot["seconds"] / 60, **tot, "share": 1.0}
    return df


def family_summary(log_df: pd.DataFrame) -> pd.DataFrame:
    g = log_df.groupby(["family"], sort=False)
    df = g.agg(runs=("experiment_id", "count"), runtime_min=("runtime_min", "sum"),
               energy_kwh=("energy_kwh", "sum"), energy_kwh_low=("energy_kwh_low", "sum"),
               energy_kwh_high=("energy_kwh_high", "sum"), emissions_kg=("emissions_kg", "sum"),
               emissions_kg_low=("emissions_kg_low", "sum"), emissions_kg_high=("emissions_kg_high", "sum")).reset_index()
    df["share"] = df["energy_kwh"] / df["energy_kwh"].sum()
    return df.sort_values("energy_kwh", ascending=False)


def model_summary(log_df: pd.DataFrame, tol: float) -> pd.DataFrame:
    """Table 2: final runs of each model (energy summed over its seeds) plus Part C tuning cost."""
    runs = log_df[log_df["task_id"].isin(["taskA", "taskB", "taskC"])]
    rows = []
    for (task, model), g in runs.groupby(["task_id", "model"], sort=False):
        fin = g[g["run_type"] == "final"]
        expl = g[g["run_type"] == "exploratory"]
        f1 = fin["test_macro_f1"].astype(float)
        e, kg = fin["energy_kwh"].sum(), fin["emissions_kg"].sum()
        rows.append({
            "task": task, "model": model, "variant": fin["variant"].iloc[0] if len(fin) else "",
            "family": g["family"].iloc[0], "seeds": int((fin["seed"] != "").sum()) or len(fin),
            "test_macro_f1_mean": f1.mean(), "test_macro_f1_std": f1.std(ddof=1) if len(f1) > 1 else np.nan,
            "runtime_min": fin["runtime_min"].sum(), "epochs_total": pd.to_numeric(fin["epochs_completed"]).sum(),
            "energy_kwh": e, "energy_kwh_low": fin["energy_kwh_low"].sum(), "energy_kwh_high": fin["energy_kwh_high"].sum(),
            "emissions_kg": kg, "emissions_kg_low": fin["emissions_kg_low"].sum(),
            "emissions_kg_high": fin["emissions_kg_high"].sum(),
            "f1_per_kwh": f1.mean() / e if e else np.nan, "f1_per_kg": f1.mean() / kg if kg else np.nan,
            "energy_train_kwh": fin["energy_train_kwh"].sum(),
            "tuning_runs": len(expl), "tuning_energy_kwh": expl["energy_kwh"].sum(),
            "tuning_emissions_kg": expl["emissions_kg"].sum(),
        })
    df = pd.DataFrame(rows)
    df["interpretation"] = [_interpret(df, r, tol) for _, r in df.iterrows()]
    return df


def _interpret(df: pd.DataFrame, r, tol: float) -> str:
    if r["model"] == "majority":
        return "no learning; near-zero cost, so F1/kWh is not meaningful"
    peers = df[(df["task"] == r["task"]) & (df["model"] != "majority") & (df["model"] != r["model"])]
    # Dominated: a peer is clearly cheaper (beyond timing noise) and at least as accurate.
    dom = peers[(peers["energy_kwh"] < (1 - tol) * r["energy_kwh"]) & (peers["test_macro_f1_mean"] >= r["test_macro_f1_mean"])]
    best = r["test_macro_f1_mean"] >= df[df["task"] == r["task"]]["test_macro_f1_mean"].max()
    parts = ["highest macro-F1 in task" if best else ""]
    if len(dom):
        parts.append("environmentally dominated by " + ", ".join(dom["model"]) +
                     f" (over {tol:.0%} cheaper and at least as accurate)")
    else:
        parts.append("not dominated")
    if r["tuning_runs"]:
        parts.append(f"+{int(r['tuning_runs'])} rate-tuning runs ({sig(r['tuning_energy_kwh'])} kWh) to choose p")
    return "; ".join(p for p in parts if p)


def comparisons(models: pd.DataFrame, ecfg: dict) -> pd.DataFrame:
    tol = float(ecfg["energy_tie_tolerance"])
    idx = models.set_index(["task", "model"])
    rows = []
    for c in ecfg.get("comparisons", []):
        key_m, key_b = (c["task"], c["model"]), (c["task"], c["baseline"])
        if key_m not in idx.index or key_b not in idx.index:
            continue
        m, b = idx.loc[key_m], idx.loc[key_b]
        d_f1 = m["test_macro_f1_mean"] - b["test_macro_f1_mean"]
        d_kg = m["emissions_kg"] - b["emissions_kg"]
        d_kwh = m["energy_kwh"] - b["energy_kwh"]
        noise = max(np.nan_to_num(m["test_macro_f1_std"]), np.nan_to_num(b["test_macro_f1_std"]))
        same_cost = abs(d_kwh) <= tol * b["energy_kwh"]
        if same_cost:
            verdict = ("same cost within timing noise; " +
                       ("gains F1" if d_f1 > 0 else "no F1 gain"))
        elif d_f1 > 0 and d_kg <= 0:
            verdict = "better and no more costly"
        elif d_f1 <= 0 and d_kg > 0:
            verdict = "environmentally dominated (more emissions, no F1 gain)"
        elif d_f1 <= 0:
            verdict = "cheaper but no better"
        else:
            verdict = "costs more, gains F1"
        if abs(d_f1) < noise:
            verdict += "; F1 difference is within one seed std"
        rows.append({
            "task": c["task"], "model": c["model"], "baseline": c["baseline"], "question": c.get("question", ""),
            "delta_macro_f1_points": d_f1 * 100, "seed_std_points": noise * 100,
            "delta_energy_kwh": d_kwh, "delta_emissions_g": d_kg * 1000,
            "delta_energy_pct": d_kwh / b["energy_kwh"] * 100 if b["energy_kwh"] else np.nan,
            "marginal_g_per_f1_point": (d_kg * 1000) / (d_f1 * 100) if d_f1 > 0 and d_kg > 0 else np.nan,
            "verdict": verdict,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- scaling and sensitivity
def scaling(seg: pd.DataFrame, ecfg: dict, n_runs: int, n_seeds: int, rd: Path, ctx: dict) -> pd.DataFrame:
    sc = ecfg["scaling"]
    h, r = float(sc["epochs_ratio"]), float(sc["runs_ratio"])
    by = {k: seg[seg["scaling"] == k] for k in SCALING}
    gpu_hw = {k for k, v in ecfg["hardware"].items() if v["n_gpu"] > 0}
    storage = _storage_bytes(rd, ctx, ecfg)

    def scenario(name, s, runs_mult):
        mult = {"fixed": 1.0, "data": s, "data_runs": s * h * r * runs_mult, "runs": r * runs_mult}
        row = {"scenario": name, "dataset_factor": s, "runs": int(round(n_runs * r * runs_mult))}
        for scen in ("low", "central", "high"):
            row[f"kwh_{scen}"] = sum(by[k][f"kwh_{scen}"].sum() * m for k, m in mult.items())
            row[f"kg_{scen}"] = sum(by[k][f"kg_{scen}"].sum() * m for k, m in mult.items())
        for k, m in mult.items():
            row[f"kwh_{k}"] = by[k]["kwh_central"].sum() * m
        row["compute_hours"] = sum(by[k]["seconds"].sum() * m for k, m in mult.items()) / 3600
        row["gpu_hours"] = sum(by[k][by[k]["hardware"].isin(gpu_hw)]["seconds"].sum() * m for k, m in mult.items()) / 3600
        row["storage_gb"] = (storage["features"] + storage["predictions"]) * s / 1e9 + storage["checkpoints"] / 1e9
        return row

    rows = []
    for s in sc["factors"]:
        name = {1: "Measured"}.get(s, f"{s}x dataset")
        rows.append(scenario(name, float(s), 1.0))
    srch = sc.get("search")
    if srch:
        k = float(srch["configs"]) * float(srch["seeds"]) / n_seeds
        rows.append(scenario(f"{srch['factor']}x + search ({srch['configs']} configs x {srch['seeds']} seeds)",
                             float(srch["factor"]), k))
    df = pd.DataFrame(rows)
    df["assumptions"] = [
        "actual runs" if row["dataset_factor"] == 1 and "search" not in row["scenario"] else
        (f"same {n_runs} runs, same epochs (H ratio {h:g}), same hardware" if "search" not in row["scenario"] else
         f"runs x{srch['configs']} configs x{srch['seeds']}/{n_seeds} seeds on top of the data growth")
        for _, row in df.iterrows()]
    return df


def _storage_bytes(rd: Path, ctx: dict, ecfg: dict) -> dict:
    meta = rd / "data_prep" / "resnet18_imagenet1k_v1.meta.json"
    feats = 0.0
    if meta.exists():
        import json
        m = json.loads(meta.read_text())
        feats = m["n_images"] * m["feature_dim"] * float(ecfg["scaling"]["feature_bytes_per_value"])
    preds = sum(p.stat().st_size for d in ("predictions", "partC/predictions") for p in (rd / d).glob("*") if p.is_file()) \
        if rd.exists() else 0
    ckpt = sum(p.stat().st_size for p in (rd / "checkpoints").rglob("*") if p.is_file()) if (rd / "checkpoints").exists() else 0
    return {"features": feats, "predictions": float(preds), "checkpoints": float(ckpt)}


def sensitivity(seg: pd.DataFrame, est: Estimator) -> pd.DataFrame:
    base = est.totals(seg, SCENARIOS["central"])
    rows = []
    for p in PARAMS:
        lo = est.totals(seg, {**SCENARIOS["central"], p: 0})
        hi = est.totals(seg, {**SCENARIOS["central"], p: 2})
        rows.append({"parameter": p, "label": PARAM_LABEL[p], "kwh_central": base[0], "kwh_low": lo[0], "kwh_high": hi[0],
                     "kg_central": base[1], "kg_low": lo[1], "kg_high": hi[1]})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- markdown
def _md_stage(df: pd.DataFrame) -> str:
    t = pd.DataFrame({
        "Stage": df["label"], "Runs": df["runs"], "Runtime (min)": df["runtime_min"].map(lambda v: f"{v:.1f}"),
        "Energy (kWh)": [rng(c, lo, hi) for c, lo, hi in zip(df["kwh_central"], df["kwh_low"], df["kwh_high"])],
        "Emissions (kgCO₂e)": [rng(c, lo, hi) for c, lo, hi in zip(df["kg_central"], df["kg_low"], df["kg_high"])],
        "Share": df["share"].map(lambda v: f"{v:.1%}")})
    return df_to_markdown(t)


def _md_models(df: pd.DataFrame) -> str:
    t = pd.DataFrame({
        "Task": df["task"], "Model": df["model"], "Seeds": df["seeds"],
        "Macro-F1": [f"{m:.4f} ± {s:.4f}" if not np.isnan(s) else f"{m:.4f}" for m, s in
                     zip(df["test_macro_f1_mean"], df["test_macro_f1_std"])],
        "Energy (kWh)": [rng(c, lo, hi) for c, lo, hi in zip(df["energy_kwh"], df["energy_kwh_low"], df["energy_kwh_high"])],
        "Emissions (kgCO₂e)": [rng(c, lo, hi) for c, lo, hi in
                               zip(df["emissions_kg"], df["emissions_kg_low"], df["emissions_kg_high"])],
        "F1/kWh": df["f1_per_kwh"].map(lambda v: sig(v)), "F1/kgCO₂e": df["f1_per_kg"].map(lambda v: sig(v)),
        "Interpretation": df["interpretation"]})
    return df_to_markdown(t)


def _md_comp(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No comparisons configured or available._\n"
    t = pd.DataFrame({
        "Task": df["task"], "Model vs baseline": df["model"] + " vs " + df["baseline"], "Question": df["question"],
        "ΔF1 (points)": df["delta_macro_f1_points"].map(lambda v: f"{v:+.2f}"),
        "Seed std (points)": df["seed_std_points"].map(lambda v: f"{v:.2f}"),
        "ΔEnergy": df["delta_energy_pct"].map(lambda v: f"{v:+.0f}%"),
        "ΔEmissions (gCO₂e)": df["delta_emissions_g"].map(lambda v: f"{'+' if v >= 0 else '−'}{sig(abs(v))}"),
        "Marginal cost (gCO₂e per F1 point)": df["marginal_g_per_f1_point"].map(lambda v: sig(v) if not np.isnan(v) else "n/a"),
        "Verdict": df["verdict"]})
    return df_to_markdown(t)


def _md_scaling(df: pd.DataFrame) -> str:
    t = pd.DataFrame({
        "Scenario": df["scenario"], "Dataset": df["dataset_factor"].map(lambda v: f"{v:g}×"), "Runs": df["runs"],
        "Energy (kWh)": [rng(c, lo, hi) for c, lo, hi in zip(df["kwh_central"], df["kwh_low"], df["kwh_high"])],
        "Emissions (kgCO₂e)": [rng(c, lo, hi) for c, lo, hi in zip(df["kg_central"], df["kg_low"], df["kg_high"])],
        "of which fixed / data / data×runs / runs (kWh)": [
            " / ".join(sig(r[f"kwh_{k}"]) for k in SCALING) for _, r in df.iterrows()],
        "Compute h (GPU h)": [f"{c:.2f} ({g:.2f})" for c, g in zip(df["compute_hours"], df["gpu_hours"])],
        "Storage (GB)": df["storage_gb"].map(lambda v: sig(v)),
        "Assumptions": df["assumptions"]})
    return df_to_markdown(t)


def _md_sens(df: pd.DataFrame) -> str:
    t = pd.DataFrame({
        "Input (others central)": df["label"],
        "Energy low–high (kWh)": [f"{sig(a)}–{sig(b)}" for a, b in zip(df["kwh_low"], df["kwh_high"])],
        "Emissions low–high (kgCO₂e)": [f"{sig(a)}–{sig(b)}" for a, b in zip(df["kg_low"], df["kg_high"])]})
    return df_to_markdown(t)


def _assumption_lines(ecfg: dict, used_hw: set[str]) -> list[str]:
    out = [f"- Method: {ecfg['measurement']['method']}. Tracker: {ecfg['measurement']['tracker']}.",
           f"- RAM power: {ecfg['ram_w_per_gb']} W per GB."]
    for k in sorted(used_hw):
        h = ecfg["hardware"][k]
        cw = h["cpu_w_per_core"]
        out.append(f"- `{k}`: {h['description']}. GPU {h['gpu_w']} W x {h['n_gpu']}; CPU {cw} W x {h['n_cores']}; "
                   f"RAM {h['ram_gb']} GB; location `{h['location']}`.")
    for k, v in ecfg["utilisation"].items():
        out.append(f"- Utilisation `{k}`: GPU {v['gpu']}, CPU {v['cpu']} (low, central, high).")
    for k, v in ecfg["locations"].items():
        out.append(f"- Location `{k}`: PUE {v['pue']}; carbon intensity {v['carbon_g_per_kwh']} gCO₂e/kWh, "
                   f"{v['carbon_basis']}. Source: {v['carbon_source']}.")
    return out


def make_report(ecfg: dict, seg: pd.DataFrame, log_df: pd.DataFrame, stages: pd.DataFrame, fams: pd.DataFrame,
                models: pd.DataFrame, comp: pd.DataFrame, scal: pd.DataFrame, sens: pd.DataFrame, ind: dict,
                ctx: dict) -> str:
    tot = stages[stages["stage"] == "total"].iloc[0]
    body = stages[stages["stage"] != "total"]
    top = body.loc[body["kwh_central"].idxmax()]
    counts = ind["run_counts"]
    lines = [
        "# Environmental impact of model development: numbers for the report",
        "",
        "Generated by `python -m crisismmd energy` from the run logs and `configs/energy.yaml`. "
        "Every figure is an **estimate** (no direct power measurement): central value with the low–high range in brackets. "
        "The range is an outer bound (all lows or all highs together), not a confidence interval.",
        "",
        "## Key numbers",
        "",
        f"- Total: **{sig(tot['kwh_central'])} kWh** ({sig(tot['kwh_low'])}–{sig(tot['kwh_high'])}) and "
        f"**{sig(tot['kg_central'])} kgCO₂e** ({sig(tot['kg_low'])}–{sig(tot['kg_high'])}) over "
        f"{tot['runtime_min']:.1f} min of compute (summed over containers, not wall-clock).",
        f"- Largest contributor: **{top['label']}**, {top['share']:.0%} of energy.",
        f"- Runs: {', '.join(f'{v} {k}' for k, v in counts.items())}. Epochs completed: {ind['epochs_completed']}.",
        f"- Wasted-compute ratio (failed + unreported exploratory) / total training energy: "
        f"**{ind['wasted_compute_ratio']:.1%}**. Logged exploratory (Part C rate tuning) share of training energy: "
        f"{ind['exploratory_share']:.1%}.",
        "",
    ]
    if ctx["notes"]:
        lines += ["## Gaps to fix before submission", ""] + [f"- {n}" for n in ctx["notes"]] + [""]
    lines += [
        "## Table 1. Computational impact by workflow stage", "", _md_stage(stages),
        "## Impact by model family", "",
        df_to_markdown(pd.DataFrame({
            "Family": fams["family"], "Runs": fams["runs"], "Runtime (min)": fams["runtime_min"].map(lambda v: f"{v:.1f}"),
            "Energy (kWh)": [rng(c, lo, hi) for c, lo, hi in zip(fams["energy_kwh"], fams["energy_kwh_low"], fams["energy_kwh_high"])],
            "Emissions (kgCO₂e)": [rng(c, lo, hi) for c, lo, hi in
                                   zip(fams["emissions_kg"], fams["emissions_kg_low"], fams["emissions_kg_high"])],
            "Share": fams["share"].map(lambda v: f"{v:.1%}")})),
        "## Table 2. Model performance and environmental cost", "",
        "Energy and emissions are summed over each model's final seeds (training + its share of evaluation overhead). "
        "Part C macro-F1 is the mean over the five test conditions. F1/kWh uses the central estimate.", "",
        _md_models(models),
        "## Marginal carbon cost of each controlled comparison", "",
        "Marginal cost = (C_model − C_baseline) / (F1_model − F1_baseline), in gCO₂e per macro-F1 point (0.01). "
        f"Only defined when the model improves F1 at extra cost. Energy gaps within ±{ecfg['energy_tie_tolerance']:.0%} "
        "are treated as ties (seed-to-seed timing noise of these short runs is that large).", "",
        _md_comp(comp),
        "## Scaling to 10× and 100× larger datasets", "",
        "E(s) = fixed + s·data + s·H·R·(data×runs) + R·runs, with H = epoch ratio and R = run ratio. Fixed: finalisation "
        f"(tables, figures) and synthetic-data smoke tests. Data-dependent: image check and ResNet18 feature extraction, "
        f"orchestrator waiting. Data×runs: training and per-run evaluation. Runs only: per-job startup "
        f"({ctx['fixed_job_startup_s']:.1f} s per job, the fastest majority-baseline job, which trains nothing).", "",
        _md_scaling(scal),
        "Feature extraction is done once per image and reused by every run, so its share grows with the dataset but "
        "not with the number of runs. A hyperparameter search multiplies only the data×runs and runs parts.", "",
        "## Sensitivity (one input at a time)", "", _md_sens(sens),
        "## Boundary, method and assumptions", "",
        "Excluded from the boundary:", "", *[f"- {x}" for x in ecfg["exclusions"]], "",
        "Assumptions:", "", *_assumption_lines(ecfg, set(seg["hardware"])), "",
        "Reconstruction: training time is the measured training loop (`train_time_s` in runs.csv). Evaluation overhead "
        "is the measured job wall time minus the training time of its runs, split evenly across the job's seeds. "
        "Container cold starts and Modal retries are not visible in the logs and are not included.", "",
        "## Checklist status (guidance section 10)", "",
        f"- [x] Unique experiment ID per run (`experiment_log.csv`, matches prediction/checkpoint file names)",
        f"- [x] Runs labelled debug / exploratory / final / failed",
        f"- [x] Consistent units (s, min, kWh, kgCO₂e, gCO₂e/kWh)",
        f"- [x] Hardware and method documented (above)",
        f"- [{'x' if ctx['n_manual'] else ' '}] Development runs logged (`configs/energy_manual_runs.csv`); "
        "**add any earlier debug, failed or repeated runs you remember**",
        f"- [x] Totals by stage and model (Tables 1 and 2, family table)",
        f"- [x] Performance-aware indicators (F1/kWh, F1/kgCO₂e, marginal cost)",
        f"- [x] 10× and 100× scenarios",
        f"- [x] Uncertainty and assumptions stated (ranges, sensitivity table)",
        f"- [ ] At least two mitigation actions evaluated: **write in the report** (see suggestions below)",
        f"- [x] Experiment log in the reproducibility artefacts (`results/energy/experiment_log.csv`)",
        f"- [x] Graphs (`results/energy/figures/`)",
        "",
        "Mitigations already in the pipeline, for 7.6: frozen ResNet18 features are extracted once and cached "
        "(every run reuses them instead of re-encoding images); early stopping with patience 3; `--skip-existing` "
        "reuses finished runs with the same data hash; smoke tests run on synthetic data before any real run; "
        "the quick profile (1 seed, 3 epochs) for sanity runs; a T4 rather than a larger GPU for small models.",
        "",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- driver
def run_energy(profile=None, overrides=None) -> dict:
    from crisismmd.energy.figures import make_energy_figures

    ecfg = load_energy_config(profile, overrides)
    rd, out = Path(ecfg["paths"]["results_dir"]), Path(ecfg["paths"]["out_dir"])
    est = Estimator(ecfg)
    seg, meta, ctx = build_segments(ecfg)
    seg = est.add_energy(seg)
    log_df = experiment_log(seg, meta, est, ecfg)
    stages = stage_summary(seg, ecfg)
    fams = family_summary(log_df)
    models = model_summary(log_df, float(ecfg["energy_tie_tolerance"]))
    comp = comparisons(models, ecfg)
    n_seeds = int(models["seeds"].max()) if len(models) else 1
    scal = scaling(seg, ecfg, len(log_df), n_seeds, rd, ctx)
    sens = sensitivity(seg, est)

    train_e = seg[seg["stage"].isin(TRAINING_STAGES)]["kwh_central"].sum()
    rt = log_df.set_index("experiment_id")["run_type"]
    e_by_type = seg.assign(run_type=seg["experiment_id"].map(rt)).groupby("run_type")["kwh_central"].sum()
    ind = {
        "total_kwh": {k: float(seg[f"kwh_{k}"].sum()) for k in SCENARIOS},
        "total_kg": {k: float(seg[f"kg_{k}"].sum()) for k in SCENARIOS},
        "run_counts": {k: int(v) for k, v in log_df["run_type"].value_counts().items()},
        "epochs_completed": int(pd.to_numeric(log_df["epochs_completed"], errors="coerce").fillna(0).sum()),
        "runtime_min": float(log_df["runtime_min"].sum()),
        "training_energy_kwh": float(train_e),
        # Unreported exploratory runs are by definition not in the log; the team adds them to the manual CSV.
        "wasted_compute_ratio": float(e_by_type.get("failed", 0.0) / train_e) if train_e else 0.0,
        "exploratory_share": float(e_by_type.get("exploratory", 0.0) / train_e) if train_e else 0.0,
        "largest_stage": stages[stages["stage"] != "total"].sort_values("kwh_central").iloc[-1]["stage"],
        "fixed_job_startup_s": ctx["fixed_job_startup_s"],
        "gaps": ctx["notes"],
        "assumptions": {k: ecfg[k] for k in ("ram_w_per_gb", "hardware", "utilisation", "locations", "measurement",
                                              "exclusions", "scaling")},
    }

    write_csv(log_df.drop(columns=["task_id"]), out / "experiment_log.csv")
    write_csv(seg, out / "segments.csv")
    for name, df, md in (("stage_summary", stages, _md_stage(stages)), ("model_summary", models, _md_models(models)),
                         ("comparisons", comp, _md_comp(comp)), ("scaling", scal, _md_scaling(scal)),
                         ("sensitivity", sens, _md_sens(sens))):
        write_csv(df, out / f"{name}.csv")
        write_text(md, out / f"{name}.md")
    write_csv(fams, out / "family_summary.csv")
    write_json(ind, out / "indicators.json")
    write_text(make_report(ecfg, seg, log_df, stages, fams, models, comp, scal, sens, ind, ctx), out / "energy_report.md")
    make_energy_figures(out / "figures", stages, models, scal, sens, fams)
    for n in ctx["notes"]:
        log.warning("energy: %s", n)
    log.info("energy: %d runs, total %.4f kWh (%.4f-%.4f), %.4f kgCO2e -> %s", len(log_df), ind["total_kwh"]["central"],
             ind["total_kwh"]["low"], ind["total_kwh"]["high"], ind["total_kg"]["central"], out)
    return ind
