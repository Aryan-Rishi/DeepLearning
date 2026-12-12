"""Environmental impact of model development (coursework Description 2).

Builds the per-run experiment log, energy (kWh) and emissions (kgCO2e) by stage and by model,
performance-aware indicators, 10x and 100x scaling scenarios, figures and the report section. It only
reads committed files (the runs.csv files and compute_log.json) plus configs/environment.yaml. That
config holds every assumption and the development runs we reconstructed from timestamped session logs.

    python -m crisismmd environment
"""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yaml

from crisismmd.config import CONFIG_DIR, PROJECT_ROOT
from crisismmd.io_utils import read_table, write_csv, write_json

log = logging.getLogger("crisismmd")
SCEN = ("central", "low", "high")
DAY = "2026-12-01"

STAGES = {  # key -> label, in report order (guidance §4.2 and Table 1)
    "development": "Development (debug, exploratory, failed)",
    "data_features": "Data preparation and feature extraction",
    "final_training": "Final training (Parts A and B)",
    "evaluation": "Evaluation",
    "partc": "Part C extension",
    "artefacts": "Artefact production and orchestration",
}
OUTSIDE = {"download": "Dataset download (outside the boundary, shown for transparency)"}


# Energy model
def _pick(v, scen):
    return v[scen] if isinstance(v, dict) else v


def component_energy(c: dict, cfg: dict, scen: str = "central", only: str | None = None) -> dict:
    """Energy in kWh (with its CPU/GPU/RAM parts) for one component under one scenario.

    For the sensitivity analysis, `only` moves just that one assumption to `scen` and keeps the rest
    at their central values.
    """
    def val(name, v):
        return _pick(v, scen if (only is None or only == name) else "central")

    hw, fac = cfg["hardware"], cfg["facility"]
    prof = cfg["profiles"][c["profile"]]
    hours = c["seconds"] / 3600.0
    if prof["where"] == "laptop":
        lap = hw["laptop"]
        cpu_wh = c.get("cpu_s", 0.0) * val("cpu_core_w", lap["core_w"]) / 3600.0
        ram_wh = hours * lap["ram_gb"] * val("ram_w_per_gb", hw["ram_w_per_gb"])
        gpu_wh, pue = 0.0, fac["pue_laptop"]
        where = "laptop"
    else:
        u = cfg["utilisation"][c["activity"]]
        f = val("utilisation", cfg["utilisation_factor"])
        n = c.get("containers", 1)
        cpu_wh = hours * n * prof["cpu"] * val("cpu_core_w", hw["cpu_core_w"]) * min(1.0, u["cpu"] * f)
        gpu_wh = hours * n * (hw["gpu_w"][prof["gpu"]] * min(1.0, u["gpu"] * f) if prof["gpu"] else 0.0)
        ram_wh = hours * n * prof["ram_gb"] * val("ram_w_per_gb", hw["ram_w_per_gb"])
        pue = val("pue", fac["pue_cloud"])
        where = "cloud"
    it = val("intensity", cfg["carbon_intensity_g_per_kwh"][where])
    kwh = (cpu_wh + gpu_wh + ram_wh) * pue / 1000.0
    return {"kwh": kwh, "kg": kwh * it / 1000.0, "cpu_kwh": cpu_wh / 1000.0, "gpu_kwh": gpu_wh / 1000.0,
            "ram_kwh": ram_wh / 1000.0, "pue_kwh": kwh - (cpu_wh + gpu_wh + ram_wh) / 1000.0, "intensity": it}


# Components and runs
def _t(hms: str) -> datetime:
    return datetime.fromisoformat(f"{DAY}T{hms}")


def _variant_of(job: dict) -> str:
    return job["model"] if job.get("p") is None else f"{job['model']}_p{int(round(job['p'] * 100))}"


def build(cfg: dict):
    """Return the components and runs tables.

    A run is one experiment (one row of the log). A component is a timed slice of one container,
    assigned to a single workflow stage, so stage totals and run totals add up to the same energy.
    """
    root = PROJECT_ROOT
    ab = read_table(root / cfg["inputs"]["runs_ab"])
    cc = read_table(root / cfg["inputs"]["runs_c"])
    cl = json.loads((root / cfg["inputs"]["compute_log"]).read_text())
    comps, runs = [], []

    def comp(run_id, stage, seconds, profile, activity, start=None, **kw):
        comps.append(dict(run_id=run_id, stage=stage, seconds=float(seconds), profile=profile,
                          activity=activity, start=start, **kw))

    # Development runs (reconstructed)
    for d in cfg["development_runs"]:
        profs = d["profile"] if isinstance(d["profile"], list) else [d["profile"]]
        stage = d.get("stage", "development")
        for p in profs:
            comp(d["id"], stage, d["wall_s"], p, d["activity"], start=_t(d["start"]),
                 cpu_s=d.get("cpu_s", 0.0), containers=d.get("containers", 1))
        prof = cfg["profiles"][profs[0]]
        runs.append(dict(
            experiment_id=d["id"], part=d["part"], task="synthetic" if d["activity"] == "smoke" else "-",
            run_type=d["run_type"], purpose=d["purpose"], model="-", seed="-",
            examples_processed=d.get("examples", 0) * max(d.get("epochs", 0), 1) if d.get("examples") else 0,
            dataset_fraction="synthetic" if d["activity"] == "smoke" else ("1.0" if d.get("examples") else "-"),
            epochs_completed=d.get("epochs", "-"), selected_epoch="-", batch_size=cfg["batch_size"] if d["activity"] == "smoke" else "-",
            device=" + ".join(cfg["profiles"][p]["device"] for p in profs), runtime_s=d["wall_s"],
            measurement=("estimated from measured CPU time" if d.get("measured_cpu") else
                         "estimated from reconstructed wall time (transcript timestamps)"),
            val_macro_f1=None, test_macro_f1=None, status=d["status"],
            cache_used="n/a", rerun_reason=d.get("rerun", d.get("note", "")), start_utc=d["start"],
            where=prof["where"]))

    # Final pipeline: setup, extract, jobs, finalize, orchestrator
    fr = cfg["final_run"]
    t0 = _t(fr["start"])
    setup_wall, extract_wall, train_wall = cl["setup_wall_s"], cl["extract_wall_s"], cl["training_wall_s"]
    finished = datetime.fromisoformat(cl["finished_utc"].replace("Z", ""))
    total_wall = (finished - t0).total_seconds()
    dl, prep = cl["setup"]["download_s"], cl["setup"]["prepare_s"]
    comp("F-DOWNLOAD", "download", dl, "modal_setup", "download", start=t0)
    comp("F-PREPARE", "data_features", setup_wall - dl, "modal_setup", "prepare", start=t0 + timedelta(seconds=dl))
    t_ex = t0 + timedelta(seconds=setup_wall)
    comp("F-EXTRACT", "data_features", extract_wall, "modal_extract", "extract", start=t_ex)
    t_tr = t_ex + timedelta(seconds=extract_wall)
    n_img = cl["extract"]["feature_meta"]["n_images"]
    shared = [
        ("F-DOWNLOAD", "Dataset download: official splits + 12,708 images (Internet Archive, 12 parallel ranges)",
         dl, "modal_setup", "download excluded from boundary (guidance §1)", "completed"),
        ("F-PREPARE", "prepare: decode-check every image, build manifests and vocabularies",
         setup_wall - dl, "modal_setup", "manifests reused by all 53 runs", "completed"),
        ("F-EXTRACT", f"extract-features: frozen ResNet18 -> 512-d for {n_img:,} images (T4)",
         extract_wall, "modal_extract", "generated once, reused by every image/fusion run (no re-extraction)",
         "completed"),
    ]

    jobs = {j["id"]: j for j in cl["jobs"]}
    ab = ab.copy()
    cc = cc.copy()
    for df in (ab, cc):
        for col in ("train_time_s", "val_macro_f1", "val_score", "test_macro_f1", "epochs_run", "selected_epoch",
                    "n_train", "test_macro_f1__complete", "test_macro_f1__mean_missing", "test_macro_f1__mean_all"):
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    # Part C: the modality-dropout rate chosen on validation (results/partC/selection.json)
    sel = json.loads((root / "results/partC/selection.json").read_text())["selected"]
    sel_variants = {v["variant"] for v in sel.values()}

    for jid, job in jobs.items():
        if job["kind"] == "matrix":
            rows = ab[(ab["task"] == job["task"]) & (ab["model"] == job["model"])]
            part = {"taskA": "A", "taskB": "B"}[job["task"]]
            train_stage, over_stage = "final_training", "evaluation"
        else:
            rows = cc[cc["variant"] == _variant_of(job)]
            part = "C"
            train_stage = over_stage = "partc"
        n = max(len(rows), 1)
        overhead = max(job["job_wall_s"] - rows["train_time_s"].fillna(0).sum(), 0.0)
        for _, r in rows.iterrows():
            seed = "-" if pd.isna(r.get("seed")) or str(r.get("seed")) in ("", "nan") else str(r["seed"]).split(".")[0]
            model = r["model"] if part != "C" else r["variant"]
            rid = f"{part}-{model}-s{seed}" if seed != "-" else f"{part}-{model}"
            tt = 0.0 if pd.isna(r["train_time_s"]) else float(r["train_time_s"])
            if tt > 0:
                comp(rid, train_stage, tt, "modal_train", "train", start=t_tr, job=jid)
            comp(rid, over_stage, overhead / n, "modal_train", "job_overhead", start=t_tr, job=jid)
            if part == "C":
                tuning = r["variant"] not in sel_variants
                val, test = r["val_score"], (None if tuning else r["test_macro_f1__mean_missing"])
                test_c = None if tuning else r["test_macro_f1__complete"]
                purpose = ("Part C modality-dropout rate tuning (validation only; not selected)" if tuning else
                           f"Part C final: {r['fusion']} fusion, modality dropout p={r['modality_dropout']}")
                rtype = "exploratory" if tuning else "final"
                task = "binary (Part A splits), complete + 25/50% missing image/text"
            else:
                val, test, test_c = r["val_macro_f1"], r["test_macro_f1"], None
                purpose = "majority-class baseline" if r["model"] == "majority" else f"{part} final: {r['model']}"
                rtype = "final"
                task = "binary informative" if part == "A" else "five-class humanitarian"
            ep = r["epochs_run"]
            stopped = str(r.get("stopped_early")) in ("True", "true", "1")
            runs.append(dict(
                experiment_id=rid, part=part, task=task, run_type=rtype, purpose=purpose, model=model, seed=seed,
                examples_processed=int(r["n_train"] * ep) if ep and not pd.isna(ep) and ep > 0 else 0,
                dataset_fraction="1.0", epochs_completed=0 if pd.isna(ep) else int(ep),
                selected_epoch="-" if pd.isna(r["selected_epoch"]) else int(r["selected_epoch"]),
                batch_size=cfg["batch_size"] if tt > 0 else "-",
                device=cfg["profiles"]["modal_train"]["device"], runtime_s=round(tt + overhead / n, 2),
                measurement="estimated from logged train_time_s + share of logged job wall time",
                val_macro_f1=val, test_macro_f1=test, test_macro_f1_complete=test_c,
                status=("early-stopped" if stopped else "completed"),
                cache_used=("yes: cached ResNet18 features + shared manifests/vocab" if model != "majority" else
                            "yes: shared manifests"),
                rerun_reason="", start_utc=t_tr.strftime("%H:%M:%S"), where="cloud", job=jid))

    # finalize container: the gap between the end of training and the finish timestamp
    fin = cl["finalize"]
    t_fin = t_tr + timedelta(seconds=train_wall)
    fin_wall = (finished - t_fin).total_seconds()
    fin_parts = {"aggregate_s": "evaluation", "export-errors_s": "evaluation", "check-outputs_s": "evaluation",
                 "report-partc_s": "partc", "figures_s": "artefacts"}
    for k, st in fin_parts.items():
        comp("F-FINALIZE", st, fin.get(k, 0.0), "modal_finalize", "finalize", start=t_fin, sub=k)
    comp("F-FINALIZE", "artefacts", max(fin_wall - sum(fin.values()), 0.0), "modal_finalize", "finalize",
         start=t_fin, sub="container start, merging job outputs, writing results")
    comp("F-ORCH", "artefacts", total_wall, "modal_orchestrator", "orchestrate", start=t0)
    shared += [
        ("F-FINALIZE", "finalize: aggregate, tables, figures, error export, Part C report, output check",
         fin_wall, "modal_finalize", "reads every run's saved predictions (no re-inference)", "completed"),
        ("F-ORCH", "pipeline orchestrator (waits on the stages above)", total_wall, "modal_orchestrator", "-",
         "completed"),
    ]
    for rid, purpose, secs, prof, cache, status in shared:
        runs.append(dict(experiment_id=rid, part="all", task="A, B, C", run_type="final", purpose=purpose,
                         model="-", seed="-", examples_processed=n_img if rid in ("F-PREPARE", "F-EXTRACT") else 0,
                         dataset_fraction="1.0", epochs_completed="-", selected_epoch="-", batch_size="-",
                         device=cfg["profiles"][prof]["device"], runtime_s=round(secs, 1),
                         measurement="estimated from logged stage wall time (compute_log.json)",
                         val_macro_f1=None, test_macro_f1=None, status=status, cache_used=cache, rerun_reason="",
                         start_utc=(t0 if rid in ("F-DOWNLOAD", "F-ORCH") else t_ex if rid == "F-EXTRACT" else
                                    t_fin if rid == "F-FINALIZE" else t0 + timedelta(seconds=dl)).strftime("%H:%M:%S"),
                         where="cloud"))
    C = pd.DataFrame(comps)
    R = pd.DataFrame(runs)
    meta = dict(t0=t0, t_ex=t_ex, t_tr=t_tr, t_fin=t_fin, finished=finished, total_wall=total_wall,
                fin_wall=fin_wall, n_images=n_img, extract_time_s=cl["extract"]["feature_meta"]["extract_time_s"])
    return C, R, meta


def add_energy(C: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    C = C.copy()
    C["containers"] = C["containers"].fillna(1).astype(int)
    C["cpu_s"] = C["cpu_s"].fillna(0.0)
    for s in SCEN:
        e = [component_energy(c, cfg, s) for c in C.to_dict("records")]
        C[f"kwh_{s}"] = [x["kwh"] for x in e]
        C[f"kg_{s}"] = [x["kg"] for x in e]
        if s == "central":
            for k in ("cpu_kwh", "gpu_kwh", "ram_kwh", "pue_kwh", "intensity"):
                C[k] = [x[k] for x in e]
    return C


# Summaries
def run_log(C: pd.DataFrame, R: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    agg = C.groupby("run_id")[[f"{m}_{s}" for m in ("kwh", "kg") for s in SCEN]].sum()
    inten = C.groupby("run_id")["intensity"].first()
    L = R.merge(agg, left_on="experiment_id", right_index=True, how="left")
    L["carbon_intensity_g_per_kwh"] = L["experiment_id"].map(inten)
    ci = cfg["carbon_intensity_g_per_kwh"]
    L["carbon_intensity_source"] = L["where"].map(lambda w: ci[w]["source"])
    L["in_boundary"] = L["experiment_id"] != "F-DOWNLOAD"
    L = L.rename(columns={"kwh_central": "energy_kwh", "kwh_low": "energy_kwh_low", "kwh_high": "energy_kwh_high",
                          "kg_central": "emissions_kgco2e", "kg_low": "emissions_kgco2e_low",
                          "kg_high": "emissions_kgco2e_high"})
    order = ["experiment_id", "part", "task", "run_type", "purpose", "model", "seed", "examples_processed",
             "dataset_fraction", "epochs_completed", "selected_epoch", "batch_size", "device", "start_utc",
             "runtime_s", "energy_kwh", "energy_kwh_low", "energy_kwh_high", "carbon_intensity_g_per_kwh",
             "carbon_intensity_source", "emissions_kgco2e", "emissions_kgco2e_low", "emissions_kgco2e_high",
             "measurement", "val_macro_f1", "test_macro_f1", "test_macro_f1_complete", "status", "cache_used",
             "rerun_reason", "in_boundary"]
    return L[order]


def stage_table(C: pd.DataFrame, L: pd.DataFrame) -> pd.DataFrame:
    inb = C[C["stage"] != "download"]
    tot = inb["kwh_central"].sum()
    rows = []
    for key, lab in {**STAGES, **OUTSIDE}.items():
        s = C[C["stage"] == key]
        if s.empty:
            continue
        ids = s["run_id"].unique()
        rows.append(dict(stage=lab, key=key, runs=len(ids), runtime_s=s["seconds"].sum(),
                         energy_kwh=s["kwh_central"].sum(), energy_kwh_low=s["kwh_low"].sum(),
                         energy_kwh_high=s["kwh_high"].sum(), emissions_kgco2e=s["kg_central"].sum(),
                         emissions_kgco2e_low=s["kg_low"].sum(), emissions_kgco2e_high=s["kg_high"].sum(),
                         share=(s["kwh_central"].sum() / tot) if key != "download" else np.nan,
                         gpu_kwh=s["gpu_kwh"].sum(), cpu_kwh=s["cpu_kwh"].sum(), ram_kwh=s["ram_kwh"].sum(),
                         pue_kwh=s["pue_kwh"].sum()))
    T = pd.DataFrame(rows)
    tot_row = T[T["key"] != "download"].sum(numeric_only=True)
    tot_row["share"] = 1.0
    tot_row["runs"] = L.loc[L["in_boundary"], "experiment_id"].nunique()
    T = pd.concat([T, pd.DataFrame([{**tot_row.to_dict(), "stage": "Total (inside boundary)", "key": "total"}])],
                  ignore_index=True)
    return T


def _verdict(dF: float, dE: float, noise: float, nm: str) -> str:
    """Interpretation of a model against a baseline: dF macro-F1 points, dE extra emissions, seed noise (points)."""
    if abs(dF) <= noise:
        return (f"environmentally dominated by {nm}: costs more, {dF:+.1f} pts is within seed noise" if dE > 0
                else f"cheaper than {nm} and on par ({dF:+.1f} pts, within seed noise)")
    if dF > 0:
        return (f"worth it vs {nm}: {dF:+.1f} pts (seed noise {noise:.1f})" if dE > 0
                else f"dominates {nm}: cheaper and {dF:+.1f} pts better")
    return (f"environmentally dominated by {nm}: costs more and {dF:+.1f} pts worse" if dE > 0
            else f"cheaper than {nm} but {dF:+.1f} pts worse")


def model_table(C: pd.DataFrame, L: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per model, summed over its three seeds.

    `energy_kwh` covers the final runs and their share of job start-up and the test pass. The `full_*`
    columns also add a share of feature extraction (for models that use images) and, for Part C
    modality dropout, the tuning runs that chose p. Without that, text-only models would look worse
    value than they really are.
    """
    learned = L[L["part"].isin(["A", "B", "C"]) & (L["model"] != "-")].copy()   # skips smoke tests
    learned["family"] = learned["model"].str.replace(r"_p\d+$", "", regex=True)
    learned["uses_img"] = ~learned["model"].str.startswith(("text_", "majority"))
    ex = C[C["run_id"] == "F-EXTRACT"][["kwh_central", "kg_central"]].sum()
    n_img = int(learned["uses_img"].sum())
    learned["full_kwh"] = learned["energy_kwh"] + learned["uses_img"] * ex["kwh_central"] / n_img
    learned["full_kg"] = learned["emissions_kgco2e"] + learned["uses_img"] * ex["kg_central"] / n_img
    fin = learned[learned["run_type"] == "final"]
    rows = []
    for (part, model), g in fin.groupby(["part", "model"], sort=False):
        f1 = pd.to_numeric(g["test_macro_f1"])
        tune = learned[(learned["part"] == part) & (learned["family"] == g["family"].iloc[0]) &
                       (learned["run_type"] == "exploratory")]
        rows.append(dict(part=part, model=model, seeds=len(g), macro_f1=f1.mean(),
                         macro_f1_std=f1.std(ddof=1) if len(g) > 1 else 0.0,
                         energy_kwh=g["energy_kwh"].sum(), emissions_kgco2e=g["emissions_kgco2e"].sum(),
                         tuning_runs=len(tune),
                         full_energy_kwh=g["full_kwh"].sum() + tune["full_kwh"].sum(),
                         full_emissions_kgco2e=g["full_kg"].sum() + tune["full_kg"].sum(),
                         runtime_s=g["runtime_s"].sum(), epochs=pd.to_numeric(g["epochs_completed"]).sum()))
    M = pd.DataFrame(rows)
    M["f1_per_kwh"] = M["macro_f1"] / M["full_energy_kwh"]
    M["f1_per_kgco2e"] = M["macro_f1"] / M["full_emissions_kgco2e"]
    comp = {"A": cfg["comparisons"]["taskA"], "B": cfg["comparisons"]["taskB"], "C": cfg["comparisons"]["taskC"]}
    base_col, mcc, interp = [], [], []
    for _, r in M.iterrows():
        mname = r["model"].split("_p")[0] if r["part"] == "C" else r["model"]
        base = comp[r["part"]].get(mname)
        if r["model"] == "majority":
            base_col.append("-"); mcc.append(np.nan); interp.append("reference only: no learning, no image features")
            continue
        if base is None:
            base_col.append("-"); mcc.append(np.nan); interp.append("comparison baseline")
            continue
        b = M[(M["part"] == r["part"]) & (M["model"].str.split("_p").str[0] == base)].iloc[0]
        # full cost: includes the extraction share and tuning runs, so a text-only baseline is not flattered
        dE = r["full_emissions_kgco2e"] - b["full_emissions_kgco2e"]
        dF = (r["macro_f1"] - b["macro_f1"]) * 100      # macro-F1 points
        noise = math.sqrt((r["macro_f1_std"] ** 2 + b["macro_f1_std"] ** 2) / 2) * 100
        base_col.append(b["model"])
        mcc.append(dE * 1000 / dF if abs(dF) > 1e-9 else np.nan)   # gCO2e per macro-F1 point
        interp.append(_verdict(dF, dE, noise, b["model"]))
    M["baseline"], M["marginal_gco2e_per_f1_point"], M["interpretation"] = base_col, mcc, interp
    return M


def family_table(C: pd.DataFrame, L: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Energy and emissions by model family inside the boundary (guidance §7.3). Runs that belong to no model
    go to 'development' or the shared pipeline, so the rows sum to the stage-table total."""
    fam = cfg["families"]
    base = lambda m: m.split("_p")[0]  # noqa: E731  (drops a modality-dropout rate suffix)
    model_of = L.set_index("experiment_id")["model"]
    inb = C[C["stage"] != "download"].copy()
    m = inb["run_id"].map(model_of)
    label = [fam["development"] if (mm == "-" and st == "development") else
             fam["pipeline"] if mm == "-" else fam[base(mm)] for mm, st in zip(m, inb["stage"])]
    inb["family"] = label
    tot = inb["kwh_central"].sum()
    rows = []
    for f, g in inb.groupby("family", sort=False):
        rows.append(dict(family=f, runs=g["run_id"].nunique(), runtime_s=g["seconds"].sum(),
                         energy_kwh=g["kwh_central"].sum(), energy_kwh_low=g["kwh_low"].sum(),
                         energy_kwh_high=g["kwh_high"].sum(), emissions_kgco2e=g["kg_central"].sum(),
                         emissions_kgco2e_low=g["kg_low"].sum(), emissions_kgco2e_high=g["kg_high"].sum(),
                         share=g["kwh_central"].sum() / tot))
    F = pd.DataFrame(rows).sort_values("energy_kwh", ascending=False, ignore_index=True)
    return F


def comparison_table(M: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Controlled pairwise comparisons (guidance §4.4): cost of each additional macro-F1 point, with the
    same full-cost accounting and seed-noise rule as Table 2."""
    key = lambda part, name: M[(M["part"] == part) & (M["model"].str.split("_p").str[0] == name)].iloc[0]  # noqa: E731
    rows = []
    for c in cfg["pairwise_comparisons"]:
        a, b = key(c["part"], c["model"]), key(c["part"], c["baseline"])
        dE = a["full_emissions_kgco2e"] - b["full_emissions_kgco2e"]
        dF = (a["macro_f1"] - b["macro_f1"]) * 100
        noise = math.sqrt((a["macro_f1_std"] ** 2 + b["macro_f1_std"] ** 2) / 2) * 100
        rows.append(dict(part=c["part"], model=a["model"], baseline=b["model"], question=c["question"],
                         delta_f1_pts=dF, seed_noise_pts=noise,
                         delta_energy_pct=(a["full_energy_kwh"] / b["full_energy_kwh"] - 1) * 100,
                         delta_emissions_g=dE * 1000,
                         marginal_gco2e_per_f1_point=dE * 1000 / dF if dF > 1e-9 and dE > 0 else np.nan,
                         verdict=_verdict(dF, dE, noise, b["model"])))
    return pd.DataFrame(rows)


def scaling_table(C: pd.DataFrame, cfg: dict, meta: dict) -> tuple[pd.DataFrame, dict]:
    """Separate fixed, data-dependent and training (N x H x R) components, then scale (guidance §6)."""
    sc = cfg["scaling"]
    inb = C[C["stage"] != "download"].copy()

    def cls(c):
        if c["activity"] == "train":
            return "training"
        if c["activity"] in ("prepare", "extract") or (c["activity"] == "finalize" and
                                                       c.get("sub") in ("aggregate_s", "export-errors_s",
                                                                        "check-outputs_s", "report-partc_s")):
            return "data"
        if c["activity"] == "job_overhead":
            return "experiment"   # per-job start-up + one test pass: scales with the number of runs
        return "fixed"
    inb["cls"] = [cls(c) for c in inb.to_dict("records")]
    base = {k: {s: inb.loc[inb["cls"] == k, f"kwh_{s}"].sum() for s in SCEN} for k in
            ("fixed", "data", "experiment", "training")}
    base_kg = {k: {s: inb.loc[inb["cls"] == k, f"kg_{s}"].sum() for s in SCEN} for k in base}
    er = sc["epochs_ratio"]
    scen_rows = []
    variants = [(s, 1, "Measured" if s == 1 else ("Medium scale" if s == 10 else "Large scale")) for s in sc["factors"]]
    variants.append((max(sc["factors"]), sc["search_configs"], f"Large scale + {sc['search_configs']}-config search"))
    for s, k, name in variants:
        out = {}
        for q in SCEN:
            h = 1.0 if s == 1 else er[q]
            parts = {"fixed": base["fixed"][q], "data": base["data"][q] * s,
                     "experiment": base["experiment"][q] * k, "training": base["training"][q] * s * h * k}
            parts_kg = {"fixed": base_kg["fixed"][q], "data": base_kg["data"][q] * s,
                        "experiment": base_kg["experiment"][q] * k, "training": base_kg["training"][q] * s * h * k}
            out[q] = (parts, parts_kg)
        p, pk = out["central"]
        scen_rows.append(dict(
            scenario=name, dataset=f"{s}x", runs="same (53 final + tuning)" if k == 1 else f"{k}x learned runs",
            fixed_kwh=p["fixed"], data_kwh=p["data"], experiment_kwh=p["experiment"], training_kwh=p["training"],
            energy_kwh=sum(p.values()), energy_kwh_low=sum(out["low"][0].values()),
            energy_kwh_high=sum(out["high"][0].values()), emissions_kgco2e=sum(pk.values()),
            emissions_kgco2e_low=sum(out["low"][1].values()), emissions_kgco2e_high=sum(out["high"][1].values()),
            extract_hours_one_t4=meta["extract_time_s"] * s / 3600,
            feature_cache_gb=sc["images_current"] * s * sc["feature_bytes_per_image"] / 1e9))
    return pd.DataFrame(scen_rows), {"by_class": base, "classes": inb.groupby("cls")["seconds"].sum().to_dict()}


def sensitivity(C: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    inb = C[C["stage"] != "download"].drop(columns=["start"]).to_dict("records")
    central = sum(component_energy(c, cfg, "central")["kg"] for c in inb)
    rows = []
    for name, lab in [("intensity", "Carbon intensity"), ("pue", "Data-centre PUE"),
                      ("utilisation", "CPU/GPU utilisation"), ("cpu_core_w", "Power per CPU core"),
                      ("ram_w_per_gb", "Memory power per GB")]:
        lo = sum(component_energy(c, cfg, "low", only=name)["kg"] for c in inb)
        hi = sum(component_energy(c, cfg, "high", only=name)["kg"] for c in inb)
        rows.append(dict(assumption=lab, key=name, low_kg=lo, high_kg=hi, central_kg=central))
    return pd.DataFrame(rows)


# Entry point
def load_env_cfg() -> dict:
    return yaml.safe_load((CONFIG_DIR / "environment.yaml").read_text())


def run_environment() -> dict:
    cfg = load_env_cfg()
    out = PROJECT_ROOT / cfg["inputs"]["out_dir"]
    out.mkdir(parents=True, exist_ok=True)
    C, R, meta = build(cfg)
    C = add_energy(C, cfg)
    L = run_log(C, R, cfg)
    S = stage_table(C, L)
    M = model_table(C, L, cfg)
    X, xinfo = scaling_table(C, cfg, meta)
    T = sensitivity(C, cfg)
    F = family_table(C, L, cfg)
    P = comparison_table(M, cfg)
    write_csv(L, out / "experiment_log.csv")
    write_csv(C.drop(columns=["start"]).assign(start_utc=C["start"].map(lambda t: t.strftime("%H:%M:%S"))),
              out / "energy_components.csv")
    write_csv(S, out / "stage_summary.csv")
    write_csv(M, out / "model_summary.csv")
    write_csv(X, out / "scaling_scenarios.csv")
    write_csv(T, out / "sensitivity.csv")
    write_csv(F, out / "family_summary.csv")
    write_csv(P, out / "comparisons.csv")
    from crisismmd.eval.environment_report import make_figures, make_report
    figs = make_figures(C, L, S, M, X, T, meta, cfg, out / "figures", F=F)
    summary = make_report(C, L, S, M, X, T, meta, cfg, xinfo, out, F=F, P=P)
    write_json(summary, out / "summary.json")
    log.info("Environmental impact: %.4f kWh, %.4f kgCO2e inside the boundary (%d runs); outputs in %s",
             summary["total_kwh"], summary["total_kg"], summary["n_runs"], out)
    return summary
