"""Energy and emissions estimates for every logged run (guidance sections 3-5).

Nothing was metered, so every run's energy comes from the guidance's engineering formula (5.2):

    E [kWh] = t [h] * (P_cpu * u_cpu + P_gpu * u_gpu + P_ram) * PUE / 1000,     C [kg] = E * I / 1000

with I in gCO2e/kWh. All power, utilisation, PUE and carbon-intensity values come from
``configs/energy.yaml`` as [low, central, high] triples.

A run is split into *segments* (a stretch of time on one hardware profile in one phase). Each segment
belongs to one workflow stage and one scaling class, so the stage table, the per-run log and the
scaling analysis all sum the same numbers.

Sources:
* ``results/runs.csv`` (Parts A/B) and ``results/partC/runs.csv``: one row per training run, with the
  training-loop time ``train_time_s``.
* ``results/compute_log.json`` (written by ``modal_app.py``): wall time of each cloud job (3 seeds of
  one model), of data preparation, feature extraction and finalisation. A job's wall time minus its
  runs' training time is split evenly between its runs as evaluation/overhead time.
* ``configs/energy_manual_runs.csv``: runs that left no record in results/ (debug, smoke tests, failed
  or exploratory runs), entered by hand.
"""
from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from crisismmd.config import load_task
from crisismmd.io_utils import read_json, read_table, run_tag, to_numeric

log = logging.getLogger("crisismmd")

PARAMS = ("cpu_w", "cpu_u", "gpu_u", "pue", "carbon")
SCENARIOS = {name: dict.fromkeys(PARAMS, i) for i, name in enumerate(("low", "central", "high"))}
SCALING = {  # scaling class -> how it grows with dataset factor s, epoch ratio h and run ratio r
    "fixed": "fixed (does not grow)",
    "data": "data-dependent (x s)",
    "data_runs": "data- and experiment-dependent (x s*H*R)",
    "runs": "experiment-dependent (x R)",
}
PART = {"taskA": ("A", "binary"), "taskB": ("B", "five-class"), "taskC": ("C", "binary, C1 missing modalities")}


def _tri(v, name: str) -> list[float]:
    t = [float(x) for x in v] if isinstance(v, (list, tuple)) else [float(v)] * 3
    if len(t) != 3 or not t[0] <= t[1] <= t[2]:
        raise ValueError(f"{name} must be a scalar or [low, central, high] in increasing order, got {v!r}")
    return t


def sig(x: float, n: int = 3) -> str:
    """Round to n significant figures without scientific notation (no false precision)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if x == 0:
        return "0"
    return f"{float(f'{x:.{n}g}'):,.{max(n - 1 - int(np.floor(np.log10(abs(x)))), 0)}f}"


class Estimator:
    """Power and energy for (hardware profile, phase) pairs under a choice of low/central/high inputs."""

    def __init__(self, ecfg: dict):
        self.hw = ecfg["hardware"]
        self.util = ecfg["utilisation"]
        self.loc = ecfg["locations"]
        self.ram_w_per_gb = float(ecfg["ram_w_per_gb"])
        for name, h in self.hw.items():
            if h["location"] not in self.loc:
                raise KeyError(f"hardware {name}: unknown location {h['location']!r}")

    def power_w(self, hw: str, phase: str, ix: dict) -> float:
        h, u = self.hw[hw], self.util[phase]
        cpu = _tri(h["cpu_w_per_core"], "cpu_w_per_core")[ix["cpu_w"]] * h["n_cores"] * _tri(u["cpu"], "cpu")[ix["cpu_u"]]
        gpu = float(h["gpu_w"]) * h["n_gpu"] * _tri(u["gpu"], "gpu")[ix["gpu_u"]]
        return cpu + gpu + float(h["ram_gb"]) * self.ram_w_per_gb

    def pue(self, hw: str, ix: dict) -> float:
        return _tri(self.loc[self.hw[hw]["location"]]["pue"], "pue")[ix["pue"]]

    def carbon(self, hw: str, ix: dict) -> float:
        return _tri(self.loc[self.hw[hw]["location"]]["carbon_g_per_kwh"], "carbon_g_per_kwh")[ix["carbon"]]

    def kwh(self, seconds: float, hw: str, phase: str, ix: dict) -> float:
        return seconds / 3600 * self.power_w(hw, phase, ix) * self.pue(hw, ix) / 1000

    def kg(self, seconds: float, hw: str, phase: str, ix: dict) -> float:
        return self.kwh(seconds, hw, phase, ix) * self.carbon(hw, ix) / 1000

    def add_energy(self, seg: pd.DataFrame) -> pd.DataFrame:
        seg = seg.copy()
        for name, ix in SCENARIOS.items():
            seg[f"kwh_{name}"] = [self.kwh(s, h, p, ix) for s, h, p in zip(seg["seconds"], seg["hardware"], seg["phase"])]
            seg[f"kg_{name}"] = [self.kg(s, h, p, ix) for s, h, p in zip(seg["seconds"], seg["hardware"], seg["phase"])]
        return seg

    def totals(self, seg: pd.DataFrame, ix: dict) -> tuple[float, float]:
        kwh = sum(self.kwh(s, h, p, ix) for s, h, p in zip(seg["seconds"], seg["hardware"], seg["phase"]))
        kg = sum(self.kg(s, h, p, ix) for s, h, p in zip(seg["seconds"], seg["hardware"], seg["phase"]))
        return kwh, kg


# ----------------------------------------------------------------------------- loading run records
def _num(df: pd.DataFrame) -> pd.DataFrame:
    keys = ("val_", "test_", "train_time_s", "epochs_run", "selected_epoch", "n_train", "seed", "modality_dropout")
    return to_numeric(df.replace("", np.nan), [c for c in df.columns if c.startswith(keys)])


def _seed_str(v) -> str:
    return "" if pd.isna(v) else str(int(v))


def _status(row, max_epochs: int) -> tuple[str, str]:
    """(run status, stopping point) in the guidance's vocabulary."""
    ep = row.get("epochs_run")
    if pd.isna(ep) or int(ep) == 0:
        return "completed", "no training (deterministic baseline)"
    sel = "" if pd.isna(row.get("selected_epoch")) else f", best epoch {int(row['selected_epoch'])}"
    if str(row.get("stopped_early")) == "True":
        return "early-stopped", f"stopped after epoch {int(ep)} (patience){sel}"
    return "completed", f"ran {int(ep)}/{max_epochs} epochs{sel}"


def _family(task: str, modalities: str, loss: str) -> str:
    if task == "taskC":
        return "fusion (Part C, missing modalities)"
    return {"none": "majority baseline", "text": "text-only", "image": "image-only"}.get(
        modalities, "fusion + class-weighted CE" if loss == "weighted_ce" else "fusion")


def _job_overheads(jobs: dict[str, dict], runs: pd.DataFrame, fixed_s: float) -> dict[str, tuple[float, float]]:
    """job id -> (fixed startup s per run, variable overhead s per run)."""
    out = {}
    for jid, g in runs.groupby("job_id"):
        if jid not in jobs:
            continue
        over = max(float(jobs[jid]["job_wall_s"]) - float(g["train_time_s"].fillna(0).sum()), 0.0)
        fixed = min(fixed_s, over)
        out[jid] = (fixed / len(g), (over - fixed) / len(g))
    return out


def build_segments(ecfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return (segments, run metadata, context). Energy columns are added by Estimator.add_energy."""
    rd = Path(ecfg["paths"]["results_dir"])
    clog_path = rd / "compute_log.json"
    clog = read_json(clog_path) if clog_path.exists() else None
    ctx: dict = {"compute_log": bool(clog), "notes": []}
    if not clog:
        ctx["notes"].append("No results/compute_log.json: job overhead, data preparation and finalisation are not "
                            "included, and runs are attributed to the local hardware profile.")
    hw_train = ecfg["run_hardware"]["cloud" if clog else "local"]
    jobs = {j["id"]: j for j in (clog or {}).get("jobs", [])}
    # Fixed per-job startup: the fastest majority-baseline job (no training at all).
    maj = [float(j["job_wall_s"]) for j in jobs.values() if j.get("model") == "majority"]
    fixed_s = min(maj) if maj else 0.0
    ctx["fixed_job_startup_s"] = fixed_s
    ctx["n_jobs"] = len(jobs)
    ctx["failed_jobs"] = (clog or {}).get("failed_jobs", [])

    runs = []
    # Parts A/B
    ab_path = rd / "runs.csv"
    if ab_path.exists():
        ab = _num(read_table(ab_path))
        ab["job_id"] = ab["task"] + "__" + ab["model"]
        ab["experiment_id"] = [run_tag(t, m, None if pd.isna(s) else int(s)) for t, m, s in
                               zip(ab["task"], ab["model"], ab["seed"])]
        ab["run_type"] = "final"
        ab["stage_train"], ab["stage_over"] = "final_training", "evaluation"
        ab["family"] = [_family(t, mo, lo) for t, mo, lo in zip(ab["task"], ab["modalities"], ab["loss"])]
        ab["architecture"] = [f"{mo}; text encoder {te}; loss {lo}" for mo, te, lo in
                              zip(ab["modalities"], ab["text_encoder"], ab["loss"])]
        ab["variant"] = ab["model"]
        ab["score"] = ab["test_macro_f1"]
        ab["val_score"] = ab["val_macro_f1"]
        runs.append(ab)
    # Part C
    c_path = rd / "partC" / "runs.csv"
    if c_path.exists():
        c = _num(read_table(c_path))
        sel_path = rd / "partC" / "selection.json"
        chosen = {v["variant"] for v in read_json(sel_path)["selected"].values()} if sel_path.exists() else set(c["variant"])
        c["job_id"] = ["taskC__" + (m if pd.isna(p) or float(p) == 0 else f"{m}__p{int(round(float(p) * 100)):02d}")
                       for m, p in zip(c["model"], c["modality_dropout"])]
        c["experiment_id"] = [f"taskC_{v}_seed{int(s)}" for v, s in zip(c["variant"], c["seed"])]
        c["run_type"] = ["final" if v in chosen else "exploratory" for v in c["variant"]]
        c["stage_train"] = c["stage_over"] = "partc"
        c["family"] = _family("taskC", "", "")
        c["architecture"] = [f"text+image; {f} fusion; modality dropout p={float(p):g}"
                             for f, p in zip(c["fusion"], c["modality_dropout"])]
        c["score"] = c[ecfg["partc_metric"]]
        c["val_score"] = c["val_score"]
        runs.append(c)
    if not runs:
        raise FileNotFoundError(f"No runs.csv under {rd}: run the pipeline (or `aggregate`/`report-partc`) first")
    runs = pd.concat(runs, ignore_index=True, sort=False)
    over = _job_overheads(jobs, runs, fixed_s)

    seg, meta = [], []
    tcfgs = {t: load_task(t) for t in runs["task"].unique()}
    for _, r in runs.iterrows():
        task = r["task"]
        tcfg = tcfgs[task]
        bs, max_ep = tcfg["training"]["batch_size"], tcfg["training"]["max_epochs"]
        f_s, v_s = over.get(r["job_id"], (0.0, 0.0))
        train_s = 0.0 if pd.isna(r["train_time_s"]) else float(r["train_time_s"])
        for stage, phase, secs, scl in ((r["stage_train"], "train", train_s, "data_runs"),
                                        (r["stage_over"], "overhead", v_s, "data_runs"),
                                        (r["stage_over"], "overhead", f_s, "runs")):
            if secs > 0:
                seg.append({"experiment_id": r["experiment_id"], "stage": stage, "phase": phase,
                            "hardware": hw_train, "seconds": secs, "scaling": scl})
        status, stop = _status(r, max_ep)
        part, task_name = PART[task]
        meta.append({
            "experiment_id": r["experiment_id"], "part": part, "task": task_name, "task_id": task,
            "run_type": r["run_type"], "stage": r["stage_train"], "model": r["model"], "variant": r["variant"],
            "family": r["family"], "architecture": r["architecture"], "seed": _seed_str(r["seed"]),
            "purpose": ("modality-dropout rate tuning (validation only)" if r["run_type"] == "exploratory"
                        else "final comparison run"),
            "n_train": int(r["n_train"]), "dataset_fraction": 1.0,
            "epochs_completed": 0 if pd.isna(r["epochs_run"]) else int(r["epochs_run"]),
            "stopping_point": stop, "batch_size": bs if train_s > 0 else "",
            "train_s": train_s, "overhead_s": f_s + v_s,
            "val_macro_f1": r["val_score"],
            "test_macro_f1": r["score"] if r["run_type"] == "final" else np.nan,
            "status": status,
            "cache_used": ("yes: cached ResNet18 image features; image encoder not re-run" if r["model"] != "majority"
                           else "n/a (no model)"),
            "rerun_reason": "", "notes": "",
        })

    # Shared pipeline stages from the cloud log (not tied to one model).
    if clog:
        day = clog.get("started_utc", "")[:10].replace("-", "")
        prep = float(clog.get("setup", {}).get("prepare_s", 0.0))
        ext = float(clog.get("extract_wall_s", clog.get("extract", {}).get("extract_stage_s", 0.0)))
        fin = float(sum(clog.get("finalize", {}).values()))
        dl = float(clog.get("setup", {}).get("download_s", 0.0))
        t0 = datetime.fromisoformat(clog["started_utc"].replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(clog["finished_utc"].replace("Z", "+00:00"))
        orch = max((t1 - t0).total_seconds() - dl, 0.0)  # download time is outside the boundary
        n_img = clog.get("extract", {}).get("feature_meta", {}).get("n_images")
        infra = [
            (f"modal_{day}_prepare", "data_prep", "cpu_job", "modal_cpu8", prep, "data",
             "image decode check in `prepare` (download itself excluded)", "no: decodes every image once"),
            (f"modal_{day}_extract", "data_prep", "extract", "modal_t4_extract", ext, "data",
             f"frozen ResNet18 feature extraction ({n_img} images)", "no: builds the reusable feature cache"),
            (f"modal_{day}_finalize", "artefacts", "cpu_job", "modal_cpu4", fin, "fixed",
             "aggregate, tables, figures, error export, output check, Part C report", "yes: reads saved predictions"),
            (f"modal_{day}_orchestrator", "orchestration", "orchestrator", "modal_orchestrator", orch, "data",
             "pipeline orchestrator waiting on the other stages (download time excluded)", "n/a"),
        ]
        for eid, stage, phase, hw, secs, scl, purpose, cache in infra:
            seg.append({"experiment_id": eid, "stage": stage, "phase": phase, "hardware": hw,
                        "seconds": secs, "scaling": scl})
            meta.append({"experiment_id": eid, "part": "A+B+C", "task": "shared", "task_id": "shared",
                         "run_type": "final", "stage": stage, "model": "", "variant": "", "family": "shared pipeline (data prep, reports, orchestration)",
                         "architecture": "", "seed": "", "purpose": purpose,
                         "n_train": "", "dataset_fraction": 1.0, "epochs_completed": "", "stopping_point": "",
                         "batch_size": "", "train_s": 0.0, "overhead_s": secs, "val_macro_f1": np.nan,
                         "test_macro_f1": np.nan, "status": "completed", "cache_used": cache,
                         "rerun_reason": "", "notes": ""})
        if ctx["failed_jobs"]:
            ctx["notes"].append(f"compute_log lists failed jobs with no timing: {ctx['failed_jobs']}")

    # Hand-entered runs (debug, smoke tests, failed, exploratory runs outside results/).
    man_path = Path(ecfg["paths"]["manual_runs"])
    n_manual = 0
    if man_path.exists():
        man = read_table(man_path)
        man = man[man["experiment_id"].fillna("").str.strip().ne("")]
        n_manual = len(man)
        for _, r in man.iterrows():
            hw = r["hardware"]
            if hw not in ecfg["hardware"]:
                raise KeyError(f"{man_path}: run {r['experiment_id']} uses unknown hardware {hw!r}")
            phase = r.get("phase") or ("laptop" if hw == "laptop" else "train")
            stage = r.get("stage") or "development"
            secs = float(r["runtime_s"])
            seg.append({"experiment_id": r["experiment_id"], "stage": stage, "phase": phase, "hardware": hw,
                        "seconds": secs, "scaling": "fixed" if r.get("scaling") == "fixed" else "data_runs"})
            frac = r.get("dataset_fraction") or ""
            meta.append({
                "experiment_id": r["experiment_id"], "part": r.get("part", ""), "task": r.get("task", ""),
                "task_id": "manual", "run_type": r["run_type"], "stage": stage, "model": r.get("model", ""),
                "variant": r.get("model", ""), "family": "development", "architecture": "",
                "seed": r.get("seed", ""), "purpose": r.get("purpose", ""), "n_train": r.get("n_train", ""),
                "dataset_fraction": frac, "epochs_completed": r.get("epochs", ""), "stopping_point": "",
                "batch_size": r.get("batch_size", ""), "train_s": secs, "overhead_s": 0.0,
                "val_macro_f1": pd.to_numeric(r.get("val_macro_f1"), errors="coerce"),
                "test_macro_f1": np.nan, "status": r.get("status", ""), "cache_used": r.get("cache_used", ""),
                "rerun_reason": r.get("rerun_reason", ""), "notes": r.get("notes", ""),
            })
    ctx["n_manual"] = n_manual
    if n_manual == 0:
        ctx["notes"].append(f"No hand-entered development runs in {man_path}: debug/failed runs are missing.")
    return pd.DataFrame(seg), pd.DataFrame(meta), ctx
