"""Run the whole coursework pipeline (Parts A, B and C1) on Modal, detached from your laptop.

    # one-off checks (CPU, ~2 min): both smoke tests inside the exact cloud image
    MODAL_PROFILE=<profile> modal run modal_app.py::smoke

    # full pipeline; --detach keeps it running if the laptop sleeps or the terminal closes
    MODAL_PROFILE=<profile> modal run --detach modal_app.py::pipeline

    # progress / results
    MODAL_PROFILE=<profile> modal app logs crisismmd-coursework
    MODAL_PROFILE=<profile> modal volume ls crisismmd-coursework /project/results
    MODAL_PROFILE=<profile> modal volume get crisismmd-coursework /project/results ./results_modal

Stages (the orchestrator ``pipeline`` itself runs in the cloud, so nothing depends on the laptop):
  1. setup_data  (CPU)  download splits + images into the Volume (scripts/download_data.py), `prepare`
  2. extract     (T4)   frozen ResNet18 feature cache
  3. train_job   (T4)   19 parallel jobs: one per (task, model[, modality-dropout rate]), 3 seeds each.
                        Each job writes only to /vol/jobs/<job>/ so parallel writers never touch the same file.
  4. finalize    (CPU)  merge jobs into /vol/project/{outputs,results}, then aggregate, tables, figures,
                        error analysis, output checks and the Part C report; timings -> results/compute_log.json,
                        then `energy` (results/energy/) from those timings

GPU choice: T4. Every model here is small (0.8-1.1M trainable parameters, batch 64, cached image features), so
step time is dominated by Python and kernel-launch overhead, not FLOPs: bigger GPUs (L4, A10G, A100, H100) cost
more per second without finishing these runs meaningfully faster. Feature extraction (~12.7k images) is
bounded by JPEG decoding on the CPU workers, not by the GPU.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "crisismmd-coursework"
LOCAL = Path(__file__).resolve().parent
PROJECT = "/root/project"
VOL = "/vol"
DATA_ROOT = f"{VOL}/data/CrisisMMD_v2.0"
GPU = "T4"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)
_ignore = ["**/__pycache__", "**/*.pyc"]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(LOCAL / "requirements.txt"))
    .pip_install("huggingface_hub>=0.30")
    .env({"PYTHONUNBUFFERED": "1", "PYTHONPATH": PROJECT})
    .add_local_dir(LOCAL / "crisismmd", f"{PROJECT}/crisismmd", ignore=_ignore)
    .add_local_dir(LOCAL / "configs", f"{PROJECT}/configs", ignore=_ignore)
    .add_local_dir(LOCAL / "scripts", f"{PROJECT}/scripts", ignore=_ignore)
    .add_local_dir(LOCAL / "tests", f"{PROJECT}/tests", ignore=_ignore)
    .add_local_file(LOCAL / "run_all.py", f"{PROJECT}/run_all.py")
)

COMMON = [f"paths.data_root={DATA_ROOT}", f"paths.processed_dir={VOL}/data/processed",
          f"paths.feature_cache={VOL}/features/resnet18_imagenet1k_v1.npz"]


def _sets(extra: list[str]) -> list[str]:
    out = []
    for s in COMMON + extra:
        out += ["--set", s]
    return out


def _run(args: list[str]) -> float:
    print("$", " ".join(args), flush=True)
    t0 = time.time()
    subprocess.run(args, check=True, cwd=PROJECT)
    return round(time.time() - t0, 1)


def _configs() -> Path:
    """configs/ inside the container (mounted at PROJECT) or next to this file locally."""
    return Path(PROJECT, "configs") if Path(PROJECT, "configs").exists() else LOCAL / "configs"


def job_specs() -> list[dict]:
    """One job per (task, model) for Parts A/B and per (model, modality-dropout rate) for Part C."""
    import yaml
    specs = []
    for task in ("taskA", "taskB"):
        cfg = yaml.safe_load((_configs() / "tasks" / f"{task}.yaml").read_text())
        for m in cfg["task"]["experiments"]:
            specs.append({"id": f"{task}__{m}", "kind": "matrix", "task": task, "model": m})
    c = yaml.safe_load((_configs() / "tasks" / "taskC.yaml").read_text())
    for m in c["task"]["experiments"]:
        exp = yaml.safe_load((_configs() / "experiments" / f"taskC_{m}.yaml").read_text())
        if exp["experiment"]["modality_dropout"]:
            for p in c["partc"]["modality_dropout_grid"]:
                specs.append({"id": f"taskC__{m}__p{int(round(p * 100)):02d}", "kind": "partc", "model": m, "p": p})
        else:
            specs.append({"id": f"taskC__{m}", "kind": "partc", "model": m, "p": None})
    return specs


# ----------------------------------------------------------------------------- stages
@app.function(image=image, volumes={VOL: volume}, cpu=8, memory=8192, timeout=4 * 3600,
              retries=modal.Retries(max_retries=2, initial_delay=10.0))
def setup_data() -> dict:
    volume.reload()
    t = {}
    marker = Path(DATA_ROOT) / "download_manifest.json"
    done = marker.exists() and json.loads(marker.read_text()).get("n_images_missing", 1) == 0
    if not done:
        # Archive parts live on the Volume (committed in the background), so a restarted container resumes them.
        t["download_s"] = _run(["python", "scripts/download_data.py", "--dest", DATA_ROOT, "--tmp", f"{VOL}/data/_downloads"])
        volume.commit()
    else:
        print("Data already downloaded:", marker.read_text(), flush=True)
    t["prepare_s"] = _run(["python", "-m", "crisismmd", "prepare"] + _sets(["data.check_workers=16"]))
    volume.commit()
    t["download_manifest"] = json.loads(marker.read_text())
    return t


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, cpu=8, memory=16384, timeout=2 * 3600)
def extract() -> dict:
    volume.reload()
    s = _run(["python", "-m", "crisismmd", "extract-features"] + _sets(["image.extract_num_workers=8"]))
    volume.commit()
    meta = json.loads(Path(f"{VOL}/features/resnet18_imagenet1k_v1.meta.json").read_text())
    return {"extract_stage_s": s, "feature_meta": meta}


@app.function(image=image, gpu=GPU, volumes={VOL: volume}, cpu=4, memory=16384, timeout=3 * 3600,
              max_containers=20, retries=modal.Retries(max_retries=1, initial_delay=10.0))
def train_job(spec: dict) -> dict:
    volume.reload()
    root = Path(f"{VOL}/jobs/{spec['id']}")
    shutil.rmtree(root, ignore_errors=True)  # a retried job starts clean
    sets = _sets([f"paths.outputs_dir={root}/outputs", f"paths.results_dir={root}/results"])
    if spec["kind"] == "matrix":
        cmd = ["python", "-m", "crisismmd", "run-matrix", "--task", spec["task"], "--models", spec["model"]] + sets
    else:
        cmd = ["python", "-m", "crisismmd", "run-partc", "--models", spec["model"]] + \
              (["--p", str(spec["p"])] if spec["p"] else []) + sets
    elapsed = _run(cmd)
    import torch
    info = {**spec, "job_wall_s": elapsed, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""}
    (root / "job.json").write_text(json.dumps(info, indent=2))
    volume.commit()
    return info


def _merge_jobs(project: Path) -> None:
    for sub in ("outputs", "results"):
        shutil.rmtree(project / sub, ignore_errors=True)
        (project / sub).mkdir(parents=True)
    for job in sorted(Path(f"{VOL}/jobs").iterdir()):
        for sub in ("outputs", "results"):
            if (job / sub).exists():
                shutil.copytree(job / sub, project / sub, dirs_exist_ok=True)
        prefix = f"{job}/"
        for rj in (project / "outputs" / "runs").rglob("run.json"):
            txt = rj.read_text()
            if prefix in txt:  # make paths portable: outputs/runs/..., results/...
                rj.write_text(txt.replace(prefix, ""))


@app.function(image=image, volumes={VOL: volume}, cpu=4, memory=16384, timeout=2 * 3600)
def finalize(timings: dict) -> dict:
    volume.reload()
    project = Path(f"{VOL}/project")
    _merge_jobs(project)
    sets = _sets([f"paths.outputs_dir={project}/outputs", f"paths.results_dir={project}/results"])
    t = {}
    for name in ("aggregate", "figures", "export-errors", "check-outputs", "report-partc"):
        t[f"{name}_s"] = _run(["python", "-m", "crisismmd", name] + sets)
    res = project / "results"
    dp = res / "data_prep"
    dp.mkdir(parents=True, exist_ok=True)
    for src in (f"{VOL}/data/processed/data_report.json", f"{VOL}/data/processed/exclusions_applied.txt",
                f"{VOL}/features/resnet18_imagenet1k_v1.meta.json", f"{DATA_ROOT}/download_manifest.json"):
        if Path(src).exists():
            shutil.copy2(src, dp / Path(src).name)
    jobs = [json.loads(p.read_text()) for p in sorted(Path(f"{VOL}/jobs").glob("*/job.json"))]
    log = {**timings, "finalize": t, "jobs": jobs, "gpu_type": GPU,
           "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (res / "compute_log.json").write_text(json.dumps(log, indent=2))
    # Environmental-impact estimates need the compute log, so they run last.
    _run(["python", "-m", "crisismmd", "energy", "--set", f"paths.results_dir={project}/results"])
    (project / "PIPELINE_DONE").write_text(log["finished_utc"])
    volume.commit()
    return log


@app.function(image=image, timeout=8 * 3600, cpu=1, memory=1024)
def pipeline(skip_setup: bool = False) -> dict:
    """Cloud-side orchestrator: safe to run with `modal run --detach`."""
    t0 = time.time()
    timings: dict = {"started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if not skip_setup:
        s = time.time()
        timings["setup"] = setup_data.remote()
        timings["setup_wall_s"] = round(time.time() - s, 1)
        s = time.time()
        timings["extract"] = extract.remote()
        timings["extract_wall_s"] = round(time.time() - s, 1)
    specs = job_specs()
    s = time.time()
    outs = list(train_job.map(specs, return_exceptions=True))
    timings["training_wall_s"] = round(time.time() - s, 1)
    failed = [(sp["id"], repr(o)) for sp, o in zip(specs, outs) if isinstance(o, Exception)]
    if failed:
        print("FAILED JOBS:", failed, flush=True)
        timings["failed_jobs"] = failed
    s = time.time()
    log = finalize.remote(timings)
    log["finalize_wall_s"] = round(time.time() - s, 1)
    log["total_wall_s"] = round(time.time() - t0, 1)
    print(json.dumps({k: v for k, v in log.items() if k != "jobs"}, indent=2), flush=True)
    return log


@app.function(image=image, cpu=4, memory=8192, timeout=1800)
def smoke() -> None:
    _run(["python", "tests/test_smoke.py"])
    _run(["python", "tests/test_partc_smoke.py"])
    print("versions:", subprocess.run(["python", "-c", "import torch, pandas, numpy, sklearn; "
                                       "print(torch.__version__, pandas.__version__, numpy.__version__, "
                                       "sklearn.__version__)"], capture_output=True, text=True).stdout, flush=True)
