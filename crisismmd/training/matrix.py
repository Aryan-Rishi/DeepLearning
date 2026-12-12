"""Run every model and seed for a task, sharing one TaskData so all runs see identical data."""
from __future__ import annotations

import logging
from pathlib import Path

from crisismmd.config import load_experiment, load_task
from crisismmd.data.datasets import TaskData
from crisismmd.io_utils import read_json
from crisismmd.training.baselines import run_majority
from crisismmd.training.trainer import run_dir, train_one_run

log = logging.getLogger("crisismmd")


def run_one(task: str, model: str, seed: int | None, profile=None, overrides=None,
            data: TaskData | None = None) -> dict:
    cfg = load_experiment(task, model, profile, overrides)
    if cfg["experiment"]["kind"] == "majority":
        return run_majority(cfg, data)
    return train_one_run(cfg, int(seed), data)


def run_matrix(task: str, profile=None, overrides=None, seeds: list[int] | None = None,
               models: list[str] | None = None, skip_existing: bool = False) -> list[dict]:
    task_cfg = load_task(task, profile, overrides)
    models = models or task_cfg["task"]["experiments"]
    seeds = seeds if seeds is not None else task_cfg["seeds"]
    cfgs = {m: load_experiment(task, m, profile, overrides) for m in models}
    needs_image = any(c["experiment"]["use_image"] for c in cfgs.values())
    data = TaskData(task_cfg, load_image=needs_image)
    log.info("Task %s: %s | vocab %d | data_hash %s", task, data.sizes(), len(data.vocab), data.data_hash[:12])
    records = []
    for m, cfg in cfgs.items():
        run_seeds = [None] if cfg["experiment"]["kind"] == "majority" else seeds
        for s in run_seeds:
            rj = Path(run_dir(cfg, m, s)) / "run.json"
            if skip_existing and rj.exists():
                prev = read_json(rj)
                if prev.get("data_hash") == data.data_hash:
                    log.info("Skipping existing %s/%s seed %s", task, m, s)
                    records.append(prev)
                    continue
            records.append(run_one(task, m, s, profile, overrides, data))
    return records
