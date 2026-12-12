"""Majority-class baseline, fitted on training labels. It is deterministic, so it has no seed."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from crisismmd.config import save_config
from crisismmd.data.datasets import TaskData
from crisismmd.eval.metrics import compute_all
from crisismmd.io_utils import write_csv, write_json
from crisismmd.repro import hardware_info, resolve_device
from crisismmd.training.trainer import experiment_meta, predictions_frame, predictions_path, run_dir

log = logging.getLogger("crisismmd")


def run_majority(cfg: dict, data: TaskData | None = None) -> dict:
    meta = experiment_meta(cfg)
    if data is None:
        data = TaskData(cfg, load_image=False)
    classes = data.classes
    counts = data.class_counts("train")
    majority = int(np.argmax(counts))  # ties -> first in class order
    prior = counts / counts.sum()
    pos = cfg["task"].get("positive_class")
    out_dir = run_dir(cfg, meta["model"], None)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, metrics = [], {}
    for split in ("dev", "test"):
        sd = data.splits[split]
        probs = np.tile(prior, (len(sd), 1))
        # Store the training prior as the "probabilities"; its argmax is the majority class.
        frames.append(predictions_frame(sd, probs, classes))
        metrics[split] = compute_all(sd.y.numpy(), np.full(len(sd), majority), classes, pos)
    write_csv(pd.concat(frames), predictions_path(cfg, meta["model"], None))
    save_config(cfg, out_dir / "config.yaml")
    record = {
        **meta,
        "seed": None,
        "majority_class": classes[majority],
        "val_macro_f1": metrics["dev"]["macro_f1"],
        "val_accuracy": metrics["dev"]["accuracy"],
        "selected_epoch": None,
        "epochs_run": 0,
        **{f"val_{k}": v for k, v in metrics["dev"].items() if k not in ("macro_f1", "accuracy")},
        **{f"test_{k}": v for k, v in metrics["test"].items()},
        "trainable_params": 0,
        "frozen_params": 0,
        "vocab_size": None,
        "train_time_s": 0.0,
        **hardware_info(resolve_device("cpu")),
        **{f"n_{k}": v for k, v in data.sizes().items()},
        "data_hash": data.data_hash,
        "class_weights": None,
        "train_class_counts": counts.tolist(),
        "eval_log": [["dev", "final"], ["test", "final"]],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_dir": str(out_dir),
        "predictions_file": str(predictions_path(cfg, meta["model"], None)),
    }
    write_json(record, out_dir / "run.json")
    log.info("[%s/majority] class=%s val macroF1 %.4f", meta["task"], classes[majority], record["val_macro_f1"])
    return record
