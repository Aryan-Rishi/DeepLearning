"""Train / evaluate Part C (C1) runs.

Same budget and rules as Part A (Adam lr 1e-3, batch 64, <= 20 epochs, patience 3, grad clip 5,
seeds 0/1/2, test predicted once after selection). Differences, all applied to every C1 model:
  * forward passes take availability indicators; training batches are complete unless modality
    dropout (rate p) removes ONE modality from a random p share of the examples (text or image, 50/50),
    drawn from a seeded generator separate from the shuffling generator;
  * the early-stopping / checkpoint criterion is the MEAN dev macro-F1 over all evaluation
    conditions (complete, 25%/50% missing image, 25%/50% missing text) using the fixed dev masks;
  * after selection, dev and test are predicted once per condition with the fixed masks.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from crisismmd.config import load_experiment, load_task, save_config
from crisismmd.data.datasets import SplitData, TaskData, iter_batches
from crisismmd.eval.metrics import compute_all
from crisismmd.io_utils import read_json, write_csv, write_json
from crisismmd.models.classifier import count_frozen, count_trainable
from crisismmd.partc.masks import availability, make_masks, mask_hash
from crisismmd.partc.model import build_c1_model
from crisismmd.repro import configure_threads, hardware_info, resolve_device, seed_everything
from crisismmd.training.trainer import predictions_frame

log = logging.getLogger("crisismmd")
TASK = "taskC"


# ----------------------------------------------------------------------------- naming / paths
def variant_name(model: str, p: float) -> str:
    return model if not p else f"{model}_p{int(round(p * 100)):02d}"


def partc_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["results_dir"]) / "partC"


def c1_run_dir(cfg: dict, variant: str, seed: int) -> Path:
    return Path(cfg["paths"]["outputs_dir"]) / "runs" / TASK / variant / f"seed{int(seed)}"


def dropout_grid(cfg: dict) -> list[float]:
    return [float(p) for p in cfg["partc"]["modality_dropout_grid"]] if cfg["experiment"]["modality_dropout"] else [0.0]


# ----------------------------------------------------------------------------- prediction
@torch.no_grad()
def predict_c1(model, sd: SplitData, avail: torch.Tensor, cfg: dict, device) -> tuple[np.ndarray, float, float | None]:
    """Return (probabilities N x C, mean CE, mean gate value or None)."""
    model.eval()
    probs, ce_sum, gate_sum, gate_n = [], 0.0, 0.0, 0
    for b in iter_batches(sd, cfg["training"]["eval_batch_size"], cfg["training"]["min_batch_len"]):
        a = avail[b["idx"]].to(device)
        logits = model(b["tokens"].to(device), b["lengths"].to(device), b["image"].to(device), a)
        ce_sum += float(F.cross_entropy(logits, b["y"].to(device), reduction="sum"))
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        if model.last_gate is not None:
            gate_sum += float(model.last_gate.mean(dim=1).sum())
            gate_n += len(b["idx"])
    n = max(len(sd), 1)
    return np.concatenate(probs).astype(np.float64), ce_sum / n, (gate_sum / gate_n if gate_n else None)


def _drop_modalities(batch_size: int, p: float, gen: torch.Generator) -> torch.Tensor:
    a = torch.ones(batch_size, 2)
    if p > 0:
        hit = torch.rand(batch_size, generator=gen) < p
        text = torch.rand(batch_size, generator=gen) < 0.5
        a[hit & text, 0] = 0.0
        a[hit & ~text, 1] = 0.0
    return a


# ----------------------------------------------------------------------------- one run
def train_c1_run(cfg: dict, seed: int, p: float, data: TaskData, masks: pd.DataFrame) -> dict:
    exp, tcfg = cfg["experiment"], cfg["training"]
    model_name, variant = exp["name"], variant_name(exp["name"], p)
    conditions = cfg["partc"]["conditions"]
    classes = data.classes
    seed_everything(seed, cfg.get("deterministic", True))
    configure_threads(cfg.get("num_threads"))
    device = resolve_device(cfg["device"])
    train, dev, test = data.splits["train"], data.splits["dev"], data.splits["test"]
    avail = {(s, c["name"]): torch.from_numpy(availability(masks, data, s, c)) for s in ("dev", "test")
             for c in conditions}

    seed_everything(seed, cfg.get("deterministic", True))
    model = build_c1_model(cfg, len(data.vocab), len(classes), seed).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    shuffle_gen = torch.Generator().manual_seed(seed)
    md_gen = torch.Generator().manual_seed(10_000 + seed)
    out_dir = c1_run_dir(cfg, variant, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("[%s/%s seed %d] params=%d device=%s p=%.2f", TASK, variant, seed, count_trainable(model), device, p)

    best, best_state, best_epoch, bad = -1.0, None, 0, 0
    curve, eval_log = [], []
    t_start = time.perf_counter()
    for epoch in range(1, tcfg["max_epochs"] + 1):
        t_ep = time.perf_counter()
        model.train()
        loss_sum, n_seen = 0.0, 0
        for b in iter_batches(train, tcfg["batch_size"], tcfg["min_batch_len"], shuffle=True, generator=shuffle_gen):
            a = _drop_modalities(len(b["y"]), p, md_gen).to(device)
            logits = model(b["tokens"].to(device), b["lengths"].to(device), b["image"].to(device), a)
            loss = criterion(logits, b["y"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            loss_sum += loss.item() * len(b["y"])
            n_seen += len(b["y"])
        row = {"epoch": epoch, "train_loss": loss_sum / n_seen}
        f1s = []
        for c in conditions:
            probs, ce, _ = predict_c1(model, dev, avail[("dev", c["name"])], cfg, device)
            f1 = compute_all(dev.y.numpy(), probs.argmax(1), classes)["macro_f1"]
            row[f"val_macro_f1__{c['name']}"] = f1
            if c["name"] == "complete":
                row["val_loss"] = ce
                row["val_ce"] = ce
            f1s.append(f1)
        eval_log.append(["dev", epoch])
        score = float(np.mean(f1s))
        row["val_macro_f1"] = score  # selection criterion: mean over validation conditions
        improved = score > best + tcfg["min_delta"]
        if improved:
            best, best_epoch, bad = score, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        row.update({"epoch_time_s": time.perf_counter() - t_ep, "is_best": False})
        curve.append(row)
        log.info("  epoch %2d train_loss %.4f val mean-cond macroF1 %.4f%s", epoch, row["train_loss"], score,
                 " *" if improved else "")
        if bad >= tcfg["patience"]:
            break
    train_time = time.perf_counter() - t_start
    for r in curve:
        r["is_best"] = r["epoch"] == best_epoch

    model.load_state_dict(best_state)
    torch.save({"state_dict": model.state_dict(), "vocab": data.vocab.to_dict(), "classes": classes,
                "standardizer": data.standardizer.to_dict() if data.standardizer else None, "config": cfg,
                "seed": seed, "modality_dropout": p, "selected_epoch": best_epoch, "val_score": best},
               out_dir / "model_best.pt")
    data.vocab.save(out_dir / "vocab.json")
    save_config(cfg, out_dir / "config.yaml")

    # ---- final predictions: dev for every condition, then test for every condition (once each)
    rec_metrics, frames = {}, []
    for split, sd in (("dev", dev), ("test", test)):
        for c in conditions:
            a = avail[(split, c["name"])]
            probs, _, gate = predict_c1(model, sd, a, cfg, device)
            eval_log.append([split, f"final:{c['name']}"])
            m = compute_all(sd.y.numpy(), probs.argmax(1), classes, cfg["task"].get("positive_class"))
            pre = "val" if split == "dev" else "test"
            rec_metrics[f"{pre}_macro_f1__{c['name']}"] = m["macro_f1"]
            rec_metrics[f"{pre}_accuracy__{c['name']}"] = m["accuracy"]
            if gate is not None:
                rec_metrics[f"{pre}_mean_gate_text__{c['name']}"] = gate
            fr = predictions_frame(sd, probs, classes)
            fr.insert(1, "condition", c["name"])
            fr.insert(2, "text_available", a[:, 0].numpy().astype(int))
            fr.insert(3, "image_available", a[:, 1].numpy().astype(int))
            frames.append(fr)
    missing = [c["name"] for c in conditions if c.get("drop")]
    for pre in ("val", "test"):
        rec_metrics[f"{pre}_macro_f1__mean_missing"] = float(np.mean([rec_metrics[f"{pre}_macro_f1__{n}"] for n in missing]))
        rec_metrics[f"{pre}_macro_f1__mean_all"] = float(np.mean([rec_metrics[f"{pre}_macro_f1__{c['name']}"]
                                                                   for c in conditions]))
    if abs(rec_metrics["val_macro_f1__mean_all"] - best) > 1e-9:
        log.warning("Final dev score %.6f differs from best epoch %.6f", rec_metrics["val_macro_f1__mean_all"], best)

    pd_dir = partc_dir(cfg)
    tag = f"{TASK}_{variant}_seed{seed}"
    write_csv(pd.concat(frames, ignore_index=True), pd_dir / "predictions" / f"{tag}.csv")
    curve_df = pd.DataFrame(curve)
    write_csv(curve_df, pd_dir / "curves" / f"{tag}.csv")
    write_csv(curve_df, out_dir / "curve.csv")
    from crisismmd.eval.figures import plot_learning_curve
    plot_learning_curve(curve_df, f"{TASK} {variant} seed {seed} (val = mean over conditions)",
                        pd_dir / "curves" / f"{tag}.png")

    record = {
        "task": TASK, "model": model_name, "variant": variant, "fusion": exp["fusion"],
        "modality_dropout": float(p), "seed": seed,
        "val_score": best, "selected_epoch": best_epoch, "epochs_run": len(curve),
        "stopped_early": len(curve) < tcfg["max_epochs"],
        **rec_metrics,
        "trainable_params": count_trainable(model), "frozen_params": count_frozen(cfg),
        "vocab_size": len(data.vocab), "train_time_s": round(train_time, 3), **hardware_info(device),
        **{f"n_{k}": v for k, v in data.sizes().items()},
        "data_hash": data.data_hash, "mask_hash": mask_hash(masks), "eval_log": eval_log,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_dir": str(out_dir), "predictions_file": str(pd_dir / "predictions" / f"{tag}.csv"),
    }
    write_json(record, out_dir / "run.json")
    log.info("[%s/%s seed %d] best epoch %d val score %.4f | test complete %.4f, mean-missing %.4f | %.1fs", TASK,
             variant, seed, best_epoch, best, rec_metrics["test_macro_f1__complete"],
             rec_metrics["test_macro_f1__mean_missing"], train_time)
    return record


# ----------------------------------------------------------------------------- matrix
def run_partc(profile=None, overrides=None, seeds: list[int] | None = None, models: list[str] | None = None,
              p_values: list[float] | None = None, skip_existing: bool = False) -> list[dict]:
    task_cfg = load_task(TASK, profile, overrides)
    models = models or task_cfg["task"]["experiments"]
    seeds = seeds if seeds is not None else task_cfg["seeds"]
    data = TaskData(task_cfg, load_image=True)
    masks = make_masks(data, task_cfg)
    write_csv(masks, partc_dir(task_cfg) / "masks.csv")
    log.info("Part C: %s | vocab %d | data_hash %s | mask_hash %s", data.sizes(), len(data.vocab),
             data.data_hash[:12], mask_hash(masks)[:12])
    records = []
    for m in models:
        cfg = load_experiment(TASK, m, profile, overrides)
        if cfg["experiment"].get("kind") != "c1":
            raise ValueError(f"{m} is not a C1 experiment")
        grid = dropout_grid(cfg)
        if p_values and cfg["experiment"]["modality_dropout"]:
            grid = [p for p in grid if any(abs(p - q) < 1e-9 for q in p_values)]
        for p in grid:
            for s in seeds:
                rj = c1_run_dir(cfg, variant_name(m, p), s) / "run.json"
                if skip_existing and rj.exists():
                    prev = read_json(rj)
                    if prev.get("data_hash") == data.data_hash and prev.get("mask_hash") == mask_hash(masks):
                        log.info("Skipping existing %s seed %s", variant_name(m, p), s)
                        records.append(prev)
                        continue
                records.append(train_c1_run(cfg, int(s), p, data, masks))
    return records
