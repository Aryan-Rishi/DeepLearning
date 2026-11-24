"""Train one (task, model, seed) run.

Early stopping: after each epoch the model is evaluated on the DEV split only. If dev macro-F1
improves strictly (> best + min_delta) the state_dict is copied as the best checkpoint and the
patience counter resets; otherwise the counter increments; training stops when it reaches
``training.patience`` or after ``training.max_epochs``. Ties keep the earlier epoch.
The best state is restored, saved, and only THEN are dev and test predicted (test exactly once).

``train_time_s``: perf_counter from the start of epoch 1 to the end of the last epoch (training
plus per-epoch dev evaluation); excludes data loading, vocab building, model construction and
final test inference.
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

from crisismmd.config import save_config
from crisismmd.data.datasets import SplitData, TaskData, iter_batches
from crisismmd.eval.metrics import compute_all
from crisismmd.io_utils import run_tag, write_csv, write_json
from crisismmd.models.classifier import build_model, count_frozen, count_trainable
from crisismmd.repro import configure_threads, hardware_info, resolve_device, seed_everything
from crisismmd.training.losses import build_criterion

log = logging.getLogger("crisismmd")


# ----------------------------------------------------------------------------- paths
def run_dir(cfg: dict, model: str, seed) -> Path:
    base = Path(cfg["paths"]["outputs_dir"]) / "runs" / cfg["task"]["name"] / model
    return base if seed is None else base / f"seed{int(seed)}"


def results_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["results_dir"])


def predictions_path(cfg: dict, model: str, seed) -> Path:
    return results_dir(cfg) / "predictions" / f"{run_tag(cfg['task']['name'], model, seed)}.csv"


def curve_path(cfg: dict, model: str, seed, ext: str) -> Path:
    return results_dir(cfg) / "curves" / f"{run_tag(cfg['task']['name'], model, seed)}.{ext}"


def experiment_meta(cfg: dict) -> dict:
    exp = cfg["experiment"]
    mods = [m for m, on in (("text", bool(exp["text_encoder"])), ("image", bool(exp["use_image"]))) if on]
    return {"task": cfg["task"]["name"], "model": exp["name"], "text_encoder": exp["text_encoder"] or "none",
            "modalities": "+".join(mods) if mods else "none", "loss": cfg["loss"]["type"]}


# ----------------------------------------------------------------------------- prediction
def _forward(model, batch, device):
    return model(tokens=batch["tokens"].to(device), lengths=batch["lengths"].to(device),
                 image=batch["image"].to(device) if batch["image"] is not None else None)


@torch.no_grad()
def predict(model, sd: SplitData, cfg: dict, device, criterion=None) -> tuple[np.ndarray, float, float]:
    """Return (probabilities N x C, mean criterion loss, mean unweighted CE)."""
    model.eval()
    probs, num, den, ce_sum = [], 0.0, 0.0, 0.0
    weight = getattr(criterion, "weight", None) if criterion is not None else None
    for b in iter_batches(sd, cfg["training"]["eval_batch_size"], cfg["training"]["min_batch_len"]):
        logits = _forward(model, b, device)
        y = b["y"].to(device)
        per_ex = F.cross_entropy(logits, y, reduction="none")
        # Criterion loss over the whole split: sum(w_y * l) / sum(w_y)  (w = 1 for plain CE),
        # matching nn.CrossEntropyLoss(weight=...) 'mean' reduction on the full split.
        w = weight[y] if weight is not None else torch.ones_like(per_ex)
        num += float((per_ex * w).sum())
        den += float(w.sum())
        ce_sum += float(per_ex.sum())
        probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    n = max(len(sd), 1)
    return np.concatenate(probs).astype(np.float64), num / max(den, 1e-12), ce_sum / n


def predictions_frame(sd: SplitData, probs: np.ndarray, classes: list[str]) -> pd.DataFrame:
    pred = probs.argmax(axis=1)
    gold = sd.y.numpy()
    df = pd.DataFrame({
        "split": sd.name,
        "row_idx": sd.frame["row_idx"].astype(int).to_numpy(),
        "tweet_id": sd.frame["tweet_id"].astype(str).to_numpy(),
        "image_id": sd.frame["image_id"].astype(str).to_numpy(),
        "gold": [classes[i] for i in gold],
        "gold_idx": gold,
        "pred": [classes[i] for i in pred],
        "pred_idx": pred,
        "correct": pred == gold,
    })
    for j, c in enumerate(classes):
        df[f"prob_{c}"] = probs[:, j]
    return df


# ----------------------------------------------------------------------------- training
def train_one_run(cfg: dict, seed: int, data: TaskData | None = None) -> dict:
    meta = experiment_meta(cfg)
    task, model_name = meta["task"], meta["model"]
    tcfg = cfg["training"]
    seed_everything(seed, cfg.get("deterministic", True))
    configure_threads(cfg.get("num_threads"))
    device = resolve_device(cfg["device"])
    if data is None:
        data = TaskData(cfg, load_image=bool(cfg["experiment"]["use_image"]))
    classes = data.classes
    train, dev, test = data.splits["train"], data.splits["dev"], data.splits["test"]
    if cfg["experiment"]["use_image"] and train.image is None:
        raise ValueError("Model needs image features but TaskData was built without them")

    seed_everything(seed, cfg.get("deterministic", True))
    model = build_model(cfg, len(data.vocab), len(classes), seed).to(device)
    criterion, weights = build_criterion(cfg, data.class_counts("train"), device)
    if tcfg["optimizer"] != "adam":
        raise ValueError("Only Adam is configured for this coursework")
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    gen = torch.Generator().manual_seed(seed)

    out_dir = run_dir(cfg, model_name, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("[%s/%s seed %d] params=%d device=%s train=%d dev=%d test=%d", task, model_name, seed,
             count_trainable(model), device, len(train), len(dev), len(test))

    best_f1, best_state, best_epoch, bad = -1.0, None, 0, 0
    curve, eval_log = [], []
    t_start = time.perf_counter()
    for epoch in range(1, tcfg["max_epochs"] + 1):
        t_ep = time.perf_counter()
        model.train()
        loss_sum, n_seen = 0.0, 0
        for b in iter_batches(train, tcfg["batch_size"], tcfg["min_batch_len"], shuffle=True, generator=gen):
            logits = _forward(model, b, device)
            loss = criterion(logits, b["y"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            loss_sum += loss.item() * len(b["y"])
            n_seen += len(b["y"])
        probs, val_loss, val_ce = predict(model, dev, cfg, device, criterion)
        eval_log.append(["dev", epoch])
        m = compute_all(dev.y.numpy(), probs.argmax(1), classes)
        improved = m["macro_f1"] > best_f1 + tcfg["min_delta"]
        if improved:
            best_f1, best_epoch, bad = m["macro_f1"], epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        curve.append({"epoch": epoch, "train_loss": loss_sum / n_seen, "val_loss": val_loss, "val_ce": val_ce,
                      "val_macro_f1": m["macro_f1"], "val_accuracy": m["accuracy"],
                      "epoch_time_s": time.perf_counter() - t_ep, "is_best": False})
        log.info("  epoch %2d train_loss %.4f val_loss %.4f val_macroF1 %.4f%s", epoch, loss_sum / n_seen,
                 val_loss, m["macro_f1"], " *" if improved else "")
        if bad >= tcfg["patience"]:
            break
    train_time = time.perf_counter() - t_start
    for row in curve:
        row["is_best"] = row["epoch"] == best_epoch

    # ---- restore best, save checkpoint, then final dev + test predictions
    model.load_state_dict(best_state)
    ckpt = {
        "state_dict": model.state_dict(),
        "vocab": data.vocab.to_dict(),
        "classes": classes,
        "standardizer": data.standardizer.to_dict() if (data.standardizer and cfg["experiment"]["use_image"]) else None,
        "config": cfg,
        "seed": seed,
        "selected_epoch": best_epoch,
        "val_macro_f1": best_f1,
    }
    torch.save(ckpt, out_dir / "model_best.pt")
    data.vocab.save(out_dir / "vocab.json")
    save_config(cfg, out_dir / "config.yaml")

    dev_probs, _, _ = predict(model, dev, cfg, device, criterion)
    eval_log.append(["dev", "final"])
    test_probs, _, _ = predict(model, test, cfg, device, criterion)
    eval_log.append(["test", "final"])
    pos = cfg["task"].get("positive_class")
    val_m = compute_all(dev.y.numpy(), dev_probs.argmax(1), classes, pos)
    test_m = compute_all(test.y.numpy(), test_probs.argmax(1), classes, pos)
    if abs(val_m["macro_f1"] - best_f1) > 1e-9:
        log.warning("Final dev macro-F1 %.6f differs from best epoch %.6f", val_m["macro_f1"], best_f1)

    preds = pd.concat([predictions_frame(dev, dev_probs, classes), predictions_frame(test, test_probs, classes)])
    write_csv(preds, predictions_path(cfg, model_name, seed))
    curve_df = pd.DataFrame(curve)
    write_csv(curve_df, curve_path(cfg, model_name, seed, "csv"))
    write_csv(curve_df, out_dir / "curve.csv")
    from crisismmd.eval.figures import plot_learning_curve
    plot_learning_curve(curve_df, f"{task} {model_name} seed {seed}", curve_path(cfg, model_name, seed, "png"))

    record = {
        **meta,
        "seed": seed,
        "val_macro_f1": best_f1,
        "val_accuracy": val_m["accuracy"],
        "selected_epoch": best_epoch,
        "epochs_run": len(curve),
        "stopped_early": len(curve) < tcfg["max_epochs"],
        **{f"val_{k}": v for k, v in val_m.items() if k not in ("macro_f1", "accuracy")},
        **{f"test_{k}": v for k, v in test_m.items()},
        "trainable_params": count_trainable(model),
        "frozen_params": count_frozen(cfg),
        "vocab_size": len(data.vocab),
        "train_time_s": round(train_time, 3),
        **hardware_info(device),
        **{f"n_{k}": v for k, v in data.sizes().items()},
        "data_hash": data.data_hash,
        "class_weights": weights,
        "train_class_counts": data.class_counts("train").tolist(),
        "eval_log": eval_log,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_dir": str(out_dir),
        "predictions_file": str(predictions_path(cfg, model_name, seed)),
    }
    write_json(record, out_dir / "run.json")
    log.info("[%s/%s seed %d] best epoch %d val macroF1 %.4f | %.1fs", task, model_name, seed, best_epoch,
             best_f1, train_time)
    return record
