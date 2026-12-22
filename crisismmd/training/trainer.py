"""Train and evaluate one (task, model, seed) run.

We early-stop on dev macro-F1 with patience 3; a tie keeps the earlier epoch. Test is only predicted
once, after the best weights are restored, so it can't influence model selection. `eval_log` in
run.json records every evaluation to show this.

train_time_s covers the epoch loop (training plus per-epoch dev evaluation), not data loading, model
construction or the final test pass.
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


def _forward(model, batch, device):
    return model(tokens=batch["tokens"].to(device), lengths=batch["lengths"].to(device),
                 image=batch["image"].to(device) if batch["image"] is not None else None)


@torch.no_grad()
def predict(
    model,
    split_data: SplitData,
    cfg: dict,
    device,
    criterion=None,
) -> tuple[np.ndarray, float, float]:
    """Return class probabilities, the mean training-criterion loss and the mean unweighted CE."""
    model.eval()
    probabilities = []
    weighted_loss_sum = 0.0
    weight_sum = 0.0
    cross_entropy_sum = 0.0
    class_weights = getattr(criterion, "weight", None) if criterion is not None else None

    for batch in iter_batches(
        split_data,
        cfg["training"]["eval_batch_size"],
        cfg["training"]["min_batch_len"],
    ):
        logits = _forward(model, batch, device)
        labels = batch["y"].to(device)
        per_example_loss = F.cross_entropy(logits, labels, reduction="none")
        # Accumulate sum(w_y * loss) / sum(w_y) so the dev loss matches what weighted CE optimises
        # (w = 1 for plain CE). Averaging per-batch means would weight batches unevenly.
        sample_weights = (
            class_weights[labels]
            if class_weights is not None
            else torch.ones_like(per_example_loss)
        )
        weighted_loss_sum += float((per_example_loss * sample_weights).sum())
        weight_sum += float(sample_weights.sum())
        cross_entropy_sum += float(per_example_loss.sum())
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())

    sample_count = max(len(split_data), 1)
    mean_weighted_loss = weighted_loss_sum / max(weight_sum, 1e-12)
    mean_cross_entropy = cross_entropy_sum / sample_count
    return np.concatenate(probabilities).astype(np.float64), mean_weighted_loss, mean_cross_entropy


def predictions_frame(
    split_data: SplitData,
    probabilities: np.ndarray,
    classes: list[str],
) -> pd.DataFrame:
    predicted_labels = probabilities.argmax(axis=1)
    gold_labels = split_data.y.numpy()
    predictions = pd.DataFrame({
        "split": split_data.name,
        "row_idx": split_data.frame["row_idx"].astype(int).to_numpy(),
        "tweet_id": split_data.frame["tweet_id"].astype(str).to_numpy(),
        "image_id": split_data.frame["image_id"].astype(str).to_numpy(),
        "gold": [classes[index] for index in gold_labels],
        "gold_idx": gold_labels,
        "pred": [classes[index] for index in predicted_labels],
        "pred_idx": predicted_labels,
        "correct": predicted_labels == gold_labels,
    })
    for class_index, class_name in enumerate(classes):
        predictions[f"prob_{class_name}"] = probabilities[:, class_index]

    return predictions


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
    train_data = data.splits["train"]
    dev_data = data.splits["dev"]
    test_data = data.splits["test"]
    if cfg["experiment"]["use_image"] and train_data.image is None:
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
             count_trainable(model), device, len(train_data), len(dev_data), len(test_data))

    best_f1, best_state, best_epoch, epochs_without_improvement = -1.0, None, 0, 0
    curve, eval_log = [], []
    training_started_at = time.perf_counter()

    for epoch in range(1, tcfg["max_epochs"] + 1):
        epoch_started_at = time.perf_counter()
        model.train()
        loss_sum = 0.0
        examples_seen = 0

        for batch in iter_batches(
            train_data,
            tcfg["batch_size"],
            tcfg["min_batch_len"],
            shuffle=True,
            generator=gen,
        ):
            logits = _forward(model, batch, device)
            loss = criterion(logits, batch["y"].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            opt.step()
            loss_sum += loss.item() * len(batch["y"])
            examples_seen += len(batch["y"])

        probabilities, val_loss, val_ce = predict(model, dev_data, cfg, device, criterion)
        eval_log.append(["dev", epoch])
        metrics = compute_all(dev_data.y.numpy(), probabilities.argmax(1), classes)
        improved = metrics["macro_f1"] > best_f1 + tcfg["min_delta"]

        if improved:
            best_f1 = metrics["macro_f1"]
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {
                name: value.detach().clone()
                for name, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1

        curve.append({
            "epoch": epoch,
            "train_loss": loss_sum / examples_seen,
            "val_loss": val_loss,
            "val_ce": val_ce,
            "val_macro_f1": metrics["macro_f1"],
            "val_accuracy": metrics["accuracy"],
            "epoch_time_s": time.perf_counter() - epoch_started_at,
            "is_best": False,
        })
        log.info(
            "  epoch %2d train_loss %.4f val_loss %.4f val_macroF1 %.4f%s",
            epoch,
            loss_sum / examples_seen,
            val_loss,
            metrics["macro_f1"],
            " *" if improved else "",
        )

        if epochs_without_improvement >= tcfg["patience"]:
            break

    train_time = time.perf_counter() - training_started_at

    for row in curve:
        row["is_best"] = row["epoch"] == best_epoch

    # Restore the best epoch and save it before test is touched.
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

    dev_probs, _, _ = predict(model, dev_data, cfg, device, criterion)
    eval_log.append(["dev", "final"])
    test_probs, _, _ = predict(model, test_data, cfg, device, criterion)
    eval_log.append(["test", "final"])
    pos = cfg["task"].get("positive_class")
    val_m = compute_all(dev_data.y.numpy(), dev_probs.argmax(1), classes, pos)
    test_m = compute_all(test_data.y.numpy(), test_probs.argmax(1), classes, pos)
    if abs(val_m["macro_f1"] - best_f1) > 1e-9:
        log.warning("Final dev macro-F1 %.6f differs from best epoch %.6f", val_m["macro_f1"], best_f1)

    preds = pd.concat([
        predictions_frame(dev_data, dev_probs, classes),
        predictions_frame(test_data, test_probs, classes),
    ])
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
