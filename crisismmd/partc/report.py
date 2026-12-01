"""Part C (C1) aggregation: tuning on validation, per-condition tables, seed-paired deltas, factorial
effects, gate statistics and figures. Outputs go to ``results/partC/``.

Order (no test data in any choice):
  1. tuning.csv + selection.json from validation scores only: for each modality-dropout model, the
     rate p with the highest mean (over seeds) validation score (mean dev macro-F1 over conditions);
     ties -> smaller p. ``select_rates`` refuses test columns.
  2. Only then test metrics are tabulated for the selected variants.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from crisismmd.eval.metrics import fmt_mean_std
from crisismmd.io_utils import df_to_markdown, read_json, write_csv, write_json, write_text
from crisismmd.partc.train import TASK, partc_dir

log = logging.getLogger("crisismmd")
ROLE = {"c1_concat": "baseline", "c1_concat_md": "ablation (no gate)", "c1_gated": "ablation (no modality dropout)",
        "c1_gated_md": "proposed"}


def load_records(cfg: dict) -> list[dict]:
    root = Path(cfg["paths"]["outputs_dir"]) / "runs" / TASK
    recs = [read_json(p) for p in sorted(root.rglob("run.json"))]
    if not recs:
        raise FileNotFoundError(f"No Part C run.json under {root}")
    for key in ("data_hash", "mask_hash"):
        vals = {r[key] for r in recs}
        if len(vals) != 1:
            raise AssertionError(f"Part C runs disagree on {key}: {vals}")
    return recs


def select_rates(val: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    leaked = [c for c in val.columns if c.startswith("test")]
    if leaked:
        raise AssertionError(f"select_rates must not see test metrics: {leaked}")
    tun = (val.groupby(["model", "variant", "modality_dropout"], sort=True)["val_score"]
           .agg(["mean", "std", "count"]).reset_index()
           .rename(columns={"mean": "val_score_mean", "std": "val_score_std", "count": "n_seeds"}))
    chosen = {}
    for model, g in tun.groupby("model", sort=True):
        g = g.sort_values(["val_score_mean", "modality_dropout"], ascending=[False, True], kind="mergesort")
        top = g.iloc[0]
        chosen[model] = {"variant": top["variant"], "modality_dropout": float(top["modality_dropout"]),
                         "mean_val_score": float(top["val_score_mean"]),
                         "grid": {f"{float(r.modality_dropout):g}": float(r.val_score_mean) for r in g.itertuples()}}
    return tun, chosen


def _ms(v) -> tuple[float, float, str]:
    v = np.asarray(pd.to_numeric(pd.Series(v), errors="coerce").dropna(), dtype=float)
    if not len(v):
        return np.nan, np.nan, "n/a"
    m, s = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    return m, s, fmt_mean_std(m, s, 4)


def aggregate_partc(cfg: dict) -> dict:
    rd = partc_dir(cfg)
    conds = [c["name"] for c in cfg["partc"]["conditions"]]
    cols = conds + ["mean_missing", "mean_all"]
    order = list(cfg["task"]["experiments"])
    baseline, proposed = cfg["partc"]["baseline"], cfg["partc"]["proposed"]
    recs = load_records(cfg)

    # ---- 1. validation-only selection of the modality-dropout rate
    val = pd.DataFrame([{k: r[k] for k in ("model", "variant", "modality_dropout", "seed", "val_score")} for r in recs])
    tuning, chosen = select_rates(val)
    write_csv(tuning, rd / "tuning.csv")
    write_text("# Part C: modality-dropout rate tuning (validation only)\n\nScore = mean dev macro-F1 over the "
               "five validation conditions, mean ± std over seeds. Highest mean wins; ties -> smaller p.\n\n"
               + df_to_markdown(tuning), rd / "tuning.md")
    selection = {"rule": "per model: modality-dropout rate with the highest mean (over seeds) validation score; "
                         "validation score = mean dev macro-F1 over all conditions; ties -> smaller rate",
                 "selected": chosen, "baseline": baseline, "proposed": proposed}
    write_json(selection, rd / "selection.json")

    # ---- 2. runs.csv (all variants) — test metrics loaded only now
    flat = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()} for r in recs]
    runs = pd.DataFrame(flat)
    lead = ["task", "model", "variant", "fusion", "modality_dropout", "seed", "val_score", "selected_epoch",
            "epochs_run"] + [f"test_macro_f1__{c}" for c in cols] + ["trainable_params", "train_time_s", "device", "gpu"]
    lead = [c for c in lead if c in runs.columns]
    runs = runs[lead + sorted(c for c in runs.columns if c not in lead)]
    runs = runs.sort_values(["model", "modality_dropout", "seed"], key=lambda s: s.map(
        {m: i for i, m in enumerate(order)}) if s.name == "model" else s).reset_index(drop=True)
    write_csv(runs, rd / "runs.csv")

    sel_variants = {m: chosen[m]["variant"] for m in order if m in chosen}
    sel = runs[runs["variant"].isin(sel_variants.values())]

    # ---- 3. main table (test macro-F1 per condition, mean ± std over seeds)
    main_rows, main_num = [], []
    for m in order:
        g = sel[sel["model"] == m]
        if g.empty:
            continue
        row = {"model": m, "role": ROLE.get(m, ""), "fusion": g["fusion"].iloc[0],
               "modality_dropout_p": float(g["modality_dropout"].iloc[0]), "n_seeds": len(g),
               "trainable_params": int(g["trainable_params"].iloc[0])}
        num = {"model": m}
        for c in cols:
            mean, std, txt = _ms(g[f"test_macro_f1__{c}"])
            row[c] = txt
            num[f"{c}_mean"], num[f"{c}_std"] = mean, std
        row["val_score"] = _ms(g["val_score"])[2]
        row["train_time_s"] = _ms(g["train_time_s"])[2]
        main_rows.append(row)
        main_num.append(num)
    main = pd.DataFrame(main_rows)
    main_numeric = pd.DataFrame(main_num)
    write_csv(main_numeric, rd / "main_numeric.csv")
    note = ("Test macro-F1 (mean ± std over seeds 0, 1, 2) under each condition with identical fixed masks. "
            "mean_missing = mean of the four missing-modality conditions; mean_all = mean of all five. "
            "Modality-dropout rate chosen on validation only (see tuning.md). Missing modalities are zeroed and "
            "every model receives availability indicators.")
    write_csv(main, rd / "main.csv")
    write_text(f"# Part C (C1): test macro-F1 by condition\n\n{note}\n\n" + df_to_markdown(main), rd / "main.md")

    # ---- 4. seed-paired deltas vs the baseline
    base = sel[sel["model"] == baseline].set_index("seed")
    drows = []
    for m in order:
        if m == baseline:
            continue
        g = sel[sel["model"] == m].set_index("seed")
        common = sorted(set(g.index) & set(base.index))
        row = {"model": m, "role": ROLE.get(m, ""), "seeds": len(common)}
        for c in cols:
            d = [float(g.at[s, f"test_macro_f1__{c}"]) - float(base.at[s, f"test_macro_f1__{c}"]) for s in common]
            mean, std, _ = _ms(d)
            row[c] = f"{mean:+.4f} ± {std:.4f}" if not np.isnan(mean) else "n/a"
            row[f"{c}_wins"] = f"{sum(x > 0 for x in d)}/{len(d)}"
        drows.append(row)
    delta = pd.DataFrame(drows)
    write_csv(delta, rd / "delta_vs_baseline.csv")
    show = delta[["model", "role"] + cols] if not delta.empty else delta
    write_text(f"# Part C: test macro-F1 difference vs {baseline} (seed-paired)\n\nEach cell: mean ± std over seeds "
               f"of (model − baseline) for the same seed. '_wins' columns in the CSV count seeds where the model is "
               f"better.\n\n" + df_to_markdown(show), rd / "delta_vs_baseline.md")

    # ---- 5. 2x2 factorial effects (fusion x modality dropout), seed-paired
    cell = {(r.fusion, r.modality_dropout > 0): r.model for r in sel.drop_duplicates("model").itertuples()}
    frows = []
    if len(cell) == 4:
        def val(model, s, c):
            g = sel[(sel["model"] == model) & (sel["seed"] == s)]
            return float(g[f"test_macro_f1__{c}"].iloc[0])
        seeds = sorted(sel["seed"].unique())
        for c in cols:
            md_eff = [0.5 * ((val(cell[("concat", True)], s, c) - val(cell[("concat", False)], s, c))
                             + (val(cell[("gated", True)], s, c) - val(cell[("gated", False)], s, c))) for s in seeds]
            gate_eff = [0.5 * ((val(cell[("gated", False)], s, c) - val(cell[("concat", False)], s, c))
                               + (val(cell[("gated", True)], s, c) - val(cell[("concat", True)], s, c))) for s in seeds]
            inter = [(val(cell[("gated", True)], s, c) - val(cell[("concat", True)], s, c))
                     - (val(cell[("gated", False)], s, c) - val(cell[("concat", False)], s, c)) for s in seeds]
            frows.append({"condition": c, "modality_dropout_effect": _ms(md_eff)[2],
                          "gated_fusion_effect": _ms(gate_eff)[2], "interaction": _ms(inter)[2]})
    fact = pd.DataFrame(frows)
    write_csv(fact, rd / "factorial_effects.csv")
    write_text("# Part C: 2×2 factorial effects on test macro-F1 (seed-paired, mean ± std)\n\n"
               "modality_dropout_effect = average over fusion types of (with MD − without MD); "
               "gated_fusion_effect = average over MD settings of (gated − concat); "
               "interaction = (gated − concat | MD) − (gated − concat | no MD).\n\n" + df_to_markdown(fact),
               rd / "factorial_effects.md")

    # ---- 6. validation per condition (transparency) and gate statistics
    vrows, grows = [], []
    for m in order:
        g = sel[sel["model"] == m]
        if g.empty:
            continue
        vrows.append({"model": m, **{c: _ms(g[f"val_macro_f1__{c}"])[2] for c in cols}})
        gc = [f"test_mean_gate_text__{c}" for c in conds]
        if all(x in g.columns for x in gc) and g[gc].notna().all().all():
            grows.append({"model": m, **{c: _ms(g[f"test_mean_gate_text__{c}"])[2] for c in conds}})
    write_csv(pd.DataFrame(vrows), rd / "val_by_condition.csv")
    write_text("# Part C: validation macro-F1 by condition (selected variants)\n\n" + df_to_markdown(pd.DataFrame(vrows)),
               rd / "val_by_condition.md")
    if grows:
        write_csv(pd.DataFrame(grows), rd / "gate_by_condition.csv")
        write_text("# Part C: mean GMU gate on the text path (test)\n\n1 = fused vector taken from the text projection, "
                   "0 = from the image projection.\n\n" + df_to_markdown(pd.DataFrame(grows)),
                   rd / "gate_by_condition.md")

    from crisismmd.partc.figures import plot_partc
    plot_partc(main_numeric, tuning, conds, rd / "figures")
    log.info("Part C aggregated: %d runs; selected %s", len(runs), sel_variants)
    return selection


def required_partc_outputs(cfg: dict) -> list[Path]:
    rd = partc_dir(cfg)
    files = ["masks.csv", "runs.csv", "tuning.csv", "tuning.md", "selection.json", "main.csv", "main.md",
             "main_numeric.csv", "delta_vs_baseline.csv", "delta_vs_baseline.md", "factorial_effects.csv",
             "factorial_effects.md", "val_by_condition.csv", "figures/macro_f1_by_condition.png",
             "figures/tuning.png"]
    return [rd / f for f in files]
