"""Error-analysis exports from the median-validation-seed runs (Markdown + HTML + CSV).

Part A (binary)
  fusion_helps: fusion correct AND text-only wrong AND image-only wrong
  fusion_fails: fusion wrong AND (text-only correct OR image-only correct)
  computed for every fusion model listed in report.error_analysis.fusion (first = primary);
  ranked by confidence (fusion's gold probability for helps; best correct unimodal gold probability
  for fails), then row_idx.
Part B (five-class)
  misclassifications of the plain-CE and weighted-CE fusion models, stratified by gold class
  (focus class first; most confident error per class, round robin), plus cases fixed / broken by
  weighting and the most frequent confusion pairs.
Images are referenced by path only, never copied.
"""
from __future__ import annotations

import html
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from crisismmd.data.prepare import manifest_path, resolve_image_path
from crisismmd.data.tokenizer import TweetTokenizer
from crisismmd.io_utils import read_json, read_predictions, read_table, run_tag, write_csv, write_text

log = logging.getLogger("crisismmd")


def _joined(cfg: dict, models: list[str], selection: dict) -> tuple[pd.DataFrame, dict]:
    task = cfg["task"]["name"]
    split = cfg["analysis"]["split"]
    rd = Path(cfg["paths"]["results_dir"])
    classes = cfg["task"]["classes"]
    m = read_table(manifest_path(cfg))
    m = m[(m["excluded"] == "False") & (m["split"] == split)].copy()
    m["row_idx"] = pd.to_numeric(m["row_idx"])
    tok = TweetTokenizer.from_config(cfg)
    m["tokens"] = [" ".join(tok(t)) for t in m["tweet_text"]]
    base = m[["split", "row_idx", "tweet_id", "image_id", "image", "event_name", "tweet_text", "tokens", "label"]]
    base = base.rename(columns={"label": "gold"}).set_index("row_idx").sort_index()
    seeds = {}
    for model in models:
        seed = selection["median_seed"][task][model]["seed"]
        seeds[model] = seed
        p = read_predictions(rd / "predictions" / f"{run_tag(task, model, seed)}.csv")
        p = p[p["split"] == split].set_index("row_idx").sort_index()
        if not (p.index.equals(base.index) and (p["tweet_id"] == base["tweet_id"]).all()
                and (p["image_id"] == base["image_id"]).all() and (p["gold"] == base["gold"]).all()):
            raise AssertionError(f"Predictions of {model} are not aligned with the manifest ({split})")
        base[f"pred__{model}"] = p["pred"]
        base[f"correct__{model}"] = p["pred"] == base["gold"]
        for c in classes:
            base[f"prob__{model}__{c}"] = p[f"prob_{c}"]
        base[f"goldprob__{model}"] = [p.at[i, f"prob_{g}"] for i, g in zip(p.index, base["gold"])]
    return base.reset_index(), seeds


def _entry_md(row, models, classes, seeds) -> str:
    lines = [f"- **tweet_id** `{row['tweet_id']}` · **image_id** `{row['image_id']}` · event `{row['event_name']}`",
             f"- **image path**: `{row['image']}`",
             f"- **tweet**: {row['tweet_text']}",
             f"- **tokens**: `{row['tokens']}`",
             f"- **gold**: **{row['gold']}**", "",
             "| model (seed) | prediction | correct | " + " | ".join(f"p({c})" for c in classes) + " |",
             "|---|---|---|" + "---|" * len(classes)]
    for m in models:
        probs = " | ".join(f"{row[f'prob__{m}__{c}']:.3f}" for c in classes)
        lines.append(f"| {m} ({seeds[m]}) | {row[f'pred__{m}']} | {'✓' if row[f'correct__{m}'] else '✗'} | {probs} |")
    return "\n".join(lines) + "\n"


def _entry_html(row, models, classes, seeds, image_root) -> str:
    img = resolve_image_path(image_root, row["image"])
    src = img.as_uri() if img.is_absolute() else html.escape(str(img))
    rows = "".join(
        f"<tr><td>{html.escape(m)} ({seeds[m]})</td><td>{html.escape(str(row[f'pred__{m}']))}</td>"
        f"<td>{'✓' if row[f'correct__{m}'] else '✗'}</td>"
        + "".join(f"<td>{row[f'prob__{m}__{c}']:.3f}</td>" for c in classes) + "</tr>" for m in models)
    head = "".join(f"<th>p({html.escape(c)})</th>" for c in classes)
    return (f"<div class='ex'><img src='{src}' alt='image {html.escape(row['image_id'])} (local path; not bundled)'>"
            f"<div><p><b>tweet_id</b> {html.escape(row['tweet_id'])} · <b>image_id</b> {html.escape(row['image_id'])}"
            f" · {html.escape(row['event_name'])}</p><p><code>{html.escape(row['image'])}</code></p>"
            f"<p>{html.escape(row['tweet_text'])}</p><p><b>gold:</b> {html.escape(row['gold'])}</p>"
            f"<table><tr><th>model (seed)</th><th>pred</th><th>ok</th>{head}</tr>{rows}</table></div></div>")


_CSS = ("body{font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#0b0b0b;"
        "background:#fcfcfb}.ex{display:flex;gap:16px;border-top:1px solid #e1e0d9;padding:12px 0}"
        ".ex img{width:224px;height:auto;flex:none;background:#eee}table{border-collapse:collapse;font-size:13px}"
        "td,th{border:1px solid #e1e0d9;padding:3px 6px}code{font-size:12px}")


def _export(sections: list[tuple[str, str, pd.DataFrame]], models, classes, seeds, cfg, title, intro, stem: Path,
            all_rows: pd.DataFrame) -> None:
    md = [f"# {title}\n", intro, ""]
    ht = [f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
          f"<style>{_CSS}</style></head><body><h1>{html.escape(title)}</h1>{intro.replace(chr(10), '<br>')}"]
    for heading, note, df in sections:
        md += [f"## {heading}\n", note, ""]
        ht += [f"<h2>{html.escape(heading)}</h2><p>{html.escape(note)}</p>"]
        if df.empty:
            md.append("_No cases in this category._\n")
            ht.append("<p><i>No cases in this category.</i></p>")
        for k, (_, row) in enumerate(df.iterrows(), 1):
            md += [f"### {heading} #{k}\n", _entry_md(row, models, classes, seeds)]
            ht.append(_entry_html(row, models, classes, seeds, cfg["paths"]["image_root"]))
    ht.append("</body></html>")
    write_text("\n".join(md), stem.with_suffix(".md"))
    write_text("\n".join(ht), stem.with_suffix(".html"))
    cols = [c for c in all_rows.columns if not c.startswith("goldprob__")]
    write_csv(all_rows[cols], stem.with_suffix(".csv"))


# ----------------------------------------------------------------------------- Part A
def export_errors_binary(cfg: dict, selection: dict) -> dict:
    ea = cfg["report"]["error_analysis"]
    fusions, txt, img = ea["fusion"], ea["text"], ea["image"]
    models = [txt, img] + fusions
    classes = cfg["task"]["classes"]
    df, seeds = _joined(cfg, models, selection)
    n = cfg["analysis"]["n_per_category_A"]
    ct, ci = df[f"correct__{txt}"], df[f"correct__{img}"]
    candidates, sections, counts = [], [], {}
    for f in fusions:
        cf = df[f"correct__{f}"]
        helps = df[cf & ~ct & ~ci].copy()
        helps["_score"] = helps[f"goldprob__{f}"]
        fails = df[~cf & (ct | ci)].copy()
        fails["_score"] = np.maximum(np.where(fails[f"correct__{txt}"], fails[f"goldprob__{txt}"], -1),
                                     np.where(fails[f"correct__{img}"], fails[f"goldprob__{img}"], -1))
        counts[f] = {"fusion_helps": len(helps), "fusion_fails": len(fails)}
        for name, d in (("fusion_helps", helps), ("fusion_fails", fails)):
            d = d.sort_values(["_score", "row_idx"], ascending=[False, True])
            d.insert(0, "category", f"{name}[{f}]")
            candidates.append(d.drop(columns="_score"))
            if f == fusions[0]:
                sections.append((f"{name} ({f})",
                                 ("fusion correct, text-only and image-only both wrong" if name == "fusion_helps"
                                  else "fusion wrong, at least one unimodal model correct")
                                 + f" — {len(d)} cases; showing up to {n}, most confident first.",
                                 d.head(n)))
    # full correctness contingency for the primary fusion model
    f0 = fusions[0]
    cont = (df.assign(text=ct, image=ci, fusion=df[f"correct__{f0}"]).groupby(["text", "image", "fusion"])
            .size().rename("n").reset_index())
    cont_md = "| text correct | image correct | fusion correct | n |\n|---|---|---|---|\n" + "".join(
        f"| {r.text} | {r.image} | {r.fusion} | {r.n} |\n" for r in cont.itertuples())
    intro = (f"Split: **{cfg['analysis']['split']}**. Runs: median-validation seed of each model "
             f"({', '.join(f'{m}: seed {s}' for m, s in seeds.items())}).\n\n"
             f"Category counts: {counts}\n\nCorrectness contingency for {f0}:\n\n{cont_md}")
    all_rows = pd.concat(candidates, ignore_index=True) if candidates else df.head(0)
    stem = Path(cfg["paths"]["results_dir"]) / "error_analysis" / f"{cfg['task']['name']}_errors"
    _export(sections, models, classes, seeds, cfg, f"{cfg['task']['name']}: where fusion helps and fails", intro,
            stem, all_rows)
    shown = sum(len(s[2]) for s in sections)
    log.info("Part A error analysis: %s (exported %d examples)", counts, shown)
    return {"counts": counts, "n_exported": shown}


# ----------------------------------------------------------------------------- Part B
def _stratified(d: pd.DataFrame, classes: list[str], first: str | None, n: int, model: str) -> pd.DataFrame:
    order = ([first] if first else []) + [c for c in classes if c != first]
    d = d.assign(_conf=[row[f"prob__{model}__{row[f'pred__{model}']}"] for _, row in d.iterrows()])
    pools = {c: d[d["gold"] == c].sort_values(["_conf", "row_idx"], ascending=[False, True]) for c in order}
    picked, k = [], 0
    while len(picked) < n and any(k < len(p) for p in pools.values()):
        for c in order:
            if k < len(pools[c]) and len(picked) < n:
                picked.append(pools[c].iloc[k])
        k += 1
    return pd.DataFrame(picked).drop(columns="_conf") if picked else d.head(0).drop(columns="_conf")


def export_errors_multiclass(cfg: dict, selection: dict) -> dict:
    ea = cfg["report"]["error_analysis"]
    fa, fb = ea["fusion"][0], ea["fusion"][1]
    models = [ea["text"], ea["image"], fa, fb]
    classes = cfg["task"]["classes"]
    focus = cfg["report"].get("focus_class")
    n = cfg["analysis"]["n_examples_B"]
    df, seeds = _joined(cfg, models, selection)
    err_a = df[~df[f"correct__{fa}"]]
    err_b = df[~df[f"correct__{fb}"]]
    fixed = df[~df[f"correct__{fa}"] & df[f"correct__{fb}"]].sort_values("row_idx")
    broken = df[df[f"correct__{fa}"] & ~df[f"correct__{fb}"]].sort_values("row_idx")
    sec_a = _stratified(err_a, classes, focus, n, fa)
    sec_b = _stratified(err_b, classes, focus, max(4, n // 2), fb)
    k_small = max(2, n // 4)

    def _pairs(e, m):
        return (e.groupby(["gold", f"pred__{m}"]).size().sort_values(ascending=False)
                .head(cfg["analysis"]["top_confusions"]))
    pairs_md = ""
    for m, e in ((fa, err_a), (fb, err_b)):
        pairs_md += f"\nTop confusions ({m}, {len(e)} errors / {len(df)}):\n\n| gold | predicted | n |\n|---|---|---|\n"
        pairs_md += "".join(f"| {g} | {p} | {c} |\n" for (g, p), c in _pairs(e, m).items())
    intro = (f"Split: **{cfg['analysis']['split']}**. Median-validation seed runs: "
             f"{', '.join(f'{m}: seed {s}' for m, s in seeds.items())}.\n\n"
             f"Fixed by weighting ({fa} wrong → {fb} right): {len(fixed)}; broken by weighting "
             f"({fa} right → {fb} wrong): {len(broken)}.\n{pairs_md}")
    sections = [
        (f"Misclassified by {fa}", f"Stratified by gold class ({focus} first), most confident error per class.", sec_a),
        (f"Misclassified by {fb}", "Same selection rule for the class-weighted model.", sec_b),
        ("Fixed by weighting", f"{fa} wrong, {fb} right (first {k_small} by row order).", fixed.head(k_small)),
        ("Broken by weighting", f"{fa} right, {fb} wrong (first {k_small} by row order).", broken.head(k_small)),
    ]
    all_rows = pd.concat([sec_a.assign(category=f"error[{fa}]"), sec_b.assign(category=f"error[{fb}]"),
                          fixed.assign(category="fixed_by_weighting"), broken.assign(category="broken_by_weighting")],
                         ignore_index=True)
    all_rows = all_rows[["category"] + [c for c in all_rows.columns if c != "category"]]
    stem = Path(cfg["paths"]["results_dir"]) / "error_analysis" / f"{cfg['task']['name']}_errors"
    _export(sections, models, classes, seeds, cfg, f"{cfg['task']['name']}: misclassification analysis", intro,
            stem, all_rows)
    shown = len(sec_a) + len(sec_b)
    log.info("Part B error analysis: %d/%d errors exported (fixed %d, broken %d)", len(sec_a), len(sec_b),
             len(fixed), len(broken))
    return {"n_errors_a": len(err_a), "n_errors_b": len(err_b), "n_exported": shown,
            "fixed": len(fixed), "broken": len(broken)}


def export_errors(task_cfgs: dict[str, dict]) -> dict:
    any_cfg = next(iter(task_cfgs.values()))
    selection = read_json(Path(any_cfg["paths"]["results_dir"]) / "selection.json")
    out = {}
    for task, cfg in task_cfgs.items():
        if len(cfg["task"]["classes"]) == 2:
            out[task] = export_errors_binary(cfg, selection)
        else:
            out[task] = export_errors_multiclass(cfg, selection)
    return out
