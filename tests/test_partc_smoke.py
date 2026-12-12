"""Part C (C1, missing modalities) smoke test on the tiny synthetic dataset.

Run:  python tests/test_partc_smoke.py      (about 20 s on a CPU)

Checks: fixed masks (rates, nesting, independence, determinism), zeroed missing representations,
model shapes, every run's outputs, test evaluated once per condition after selection, CPU
determinism, validation-only rate selection, and the Part C report files.
"""
from __future__ import annotations

import logging
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from crisismmd.cli import report_partc  # noqa: E402
from crisismmd.config import CONFIG_DIR, load_experiment, load_task  # noqa: E402
from crisismmd.data.datasets import TaskData  # noqa: E402
from crisismmd.data.prepare import run_prepare  # noqa: E402
from crisismmd.features.extract import extract_features  # noqa: E402
from crisismmd.io_utils import read_json, setup_logging  # noqa: E402
from crisismmd.partc.masks import availability, make_masks  # noqa: E402
from crisismmd.partc.model import build_c1_model  # noqa: E402
from crisismmd.partc.report import select_rates  # noqa: E402
from crisismmd.partc.train import run_partc  # noqa: E402
from synthetic import SIZES_A, make_synthetic  # noqa: E402
from test_smoke import overrides_for  # noqa: E402

PROFILE = CONFIG_DIR / "profiles" / "smoke.yaml"
CHECKS: list[str] = []


def ok(msg: str) -> None:
    CHECKS.append(msg)
    print(f"  [ok] {msg}")


def run(work: Path) -> None:
    info = make_synthetic(work)
    ov = overrides_for(work / "run", info["data_root"]) + [f"task.expected_counts={SIZES_A}"]
    cfg_a = load_task("taskA", PROFILE, ov)
    cfg_c = load_task("taskC", PROFILE, ov)
    run_prepare([cfg_a, cfg_c])
    extract_features([cfg_a], force=True)

    data = TaskData(cfg_c, load_image=True)
    data_a = TaskData(cfg_a, load_image=True)
    assert data.data_hash == data_a.data_hash and data.vocab.itos == data_a.vocab.itos
    ok("taskC reuses the taskA manifest: identical rows (data_hash) and vocabulary")

    m1, m2 = make_masks(data, cfg_c), make_masks(data, cfg_c)
    assert m1.equals(m2)
    for split in ("dev", "test"):
        g = m1[m1["split"] == split]
        n = len(g)
        for mod in ("text", "image"):
            assert g[f"{mod}_missing_25"].sum() == round(0.25 * n) and g[f"{mod}_missing_50"].sum() == round(0.5 * n)
            assert not (g[f"{mod}_missing_25"] & ~g[f"{mod}_missing_50"]).any()
        assert not g["text_missing_50"].equals(g["image_missing_50"])
    conds = {c["name"]: c for c in cfg_c["partc"]["conditions"]}
    a = availability(m1, data, "dev", conds["text_missing_50"])
    assert a[:, 1].all() and (a[:, 0] == 0).sum() == round(0.5 * len(a))
    ok("masks: deterministic, exact 25%/50% rates, nested, text/image independent, one modality per condition")

    for name in ("c1_concat", "c1_gated"):
        cfg = load_experiment("taskC", name, PROFILE, ov)
        model = build_c1_model(cfg, 300, 2, seed=0).eval()
        tok, lens = torch.randint(2, 300, (4, 9)), torch.tensor([9, 5, 2, 1])
        img = torch.randn(4, 512)
        no_text = torch.tensor([[0.0, 1.0]] * 4)
        no_img = torch.tensor([[1.0, 0.0]] * 4)
        with torch.no_grad():
            assert model(tok, lens, img, torch.ones(4, 2)).shape == (4, 2)
            assert torch.allclose(model(tok, lens, img, no_text), model(torch.randint(2, 300, (4, 9)), lens, img, no_text))
            assert torch.allclose(model(tok, lens, img, no_img), model(tok, lens, torch.randn(4, 512), no_img))
    ok("models: concat and gated output C logits; a missing modality's input has no effect (zeroed)")

    recs = run_partc(PROFILE, ov)
    assert len(recs) == 3 * (2 + 2 * len(cfg_c["partc"]["modality_dropout_grid"]))
    names = [c["name"] for c in cfg_c["partc"]["conditions"]]
    for r in recs:
        tests = [e for e in r["eval_log"] if e[0] == "test"]
        assert tests == [["test", f"final:{n}"] for n in names] and r["eval_log"][-len(names):] == tests
        curve = pd.read_csv(Path(r["run_dir"]) / "curve.csv")
        assert r["selected_epoch"] == int(curve["epoch"][curve["val_macro_f1"].idxmax()])
        assert abs(r["val_score"] - np.mean([r[f"val_macro_f1__{n}"] for n in names])) < 1e-9
        p = pd.read_csv(r["predictions_file"], dtype=str)
        assert set(p["condition"]) == set(names) and set(p["split"]) == {"dev", "test"}
    ok("every run: selected epoch = argmax of mean-over-conditions val macro-F1; test predicted once per "
       "condition, after selection; predictions for all conditions")

    again = run_partc(PROFILE, ov, seeds=[1], models=["c1_gated_md"], p_values=[0.5])[0]
    first = [r for r in recs if r["variant"] == "c1_gated_md_p50" and r["seed"] == 1][0]
    assert again["val_score"] == first["val_score"] and again["selected_epoch"] == first["selected_epoch"]
    ok("CPU determinism: same variant and seed -> identical selection")

    try:
        select_rates(pd.DataFrame({"model": ["m"], "variant": ["m"], "modality_dropout": [0.0], "seed": [0],
                                   "val_score": [0.5], "test_macro_f1__complete": [0.4]}))
        raise AssertionError("select_rates accepted test columns")
    except AssertionError as e:
        assert "must not see test" in str(e)
    missing = report_partc(PROFILE, ov)
    assert not missing, missing
    rd = Path(cfg_c["paths"]["results_dir"]) / "partC"
    sel = read_json(rd / "selection.json")["selected"]
    tun = pd.read_csv(rd / "tuning.csv")
    for model in ("c1_concat_md", "c1_gated_md"):
        g = tun[tun["model"] == model].sort_values(["val_score_mean", "modality_dropout"], ascending=[False, True])
        assert abs(sel[model]["modality_dropout"] - g["modality_dropout"].iloc[0]) < 1e-12
    main = pd.read_csv(rd / "main.csv")
    assert list(main["model"]) == ["c1_concat", "c1_concat_md", "c1_gated", "c1_gated_md"]
    ok("report: rate chosen by validation only (refuses test columns); main / delta / factorial tables and figures")


def test_partc_smoke():
    setup_logging(logging.WARNING)
    logging.getLogger("crisismmd").setLevel(logging.WARNING)
    work = Path(tempfile.mkdtemp(prefix="crisismmd_partc_"))
    try:
        run(work)
    finally:
        if "--keep" not in sys.argv:
            shutil.rmtree(work, ignore_errors=True)
        else:
            print(f"Kept artefacts in {work}")


if __name__ == "__main__":
    print("Part C smoke test")
    test_partc_smoke()
    print(f"\nALL {len(CHECKS)} PART C CHECKS PASSED")
