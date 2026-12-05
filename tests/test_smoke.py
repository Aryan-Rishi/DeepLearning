"""End-to-end smoke test on a tiny SYNTHETIC dataset (no real data, no weight download).

Run:  python tests/test_smoke.py          (or `pytest tests/test_smoke.py` if pytest is installed)

Exercises every stage (prepare, extract, run-matrix for both tasks with seeds 0-2, aggregate, tables,
figures, error export, output check) plus unit checks of the tokenizer, vocab, models, metrics and
losses, determinism, string IDs, and a no-test-leakage check (permuted test labels leave
validation curves, checkpoint selection and median-seed selection unchanged).
"""
from __future__ import annotations

import logging
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from crisismmd.cli import check_outputs  # noqa: E402
from crisismmd.config import CONFIG_DIR, load_experiment, load_task  # noqa: E402
from crisismmd.data.datasets import TaskData  # noqa: E402
from crisismmd.data.prepare import manifest_path, run_prepare  # noqa: E402
from crisismmd.data.tokenizer import TweetTokenizer  # noqa: E402
from crisismmd.data.vocab import PAD_ID, UNK_ID, Vocab  # noqa: E402
from crisismmd.eval.aggregate import aggregate, select_median_seeds  # noqa: E402
from crisismmd.eval.errors import export_errors  # noqa: E402
from crisismmd.eval.figures import make_figures  # noqa: E402
from crisismmd.eval.metrics import compute_all, macro_f1  # noqa: E402
from crisismmd.eval.tables import make_tables  # noqa: E402
from crisismmd.features.cache import features_for_manifest, load_id_keyed  # noqa: E402
from crisismmd.features.extract import extract_features  # noqa: E402
from crisismmd.io_utils import read_json, read_predictions, read_table, setup_logging  # noqa: E402
from crisismmd.models.classifier import build_model, load_checkpoint  # noqa: E402
from crisismmd.models.text_encoders import BiLSTMEncoder, TextCNN  # noqa: E402
from crisismmd.training.losses import class_weights  # noqa: E402
from crisismmd.training.matrix import run_matrix, run_one  # noqa: E402
from crisismmd.training.trainer import predict  # noqa: E402
from synthetic import SIZES_A, SIZES_B, make_synthetic, permute_test_labels  # noqa: E402

PROFILE = CONFIG_DIR / "profiles" / "smoke.yaml"
TASKS = ["taskA", "taskB"]
CHECKS: list[str] = []


def ok(msg: str) -> None:
    CHECKS.append(msg)
    print(f"  [ok] {msg}")


def overrides_for(tmp: Path, data_root: Path, image_root: Path | None = None) -> list[str]:
    p = lambda x: Path(x).as_posix()  # noqa: E731
    o = [f"paths.data_root={p(data_root)}", f"paths.processed_dir={p(tmp / 'processed')}",
         f"paths.feature_cache={p(tmp.parent / 'features' / 'cache.npz')}",
         f"paths.exclusion_file={p(tmp.parent / 'exclusions.txt')}",
         f"paths.outputs_dir={p(tmp / 'outputs')}", f"paths.results_dir={p(tmp / 'results')}"]
    if image_root is not None:
        o.append(f"paths.image_root={p(image_root)}")
    return o


def task_cfgs_with_counts(ov: list[str]) -> dict:
    sizes = {"taskA": SIZES_A, "taskB": SIZES_B}
    return {t: load_task(t, PROFILE, ov + [f"task.expected_counts={sizes[t]}"]) for t in TASKS}


# ============================================================================ unit checks
def unit_checks() -> None:
    print("Unit checks")
    tok = TweetTokenizer()
    got = tok("RT @FEMA: Bridge DOWN in #HurricaneHarvey!! 3,000 homes &amp; more http://t.co/abc :)")
    exp = ["<user>", "bridge", "down", "in", "<hashtag>", "hurricaneharvey", "!", "!", "<num>", "homes", "more", "<url>"]
    assert got == exp, got
    assert tok("") == []
    ok("tokenizer: lowercase, RT strip, <user>/<hashtag>/<num>/<url>, punctuation, html unescape")

    v = Vocab.build([["a", "b", "a"], ["a", "c", "b"]], min_freq=2, max_len=4)
    assert v.itos[:2] == ["<pad>", "<unk>"] and PAD_ID == 0 and UNK_ID == 1
    assert v.itos[2:] == ["a", "b"] and v.encode(["c"]) == [UNK_ID] and v.encode([]) == [UNK_ID]
    t, l = v.encode_batch([["a", "b", "a", "b", "a", "b"], ["b"]])
    assert t.shape == (2, 4) and l.tolist() == [4, 1] and t[1, 1:].eq(PAD_ID).all()
    ok("vocab: <pad>=0, <unk>=1, min_freq, (-freq, token) order, truncation to max_len, empty -> [<unk>]")

    # macro-F1 with a never-predicted class counts F1=0 for it
    y, yp = np.array([0, 0, 1, 1, 2]), np.array([0, 0, 1, 1, 1])
    f1_c2 = 2 * (1.0 * 2 / 3) / (1.0 + 2 / 3)  # class 1: P=2/3, R=1
    assert abs(macro_f1(y, yp, 3) - (1.0 + f1_c2 + 0.0) / 3) < 1e-12
    m = compute_all(y, yp, ["x", "y", "z"], positive_class="y")
    assert m["f1_z"] == 0.0 and m["support_z"] == 1 and m["correct_y"] == 2 and m["pos_recall"] == 1.0
    ok("metrics: explicit labels -> unpredicted class F1=0 included in macro-F1; per-class correct counts")

    w = class_weights(np.array([50, 30, 15, 4, 1]))
    assert np.allclose(w, 100 / (5 * np.array([50, 30, 15, 4, 1])))
    ok("weighted CE: w_c = N / (C * n_c)")

    torch.manual_seed(0)
    emb = torch.randn(3, 7, 128)
    lens = torch.tensor([7, 3, 1])
    for k in range(3):
        emb[k, lens[k]:] = 0.0
    lstm = BiLSTMEncoder(128, 128).eval()
    cnn = TextCNN(128, [2, 3, 4, 5], 64).eval()
    padded = torch.cat([emb, torch.zeros(3, 9, 128)], 1)
    with torch.no_grad():
        assert lstm(emb, lens).shape == (3, 256) and cnn(emb, lens).shape == (3, 256)
        assert torch.allclose(lstm(emb, lens), lstm(padded, lens), atol=1e-6)
        assert torch.allclose(cnn(emb, lens), cnn(padded, lens), atol=1e-6)
    ok("encoders: TextCNN and BiLSTM both 256-d; outputs invariant to extra padding (packing / masked max)")


def model_identity_checks(ov: list[str]) -> None:
    a = load_experiment("taskA", "fusion_cnn", PROFILE, ov)
    b = load_experiment("taskA", "fusion_bilstm", PROFILE, ov)
    ma, mb = build_model(a, 500, 2, seed=1), build_model(b, 500, 2, seed=1)
    for part in ("head", "image_branch"):
        sa, sb = getattr(ma, part).state_dict(), getattr(mb, part).state_dict()
        assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa), part
    assert torch.equal(ma.text_branch.embedding.weight, mb.text_branch.embedding.weight)
    out = ma(tokens=torch.randint(0, 500, (4, 9)), lengths=torch.tensor([9, 5, 2, 1]), image=torch.randn(4, 512))
    assert out.shape == (4, 2)
    ok("fusion_cnn vs fusion_bilstm: identical head/image-branch keys, shapes and initial weights for a seed")


# ============================================================================ pipeline
def smoke_pipeline(work: Path) -> None:
    t0 = time.perf_counter()
    info = make_synthetic(work)
    run1 = work / "run1"
    ov = overrides_for(run1, info["data_root"])
    model_identity_checks(ov)

    print("Prepare")
    cfgs = task_cfgs_with_counts(ov)
    report = run_prepare(list(cfgs.values()))
    for t, c in cfgs.items():
        m = read_table(manifest_path(c))
        ex = dict(zip(m.loc[m["excluded"] == "True", "image_id"], m.loc[m["excluded"] == "True", "exclude_reason"]))
        expected = {k: v for k, v in info["excluded"].items() if k in set(m["image_id"])}
        assert ex == expected, (t, ex, expected)
        assert pd.api.types.is_string_dtype(m["tweet_id"]) and set(m["tweet_id"]) <= info["tweet_ids"]
        r = report[t]["splits"]
        assert r["train"]["excluded"] == 3 and r["dev"]["excluded"] == 1 and r["test"]["excluded"] == 0
        assert r["train"]["final_minus_expected"] == -3 and r["train"]["loaded_minus_expected"] == 0
    raw = (Path(cfgs["taskA"]["paths"]["processed_dir"]) / "taskA_manifest.csv").read_text(encoding="utf-8")
    assert any(i.startswith("000") for i in info["tweet_ids"]) and "000913" in raw and "e+" not in raw.lower()
    ok("prepare: exclusion file / missing / corrupt images excluded with reasons; report deltas; IDs exact strings")

    print("Extract features (random-init ResNet18, synthetic JPEGs)")
    cache = extract_features(list(cfgs.values()), force=True)
    ids, feats = load_id_keyed(cache, cfgs["taskA"])
    usable = info["image_ids"] - set(info["excluded"])
    assert set(ids) == usable and feats.shape == (len(usable), 512) and feats.dtype == np.float32
    assert np.isfinite(feats).all() and all(isinstance(i, str) for i in ids)
    assert read_json(cache.with_name("cache.meta.json"))["n_images"] == len(usable)
    ok(f"feature cache: {feats.shape} float32, keyed by string image_id, meta written")

    # Alternative cache formats return the same matrix.
    m = read_table(manifest_path(cfgs["taskA"]))
    m = m[m["excluded"] == "False"].reset_index(drop=True)
    ref = features_for_manifest(cfgs["taskA"], m)
    torch.save({"image_ids": ids, "features": torch.from_numpy(feats)}, work / "features" / "c1.pt")
    torch.save({i: torch.from_numpy(f) for i, f in zip(ids, feats)}, work / "features" / "c2.pt")
    full = read_table(manifest_path(cfgs["taskA"]))
    index = {i: k for k, i in enumerate(ids)}
    rowk = {}
    for split in ("train", "dev", "test"):
        s = full[full["split"] == split]
        rowk[f"informative_{split}"] = np.stack([feats[index[i]] if i in index else np.zeros(512, np.float32)
                                                 for i in s["image_id"]])
    np.savez(work / "features" / "rows.npz", **rowk)
    for path, keying in (("c1.pt", "image_id"), ("c2.pt", "image_id"), ("rows.npz", "row")):
        c = load_task("taskA", PROFILE, ov + [f"paths.feature_cache={(work / 'features' / path).as_posix()}",
                                              f"features.keying={keying}"])
        assert np.array_equal(features_for_manifest(c, m), ref), path
    ok("provided-cache adapters (.pt ids+features, .pt dict, row-keyed .npz) match the extracted cache")

    print("Run matrix (both tasks, seeds 0-2)")
    recs = {t: run_matrix(t, PROFILE, ov) for t in TASKS}
    assert len(recs["taskA"]) == 16 and len(recs["taskB"]) == 13
    for t, rs in recs.items():
        for r in rs:
            if r["model"] == "majority":
                continue
            curve = pd.read_csv(Path(r["run_dir"]) / "curve.csv")
            assert r["selected_epoch"] == int(curve["epoch"][curve["val_macro_f1"].idxmax()])  # first argmax
            assert abs(r["val_macro_f1"] - curve["val_macro_f1"].max()) < 1e-12
            assert [e for e in r["eval_log"] if e[0] == "test"] == [["test", "final"]]
            assert r["eval_log"][-1] == ["test", "final"]
            for f in ("run.json", "model_best.pt", "vocab.json", "config.yaml", "curve.csv"):
                assert (Path(r["run_dir"]) / f).exists(), f
            p = read_predictions(r["predictions_file"])
            probs = p[[c for c in p.columns if c.startswith("prob_")]].to_numpy()
            assert np.allclose(probs.sum(1), 1, atol=1e-6) and set(p["split"]) == {"dev", "test"}
            assert set(p["tweet_id"]) <= info["tweet_ids"] and set(p["image_id"]) <= info["image_ids"]
    a_fc = [r for r in recs["taskA"] if r["model"] == "fusion_cnn"]
    a_fb = [r for r in recs["taskA"] if r["model"] == "fusion_bilstm"]
    assert all(x["n_train"] == y["n_train"] and x["data_hash"] == y["data_hash"] for x, y in zip(a_fc, a_fb))
    wce = [r for r in recs["taskB"] if r["model"] == "fusion_cnn_wce"][0]
    assert np.allclose(wce["class_weights"], class_weights(np.array(wce["train_class_counts"])))
    ok("every run: checkpoint/vocab/config/curve/predictions; selected_epoch = first argmax val F1; "
       "test evaluated once after selection; probabilities sum to 1")

    print("Determinism + no-test-leakage")
    curve0 = pd.read_csv(Path(a_fc[0]["run_dir"]) / "curve.csv")
    again = run_one("taskA", "fusion_cnn", 0, PROFILE, ov)
    curve1 = pd.read_csv(Path(again["run_dir"]) / "curve.csv")
    cols = ["train_loss", "val_loss", "val_macro_f1"]
    assert np.array_equal(curve0[cols].to_numpy(), curve1[cols].to_numpy())
    ok("CPU determinism: same seed -> identical learning curve")

    run2 = work / "run2"
    permute_test_labels(work, run2 / "data")
    ov2 = overrides_for(run2, run2 / "data" / "CrisisMMD_v2.0", image_root=info["data_root"])
    cfgs2 = task_cfgs_with_counts(ov2)
    run_prepare([cfgs2["taskA"]])
    leak_recs = run_matrix("taskA", PROFILE, ov2, models=["fusion_cnn"])
    for r_orig, r_perm in zip(a_fc, leak_recs):
        c_o = pd.read_csv(Path(r_orig["run_dir"]) / "curve.csv")[cols].to_numpy()
        c_p = pd.read_csv(Path(r_perm["run_dir"]) / "curve.csv")[cols].to_numpy()
        assert np.array_equal(c_o, c_p) and r_orig["selected_epoch"] == r_perm["selected_epoch"]
        assert r_orig["val_macro_f1"] == r_perm["val_macro_f1"]
    val_cols = ["task", "model", "seed", "val_macro_f1"]
    s1 = select_median_seeds(pd.DataFrame(a_fc)[val_cols])
    s2 = select_median_seeds(pd.DataFrame(leak_recs)[val_cols])
    assert s1 == s2
    ok("permuting TEST labels changes nothing in training curves, selected epochs or median-seed selection")

    print("Aggregate, tables, figures, errors")
    selection = aggregate(cfgs)
    make_tables(cfgs, CONFIG_DIR / "published_baselines.yaml")
    make_figures(cfgs)
    err = export_errors(cfgs)
    rd = Path(cfgs["taskA"]["paths"]["results_dir"])

    try:
        select_median_seeds(pd.DataFrame({"task": ["t"], "model": ["m"], "seed": [0], "val_macro_f1": [0.5],
                                          "test_macro_f1": [0.4]}))
        raise AssertionError("select_median_seeds accepted test columns")
    except AssertionError as e:
        assert "must not see test" in str(e)
    for t in TASKS:
        for model, sel in selection["median_seed"][t].items():
            if model == "majority":
                continue
            vals = sorted((v, int(s)) for s, v in sel["all_seeds"].items())
            assert sel["seed"] == vals[1][1] and len(vals) == 3
    ok("selection.json: median-by-validation seed (independent recomputation); refuses test columns")

    runs = read_table(rd / "runs.csv")
    assert len(runs) == 29, len(runs)
    need = ["task", "model", "text_encoder", "loss", "seed", "val_macro_f1", "selected_epoch", "test_macro_f1",
            "test_accuracy", "test_weighted_f1", "trainable_params", "train_time_s", "device", "cpu",
            "test_pos_precision", "test_pos_recall", "test_correct_affected_individuals"]
    assert all(c in runs.columns for c in need), [c for c in need if c not in runs.columns]
    assert runs.groupby("task")["data_hash"].nunique().eq(1).all()
    summ = read_json(rd / "summary.json")
    assert set(summ["taskA"]) == {"majority", "text_cnn", "text_bilstm", "image_mlp", "fusion_cnn", "fusion_bilstm"}
    ok("runs.csv: 29 rows (27 learned + 2 majority), required columns; summary.csv/json; one data_hash per task")

    missing = check_outputs(cfgs)
    assert not missing, missing
    ok("all required output files present (runs, summary, predictions, curves, confusion, tables, errors, checkpoints)")

    md_a = (rd / "error_analysis" / "taskA_errors.md").read_text(encoding="utf-8")
    ca = err["taskA"]["counts"]["fusion_cnn"]
    n_a = cfgs["taskA"]["analysis"]["n_per_category_A"]
    assert md_a.count("### fusion_helps") == min(ca["fusion_helps"], n_a)
    assert md_a.count("### fusion_fails") == min(ca["fusion_fails"], n_a)
    assert err["taskB"]["n_exported"] >= min(4, err["taskB"]["n_errors_a"])
    assert ca["fusion_helps"] + ca["fusion_fails"] > 0 and err["taskB"]["n_exported"] > 0, \
        "synthetic data produced no error cases; entry rendering untested"
    ea = read_table(rd / "error_analysis" / "taskA_errors.csv")
    assert set(ea["tweet_id"]) <= info["tweet_ids"]
    ok(f"error exports: taskA {ca}, taskB exported {err['taskB']['n_exported']} misclassifications")

    imgs = [p for d in (rd, run1 / "outputs") for p in d.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")]
    assert not imgs, imgs
    ok("no raw images under results/ or outputs/")

    # Selected checkpoint reproduces its saved dev probabilities.
    for t in TASKS:
        model, ck = load_checkpoint(rd / "checkpoints" / t / "model_best.pt")
        data = TaskData(ck["config"], load_image=bool(ck["config"]["experiment"]["use_image"]))
        assert data.vocab.itos == ck["vocab"]["itos"]
        probs, _, _ = predict(model, data.splits["dev"], ck["config"], torch.device("cpu"))
        sel = selection["selected_model"][t]
        p = read_predictions(rd / "predictions" / f"{t}_{sel['model']}_seed{sel['seed']}.csv")
        p = p[p["split"] == "dev"]
        saved = p[[f"prob_{c}" for c in ck["classes"]]].to_numpy()
        assert np.allclose(probs, saved, atol=1e-6)
    ok("selected checkpoints reload (weights_only) and reproduce saved dev probabilities")
    energy_checks(rd, ov)
    print(f"Pipeline smoke test finished in {time.perf_counter() - t0:.1f}s")


def energy_checks(rd: Path, ov: list[str]) -> None:
    """Environmental-impact stage: formula, local path (no compute log) and cloud path (synthetic compute log)."""
    import json

    from crisismmd.energy.estimate import SCENARIOS, Estimator
    from crisismmd.energy.report import run_energy

    hw = {"cpu_w_per_core": [8, 10, 12], "n_cores": 4, "gpu_w": 70, "n_gpu": 1, "ram_gb": 16, "location": "x"}
    est = Estimator({"hardware": {"h": hw}, "utilisation": {"train": {"gpu": [0.1, 0.3, 0.5], "cpu": [0.5, 0.5, 0.5]}},
                     "locations": {"x": {"pue": [1.0, 1.2, 1.5], "carbon_g_per_kwh": [100, 400, 800]}},
                     "ram_w_per_gb": 0.5})
    c = SCENARIOS["central"]
    watts = 10 * 4 * 0.5 + 70 * 0.3 + 16 * 0.5
    assert abs(est.power_w("h", "train", c) - watts) < 1e-9
    assert abs(est.kwh(7200, "h", "train", c) - 2 * watts * 1.2 / 1000) < 1e-12
    assert abs(est.kg(7200, "h", "train", c) - 2 * watts * 1.2 / 1000 * 0.4) < 1e-12
    assert est.kwh(3600, "h", "train", SCENARIOS["low"]) < est.kwh(3600, "h", "train", c) \
        < est.kwh(3600, "h", "train", SCENARIOS["high"])

    out = rd / "energy"
    eov = [o for o in ov if o.startswith("paths.results_dir=")]
    for cloud in (False, True):
        if cloud:  # fake Modal log: every job took its runs' training time + 6 s; majority jobs 2 s
            runs = read_table(rd / "runs.csv")
            runs["train_time_s"] = pd.to_numeric(runs["train_time_s"])
            jobs = [{"id": f"{t}__{m}", "model": m, "job_wall_s": float(g["train_time_s"].sum()) + (2.0 if m == "majority" else 6.0)}
                    for (t, m), g in runs.groupby(["task", "model"])]
            (rd / "compute_log.json").write_text(json.dumps({
                "started_utc": "2026-01-01T00:00:00Z", "finished_utc": "2026-01-01T00:10:00Z",
                "setup": {"prepare_s": 10.0, "download_s": 60.0}, "extract_wall_s": 100.0,
                "extract": {"feature_meta": {"n_images": 10}}, "finalize": {"aggregate_s": 5.0}, "jobs": jobs}))
        ind = run_energy(None, eov)
        log_df = read_table(out / "experiment_log.csv")
        num = lambda col: pd.to_numeric(log_df[col])  # noqa: E731
        stages = read_table(out / "stage_summary.csv")
        tot = float(stages.loc[stages["stage"] == "total", "kwh_central"].iloc[0])
        assert abs(num("energy_kwh").sum() - tot) < 1e-12 and abs(ind["total_kwh"]["central"] - tot) < 1e-12
        assert (num("energy_kwh_low") <= num("energy_kwh") + 1e-15).all()
        assert (num("energy_kwh") <= num("energy_kwh_high") + 1e-15).all()
        assert log_df["experiment_id"].is_unique and set(log_df["run_type"]) <= {"debug", "exploratory", "final", "failed"}
        for f in ("energy_by_stage", "energy_by_family", "f1_vs_energy", "energy_by_model", "scaling", "sensitivity"):
            assert (out / "figures" / f"{f}.png").exists(), f
        scal = read_table(out / "scaling.csv")
        k = pd.to_numeric(scal["kwh_central"]).to_numpy()
        assert k[0] < k[1] < k[2], k
        ab = log_df[log_df["part"].isin(["A", "B"])]
        assert len(ab) == 29
        if cloud:
            over = pd.to_numeric(ab["overhead_s"])
            maj = ab["model"] == "majority"
            assert np.allclose(over[maj], 2.0) and np.allclose(over[~maj], 2.0), over  # 6 s split over 3 seeds
            assert {"data_prep", "artefacts", "orchestration"} <= set(stages["stage"])
            orch = log_df[log_df["experiment_id"].str.endswith("_orchestrator")]
            assert abs(float(orch["runtime_s"].iloc[0]) - (600 - 60)) < 1e-9  # download time excluded
        else:
            assert np.allclose(pd.to_numeric(ab["overhead_s"]), 0.0)
    (rd / "compute_log.json").unlink()
    ok("energy: formula matches hand calculation; log/stage totals agree; low<=central<=high; "
       "job overhead split; download excluded; scaling monotone; figures written")


def test_smoke_pipeline():
    setup_logging(logging.WARNING)
    logging.getLogger("crisismmd").setLevel(logging.WARNING)
    unit_checks()
    work = Path(tempfile.mkdtemp(prefix="crisismmd_smoke_"))
    try:
        smoke_pipeline(work)
    finally:
        if "--keep" not in sys.argv:
            shutil.rmtree(work, ignore_errors=True)
        else:
            print(f"Kept smoke artefacts in {work}")


if __name__ == "__main__":
    test_smoke_pipeline()
    print(f"\nALL {len(CHECKS)} SMOKE CHECKS PASSED")
