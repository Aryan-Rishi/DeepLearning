"""Checks for the environmental-impact accounting (guidance Description 2), run on the committed logs.

Run:  python tests/test_environment.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from crisismmd.eval import environment as E  # noqa: E402

REQUIRED = ["experiment_id", "part", "task", "run_type", "model", "seed", "examples_processed",
            "dataset_fraction", "epochs_completed", "batch_size", "device", "runtime_s", "energy_kwh",
            "carbon_intensity_g_per_kwh", "carbon_intensity_source", "emissions_kgco2e", "val_macro_f1",
            "test_macro_f1", "status", "cache_used", "rerun_reason"]


def main():
    cfg = E.load_env_cfg()
    C, R, meta = E.build(cfg)
    C = E.add_energy(C, cfg)
    L = E.run_log(C, R, cfg)
    S = E.stage_table(C, L)
    F = E.family_table(C, L, cfg)
    M = E.model_table(C, L, cfg)
    P = E.comparison_table(M, cfg)
    checks = []

    def ok(cond, msg):
        assert cond, msg
        checks.append(msg)

    ok(L["experiment_id"].is_unique, "every run has a unique experiment ID")
    ok(set(L["run_type"]) <= {"debug", "exploratory", "final", "failed"}, "run types are the four allowed labels")
    ok(all(c in L.columns for c in REQUIRED), "all compulsory log fields (guidance §3) are present")
    ok(L["energy_kwh"].notna().all() and (L["energy_kwh"] > 0).all(), "every run has a positive energy estimate")
    ok(((L["energy_kwh_low"] <= L["energy_kwh"]) & (L["energy_kwh"] <= L["energy_kwh_high"])).all(),
       "low <= central <= high for every run")
    ok(np.allclose(L["emissions_kgco2e"], L["energy_kwh"] * L["carbon_intensity_g_per_kwh"] / 1000),
       "C = E x I for every run (§4.1)")
    tot = S.loc[S["key"] == "total", "energy_kwh"].iloc[0]
    ok(np.isclose(tot, L.loc[L["in_boundary"], "energy_kwh"].sum()), "stage totals equal the sum over runs (§4.2)")
    ok(not L.loc[L["experiment_id"] == "F-DOWNLOAD", "in_boundary"].iloc[0], "dataset download is outside the boundary")
    learned = L[L["part"].isin(["A", "B"]) & (L["model"] != "majority")]
    ok(len(learned) == 27 and (L[(L["part"] == "C") & (L["model"] != "-")].shape[0] == 24),
       "27 learned A/B runs and 24 Part C runs are logged")
    ok(L.loc[L["run_type"] == "exploratory", "test_macro_f1"].isna().all(), "no test score is logged for tuning runs")
    ok((L.loc[L["run_type"] == "failed", "rerun_reason"].str.len() > 0).all(), "every failed run states its reason")
    ok(np.isclose(F["energy_kwh"].sum(), tot) and np.isclose(F["share"].sum(), 1.0),
       "model-family energies sum to the stage total (§7.3)")
    ok(F["runs"].sum() == L["in_boundary"].sum(), "every in-boundary run belongs to exactly one family")
    ok(len(P) == len(cfg["pairwise_comparisons"]) and P["verdict"].str.len().gt(0).all(),
       "every configured pairwise comparison has a verdict (§4.4)")
    ok(P["marginal_gco2e_per_f1_point"].dropna().gt(0).all(), "marginal cost is only reported when F1 gains at extra cost")
    for m in checks:
        print(f"  [ok] {m}")
    print(f"\nALL {len(checks)} ENVIRONMENT CHECKS PASSED")


if __name__ == "__main__":
    main()
