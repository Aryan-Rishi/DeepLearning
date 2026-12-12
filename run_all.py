"""Run the whole pipeline in order.

  python run_all.py                                        # full run (seeds 0,1,2, up to 20 epochs)
  python run_all.py --profile configs/profiles/quick.yaml  # quick CPU sanity run
  python run_all.py --feature-cache path/to/provided.npz   # use a teaching-team feature cache

The stages run in this order: prepare, extract features (skipped if the cache already exists),
train Task A, Task B and Part C, aggregate, figures, error exports, output check, Part C report and
finally the environmental-impact analysis (`environment`), which is skipped for profile or
results-dir overrides because it reads the committed results/. Pass --skip-partc to leave Part C out.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from crisismmd.cli import ALL_TASKS, check_outputs, task_cfgs
from crisismmd.config import CONFIG_DIR
from crisismmd.io_utils import setup_logging

log = logging.getLogger("crisismmd")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", default=None)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--feature-cache", default=None, help="path to an existing/provided feature cache")
    p.add_argument("--skip-existing", action="store_true", help="reuse finished runs with the same data_hash")
    p.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    p.add_argument("--skip-partc", action="store_true", help="run Parts A and B only")
    a = p.parse_args(argv)
    setup_logging()
    overrides = list(a.set) + ([f"paths.feature_cache={a.feature_cache}"] if a.feature_cache else [])

    from crisismmd.cli import report_partc
    from crisismmd.data.prepare import run_prepare
    from crisismmd.eval.aggregate import aggregate
    from crisismmd.eval.errors import export_errors
    from crisismmd.eval.figures import make_figures
    from crisismmd.eval.tables import make_tables
    from crisismmd.features.extract import extract_features
    from crisismmd.partc.train import run_partc
    from crisismmd.training.matrix import run_matrix

    t0 = time.perf_counter()
    cfgs = task_cfgs(a.tasks, a.profile, overrides)
    partc = not a.skip_partc
    log.info("== prepare")
    run_prepare(list(cfgs.values()))
    log.info("== extract features")
    extract_features(list(cfgs.values()))
    for task in cfgs:
        log.info("== run matrix %s", task)
        run_matrix(task, a.profile, overrides, skip_existing=a.skip_existing)
    if partc:
        log.info("== Part C (C1 missing modalities) runs")
        run_partc(a.profile, overrides, skip_existing=a.skip_existing)
    log.info("== aggregate + tables")
    aggregate(cfgs)
    make_tables(cfgs, CONFIG_DIR / "published_baselines.yaml")
    log.info("== figures")
    make_figures(cfgs)
    log.info("== error analysis")
    export_errors(cfgs)
    missing = check_outputs(cfgs)
    if partc:
        log.info("== Part C report")
        missing += report_partc(a.profile, overrides)
    if any(o.startswith("paths.results_dir=") for o in overrides) or a.profile:
        log.info("== environmental impact: skipped (it reads the committed results/, not a profile's output dir)")
    else:
        log.info("== environmental impact (energy / emissions estimates)")
        from crisismmd.eval.environment import run_environment
        run_environment()
    log.info("Finished in %.1f min", (time.perf_counter() - t0) / 60)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
