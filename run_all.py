"""Run the whole pipeline in order.

  python run_all.py                                        # full run (seeds 0,1,2, up to 20 epochs)
  python run_all.py --profile configs/profiles/quick.yaml  # quick CPU sanity run
  python run_all.py --feature-cache path/to/provided.npz   # use a teaching-team feature cache

Stages: prepare -> extract-features (skipped if the cache exists) -> run-matrix taskA -> run-matrix taskB
        -> aggregate (+tables) -> figures -> export-errors -> check-outputs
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
    a = p.parse_args(argv)
    setup_logging()
    overrides = list(a.set) + ([f"paths.feature_cache={a.feature_cache}"] if a.feature_cache else [])

    from crisismmd.data.prepare import run_prepare
    from crisismmd.eval.aggregate import aggregate
    from crisismmd.eval.errors import export_errors
    from crisismmd.eval.figures import make_figures
    from crisismmd.eval.tables import make_tables
    from crisismmd.features.extract import extract_features
    from crisismmd.training.matrix import run_matrix

    t0 = time.perf_counter()
    cfgs = task_cfgs(a.tasks, a.profile, overrides)
    log.info("== 1/7 prepare")
    run_prepare(list(cfgs.values()))
    log.info("== 2/7 extract features")
    extract_features(list(cfgs.values()))
    for i, task in enumerate(cfgs, 3):
        log.info("== %d/7 run matrix %s", i, task)
        run_matrix(task, a.profile, overrides, skip_existing=a.skip_existing)
    log.info("== 5/7 aggregate + tables")
    aggregate(cfgs)
    make_tables(cfgs, CONFIG_DIR / "published_baselines.yaml")
    log.info("== 6/7 figures")
    make_figures(cfgs)
    log.info("== 7/7 error analysis")
    export_errors(cfgs)
    missing = check_outputs(cfgs)
    log.info("Finished in %.1f min", (time.perf_counter() - t0) / 60)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
