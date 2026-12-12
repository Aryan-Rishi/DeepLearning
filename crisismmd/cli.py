"""Command-line interface: one subcommand per pipeline stage.

  python -m crisismmd prepare          [--tasks taskA taskB]
  python -m crisismmd extract-features [--tasks taskA taskB] [--force]
  python -m crisismmd train            --task taskA --model fusion_cnn --seed 0
  python -m crisismmd run-matrix       --task taskA [--seeds 0 1 2] [--models ...] [--skip-existing]
  python -m crisismmd aggregate        (runs.csv, selection.json, summary, tables, selected checkpoints)
  python -m crisismmd figures          (confusion matrices, learning curves, summary bars)
  python -m crisismmd export-errors
  python -m crisismmd check-outputs
  python -m crisismmd run-partc        [--models ...] [--p 0.25 0.5] [--seeds 0 1 2] [--skip-existing]
  python -m crisismmd report-partc     (Part C tables, deltas, factorial effects, figures)
  python -m crisismmd energy           (environmental impact: run log, kWh/kgCO2e tables, scaling, figures)
  python -m crisismmd environment      (energy / CO2e run log, tables, figures, report section)

Global options (before or after the subcommand): --profile PATH, --set key.sub=value (repeatable).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from crisismmd.config import CONFIG_DIR, load_task
from crisismmd.io_utils import read_json, required_outputs, setup_logging

log = logging.getLogger("crisismmd")
ALL_TASKS = ["taskA", "taskB"]


def _norm_task(t: str) -> str:
    return {"a": "taskA", "b": "taskB"}.get(t.lower(), t)


def task_cfgs(tasks, profile, overrides) -> dict[str, dict]:
    return {t: load_task(t, profile, overrides) for t in [_norm_task(x) for x in tasks]}


def cmd_prepare(a):
    from crisismmd.data.prepare import run_prepare
    run_prepare(list(task_cfgs(a.tasks, a.profile, a.set).values()))


def cmd_extract(a):
    from crisismmd.features.extract import extract_features
    extract_features(list(task_cfgs(a.tasks, a.profile, a.set).values()), force=a.force)


def cmd_train(a):
    from crisismmd.training.matrix import run_one
    rec = run_one(_norm_task(a.task), a.model, a.seed, a.profile, a.set)
    log.info("val_macro_f1=%.4f selected_epoch=%s", rec["val_macro_f1"], rec["selected_epoch"])


def cmd_matrix(a):
    from crisismmd.training.matrix import run_matrix
    run_matrix(_norm_task(a.task), a.profile, a.set, seeds=a.seeds, models=a.models, skip_existing=a.skip_existing)


def cmd_aggregate(a):
    from crisismmd.eval.aggregate import aggregate
    from crisismmd.eval.tables import make_tables
    cfgs = task_cfgs(a.tasks, a.profile, a.set)
    aggregate(cfgs)
    make_tables(cfgs, CONFIG_DIR / "published_baselines.yaml")


def cmd_figures(a):
    from crisismmd.eval.figures import make_figures
    make_figures(task_cfgs(a.tasks, a.profile, a.set))


def cmd_errors(a):
    from crisismmd.eval.errors import export_errors
    export_errors(task_cfgs(a.tasks, a.profile, a.set))


def check_outputs(cfgs: dict[str, dict]) -> list[Path]:
    any_cfg = next(iter(cfgs.values()))
    rd = Path(any_cfg["paths"]["results_dir"])
    selection = read_json(rd / "selection.json")
    req = required_outputs(rd, {t: c["task"]["experiments"] for t, c in cfgs.items()}, any_cfg["seeds"], selection)
    missing = [p for p in req if not p.exists()]
    for p in missing:
        log.error("MISSING output: %s", p)
    log.info("Output check: %d/%d required files present", len(req) - len(missing), len(req))
    return missing


def cmd_check(a):
    if check_outputs(task_cfgs(a.tasks, a.profile, a.set)):
        sys.exit(1)


def cmd_partc(a):
    from crisismmd.partc.train import run_partc
    run_partc(a.profile, a.set, seeds=a.seeds, models=a.models, p_values=a.p, skip_existing=a.skip_existing)


def report_partc(profile=None, overrides=None) -> list[Path]:
    from crisismmd.partc.report import aggregate_partc, required_partc_outputs
    cfg = load_task("taskC", profile, overrides)
    aggregate_partc(cfg)
    req = required_partc_outputs(cfg)
    missing = [p for p in req if not p.exists()]
    for p in missing:
        log.error("MISSING Part C output: %s", p)
    log.info("Part C output check: %d/%d required files present", len(req) - len(missing), len(req))
    return missing


def cmd_partc_report(a):
    if report_partc(a.profile, a.set):
        sys.exit(1)


def cmd_energy(a):
    from crisismmd.energy.report import run_energy
    run_energy(a.profile, a.set)


def cmd_environment(a):
    from crisismmd.eval.environment import run_environment
    run_environment()


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--profile", default=None, help="overlay YAML, e.g. configs/profiles/quick.yaml")
    common.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="config override, e.g. --set training.max_epochs=5 (repeatable)")
    common.add_argument("--tasks", nargs="+", default=ALL_TASKS)
    common.add_argument("--log-level", default="INFO")
    p = argparse.ArgumentParser(prog="python -m crisismmd", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", parents=[common]).set_defaults(fn=cmd_prepare)
    s = sub.add_parser("extract-features", parents=[common])
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_extract)
    s = sub.add_parser("train", parents=[common])
    s.add_argument("--task", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser("run-matrix", parents=[common])
    s.add_argument("--task", required=True)
    s.add_argument("--seeds", type=int, nargs="+", default=None)
    s.add_argument("--models", nargs="+", default=None)
    s.add_argument("--skip-existing", action="store_true")
    s.set_defaults(fn=cmd_matrix)
    sub.add_parser("aggregate", parents=[common]).set_defaults(fn=cmd_aggregate)
    sub.add_parser("figures", parents=[common]).set_defaults(fn=cmd_figures)
    sub.add_parser("export-errors", parents=[common]).set_defaults(fn=cmd_errors)
    sub.add_parser("check-outputs", parents=[common]).set_defaults(fn=cmd_check)
    s = sub.add_parser("run-partc", parents=[common])
    s.add_argument("--seeds", type=int, nargs="+", default=None)
    s.add_argument("--models", nargs="+", default=None)
    s.add_argument("--p", type=float, nargs="+", default=None, help="subset of the modality-dropout grid")
    s.add_argument("--skip-existing", action="store_true")
    s.set_defaults(fn=cmd_partc)
    sub.add_parser("report-partc", parents=[common]).set_defaults(fn=cmd_partc_report)
    sub.add_parser("energy", parents=[common]).set_defaults(fn=cmd_energy)
    sub.add_parser("environment", parents=[common]).set_defaults(fn=cmd_environment)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    setup_logging(getattr(logging, a.log_level.upper()))
    a.fn(a)


if __name__ == "__main__":
    main()
