"""Command-line interface: ``python -m sediment.cli <command>`` (research.md 11).

Commands: ``verify``, ``profile``, ``manifest``, ``train``, ``tune``, ``run``,
``freeze``, ``report``. Flags beyond research.md 11:

* every command: ``--log-level``; ``--threads`` sets ``torch.set_num_threads``
  (CPU-core-hour accounting multiplies wall time by this thread count; the thread
  count is part of the platform fingerprint, so give ``manifest``, ``freeze``, ``run``
  and ``report`` of one confirmatory run the same value);
* ``profile --out``: write ``resources.json``; ``manifest --split all`` or a section
  name (``test``, ``ood/<env>``, ``diagnostic/<suite>``) or a split namespace;
* ``train --lr``: recorded learning-rate override (validation-only sensitivity study);
* ``run --override-cap``: run although the projected cost exceeds the cap (recorded
  in ``metadata.json``); ``--skip-ood`` / ``--skip-diagnostics``: leave those
  conditions unexecuted (the report lists them as not executed; refused for a
  confirmatory configuration; the run exits 2 because the registered plan is not
  complete);
* ``freeze --allow-dirty``: freeze from a dirty git tree (non-confirmatory use only).

Exit codes: 0 success, 1 verification failure, 2 run finished with recorded
failures or with units of the registered plan not complete, 3 refused (budget cap,
protocol, or integrity check).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import torch

from sediment.config import load_experiment_config
from sediment.train import DEVICE_CHOICES

EXIT_OK, EXIT_VERIFY_FAILED, EXIT_RUN_FAILURES, EXIT_REFUSED = 0, 1, 2, 3


def _print_json(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, default=str))


def cmd_verify(args) -> int:
    from sediment.verify import run_verify

    result = run_verify(load_experiment_config(args.config), device=args.device)
    for c in result["checks"]:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {c['check']}: {c['detail']}")
    print("verify: all checks passed" if result["passed"] else "verify: FAILED")
    return EXIT_OK if result["passed"] else EXIT_VERIFY_FAILED


def cmd_profile(args) -> int:
    from sediment.profile import run_profile, summarize_profile

    result = run_profile(load_experiment_config(args.config), device=args.device, out_path=args.out)
    print(summarize_profile(result))
    if args.out:
        print(f"wrote {args.out}")
    return EXIT_OK


def cmd_manifest(args) -> int:
    from sediment.data.manifests import (
        build_manifest,
        manifest_sections,
        write_manifest,
    )

    config = load_experiment_config(args.config)
    specs = manifest_sections(config)
    if args.split == "all":
        sections = None
    else:
        sections = [name for name, split in specs if args.split in (name, split)]
        if not sections:
            known = sorted({n for n, _ in specs} | {s for _, s in specs})
            raise SystemExit(f"--split {args.split!r} matches no section; choose 'all' or one of {known}")
    manifest = build_manifest(config, sections=sections)
    written = write_manifest(args.out, manifest)
    print(f"{'wrote' if written else 'unchanged (identical manifest exists)'} {args.out}")
    print(f"manifest_sha256 {manifest['manifest_sha256']}; sections {[s['name'] for s in manifest['sections']]}")
    return EXIT_OK


def cmd_train(args) -> int:
    from sediment.pipeline import train_unit

    config = load_experiment_config(args.config)
    res = train_unit(config, args.model, args.seed, args.out, device=args.device, lr=args.lr)
    _print_json({k: getattr(res, k) for k in ("method_id", "config_id", "seed", "steps", "batches", "best_step",
                                               "best_val_nll", "completed", "counters", "lr", "out_dir", "provenance")})
    return EXIT_OK if res.completed else EXIT_RUN_FAILURES


def cmd_tune(args) -> int:
    from sediment.pipeline import tune_baselines

    tuning = tune_baselines(load_experiment_config(args.config), args.out, device=args.device)
    print(f"wrote {Path(args.out) / 'tuning.json'}")
    _print_json(tuning["family_best"])
    return EXIT_OK


def cmd_run(args) -> int:
    from sediment.pipeline import RunOptions, run_experiment

    opts = RunOptions(device=args.device, protocol=args.protocol, override_cap=args.override_cap,
                      skip_ood=args.skip_ood, skip_diagnostics=args.skip_diagnostics)
    summary = run_experiment(load_experiment_config(args.config), args.out, opts)
    print(f"run {summary.run_id}: {summary.units_completed}/{summary.units_total} evaluation units complete, "
          f"{len(summary.units_skipped)} skipped, {summary.failures} new failures")
    print(f"registered plan: {summary.units_registered_completed}/{summary.units_registered} units complete")
    print(f"budget: {summary.budget['projection']['cap_kind']} {summary.budget['projection']['compared_hours']:.4f} "
          f"vs cap {summary.budget['projection']['cap_hours']} (override_cap={summary.budget['override_cap']})")
    cost = summary.measured_cost
    print(f"measured cost: {cost['cap_kind']} {cost['compared_hours']:.4f} vs cap {cost['cap_hours']} "
          f"(within_cap={cost['within_cap']}; records without a measured cost: {cost['unmeasured_records']})")
    return EXIT_OK if summary.complete else EXIT_RUN_FAILURES


def cmd_freeze(args) -> int:
    from sediment.pipeline import freeze_protocol

    protocol = freeze_protocol(load_experiment_config(args.config), pilot_dir=args.pilot, out_path=args.out,
                               allow_dirty=args.allow_dirty)
    print(f"wrote {args.out} (protocol_sha256 {protocol['protocol_sha256']})")
    print(f"confirm_manifest_sha256 {protocol['confirm_manifest_sha256']}; git {protocol['git_commit'][:12]} dirty={protocol['git_dirty']}")
    return EXIT_OK


def cmd_report(args) -> int:
    from sediment.report import build_report

    summary = build_report(args.input, args.out)
    print(f"wrote {Path(args.out) / 'report.md'}, summary.json, and {len(summary['figures'])} figures")
    for name, h in summary["hypotheses"].items():
        print(f"{name}: {h['status']}")
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sediment.cli", description="sediment experiment pipeline")
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name: str, fn, help_text: str, *, config: bool = True, device: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text)
        if config:
            p.add_argument("--config", required=True, help="experiment YAML (environments.yaml beside it)")
        if device:
            p.add_argument("--device", default="auto", choices=DEVICE_CHOICES, help="auto = cuda if available, else cpu")
        p.add_argument("--threads", type=int, default=None,
                       help="torch CPU threads (default: torch's choice); part of the platform fingerprint")
        p.set_defaults(func=fn)
        return p

    add("verify", cmd_verify, "deterministic analytical checks and a tiny training/evaluation cycle")
    p = add("profile", cmd_profile, "measure throughput and memory; project the full run cost against the cap")
    p.add_argument("--out", default=None, help="write resources.json (a .json path or a directory)")
    p = add("manifest", cmd_manifest, "write a deterministic, immutable split manifest", device=False)
    p.add_argument("--split", default="all", help="'all', a section name, or a split namespace")
    p.add_argument("--out", required=True)
    p = add("train", cmd_train, "train one learned model (resumes at batch boundaries)")
    p.add_argument("--model", required=True)
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--out", required=True)
    p.add_argument("--lr", type=float, default=None, help="learning-rate override (recorded in the config id)")
    p = add("tune", cmd_tune, "score deterministic baseline grids on validation; write frozen tuning.json")
    p.add_argument("--out", required=True)
    p = add("run", cmd_run, "orchestrated run: train, tune, select on validation, evaluate every unit")
    p.add_argument("--out", required=True)
    p.add_argument("--protocol", default=None, help="frozen protocol.json (required for confirmatory configs)")
    p.add_argument("--override-cap", action="store_true", help="run although the projected cost exceeds the cap")
    p.add_argument("--skip-ood", action="store_true", help="leave OOD conditions unexecuted")
    p.add_argument("--skip-diagnostics", action="store_true", help="leave orthogonal and diagnostic suites unexecuted")
    p = add("freeze", cmd_freeze, "write the sealed confirmatory protocol before test access", device=False)
    p.add_argument("--pilot", required=True, help="pilot run directory")
    p.add_argument("--out", required=True, help="protocol.json path")
    p.add_argument("--allow-dirty", action="store_true", help="allow a dirty git tree (non-confirmatory use only)")
    p = add("report", cmd_report, "aggregate raw artifacts into report.md, summary.json and figures", config=False, device=False)
    p.add_argument("--input", required=True, help="run directory")
    p.add_argument("--out", required=True, help="report directory")
    return parser


def _refusal_errors() -> tuple[type[BaseException], ...]:
    """Integrity, protocol, and budget refusals (exit code 3); evaluated only when a
    command raises, so the heavy modules load lazily."""
    from sediment.data.manifests import ManifestError
    from sediment.evaluate import SelectionGateError
    from sediment.io import ImmutableFileError
    from sediment.pipeline import BudgetError, ProtocolError
    from sediment.report import ReportError

    return (BudgetError, ProtocolError, ManifestError, SelectionGateError, ImmutableFileError, ReportError)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if getattr(args, "threads", None):
        torch.set_num_threads(args.threads)
    try:
        return args.func(args)
    except _refusal_errors() as exc:
        print(f"{args.command} refused: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
