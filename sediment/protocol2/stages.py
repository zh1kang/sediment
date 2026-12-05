"""Stages of a protocol 2.0.0 run (amendment 2.0.0, section 8).

Run directory::

    <run>/protocol.json, validation_manifest.json   written by freeze
    <run>/config.resolved.yaml                      written once by the first stage
    <run>/tune/<env>/chunk_<i>.jsonl                rule-validation scores (stage ``tune``)
    <run>/models/<recipe>/<config_id>/seed_<s>/     training unit, ``summary.json`` or ``failed.json`` last (stage ``train``)
    <run>/selection.json                            sealed R*(L), load-blind rule, learned choices, checkpoints
    <run>/test_manifest.json                        test stream hashes, written after selection.json (stage ``select``)
    <run>/eval/<env>/<keys>/<unit>.jsonl            per-episode test records (stages ``eval-rules``, ``eval-learned``)
    <run>/targeted/<unit>.json                      natural targeted-suite aggregates
    <run>/cost/<stage>/<index>/<stamp>.json         wall time x threads of every unit invocation
    <run>/invocations/<stage>-<index>-<stamp>.json  git state, platform, packages of every invocation

Every unit writes only its own files and is skipped when its final file exists, so array
tasks run in parallel and a resubmission resumes. A training unit resumes at its last
batch boundary. Order: ``tune`` and ``train`` (independent), then ``select``, then
``eval-rules`` and ``eval-learned``. ``select`` refuses to seal a selection while a test
manifest or any evaluation output exists, and evaluation refuses to run without a sealed
selection linked to the protocol and a test manifest linked to that selection.

Numerical failure rule (amendment 2.0.0, sections 3.2 and 6.1): a training unit that raises
``FloatingPointError`` (non-finite loss, gradient or validation score) writes
``failed.json`` as its final file; training is deterministic, so there is no retry. A
failed candidate leaves its choice group; a role whose only arm failed on any seed, or
whose every candidate failed, is ``incomplete`` and is not evaluated on test streams.
"""

from __future__ import annotations

import json
import logging
import math
import os
import socket
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from sediment import SCHEMA_VERSION
from sediment.config import canonical_json
from sediment.data.events import collate_episodes
from sediment.data.manifests import platform_fingerprint
from sediment.evaluate import (
    EvalContext,
    SelectionGateError,
    evaluate_natural_episodes,
    evaluate_targeted_suite,
    load_verified_selection,
    rank_candidates,
    seal,
)
from sediment.io import (
    append_jsonl_atomic,
    read_json,
    read_jsonl,
    write_bytes_atomic,
    write_json_atomic,
    write_json_immutable,
)
from sediment.metrics import CORE_QUERY_METRICS
from sediment.models import build_model_for_env
from sediment.pipeline import (
    BudgetError,
    ProtocolError,
    git_state,
    package_versions,
    sha256_file,
)
from sediment.protocol2.config import (
    Protocol2Config,
    load_resolved_protocol2_config,
    resolved_protocol2_yaml,
)
from sediment.protocol2.design import (
    CHOICE_ROLES,
    REFERENCES,
    ROLES,
    RULE_VALIDATION_SPLIT,
    SELECTION_RULE,
    TARGETED_SPLIT,
    TEST_SPLIT,
    TUNE_CHUNKS,
    Arm,
    RuleConfig,
    check_pool_families,
    choice_rule,
    eval_learned_units,
    pool_configs,
    pool_sha256,
    train_units,
    trained_arms,
    tune_units,
)
from sediment.protocol2.protocol import (
    PROTOCOL_FILE,
    VALIDATION_MANIFEST_FILE,
    verify_protocol,
)
from sediment.protocol2.streams import (
    build_test_manifest,
    check_cases,
    check_episodes,
    checkpoint_validation_episodes,
    keyed,
    manifest_section,
    rule_validation_episodes,
    section_name,
    targeted_cases,
    test_episodes,
    verify_manifest_content,
)
from sediment.protocol2.trainer import load_arm_model, train_arm
from sediment.train import (
    DONE_SENTINEL,
    VALIDATION_METRICS,
    evaluate_validation,
    final_quarter_window,
)

logger = logging.getLogger(__name__)

STAGES = ("tune", "train", "select", "eval-rules", "eval-learned")
CONFIG_RESOLVED_FILE = "config.resolved.yaml"
SELECTION_FILE = "selection.json"
TEST_MANIFEST_FILE = "test_manifest.json"
SUMMARY_FILE = "summary.json"
FAILED_FILE = "failed.json"
# Records kept per test stream: the endpoint and its NLL, and current-query accuracy.
KEPT_RECORDS = {("final_quarter_stable", "accuracy"), ("final_quarter_stable", "nll"), ("final_quarter_current", "accuracy")}


def utc_stamp() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())


def _write_text_once(path: Path, text: str) -> None:
    """Write ``text`` once (unique temporary name, so parallel tasks may race safely);
    an existing file must hold the same text."""
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise ProtocolError(f"{path} exists with other content; a run directory is bound to one configuration")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def state_bytes(model) -> dict[str, int]:
    report = model.initial_state(1, "cpu").byte_report()
    logical = int(model.logical_bytes_per_stream()) if hasattr(model, "logical_bytes_per_stream") else report["logical_used_bytes_per_stream"]
    return {"allocated_bytes_per_stream": int(report["allocated_bytes_per_stream"]), "logical_used_bytes_per_stream": logical}


# ---------------------------------------------------------------------------
# Run handle
# ---------------------------------------------------------------------------


@dataclass
class Run:
    config: Protocol2Config
    run_dir: Path
    protocol: dict[str, Any]
    validation_manifest: dict[str, Any]
    override_cap: bool = False

    @property
    def run_id(self) -> str:
        return f"{self.config.name}_{self.protocol['protocol_sha256'][:12]}"

    def path(self, *parts: str) -> Path:
        return self.run_dir.joinpath(*parts)


def open_run(config: Protocol2Config, run_dir: str | Path, protocol_path: str | Path, *, override_cap: bool = False) -> Run:
    """Verify the frozen protocol against the current state and bind the run directory
    to it: ``protocol.json``, ``validation_manifest.json`` and ``config.resolved.yaml``
    are copied once and must match afterwards."""
    run_dir = Path(run_dir)
    protocol_path = Path(protocol_path)
    protocol = read_json(protocol_path)
    verify_protocol(protocol, config)
    manifest_path = protocol_path.parent / VALIDATION_MANIFEST_FILE
    if not manifest_path.exists():
        raise ProtocolError(f"{manifest_path} is missing; freeze writes it beside protocol.json")
    manifest = read_json(manifest_path)
    verify_manifest_content(manifest, config, "validation")
    if manifest["manifest_sha256"] != protocol["validation_manifest_sha256"]:
        raise ProtocolError("validation_manifest.json does not match the frozen validation_manifest_sha256")
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, obj in ((PROTOCOL_FILE, protocol), (VALIDATION_MANIFEST_FILE, manifest)):
        target = run_dir / name
        if target.resolve() != (protocol_path.parent / name).resolve():
            write_json_immutable(target, obj)
    _write_text_once(run_dir / CONFIG_RESOLVED_FILE, resolved_protocol2_yaml(config))
    if load_resolved_protocol2_config(run_dir / CONFIG_RESOLVED_FILE).config_hash() != config.config_hash():
        raise ProtocolError(f"{run_dir / CONFIG_RESOLVED_FILE} does not resolve to the configuration")
    return Run(config, run_dir, protocol, manifest, override_cap)


def measured_core_hours(run_dir: Path) -> float:
    return sum(r["wall_s"] * r["torch_threads"] / 3600 for r in map(read_json, sorted((run_dir / "cost").rglob("*.json"))))


def _check_budget(run: Run) -> None:
    spent = measured_core_hours(run.run_dir)
    if spent >= run.config.cpu_core_hours_cap and not run.override_cap:
        raise BudgetError(f"measured cost {spent:.2f} CPU core-hours reached the cap {run.config.cpu_core_hours_cap}; "
                          "pass --override-cap to continue (recorded)")


def _record_invocation(run: Run, stage: str, index: int | None, wall_s: float, stamp: str, outcome: str) -> None:
    label = f"{stage}-{'all' if index is None else index}-{stamp}-{socket.gethostname()}-{os.getpid()}"
    write_json_atomic(run.path("invocations", f"{label}.json"), {
        "schema_version": SCHEMA_VERSION, "run_id": run.run_id, "stage": stage, "index": index, "argv": list(sys.argv),
        "started_utc": stamp, "wall_s": wall_s, "outcome": outcome, "host": socket.gethostname(), **git_state(),
        "platform_fingerprint": platform_fingerprint(), "packages": package_versions(), "override_cap": run.override_cap,
        "torch_threads": torch.get_num_threads(),
    })


def _record_cost(run: Run, stage: str, index: int, wall_s: float, outcome: str) -> None:
    write_json_atomic(run.path("cost", stage, str(index), f"{utc_stamp()}-{socket.gethostname()}-{os.getpid()}.json"),
                      {"stage": stage, "index": index, "wall_s": wall_s, "torch_threads": torch.get_num_threads(),
                       "host": socket.gethostname(), "outcome": outcome})


def _validation_section(run: Run, kind: str, env_name: str) -> dict[str, Any]:
    return manifest_section(run.validation_manifest, section_name(kind, env_name))


# ---------------------------------------------------------------------------
# Stage: tune (rule-validation scores of the pool and the references)
# ---------------------------------------------------------------------------


def tune_path(run_dir: Path, env_name: str, chunk: int) -> Path:
    return run_dir / "tune" / env_name / f"chunk_{chunk}.jsonl"


def validation_row(model, collated, *, env_name: str, rc: RuleConfig, episode_ids: list[str], reference: bool,
                   window: tuple[int, int]) -> dict[str, Any]:
    t0 = time.perf_counter()
    res = evaluate_validation(model, collated, window=window, per_episode=True)
    row = {"environment": env_name, "split": RULE_VALIDATION_SPLIT, "method_id": rc.method_id, "config_id": rc.config_id,
           "params": rc.params_dict, "reference": reference, "episode_ids": episode_ids,
           "stable_accuracy_macro": res["stable_accuracy_macro"], "stable_nll_macro": res["stable_nll_macro"],
           "stable_accuracy_episodes": res["stable_accuracy_episodes"], "stable_nll_episodes": res["stable_nll_episodes"],
           "seconds": time.perf_counter() - t0}
    if reference:
        row["state"] = state_bytes(model)
    return row


def run_tune_unit(run: Run, index: int) -> None:
    config = run.config
    env_name, chunk = tune_units(config)[index]
    path = tune_path(run.run_dir, env_name, chunk)
    if path.exists():
        return
    reference = chunk == TUNE_CHUNKS
    configs = REFERENCES if reference else pool_configs()[chunk::TUNE_CHUNKS]
    partial = path.with_name(path.name + ".partial")
    rows = read_jsonl(partial)
    done = {r["config_id"] for r in rows}
    eps = rule_validation_episodes(config, env_name)
    check_episodes(eps, _validation_section(run, "rule_validation", env_name))
    collated = collate_episodes(eps)
    ids = [ep.episode_id for ep in eps]
    env = config.env(env_name)
    window = final_quarter_window(config.horizon)
    for rc in configs:
        if rc.config_id in done:
            continue
        model = build_model_for_env(rc.method_id, env, params=rc.params_dict or None)
        append_jsonl_atomic(partial, [validation_row(model, collated, env_name=env_name, rc=rc, episode_ids=ids,
                                                     reference=reference, window=window)])
    rows = read_jsonl(partial)
    if [r["config_id"] for r in rows] != [rc.config_id for rc in configs]:
        raise RuntimeError(f"{partial}: rows do not match the planned configurations")
    # A chunk with no configuration (a pool smaller than TUNE_CHUNKS) has no partial file.
    write_bytes_atomic(path, partial.read_bytes() if partial.exists() else b"")
    partial.unlink(missing_ok=True)
    logger.info("tune %s chunk %d: %d configurations", env_name, chunk, len(rows))


def tune_rows(run_dir: Path, config: Protocol2Config) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Every tune row and the SHA-256 of every tune file."""
    rows, hashes = [], {}
    for env_name, chunk in tune_units(config):
        path = tune_path(run_dir, env_name, chunk)
        if not path.exists():
            raise RuntimeError(f"{path} is missing; the tune stage is not complete")
        rows += read_jsonl(path)
        hashes[str(path.relative_to(run_dir))] = sha256_file(path)
    return rows, hashes


# ---------------------------------------------------------------------------
# Stage: train
# ---------------------------------------------------------------------------


def model_dir(run_dir: Path, config: Protocol2Config, arm: Arm, seed: int) -> Path:
    return Path(run_dir) / "models" / arm.recipe / arm.config_id(config) / f"seed_{seed}"


def unit_dir(run: Run, arm: Arm, seed: int) -> Path:
    return model_dir(run.run_dir, run.config, arm, seed)


def pooled_validation(run: Run, arm: Arm, seed: int, checkpoint: Path) -> dict[str, Any]:
    """Final-quarter stable scores of ``best.pt`` on the rule-validation streams of the
    load-blind pool environments (used for the choice roles; reported for every arm)."""
    config = run.config
    out = {}
    window = final_quarter_window(config.horizon)
    for env_name in config.pooled_environments:
        eps = rule_validation_episodes(config, env_name)
        check_episodes(eps, _validation_section(run, "rule_validation", env_name))
        model, _ = load_arm_model(config, arm, seed, checkpoint, config.env(env_name))
        res = evaluate_validation(model, collate_episodes(eps), window=window, per_episode=True)
        out[env_name] = {k: res[k] for k in ("stable_accuracy_macro", "stable_nll_macro", "stable_accuracy_episodes",
                                             "stable_nll_episodes")}
        out[env_name]["episode_ids"] = [ep.episode_id for ep in eps]
    return out


def run_train_unit(run: Run, index: int) -> None:
    config = run.config
    arm, seed = train_units(config)[index]
    out = unit_dir(run, arm, seed)
    if (out / SUMMARY_FILE).exists() or (out / FAILED_FILE).exists():
        return
    val = checkpoint_validation_episodes(config)
    check_episodes(val, _validation_section(run, "checkpoint_validation", config.natural_environment))
    git = git_state()
    try:
        summary = _train_and_summarize(run, arm, seed, out, val, git)
    except FloatingPointError as exc:
        # Registered numerical failure: final for the unit, no retry (training is deterministic).
        write_json_atomic(out / FAILED_FILE, {
            "schema_version": SCHEMA_VERSION, "arm": arm.name(config), "seed": seed, "failure_class": "numerical",
            "error": str(exc), "retries": 0, "git_commit": git["git_commit"], "written_utc": utc_stamp()})
        logger.warning("%s seed %d failed numerically: %s", arm.name(config), seed, exc)
        return
    write_json_atomic(out / SUMMARY_FILE, summary)


def _train_and_summarize(run: Run, arm: Arm, seed: int, out: Path, val, git: Mapping[str, Any]) -> dict[str, Any]:
    config = run.config
    trainer, res = train_arm(config, arm, seed, out, val_episodes=val,
                             source={"git_commit": git["git_commit"], "git_dirty": git["git_dirty"]})
    if not res.completed:
        raise RuntimeError(f"{arm.name(config)} seed {seed}: training stopped at step {res.steps}")
    best = out / "checkpoints" / "best.pt"
    curve = read_jsonl(out / VALIDATION_METRICS)
    chosen = max(curve, key=lambda r: (r["val_long_stable_accuracy_macro"], -r["step"]))
    recipe = config.recipes[arm.recipe]
    pooled = pooled_validation(run, arm, seed, best)
    for env_name, v in pooled.items():
        if not all(x is not None and math.isfinite(x) for x in (v["stable_accuracy_macro"], v["stable_nll_macro"])):
            raise FloatingPointError(f"non-finite rule-validation score of best.pt on {env_name}")
    summary = {
        "schema_version": SCHEMA_VERSION, "arm": arm.name(config), "recipe": recipe.to_dict(), "method_id": arm.method_id,
        "config_id": arm.config_id(config), "params": dict(arm.params), "lr": trainer.lr, "seed": seed, "steps": res.steps,
        "parameters": trainer.model.parameter_count(), "best_step": chosen["step"],
        "best_val_long_accuracy": chosen["val_long_stable_accuracy_macro"],
        "best_at_last_check": chosen["step"] == res.steps,
        "val_long_curve": [[r["step"], r["val_long_stable_accuracy_macro"]] for r in curve],
        "best_checkpoint_sha256": sha256_file(best), "provenance": res.provenance,
        "events_per_row": recipe.events_per_row(), "batch_size": config.training.batch_size,
        "pooled_validation": pooled,
    }
    if res.best_step != chosen["step"]:
        raise RuntimeError(f"{out}: best.pt step {res.best_step} differs from the validation log ({chosen['step']})")
    return summary


COMPLETE, FAILED = "complete", "failed"


def train_outcome(run_dir: Path, config: Protocol2Config, arm: Arm, seed: int) -> tuple[str, dict[str, Any]]:
    """``("complete", summary)`` or ``("failed", failure record)`` of a training unit;
    refuses a unit that is neither (the train stage is not finished)."""
    out = model_dir(run_dir, config, arm, seed)
    done = (out / SUMMARY_FILE).exists() and (out / DONE_SENTINEL).exists()
    failed = (out / FAILED_FILE).exists()
    if done and failed:
        raise RuntimeError(f"{out}: holds both {SUMMARY_FILE} and {FAILED_FILE}")
    if failed:
        return FAILED, read_json(out / FAILED_FILE)
    if not done:
        raise RuntimeError(f"{arm.name(config)} seed {seed}: training is not complete")
    return COMPLETE, read_json(out / SUMMARY_FILE)


def train_summary(run: Run, arm: Arm, seed: int) -> dict[str, Any]:
    status, record = train_outcome(run.run_dir, run.config, arm, seed)
    if status != COMPLETE:
        raise RuntimeError(f"{arm.name(run.config)} seed {seed}: training failed ({record['error']})")
    return record


# ---------------------------------------------------------------------------
# Stage: select (sealed before any test stream exists)
# ---------------------------------------------------------------------------

_KEEP = ("method_id", "config_id", "params", "stable_accuracy_macro", "stable_nll_macro")


def rule_selection(config: Protocol2Config, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """R*(L) per environment (with family bests and the top 10) and the load-blind
    configuration, from the rule-validation rows of the pool. References and privileged
    methods never enter the ranking."""
    pool = [r for r in rows if not r["reference"]]
    check_pool_families(tuple({r["method_id"] for r in pool}))
    expected = {rc.config_id for rc in pool_configs()}
    per_env = {}
    for env_name in config.evaluation_environments:
        cand = [r for r in pool if r["environment"] == env_name]
        if sorted(r["config_id"] for r in cand) != sorted(expected):
            raise RuntimeError(f"{env_name}: the scored configurations differ from the registered pool")
        ranked = rank_candidates(cand, probabilistic=True)
        family_best: dict[str, Any] = {}
        for r in ranked:
            family_best.setdefault(r["method_id"], {k: r[k] for k in _KEEP})
        per_env[env_name] = {"selected": {k: ranked[0][k] for k in _KEEP}, "top": [{k: r[k] for k in _KEEP} for r in ranked[:10]],
                             "family_best": family_best}
    pooled = config.pooled_environments
    scores: dict[str, dict[str, Any]] = {}
    for r in pool:
        if r["environment"] in pooled:
            s = scores.setdefault(r["config_id"], {"method_id": r["method_id"], "config_id": r["config_id"], "params": r["params"],
                                                   "acc": {}, "nll": {}})
            s["acc"][r["environment"]] = r["stable_accuracy_macro"]
            s["nll"][r["environment"]] = r["stable_nll_macro"]
    blind = [{"method_id": s["method_id"], "config_id": s["config_id"], "params": s["params"],
              "stable_accuracy_macro": sum(s["acc"].values()) / len(pooled), "stable_nll_macro": sum(s["nll"].values()) / len(pooled)}
             for s in scores.values()]
    ranked_blind = rank_candidates(blind, probabilistic=True)
    return {"rule": SELECTION_RULE, "configurations": len(expected), "pool_sha256": pool_sha256(), "environments": per_env,
            "load_blind": {"environments": list(pooled), "rule": "mean over the environments (equal weight), same ranking",
                           "selected": ranked_blind[0], "top": ranked_blind[:10]}}


def arm_choice_score(summaries: Sequence[Mapping[str, Any]], envs: Sequence[str]) -> dict[str, Any]:
    acc = [sum(s["pooled_validation"][e]["stable_accuracy_macro"] for e in envs) / len(envs) for s in summaries]
    nll = [sum(s["pooled_validation"][e]["stable_nll_macro"] for e in envs) / len(envs) for s in summaries]
    return {"accuracy": sum(acc) / len(acc), "nll": sum(nll) / len(nll), "per_seed_accuracy": {str(s["seed"]): a for s, a in zip(summaries, acc)}}


Outcomes = dict[str, dict[int, tuple[str, dict[str, Any]]]]


def learned_outcomes(config: Protocol2Config, run_dir: Path) -> Outcomes:
    """``arm name -> seed -> (status, record)`` of every training unit."""
    return {a.name(config): {s: train_outcome(run_dir, config, a, s) for s in config.training.seeds} for a in trained_arms()}


def _arm_complete(config: Protocol2Config, outcomes: Outcomes, arm: Arm) -> bool:
    return all(status == COMPLETE for status, _ in outcomes[arm.name(config)].values())


def learned_choices(config: Protocol2Config, outcomes: Outcomes) -> dict[str, Any]:
    """The choice of every choice role from the arms that completed on every seed; an arm
    that failed on any seed leaves the group, and ``chosen`` is None when every candidate
    failed."""
    out = {}
    for role in CHOICE_ROLES:
        ok = [a for a in ROLES[role] if _arm_complete(config, outcomes, a)]
        scores = {a.name(config): arm_choice_score([outcomes[a.name(config)][s][1] for s in config.training.seeds],
                                                   config.pooled_environments) for a in ok}
        chosen = min(scores, key=lambda n: (-scores[n]["accuracy"], scores[n]["nll"], n)) if scores else None
        out[role] = {"rule": choice_rule(), "scores": scores, "chosen": chosen,
                     "excluded_failed": [a.name(config) for a in ROLES[role] if a not in ok]}
    return out


def incomplete_roles(config: Protocol2Config, outcomes: Outcomes, choices: Mapping[str, Any]) -> dict[str, str]:
    """Roles reported ``incomplete`` under the numerical failure rule, with the reason."""
    out = {}
    for role, arms in ROLES.items():
        if role in choices:
            if choices[role]["chosen"] is None:
                out[role] = "every candidate failed numerically"
            continue
        name = arms[0].name(config)
        failed = [s for s, (status, _) in outcomes[name].items() if status != COMPLETE]
        if failed:
            out[role] = f"{name} failed numerically on seeds {failed}"
    return out


def training_failures(config: Protocol2Config, outcomes: Outcomes) -> list[dict[str, Any]]:
    return [{"arm": name, "seed": s, "error": rec["error"]} for name, by_seed in outcomes.items()
            for s, (status, rec) in by_seed.items() if status != COMPLETE]


def sealed_checkpoints(config: Protocol2Config, run_dir: Path, outcomes: Outcomes) -> dict[str, Any]:
    """``best.pt`` step, validation score and SHA-256 of every completed unit; refuses a
    checkpoint that changed after training."""
    out = {}
    for arm in trained_arms():
        for seed in config.training.seeds:
            status, s = outcomes[arm.name(config)][seed]
            if status != COMPLETE:
                continue
            best = model_dir(run_dir, config, arm, seed) / "checkpoints" / "best.pt"
            if sha256_file(best) != s["best_checkpoint_sha256"]:
                raise SelectionGateError(f"{best}: changed after training")
            out[f"{arm.name(config)}@{seed}"] = {"best_step": s["best_step"], "best_val_long_accuracy": s["best_val_long_accuracy"],
                                                 "sha256": s["best_checkpoint_sha256"]}
    return out


def selection_inputs(config: Protocol2Config, run_dir: Path) -> dict[str, Any]:
    """Every field of ``selection.json`` that is computed from the tune and train outputs."""
    rows, tune_hashes = tune_rows(run_dir, config)
    outcomes = learned_outcomes(config, run_dir)
    choices = learned_choices(config, outcomes)
    return {"tune_files": tune_hashes, "rules": rule_selection(config, rows), "learned_choices": choices,
            "incomplete_roles": incomplete_roles(config, outcomes, choices),
            "training_failures": training_failures(config, outcomes),
            "checkpoints": sealed_checkpoints(config, run_dir, outcomes)}


def verify_selection_inputs(config: Protocol2Config, run_dir: Path, selection: Mapping[str, Any]) -> None:
    """Recompute every computed field of a sealed selection from the raw tune files and
    training units and refuse any difference (tune file hashes, R*(L), family bests,
    load-blind rule, learned choices, failures and checkpoint hashes)."""
    try:
        recomputed = selection_inputs(config, Path(run_dir))
    except RuntimeError as exc:
        raise SelectionGateError(f"selection inputs cannot be recomputed: {exc}") from exc
    for key, value in recomputed.items():
        if json.loads(canonical_json(value)) != selection.get(key):
            raise SelectionGateError(f"selection.json field {key!r} differs from the value recomputed from the run outputs")


def role_arm(config: Protocol2Config, selection: Mapping[str, Any], role: str) -> Arm:
    if role in selection["incomplete_roles"]:
        raise SelectionGateError(f"role {role} is incomplete ({selection['incomplete_roles'][role]}); it has no evaluated arm")
    arms = ROLES[role]
    if len(arms) == 1:
        return arms[0]
    chosen = selection["learned_choices"][role]["chosen"]
    return next(a for a in arms if a.name(config) == chosen)


def run_select(run: Run) -> dict[str, Any]:
    config = run.config
    sel_path, man_path = run.path(SELECTION_FILE), run.path(TEST_MANIFEST_FILE)
    if sel_path.exists():
        selection = load_verified_selection(run.run_dir)
        verify_selection_inputs(config, run.run_dir, selection)
    else:
        if man_path.exists():
            raise SelectionGateError(f"{man_path} exists without {sel_path}; test streams must not precede the selection")
        outputs = [p for d in ("eval", "targeted") if run.path(d).exists() for p in run.path(d).rglob("*") if p.is_file()]
        if outputs:
            raise SelectionGateError(f"{outputs[0]} (and {len(outputs) - 1} more) exist without {sel_path}; evaluation outputs "
                                     "must not precede the selection")
        selection = seal({
            "schema_version": SCHEMA_VERSION, "run_id": run.run_id, "protocol_sha256": run.protocol["protocol_sha256"],
            "config_sha256": config.config_hash(), "written_utc": utc_stamp(), **selection_inputs(config, run.run_dir),
        }, "selection_sha256")
        write_json_immutable(sel_path, selection)
        selection = load_verified_selection(run.run_dir)
    if man_path.exists():
        load_test_manifest(run, selection)
    else:
        write_json_immutable(man_path, build_test_manifest(config, selection["selection_sha256"]))
    return selection


def load_test_manifest(run: Run, selection: Mapping[str, Any]) -> dict[str, Any]:
    path = run.path(TEST_MANIFEST_FILE)
    if not path.exists():
        raise SelectionGateError(f"{path} is missing; run the select stage first")
    manifest = read_json(path)
    verify_manifest_content(manifest, run.config, "test")
    if manifest.get("selection_sha256") != selection["selection_sha256"]:
        raise SelectionGateError(f"{path} was not written after the sealed selection.json")
    return manifest


# ---------------------------------------------------------------------------
# Stages: evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalTarget:
    """One evaluated controller: a rule configuration (``seed`` None) or a learned arm."""

    label: str
    method_id: str
    config_id: str
    roles: tuple[str, ...]
    seed: int | None = None
    recipe: str | None = None


def rule_targets(config: Protocol2Config, selection: Mapping[str, Any], env_name: str) -> list[tuple[EvalTarget, RuleConfig]]:
    """R*(env), the load-blind rule, the family bests of env, and the references."""
    rules = selection["rules"]
    entries = [("R*", rules["environments"][env_name]["selected"]), ("load_blind", rules["load_blind"]["selected"])]
    entries += [(f"family_best:{f}", v) for f, v in rules["environments"][env_name]["family_best"].items()]
    entries += [("reference", {"method_id": rc.method_id, "params": rc.params_dict}) for rc in REFERENCES]
    merged: dict[str, tuple[RuleConfig, list[str]]] = {}
    for role, e in entries:
        rc = RuleConfig.of(e["method_id"], e["params"])
        merged.setdefault(rc.config_id, (rc, []))[1].append(role)
    return [(EvalTarget(cid, rc.method_id, cid, tuple(roles)), rc) for cid, (rc, roles) in merged.items()]


def eval_path(run_dir: Path, env_name: str, keys: str, label: str) -> Path:
    return run_dir / "eval" / env_name / keys / f"{label}.jsonl"


def targeted_path(run_dir: Path, label: str) -> Path:
    return run_dir / "targeted" / f"{label}.json"


def _evaluate_natural(run: Run, target: EvalTarget, model, eps, env_name: str, keys: str, path: Path) -> None:
    t0 = time.perf_counter()
    env = run.config.env(env_name)
    result = evaluate_natural_episodes(
        model, eps, ctx=EvalContext(run.run_id, run.run_dir, TEST_SPLIT, env_name), method_id=target.method_id,
        config_id=target.config_id, seed=target.seed, horizons=(run.config.horizon,), gate_diagnostics=False, detail_horizons=(),
        window_metrics=CORE_QUERY_METRICS, strata_metrics=CORE_QUERY_METRICS,
    )
    extra = {"unit": target.label, "roles": list(target.roles), "recipe": target.recipe, "keys": keys, "K": env.K, "d_k": env.d_k,
             **state_bytes(model)}
    rows = [{**r, **extra} for r in result.episode_records
            if r["horizon"] == run.config.horizon and (r["stratum"], r["metric_name"]) in KEPT_RECORDS]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.unlink(missing_ok=True)
    append_jsonl_atomic(tmp, rows)
    os.replace(tmp, path)
    logger.info("evaluated %s on %s/%s in %.0fs", target.label, env_name, keys, time.perf_counter() - t0)


def _evaluate_targeted(run: Run, target: EvalTarget, model, cases) -> None:
    path = targeted_path(run.run_dir, target.label)
    if path.exists():
        return
    result = evaluate_targeted_suite(model, cases, ctx=EvalContext(run.run_id, run.run_dir, TARGETED_SPLIT, run.config.natural_environment),
                                     method_id=target.method_id, config_id=target.config_id, seed=target.seed, batch_size=128,
                                     per_case=False)
    write_json_atomic(path, {"unit": target.label, "roles": list(target.roles), "method_id": target.method_id,
                             "config_id": target.config_id, "seed": target.seed, "recipe": target.recipe,
                             "targeted": result.summary["targeted"], "cases_per_cell": run.config.streams.targeted_cases})


def _test_streams(run: Run, manifest: Mapping[str, Any], env_name: str) -> dict[str, list]:
    base = test_episodes(run.config, env_name)
    out = {}
    for keys in run.config.key_conditions(env_name):
        eps = keyed(base, keys)
        check_episodes(eps, manifest_section(manifest, section_name("test", env_name, keys)))
        out[keys] = eps
    return out


def _targeted(run: Run, manifest: Mapping[str, Any]):
    cases = targeted_cases(run.config)
    check_cases(cases, manifest_section(manifest, section_name("targeted", run.config.natural_environment)))
    return cases


def _open_evaluation(run: Run) -> tuple[dict[str, Any], dict[str, Any]]:
    selection = load_verified_selection(run.run_dir)
    return selection, load_test_manifest(run, selection)


def run_eval_rules_unit(run: Run, index: int) -> None:
    config = run.config
    env_name = config.evaluation_environments[index]
    selection, manifest = _open_evaluation(run)
    targets = rule_targets(config, selection, env_name)
    streams = None
    env = config.env(env_name)
    for keys in config.key_conditions(env_name):
        todo = [(t, rc) for t, rc in targets if not eval_path(run.run_dir, env_name, keys, t.label).exists()]
        if not todo:
            continue
        streams = streams or _test_streams(run, manifest, env_name)
        for t, rc in todo:
            model = build_model_for_env(rc.method_id, env, params=rc.params_dict or None)
            _evaluate_natural(run, t, model, streams[keys], env_name, keys, eval_path(run.run_dir, env_name, keys, t.label))
    if env_name == config.natural_environment:
        todo = [(t, rc) for t, rc in targets if not targeted_path(run.run_dir, t.label).exists()]
        if todo:
            cases = _targeted(run, manifest)
            for t, rc in todo:
                _evaluate_targeted(run, t, build_model_for_env(rc.method_id, env, params=rc.params_dict or None), cases)


def learned_target(config: Protocol2Config, selection: Mapping[str, Any], role: str, seed: int) -> tuple[EvalTarget, Arm]:
    arm = role_arm(config, selection, role)
    cid = arm.config_id(config)
    return EvalTarget(f"{arm.recipe}__{cid}@{seed}", arm.method_id, cid, (role,), seed, arm.recipe), arm


def run_eval_learned_unit(run: Run, index: int) -> None:
    config = run.config
    role, seed = eval_learned_units(config)[index]
    selection, manifest = _open_evaluation(run)
    if role in selection["incomplete_roles"]:
        logger.warning("role %s is incomplete (%s); unit %d evaluates nothing", role, selection["incomplete_roles"][role], index)
        return
    target, arm = learned_target(config, selection, role, seed)
    best = unit_dir(run, arm, seed) / "checkpoints" / "best.pt"
    recorded = selection["checkpoints"][f"{arm.name(config)}@{seed}"]["sha256"]
    if sha256_file(best) != recorded:
        raise SelectionGateError(f"{best} does not match the checkpoint sealed in selection.json")
    for env_name in config.evaluation_environments:
        todo = [k for k in config.key_conditions(env_name) if not eval_path(run.run_dir, env_name, k, target.label).exists()]
        if not todo:
            continue
        streams = _test_streams(run, manifest, env_name)
        model, _ = load_arm_model(config, arm, seed, best, config.env(env_name))
        for keys in todo:
            _evaluate_natural(run, target, model, streams[keys], env_name, keys, eval_path(run.run_dir, env_name, keys, target.label))
    if not targeted_path(run.run_dir, target.label).exists():
        model, _ = load_arm_model(config, arm, seed, best, config.main_environment)
        _evaluate_targeted(run, target, model, _targeted(run, manifest))


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def unit_count(config: Protocol2Config, stage: str) -> int:
    return {"tune": len(tune_units(config)), "train": len(train_units(config)), "select": 1,
            "eval-rules": len(config.evaluation_environments), "eval-learned": len(eval_learned_units(config))}[stage]


_RUNNERS = {"tune": run_tune_unit, "train": run_train_unit, "select": lambda run, _i: run_select(run),
            "eval-rules": run_eval_rules_unit, "eval-learned": run_eval_learned_unit}


def run_stage(run: Run, stage: str, index: int | None = None) -> None:
    """Run one unit (``index``) or every unit of ``stage`` in order."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; stages: {STAGES}")
    n = unit_count(run.config, stage)
    if index is not None and not 0 <= index < n:
        raise ValueError(f"stage {stage!r} has units 0..{n - 1}, got {index}")
    stamp = utc_stamp()
    t_all = time.perf_counter()
    outcome = "interrupted"
    try:
        for i in ([index] if index is not None else range(n)):
            _check_budget(run)
            t0 = time.perf_counter()
            unit_outcome = "interrupted"
            try:
                _RUNNERS[stage](run, i)
                unit_outcome = "ok"
            except Exception:
                unit_outcome = "error"
                raise
            finally:
                # Failed and interrupted units count against the cap.
                _record_cost(run, stage, i, time.perf_counter() - t0, unit_outcome)
        outcome = "ok"
    except Exception:
        outcome = "error"
        raise
    finally:
        _record_invocation(run, stage, index, time.perf_counter() - t_all, stamp, outcome)


def run_all(run: Run) -> None:
    for stage in STAGES:
        run_stage(run, stage)


__all__ = [
    "FAILED_FILE",
    "STAGES",
    "Run",
    "eval_path",
    "measured_core_hours",
    "open_run",
    "role_arm",
    "rule_targets",
    "run_all",
    "run_stage",
    "selection_inputs",
    "targeted_path",
    "train_summary",
    "unit_count",
    "unit_dir",
    "verify_selection_inputs",
]
