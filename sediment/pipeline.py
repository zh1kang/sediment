"""Experiment orchestration: run directories, tuning, training units, evaluation plan,
the orchestrated ``run``, and the confirmatory ``freeze``.

Run directory layout (FINAL_PLAN.md 7.3)::

    <run>/config.resolved.yaml     immutable resolved configuration
    <run>/manifest.json            immutable split manifest (public + target hashes)
    <run>/metadata.json            run id, git state, packages, device, invocations
    <run>/protocol.json            confirmatory runs only (copied from ``freeze``)
    <run>/selection.json           sealed baseline selection, written before test access
    <run>/resources.json           profile, budget check, byte counts, measured timings
    <run>/failures.jsonl           structured failures (never zero-scored)
    <run>/baselines/tuning.json    validation scores of every deterministic grid config
    <run>/models/<method>/<config>/seed_<seed>/   checkpoints, train/validation logs, .done
    <run>/eval_episode_metrics.jsonl, eval_stratum_metrics.jsonl, gate_summary.jsonl
    <run>/eval_progress.jsonl      one line per completed evaluation unit

Every stage is idempotent. Training resumes at batch boundaries; an evaluation unit
is complete only after its records are appended and its key is written to
``eval_progress.jsonl``. On restart, records of incomplete units are removed before
the unit runs again (explicit reconciliation of partial state).

Evaluation units carry a ``suite`` field on every record (``natural``,
``paired_prefix``, ``targeted``, ``idle_gap``); a unit is identified by
``(suite, split, environment, config_id, seed)``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import logging
import os
import platform
import resource
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sediment import PROTOCOL_VERSION, SCHEMA_VERSION
from sediment.config import ExperimentConfig, load_resolved_config, resolved_config_yaml
from sediment.data.events import EpisodeData, EventKind, collate_episodes
from sediment.data.generator import (
    generate_episode,
    public_stream_hash,
    target_stream_hash,
)
from sediment.data.manifests import (
    ManifestError,
    build_manifest,
    load_manifest,
    platform_fingerprint,
    verify_manifest,
    write_manifest,
)
from sediment.data.schedules import iter_paired_prefix_suite, iter_targeted_suite
from sediment.evaluate import (
    EPISODE_METRICS_FILE,
    GATE_SUMMARY_FILE,
    MEAN_WRITE_METHOD,
    PROTOCOL_FILE,
    SELECTION_FILE,
    SELECTION_RULE,
    SHUFFLE_METHOD,
    STRATUM_METRICS_FILE,
    EvalContext,
    EvalResult,
    SelectionGateError,
    build_idle_gap_episodes,
    build_sediment_interventions,
    evaluate_idle_gap_suite,
    evaluate_natural_episodes,
    evaluate_paired_prefix_suite,
    evaluate_targeted_suite,
    record_failure,
    seal,
    select_baselines_from_validation,
    validation_candidate,
    verify_sealed,
)
from sediment.io import (
    append_jsonl_atomic,
    read_json,
    read_jsonl,
    rewrite_jsonl_atomic,
    write_json_atomic,
    write_json_immutable,
)
from sediment.metrics import CORE_QUERY_METRICS, QUERY_METRICS
from sediment.models import (
    EVAL_INTERVENTIONS,
    GRIDS,
    LEARNED_METHODS,
    MODEL_ROSTER,
    PRINCIPAL_BASELINE_FAMILIES,
    build_model_for_env,
)
from sediment.models import (
    config_id as make_config_id,
)
from sediment.models.baselines import ChanceReference, OracleBaseline
from sediment.models.bayes import ID_PRIOR, ZeroSupportError
from sediment.rng import STATISTICS_SEED
from sediment.statistics import (
    H1_THRESHOLD_PP,
    H2_DELAY_MARGIN,
    H2_RETENTION_THRESHOLD_PP,
    N_BOOT,
)
from sediment.train import (
    DONE_SENTINEL,
    TRAIN_METRICS,
    VALIDATION_METRICS,
    TrainResult,
    episodes_hash,
    evaluate_validation,
    learned_config_id,
    load_trained_model,
    resolve_device,
    train_model,
    validation_episodes,
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_RESOLVED_FILE = "config.resolved.yaml"
MANIFEST_FILE = "manifest.json"
METADATA_FILE = "metadata.json"
RESOURCES_FILE = "resources.json"
EVAL_PROGRESS_FILE = "eval_progress.jsonl"
TUNING_DIR = "baselines"
TUNING_FILE = "tuning.json"
MEAN_GATE_FILE = "validation_mean_gate.json"

SUITES = ("natural", "paired_prefix", "targeted", "idle_gap")
SUITE_SECTIONS = {
    "paired_prefix": "diagnostic/paired_prefix",
    "targeted": "diagnostic/targeted",
    "idle_gap": "diagnostic/idle_gap",
}
TUNED_FAMILIES: tuple[str, ...] = tuple(GRIDS)
# Every principal-family grid configuration is also evaluated on the targeted suite:
# it traces the temporary-retention vs adaptation-delay trade-off (research.md 9, H2).
TRADEOFF_FAMILIES: tuple[str, ...] = tuple(f for f in PRINCIPAL_BASELINE_FAMILIES if f in GRIDS)
NUMERIC_TOLERANCE = {"float32": {"atol": 1e-5, "rtol": 1e-5}, "float64": {"atol": 1e-12, "rtol": 0.0}}
SUITE_BATCH = {"paired_prefix": 128, "targeted": 128, "idle_gap": 64}


class ProtocolError(RuntimeError):
    """The frozen protocol does not match the current code, configuration, or platform."""


class BudgetError(RuntimeError):
    """The projected cost exceeds the configured cap and ``--override-cap`` was not given."""


# ---------------------------------------------------------------------------
# Environment metadata
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git(args: Sequence[str], repo_root: Path) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


def git_state(repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    """Commit, dirty flag, and porcelain status (``None`` outside a git checkout)."""
    root = Path(repo_root)
    commit = _git(["rev-parse", "HEAD"], root)
    status = _git(["status", "--porcelain", "--untracked-files=normal"], root)
    if commit is None or status is None:
        return {"git_commit": None, "git_dirty": None, "git_status": []}
    lines = [line for line in status.splitlines() if line.strip()]
    return {"git_commit": commit.strip(), "git_dirty": bool(lines), "git_status": lines[:50]}


def package_versions() -> dict[str, Any]:
    import matplotlib
    import yaml

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "numpy": np.__version__,
        "pyyaml": yaml.__version__,
        "matplotlib": matplotlib.__version__,
    }


def device_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": str(device),
        "device_type": device.type,
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
    }
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        info.update({"cuda_device_name": props.name, "cuda_total_memory_bytes": int(props.total_memory)})
    return info


def peak_memory(device: torch.device) -> dict[str, Any]:
    """Peak CUDA allocation (on GPU) and the process peak resident set size."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = int(rss if sys.platform == "darwin" else rss * 1024)  # macOS reports bytes, Linux KiB
    out: dict[str, Any] = {"cpu_max_rss_bytes": rss_bytes}
    if device.type == "cuda":
        out["cuda_max_memory_allocated_bytes"] = int(torch.cuda.max_memory_allocated(device))
    return out


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify_failure(exc: BaseException) -> str:
    """``failure_class`` of an exception (research.md 12)."""
    oom = getattr(torch, "OutOfMemoryError", None)
    if isinstance(exc, MemoryError) or (oom is not None and isinstance(exc, oom)):
        return "resource"
    if isinstance(exc, ZeroSupportError):
        return "scientific"
    if isinstance(exc, FloatingPointError):
        return "numerical"
    return "implementation"


# Integrity errors abort the run instead of being recorded as a unit failure.
_FATAL = (SelectionGateError, ManifestError, ProtocolError, BudgetError, KeyboardInterrupt)


# ---------------------------------------------------------------------------
# Run directory
# ---------------------------------------------------------------------------


def make_run_id(config: ExperimentConfig, git_commit: str | None) -> str:
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sha = (git_commit or "nogit")[:7]
    return f"{config.name}_{stamp}_{sha}_{config.config_hash()[:8]}"


def write_resolved_config(run_dir: Path, config: ExperimentConfig) -> None:
    """Write ``config.resolved.yaml`` once; an existing file must resolve to the same hash."""
    path = run_dir / CONFIG_RESOLVED_FILE
    if path.exists():
        if load_resolved_config(path).config_hash() != config.config_hash():
            raise ProtocolError(f"{path} holds a different configuration; a run directory is bound to one config")
        return
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(resolved_config_yaml(config), encoding="utf-8")
    os.replace(tmp, path)


def ensure_manifest(run_dir: Path, config: ExperimentConfig) -> dict[str, Any]:
    """Build and write ``manifest.json`` or fully verify an existing one by regeneration."""
    path = run_dir / MANIFEST_FILE
    if path.exists():
        manifest = load_manifest(path)
        verify_manifest(manifest, config)
        return manifest
    manifest = build_manifest(config)
    write_manifest(path, manifest)
    return manifest


def section(manifest: Mapping[str, Any], name: str) -> dict[str, Any]:
    for s in manifest["sections"]:
        if s["name"] == name:
            return s
    raise ManifestError(f"manifest has no section {name!r}")


def begin_metadata(run_dir: Path, config: ExperimentConfig, *, command: str, device: torch.device, options: Mapping[str, Any]) -> dict[str, Any]:
    """Create ``metadata.json`` (run id fixed at first invocation) and append this invocation."""
    path = run_dir / METADATA_FILE
    git = git_state()
    if path.exists():
        meta = read_json(path)
        if meta["config_hash"] != config.config_hash():
            raise ProtocolError(f"{path}: run directory belongs to config {meta['config_hash'][:8]}")
    else:
        meta = {
            "schema_version": SCHEMA_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "run_id": make_run_id(config, git["git_commit"]),
            "config_name": config.name,
            "config_hash": config.config_hash(),
            "created_utc": utc_now(),
            "statistics_seed": STATISTICS_SEED,
            "numeric_tolerance": NUMERIC_TOLERANCE,
            "invocations": [],
        }
    meta["invocations"].append(
        {
            "command": command,
            "argv": list(sys.argv),
            "started_utc": utc_now(),
            **git,
            "packages": package_versions(),
            "platform_fingerprint": platform_fingerprint(),
            "device": device_info(device),
            "deterministic_algorithms": {"requested": True, "warn_only": True, "scope": "training"},
            "options": dict(options),
        }
    )
    write_json_atomic(path, meta)
    return meta


def update_invocation(run_dir: Path, **fields: Any) -> None:
    path = run_dir / METADATA_FILE
    meta = read_json(path)
    meta["invocations"][-1].update(fields)
    write_json_atomic(path, meta)


def _update_resources(run_dir: Path, fn) -> None:
    path = run_dir / RESOURCES_FILE
    data = read_json(path) if path.exists() else {"schema_version": SCHEMA_VERSION}
    fn(data)
    write_json_atomic(path, data)


def model_dir(run_dir: Path, method_id: str, config_id: str, seed: int) -> Path:
    return run_dir / "models" / method_id / config_id / f"seed_{seed}"


# ---------------------------------------------------------------------------
# Training units
# ---------------------------------------------------------------------------


_PARTIAL_TRAIN_FILES = ("checkpoints/initial.pt", "checkpoints/best.pt", "checkpoints/final.pt", TRAIN_METRICS, VALIDATION_METRICS)


def train_unit(
    config: ExperimentConfig,
    method_id: str,
    seed: int,
    out_dir: str | Path,
    *,
    device: torch.device | str = "cpu",
    lr: float | None = None,
    val_episodes: Sequence[EpisodeData] | None = None,
) -> TrainResult:
    """Train one learned model idempotently.

    A unit with a valid ``.done`` returns its recorded result; a unit with ``last.pt``
    resumes from that batch boundary. A unit interrupted before its first completed
    batch holds only deterministic partial outputs; they are removed and training
    restarts from the initial state.
    """
    out_dir = Path(out_dir)
    kw = dict(device=device, lr=lr, val_episodes=val_episodes)
    if (out_dir / DONE_SENTINEL).exists():
        return train_model(config, method_id, seed, out_dir, **kw)
    last = out_dir / "checkpoints" / "last.pt"
    if last.exists():
        logger.info("resuming %s seed %s from %s", method_id, seed, last)
        return train_model(config, method_id, seed, out_dir, resume_from=last, **kw)
    partial = [out_dir / name for name in _PARTIAL_TRAIN_FILES if (out_dir / name).exists()]
    if partial:
        logger.warning("removing partial outputs of an interrupted first batch: %s", [str(p) for p in partial])
        for p in partial:
            p.unlink()
    return train_model(config, method_id, seed, out_dir, **kw)


def _train_result_record(res: TrainResult, wall_s: float, device: torch.device) -> dict[str, Any]:
    return {
        "method_id": res.method_id,
        "config_id": res.config_id,
        "seed": res.seed,
        "completed": res.completed,
        "steps": res.steps,
        "batches": res.batches,
        "best_step": res.best_step,
        "best_val_nll": res.best_val_nll,
        "lr": res.lr,
        "wall_s": wall_s,
        "device": str(device),
        **res.counters,
    }


# ---------------------------------------------------------------------------
# Tuning (deterministic baseline grids on validation)
# ---------------------------------------------------------------------------


def _verify_episodes(episodes: Sequence[EpisodeData], manifest_section: Mapping[str, Any]) -> None:
    """Regenerated natural episodes must match the manifest (public and target hashes)."""
    stored = {r["episode_id"]: r for r in manifest_section["episodes"]}
    if len(stored) != len(episodes):
        raise ManifestError(f"section {manifest_section['name']!r}: {len(episodes)} episodes, manifest has {len(stored)}")
    for ep in episodes:
        rec = stored.get(ep.episode_id)
        if rec is None or rec["public_stream_hash"] != public_stream_hash(ep) or rec["target_stream_hash"] != target_stream_hash(ep):
            raise ManifestError(f"{ep.episode_id}: stream does not match the manifest")


def tune_baselines(
    config: ExperimentConfig,
    out_dir: str | Path,
    *,
    device: torch.device | str = "cpu",
    manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score every deterministic grid configuration on the fixed validation streams and
    write the immutable ``tuning.json``. Validation only: no test, OOD, or diagnostic
    stream is generated here."""
    out_path = Path(out_dir) / TUNING_FILE
    episodes = validation_episodes(config)
    if manifest is not None:
        _verify_episodes(episodes, section(manifest, "validation"))
    val_hash = episodes_hash(episodes)
    if out_path.exists():
        tuning = read_json(out_path)
        verify_sealed(tuning, "tuning_sha256", str(out_path))
        if tuning["config_hash"] != config.config_hash() or tuning["val_manifest_hash"] != val_hash:
            raise ProtocolError(f"{out_path} was produced for a different configuration or validation set")
        return tuning
    collated = collate_episodes(episodes)
    env = config.main_environment
    device = resolve_device(device)
    candidates = []
    for family in TUNED_FAMILIES:
        for params in GRIDS[family]:
            model = build_model_for_env(family, env, params=params)
            cand = validation_candidate(model, collated, method_id=family, config_id=make_config_id(family, params), seed=None, device=device)
            candidates.append({**cand, "params": dict(params)})
    best = {}
    for family in TUNED_FAMILIES:
        rows = [c for c in candidates if c["method_id"] == family]
        if family == "table_threshold":
            rows.sort(key=lambda c: (-c["stable_accuracy_macro"], c["config_id"]))
        else:
            rows.sort(key=lambda c: (-c["stable_accuracy_macro"], c["stable_nll_macro"], c["config_id"]))
        best[family] = rows[0]["config_id"]
    tuning = seal(
        {
            "schema_version": SCHEMA_VERSION,
            "config_hash": config.config_hash(),
            "val_manifest_hash": val_hash,
            "split": "validation",
            "rule": SELECTION_RULE,
            "candidates": candidates,
            "family_best": best,
        },
        "tuning_sha256",
    )
    write_json_immutable(out_path, tuning)
    return tuning


def learned_candidates(run_dir: Path, config: ExperimentConfig, val_episodes: Sequence[EpisodeData], device: torch.device) -> list[dict[str, Any]]:
    """Validation scores of ``dual_trainable_constant`` ``best.pt`` for every seed."""
    collated = collate_episodes(list(val_episodes))
    out = []
    method = "dual_trainable_constant"
    cid = learned_config_id(method, config.training)
    for seed in config.training.seeds:
        unit = model_dir(run_dir, method, cid, seed)
        if not (unit / DONE_SENTINEL).exists():
            raise RuntimeError(f"{method} seed {seed}: training is not complete; selection needs every seed")
        path = unit / "checkpoints" / "best.pt"
        if not path.exists():
            raise RuntimeError(f"{method} seed {seed}: best.pt missing despite completion sentinel")
        model = load_trained_model(path, method_id=method, config_id=cid, seed=seed, config=config, device=device)
        scores = evaluate_validation(model, collated, device)
        out.append({"method_id": method, "config_id": cid, "seed": seed,
                    "stable_accuracy_macro": scores["stable_accuracy_macro"], "stable_nll_macro": scores["stable_nll_macro"]})
    return out


# ---------------------------------------------------------------------------
# Evaluation plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalUnit:
    """One (method configuration, seed) evaluated on one manifest section."""

    suite: str
    section: str
    split: str
    environment: str
    method_id: str
    config_id: str
    params: tuple[tuple[str, Any], ...]
    seed: int | None
    detail: bool

    @property
    def key(self) -> str:
        return unit_key(self.suite, self.split, self.environment, self.config_id, self.seed)


def unit_key(suite: str, split: str, environment: str, config_id: str, seed: int | None) -> str:
    return f"{suite}|{split}|{environment}|{config_id}|{seed}"


def record_unit_key(record: Mapping[str, Any]) -> str:
    return unit_key(record["suite"], record["split"], record["environment"], record["config_id"], record["seed"])


def natural_sections(config: ExperimentConfig, *, include_ood: bool = True, include_diagnostics: bool = True) -> list[tuple[str, str, str]]:
    """``(section, split, environment)`` of the natural-stream sections evaluated."""
    ev = config.evaluation
    out = [("test", ev.split, config.environment)]
    if include_ood:
        out += [(f"ood/{e}", f"{ev.ood_split_prefix}_{e}", e) for e in ev.ood_environments]
    if include_diagnostics and ev.orthogonal_environment is not None:
        out.append(("diagnostic/orthogonal", ev.diagnostic_split, ev.orthogonal_environment))
    return out


def _matches_id_prior(config: ExperimentConfig, env_name: str) -> bool:
    env = config.env(env_name)
    p = ID_PRIOR
    return (env.p_perm, env.p_temp, env.duration_min, env.duration_max) == (p.p_perm, p.p_temp, p.duration_min, p.duration_max)


def build_eval_plan(
    config: ExperimentConfig,
    selected_config_ids: Iterable[str],
    *,
    include_ood: bool = True,
    include_diagnostics: bool = True,
) -> list[EvalUnit]:
    """Every evaluation unit of a run.

    * learned methods and the two ``sediment`` interventions: every seed, every natural
      section and diagnostic suite (the shuffled-evidence intervention on natural
      streams only);
    * validation-selected grid configurations, ``delta_single``, ``delta_wide`` and
      ``bayes_known_smoothed``: every section and suite;
    * every other grid configuration (M10): the main test section (windows only) and,
      for the principal families, the targeted-suite aggregates (trade-off curve,
      when ``evaluation.tradeoff_grid``);
    * ``oracle``: every section and suite except paired prefixes (it reads private
      targets, so its predictions are not causal);
    * ``bayes_known_exact``: natural sections whose transition law equals the ID prior;
    * ``chance``: natural sections (an analytical reference).

    Detail units write conditional strata, gate diagnostics, and calibration metrics
    for the main test section and per-case diagnostic records; other natural sections
    and non-detail units write accuracy and NLL windows only.
    """
    ev = config.evaluation
    selected = set(selected_config_ids)
    naturals = natural_sections(config, include_ood=include_ood, include_diagnostics=include_diagnostics)
    suites = list(SUITE_SECTIONS) if include_diagnostics else []
    diag_split, diag_env = ev.diagnostic_split, ev.diagnostic_environment
    units: list[EvalUnit] = []

    def add(method_id: str, cid: str, params: Mapping[str, Any] | None, seed: int | None, *, sections, suite_list, detail: bool = True) -> None:
        p = tuple(sorted((params or {}).items()))
        for name, split, env in sections:
            units.append(EvalUnit("natural", name, split, env, method_id, cid, p, seed, detail and name == "test"))
        for suite in suite_list:
            units.append(EvalUnit(suite, SUITE_SECTIONS[suite], diag_split, diag_env, method_id, cid, p, seed, detail))

    for method in LEARNED_METHODS:
        cid = learned_config_id(method, config.training)
        for seed in config.training.seeds:
            add(method, cid, None, seed, sections=naturals, suite_list=suites)
    for method in EVAL_INTERVENTIONS:
        for seed in config.training.seeds:
            add(method, make_config_id(method), None, seed, sections=naturals,
                suite_list=[] if method == SHUFFLE_METHOD else suites)
    for family in TUNED_FAMILIES:
        for params in GRIDS[family]:
            cid = make_config_id(family, params)
            if cid in selected:
                add(family, cid, params, None, sections=naturals, suite_list=suites)
            else:
                add(family, cid, params, None, sections=naturals[:1], suite_list=["targeted"] if family in TRADEOFF_FAMILIES and suites and ev.tradeoff_grid else [],
                    detail=False)
    for method in ("delta_single", "delta_wide", "bayes_known_smoothed"):
        add(method, method, None, None, sections=naturals, suite_list=suites)
    # The oracle reads private targets, which differ between paired-prefix branches
    # before divergence, so it is excluded from that causality-checked suite.
    add("oracle", "oracle", None, None, sections=naturals, suite_list=[s for s in suites if s != "paired_prefix"])
    add("bayes_known_exact", "bayes_known_exact", None, None, sections=[s for s in naturals if _matches_id_prior(config, s[2])], suite_list=[])
    add("chance", "chance", None, None, sections=naturals, suite_list=[])
    keys = [u.key for u in units]
    if len(set(keys)) != len(keys):
        raise AssertionError("evaluation units must have unique keys")
    return units


# ---------------------------------------------------------------------------
# Episodes per section
# ---------------------------------------------------------------------------


def _check_case_streams(case_index: str, branches: Mapping[str, EpisodeData], stored: Mapping[str, Mapping[str, Any]]) -> None:
    rec = stored.get(case_index)
    if rec is None:
        raise ManifestError(f"{case_index}: not in the manifest")
    for branch, ep in branches.items():
        s = rec["streams"][branch]
        if s["public_stream_hash"] != public_stream_hash(ep) or s["target_stream_hash"] != target_stream_hash(ep):
            raise ManifestError(f"{case_index}/{branch}: stream does not match the manifest")


def load_section_data(config: ExperimentConfig, manifest: Mapping[str, Any], name: str) -> Any:
    """Regenerate one manifest section and verify every stream against its hashes."""
    sec = section(manifest, name)
    ev = config.evaluation
    seed = config.master_seed
    if sec["kind"] == "natural":
        env = config.env(sec["environment"])
        eps = [
            generate_episode(env, sec["horizon"], master_seed=seed, split=sec["split"], episode_index=rec["episode_index"])
            for rec in sec["episodes"]
        ]
        _verify_episodes(eps, sec)
        return eps
    env = config.env(sec["environment"])
    stored = {r["episode_index"]: r for r in sec["episodes"]}
    if name == "diagnostic/paired_prefix":
        cases = list(iter_paired_prefix_suite(env, master_seed=seed, split=sec["split"], num_cases=ev.paired_prefix_cases))
        for c in cases:
            _check_case_streams(c.episode_index, {"permanent": c.permanent, "temporary": c.temporary}, stored)
        return cases
    if name == "diagnostic/targeted":
        cases = list(iter_targeted_suite(env, master_seed=seed, split=sec["split"], num_cases=ev.targeted_cases))
        for c in cases:
            _check_case_streams(c.episode_index, {"permanent": c.permanent, "temporary": c.temporary}, stored)
        return cases
    if name == "diagnostic/idle_gap":
        return build_idle_gap_episodes(
            env, master_seed=seed, split=sec["split"], num_cases=ev.idle_gap_cases, gaps=ev.idle_gap_lengths, manifest_section=sec
        )
    raise ManifestError(f"unknown section {name!r}")


def _event_counts(episodes: Iterable[EpisodeData]) -> dict[str, int]:
    obs = queries = total = 0
    for ep in episodes:
        total += ep.length
        obs += int(np.sum(ep.kind == int(EventKind.OBSERVE)))
        queries += int(np.sum((ep.kind == int(EventKind.QUERY_CURRENT)) | (ep.kind == int(EventKind.QUERY_STABLE))))
    return {"total_events": total, "observed_events": obs, "query_events": queries}


def section_episodes(suite: str, data: Any) -> list[EpisodeData]:
    if suite == "natural":
        return list(data)
    if suite in ("paired_prefix", "targeted"):
        return [ep for c in data for ep in (c.permanent, c.temporary)]
    return [e.episode for e in data]


# ---------------------------------------------------------------------------
# Model construction for a unit
# ---------------------------------------------------------------------------


class _ModelCache:
    """Loaded learned checkpoints and ``sediment`` interventions, built once per run."""

    def __init__(self, run_dir: Path, config: ExperimentConfig, device: torch.device) -> None:
        self.run_dir, self.config, self.device = run_dir, config, device
        self._val: list[EpisodeData] | None = None
        self._interventions: dict[int, Any] = {}

    def val_episodes(self) -> list[EpisodeData]:
        if self._val is None:
            self._val = validation_episodes(self.config)
        return self._val

    def learned(self, method_id: str, seed: int):
        cid = learned_config_id(method_id, self.config.training)
        path = model_dir(self.run_dir, method_id, cid, seed) / "checkpoints" / "best.pt"
        return load_trained_model(path, method_id=method_id, config_id=cid, seed=seed, config=self.config, device=self.device)

    def intervention(self, method_id: str, seed: int):
        if seed not in self._interventions:
            trained = self.learned("sediment", seed)
            iv = build_sediment_interventions(trained, seed=seed, val_episodes=self.val_episodes(), device=self.device)
            n_obs = sum(int(np.sum(ep.kind == int(EventKind.OBSERVE))) for ep in self.val_episodes())
            path = model_dir(self.run_dir, "sediment", learned_config_id("sediment", self.config.training), seed) / MEAN_GATE_FILE
            payload = {
                "schema_version": SCHEMA_VERSION,
                "seed": seed,
                "split": "validation",
                "checkpoint": "best",
                "validation_mean_gate": iv.validation_mean_gate,
                "observe_count": n_obs,
                "val_manifest_hash": episodes_hash(self.val_episodes()),
            }
            write_json_immutable(path, payload)
            self._interventions[seed] = iv
        iv = self._interventions[seed]
        return iv.shuffle_evidence if method_id == SHUFFLE_METHOD else iv.mean_write_matched

    def build(self, unit: EvalUnit):
        spec = MODEL_ROSTER[unit.method_id]
        env = self.config.env(unit.environment)
        if spec.learned:
            return self.learned(unit.method_id, unit.seed)
        if spec.eval_only:
            return self.intervention(unit.method_id, unit.seed)
        if unit.method_id == "oracle":
            return OracleBaseline(env.V)
        if unit.method_id == "chance":
            return ChanceReference(env.V)
        return build_model_for_env(unit.method_id, env, params=dict(unit.params) or None)


def method_cost_profile(config: ExperimentConfig) -> dict[str, Any]:
    """Trainable parameters and persistent recurrent bytes per stream of each method
    (main environment), from the model's own state accounting."""
    env = config.main_environment
    out: dict[str, Any] = {}
    for method_id, spec in MODEL_ROSTER.items():
        entry: dict[str, Any] = {"family": spec.family, "input_view": spec.input_view, "learned": spec.learned,
                                 "eval_only": spec.eval_only, "state_matched": spec.state_matched}
        if spec.input_view in ("neural", "wide", "symbolic"):
            params = dict(spec.grid[0]) if spec.grid else ({"mean_g": 0.25} if method_id == MEAN_WRITE_METHOD else None)
            model = build_model_for_env(method_id, env, params=params, seed=0 if (spec.learned or method_id == SHUFFLE_METHOD) else None)
            entry["trainable_parameters"] = int(model.parameter_count())
            entry.update(model.initial_state(1, "cpu").byte_report())
            if hasattr(model, "logical_bytes_per_stream"):
                entry["logical_used_bytes_per_stream"] = int(model.logical_bytes_per_stream())
            entry["precision"] = "float64" if method_id.startswith("bayes_known") else "float32"
        else:
            entry.update({"trainable_parameters": 0, "allocated_bytes_per_stream": 0, "logical_used_bytes_per_stream": 0,
                          "precision": None})
        out[method_id] = entry
    return out


# ---------------------------------------------------------------------------
# Evaluation of one unit
# ---------------------------------------------------------------------------


def evaluate_unit(unit: EvalUnit, model, data: Any, *, run_id: str, run_dir: Path, device: torch.device, horizons: Sequence[int]) -> EvalResult:
    ctx = EvalContext(run_id, run_dir, unit.split, unit.environment, run_device_for(unit.method_id, device))
    kw = dict(ctx=ctx, method_id=unit.method_id, config_id=unit.config_id, seed=unit.seed)
    if unit.suite == "natural":
        return evaluate_natural_episodes(
            model, data, horizons=horizons, gate_diagnostics=unit.detail,
            detail_horizons=(max(horizons),) if unit.detail else (),
            window_metrics=QUERY_METRICS if unit.detail else CORE_QUERY_METRICS, strata_metrics=CORE_QUERY_METRICS, **kw,
        )
    if unit.suite == "paired_prefix":
        return evaluate_paired_prefix_suite(model, data, batch_size=SUITE_BATCH["paired_prefix"], **kw)
    if unit.suite == "targeted":
        return evaluate_targeted_suite(model, data, batch_size=SUITE_BATCH["targeted"], per_case=unit.detail, **kw)
    if unit.suite == "idle_gap":
        return evaluate_idle_gap_suite(model, data, batch_size=SUITE_BATCH["idle_gap"], **kw)
    raise ValueError(unit.suite)


def run_device_for(method_id: str, device: torch.device) -> torch.device:
    return torch.device("cpu") if MODEL_ROSTER[method_id].family == "symbolic" else device


def section_horizons(config: ExperimentConfig, section_name: str) -> tuple[int, ...]:
    ev = config.evaluation
    if section_name == "test":
        return ev.horizons
    if section_name.startswith("ood/"):
        return ev.ood_horizons
    if section_name == "diagnostic/orthogonal":
        return ev.orthogonal_horizons
    return ()


def reconcile_eval_outputs(run_dir: Path) -> set[str]:
    """Completed unit keys; records of incomplete units are removed from the JSONL files."""
    done = {r["unit"] for r in read_jsonl(run_dir / EVAL_PROGRESS_FILE)}
    for name in (EPISODE_METRICS_FILE, STRATUM_METRICS_FILE, GATE_SUMMARY_FILE):
        path = run_dir / name
        if not path.exists():
            continue
        rows = read_jsonl(path)
        keep = [r for r in rows if record_unit_key(r) in done]
        if len(keep) != len(rows):
            logger.warning("%s: removing %d records of incomplete evaluation units", name, len(rows) - len(keep))
            rewrite_jsonl_atomic(path, keep)
    return done


def write_unit_result(run_dir: Path, unit: EvalUnit, result: EvalResult) -> None:
    for records in (result.episode_records, result.stratum_records, result.gate_records):
        for r in records:
            r["suite"] = unit.suite
    append_jsonl_atomic(run_dir / EPISODE_METRICS_FILE, result.episode_records)
    append_jsonl_atomic(run_dir / STRATUM_METRICS_FILE, result.stratum_records)
    append_jsonl_atomic(run_dir / GATE_SUMMARY_FILE, result.gate_records)
    append_jsonl_atomic(run_dir / EVAL_PROGRESS_FILE, [{"unit": unit.key, "completed_utc": utc_now()}])


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


def research_md_sha256(repo_root: str | Path = REPO_ROOT) -> str:
    return sha256_file(Path(repo_root) / "research.md")


def method_roster(config: ExperimentConfig) -> dict[str, Any]:
    return {
        "learned": list(LEARNED_METHODS),
        "interventions": list(EVAL_INTERVENTIONS),
        "grids": {f: [make_config_id(f, p) for p in GRIDS[f]] for f in TUNED_FAMILIES},
        "architectural": ["delta_single", "gated_delta_single", "delta_wide"],
        "symbolic": ["table_threshold", "bayes_known_exact", "bayes_known_smoothed"],
        "references": ["oracle", "chance"],
        "principal_families": list(PRINCIPAL_BASELINE_FAMILIES),
        "seeds": list(config.training.seeds),
    }


def hypothesis_thresholds() -> dict[str, Any]:
    return {
        "H1": {"min_difference_pp": H1_THRESHOLD_PP, "ci": "95% two-way paired bootstrap excludes 0", "endpoint": "final-quarter stable accuracy at the maximum horizon"},
        "H2": {"temporary_retention_min_pp": H2_RETENTION_THRESHOLD_PP, "max_delay_increase_observations": H2_DELAY_MARGIN},
        "H3": {"comparator": "dual_instant", "ci": "95% paired bootstrap lower bound > 0"},
        "H4": {"rule": "positive CI at the maximum horizon and positive point difference in every later stream quarter"},
        "n_boot": N_BOOT,
    }


def freeze_protocol(
    config: ExperimentConfig,
    *,
    pilot_dir: str | Path,
    out_path: str | Path,
    allow_dirty: bool = False,
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Write the sealed confirmatory ``protocol.json`` before any confirmatory test access.

    Refuses a dirty git tree unless ``allow_dirty``. The confirm manifest (which only
    hashes streams; no model sees them) is written beside the protocol and its hash is
    frozen. Deterministic baselines are reselected on the confirm validation split by
    the frozen rule, before test access.
    """
    git = git_state(repo_root)
    if git["git_commit"] is None:
        raise ProtocolError(f"{repo_root} is not a git checkout; freeze needs a commit")
    if git["git_dirty"] and not allow_dirty:
        raise ProtocolError("git working tree is dirty; commit first or pass --allow-dirty (non-confirmatory use only)")
    if config.evaluation.split != "confirm_test":
        raise ProtocolError(f"freeze needs a confirmatory config (evaluation.split == 'confirm_test'), got {config.evaluation.split!r}")
    pilot = Path(pilot_dir)
    pilot_meta_path = pilot / METADATA_FILE
    if not pilot_meta_path.exists():
        raise ProtocolError(f"{pilot}: no pilot run (missing {METADATA_FILE})")
    pilot_meta = read_json(pilot_meta_path)
    pilot_summary: dict[str, Any] = {
        "run_dir": str(pilot),
        "run_id": pilot_meta.get("run_id"),
        "config_name": pilot_meta.get("config_name"),
        "config_hash": pilot_meta.get("config_hash"),
    }
    for name in (SELECTION_FILE, MANIFEST_FILE, "report/summary.json"):
        p = pilot / name
        pilot_summary[f"{name}_sha256"] = sha256_file(p) if p.exists() else None
    summary_path = pilot / "report" / "summary.json"
    if summary_path.exists():
        pilot_summary["hypotheses"] = {k: v.get("status") for k, v in read_json(summary_path).get("hypotheses", {}).items()}

    out_path = Path(out_path)
    manifest = build_manifest(config)
    write_manifest(out_path.parent / MANIFEST_FILE, manifest)
    ev = config.evaluation
    protocol = seal(
        {
            "schema_version": SCHEMA_VERSION,
            "protocol_version": PROTOCOL_VERSION,
            "created_utc": utc_now(),
            "git_commit": git["git_commit"],
            "git_dirty": git["git_dirty"],
            "allow_dirty": bool(allow_dirty),
            "research_md_sha256": research_md_sha256(repo_root),
            "config_name": config.name,
            "config_sha256": config.config_hash(),
            "confirm_manifest_sha256": manifest["manifest_sha256"],
            "platform_fingerprint": platform_fingerprint(),
            "statistics_seed": STATISTICS_SEED,
            "thresholds": hypothesis_thresholds(),
            "selection_rule": {
                "rule": SELECTION_RULE,
                "candidates": list(PRINCIPAL_BASELINE_FAMILIES),
                "learned_candidate_score": "seed-averaged best.pt validation score over all confirmatory seeds",
                "reselection": "deterministic baselines are reselected on the confirm validation split before any test access",
                "table_threshold": "maximum validation stable accuracy, then lexicographic config_id",
            },
            "split_namespaces": {
                "train": [f"train_seed_{s}" for s in config.training.seeds],
                "validation": "validation",
                "test": ev.split,
                "ood": [f"{ev.ood_split_prefix}_{e}" for e in ev.ood_environments],
                "diagnostic": ev.diagnostic_split,
            },
            "method_roster": method_roster(config),
            "pilot_summary": pilot_summary,
        },
        "protocol_sha256",
    )
    write_json_immutable(out_path, protocol)
    return protocol


def protocol_problems(protocol: Mapping[str, Any], config: ExperimentConfig, *, repo_root: str | Path = REPO_ROOT) -> list[str]:
    """Fields of a sealed protocol that do not match the current code commit, tree state,
    research.md, config, platform, decision rules, or statistics seed (empty if none)."""
    problems = []
    if protocol["config_sha256"] != config.config_hash():
        problems.append("config_sha256")
    if protocol["research_md_sha256"] != research_md_sha256(repo_root):
        problems.append("research_md_sha256")
    git = git_state(repo_root)
    if protocol["git_commit"] != git["git_commit"]:
        problems.append("git_commit")
    if git["git_dirty"] and not protocol.get("allow_dirty"):
        problems.append("git working tree is dirty")
    if protocol["platform_fingerprint"] != platform_fingerprint():
        problems.append("platform_fingerprint")
    if protocol["method_roster"] != method_roster(config) or protocol["selection_rule"]["rule"] != SELECTION_RULE:
        problems.append("method_roster/selection_rule")
    if protocol["thresholds"] != hypothesis_thresholds():
        problems.append("thresholds")
    if protocol["statistics_seed"] != STATISTICS_SEED:
        problems.append("statistics_seed")
    return problems


def verify_protocol(protocol: Mapping[str, Any], config: ExperimentConfig, *, repo_root: str | Path = REPO_ROOT) -> None:
    """Abort unless the protocol is sealed and ``protocol_problems`` finds nothing."""
    verify_sealed(protocol, "protocol_sha256", "protocol")
    problems = protocol_problems(protocol, config, repo_root=repo_root)
    if problems:
        raise ProtocolError(f"protocol does not match the current state: {problems}")


# ---------------------------------------------------------------------------
# Orchestrated run
# ---------------------------------------------------------------------------


@dataclass
class RunOptions:
    device: str = "auto"
    protocol: str | Path | None = None
    override_cap: bool = False
    skip_ood: bool = False
    skip_diagnostics: bool = False


@dataclass
class RunSummary:
    run_dir: Path
    run_id: str
    failures: int
    units_total: int
    units_completed: int
    units_skipped: list[str]
    budget: dict[str, Any]


def check_budget(config: ExperimentConfig, run_dir: Path, device: torch.device, *, override_cap: bool) -> dict[str, Any]:
    """Measured cost projection (cached in ``resources.json``) against the cap (M15)."""
    from sediment.profile import run_profile

    path = run_dir / RESOURCES_FILE
    cached = read_json(path).get("profile") if path.exists() else None
    if (
        cached
        and cached.get("config_hash") == config.config_hash()
        and cached.get("device") == str(device)
        and cached.get("hardware") == device_info(device)
    ):
        prof = cached
    else:
        prof = run_profile(config, device=str(device))
        _update_resources(run_dir, lambda d: d.__setitem__("profile", prof))
    check = {
        "within_budget": prof["within_budget"],
        "projection": prof["projection"],
        "override_cap": bool(override_cap),
        "profile_measured_utc": prof["measured_utc"],
    }
    if not prof["within_budget"] and not override_cap:
        raise BudgetError(
            f"projected cost {prof['projection']['compared_hours']:.3f} {prof['projection']['cap_kind']} exceeds the cap "
            f"{prof['projection']['cap_hours']}; reduce the plan or pass --override-cap (recorded in metadata.json)"
        )
    return check


def run_experiment(config: ExperimentConfig, out_dir: str | Path, options: RunOptions | None = None) -> RunSummary:
    """The orchestrated run (research.md 11): budget check, manifest, training, tuning,
    validation selection (sealed before any test access), then every evaluation unit."""
    opts = options or RunOptions()
    run_dir = Path(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(opts.device)
    if config.evaluation.split == "confirm_test" and opts.protocol is None and not (run_dir / PROTOCOL_FILE).exists():
        raise ProtocolError("a confirmatory run needs --protocol (written by freeze)")
    t_start = time.perf_counter()
    write_resolved_config(run_dir, config)
    meta = begin_metadata(run_dir, config, command="run", device=device, options={
        "protocol": None if opts.protocol is None else str(opts.protocol), "override_cap": opts.override_cap,
        "skip_ood": opts.skip_ood, "skip_diagnostics": opts.skip_diagnostics, "device": opts.device,
    })
    run_id = meta["run_id"]
    budget = check_budget(config, run_dir, device, override_cap=opts.override_cap)
    update_invocation(run_dir, budget_check=budget)

    protocol = None
    if opts.protocol is not None:
        protocol = read_json(opts.protocol)
        verify_protocol(protocol, config)
        write_json_immutable(run_dir / PROTOCOL_FILE, protocol)
    elif (run_dir / PROTOCOL_FILE).exists():
        protocol = read_json(run_dir / PROTOCOL_FILE)
        verify_protocol(protocol, config)
    manifest = ensure_manifest(run_dir, config)
    if protocol is not None and manifest["manifest_sha256"] != protocol["confirm_manifest_sha256"]:
        raise ProtocolError("manifest.json does not match the frozen confirm_manifest_sha256")
    _update_resources(run_dir, lambda d: d.update({
        "hardware": device_info(device),
        "precision": {"recurrent_state": "float32", "bayes_known": "float64", "mixed_precision": False},
        "methods": method_cost_profile(config),
    }))
    failures = 0

    def fail(exc: BaseException, *, method_id, config_id, seed, stage) -> None:
        nonlocal failures
        failures += 1
        rec = record_failure(run_dir, run_id=run_id, failure_class=classify_failure(exc), method_id=method_id,
                             config_id=config_id, seed=seed, stage=stage, exc=exc)
        logger.error("%s failed (%s): %s", stage, rec["failure_class"], exc)

    # Stage 1: training (every learned method and seed) and validation tuning.
    val_eps = validation_episodes(config)
    _verify_episodes(val_eps, section(manifest, "validation"))
    trained: dict[tuple[str, int], bool] = {}
    det_events: list[Any] = []
    for method in LEARNED_METHODS:
        cid = learned_config_id(method, config.training)
        for seed in config.training.seeds:
            unit_dir = model_dir(run_dir, method, cid, seed)
            was_done = (unit_dir / DONE_SENTINEL).exists()
            t0 = time.perf_counter()
            try:
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                res = train_unit(config, method, seed, unit_dir, device=device, val_episodes=val_eps)
                trained[(method, seed)] = res.completed
                det_events += [f"{method}/{seed}: {w}" for w in res.determinism.get("warnings", []) + res.determinism.get("exceptions", [])]
                if not was_done:  # keep the timing of the invocation that did the work
                    rec = {**_train_result_record(res, time.perf_counter() - t0, device), **peak_memory(device)}
                    _update_resources(run_dir, lambda d, k=f"{method}|{seed}", r=rec: d.setdefault("training", {}).__setitem__(k, r))
            except _FATAL:
                raise
            except Exception as exc:  # recorded; dependent evaluation units are skipped
                trained[(method, seed)] = False
                fail(exc, method_id=method, config_id=cid, seed=seed, stage="train")
    update_invocation(run_dir, deterministic_algorithms={"requested": True, "warn_only": True, "events": det_events})
    tuning = tune_baselines(config, run_dir / TUNING_DIR, device=device, manifest=manifest)

    # Stage 2: frozen validation selection, sealed before any test access.
    selection_path = run_dir / SELECTION_FILE
    try:
        cands = [c for c in tuning["candidates"]] + learned_candidates(run_dir, config, val_eps, device)
        selection = select_baselines_from_validation(cands, out_path=selection_path, expected_seeds=config.training.seeds, protocol=protocol)
    except _FATAL:
        raise
    except Exception as exc:
        fail(exc, method_id=None, config_id=None, seed=None, stage="selection")
        update_invocation(run_dir, finished_utc=utc_now(), failures=failures, aborted="selection")
        return RunSummary(run_dir, run_id, failures, 0, 0, [], budget)
    selected = [selection["principal"]["config_id"]] + ([selection["table_threshold"]["config_id"]] if selection["table_threshold"] else [])

    # Stages 3-4: evaluation units, grouped by section.
    plan = build_eval_plan(config, selected, include_ood=not opts.skip_ood, include_diagnostics=not opts.skip_diagnostics)
    done = reconcile_eval_outputs(run_dir)
    cache = _ModelCache(run_dir, config, device)
    by_section: dict[str, list[EvalUnit]] = defaultdict(list)
    for u in plan:
        by_section[u.section].append(u)
    skipped: list[str] = []
    completed = sum(u.key in done for u in plan)
    for name, units in by_section.items():
        todo = [u for u in units if u.key not in done]
        if not todo:
            continue
        data = load_section_data(config, manifest, name)
        episodes = section_episodes(todo[0].suite, data)
        counts = _event_counts(episodes)
        horizons = section_horizons(config, name)
        for unit in todo:
            needs = "sediment" if MODEL_ROSTER[unit.method_id].eval_only else unit.method_id
            if MODEL_ROSTER[needs].learned and not trained.get((needs, unit.seed), False):
                skipped.append(unit.key)
                continue
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            try:
                model = cache.build(unit)
                result = evaluate_unit(unit, model, data, run_id=run_id, run_dir=run_dir, device=device, horizons=horizons)
                write_unit_result(run_dir, unit, result)
            except _FATAL:
                raise
            except Exception as exc:
                fail(exc, method_id=unit.method_id, config_id=unit.config_id, seed=unit.seed, stage=f"evaluate:{unit.suite}:{name}")
                continue
            wall = time.perf_counter() - t0
            completed += 1
            timing = {"suite": unit.suite, "section": name, "method_id": unit.method_id, "config_id": unit.config_id,
                      "seed": unit.seed, "wall_s": wall, "device": str(run_device_for(unit.method_id, device)),
                      "batch_episodes": len(episodes), **counts, **peak_memory(device)}
            _update_resources(run_dir, lambda d, k=unit.key, t=timing: d.setdefault("eval_units", {}).__setitem__(k, t))
            logger.info("evaluated %s in %.2fs", unit.key, wall)
        del data, episodes

    wall = time.perf_counter() - t_start
    mem = peak_memory(device)
    _update_resources(run_dir, lambda d: d.setdefault("invocations", []).append(
        {"command": "run", "finished_utc": utc_now(), "wall_s": wall, "device": str(device),
         "device_time_s": wall if device.type == "cuda" else None, **mem}))
    update_invocation(run_dir, finished_utc=utc_now(), failures=failures, wall_s=wall, units_total=len(plan),
                      units_completed=completed, units_skipped=skipped)
    return RunSummary(run_dir, run_id, failures, len(plan), completed, skipped, budget)


__all__ = [
    "BudgetError",
    "EvalUnit",
    "ProtocolError",
    "RunOptions",
    "RunSummary",
    "build_eval_plan",
    "check_budget",
    "freeze_protocol",
    "git_state",
    "protocol_problems",
    "run_experiment",
    "train_unit",
    "tune_baselines",
    "verify_protocol",
]
