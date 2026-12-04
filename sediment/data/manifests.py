"""Immutable split manifests: namespaces, seed and stream hashes, platform fingerprint.

A manifest lists every fixed episode of an experiment configuration with its derived
substream seeds and the SHA-256 hashes of its public events and private targets.
Verification regenerates every stream and aborts on any mismatch, including a change
of platform or package versions (FINAL_PLAN.md B9).
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from sediment import SCHEMA_VERSION
from sediment.config import ExperimentConfig, canonical_json, sha256_hex
from sediment.data.events import EpisodeData, EventKind
from sediment.data.generator import (
    generate_episode,
    generate_train_batch,
    public_stream_hash,
    target_stream_hash,
)
from sediment.data.schedules import (
    iter_idle_gap_suite,
    iter_paired_prefix_suite,
    iter_targeted_suite,
    orthogonal_episode_index,
)
from sediment.rng import EpisodeStreams, train_split_name

FIXED_SPLITS = frozenset(
    {"validation", "validation_long", "pilot_eval", "diagnostic_dev", "diagnostic_pilot", "confirm_test", "diagnostic_confirm"}
)
_SPLIT_PATTERNS = (
    re.compile(r"^train_seed_\d+$"),
    re.compile(r"^pilot_ood_[a-z][a-z0-9_]*$"),
    re.compile(r"^confirm_ood_[a-z][a-z0-9_]*$"),
)


class ManifestError(RuntimeError):
    """Raised when a manifest is inconsistent, collides, or does not match regeneration."""


def validate_split_name(split: str) -> str:
    if split in FIXED_SPLITS or any(p.match(split) for p in _SPLIT_PATTERNS):
        return split
    raise ManifestError(f"unknown split namespace {split!r}")


# ---------------------------------------------------------------------------
# Platform fingerprint and atomic IO
# ---------------------------------------------------------------------------


def _linalg_library(deps: dict[str, Any], name: str) -> str:
    entry = deps.get("Build Dependencies", {}).get(name, {})
    return f"{entry.get('name', 'unknown')} {entry.get('version', 'unknown')}"


def cpu_model() -> str:
    """CPU model name (Linux ``/proc/cpuinfo``, macOS ``sysctl``), else ``platform.processor()``."""
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    return platform.processor() or platform.machine()


def platform_fingerprint() -> dict[str, Any]:
    """Interpreter, OS/architecture, CPU model, package versions, NumPy BLAS/LAPACK build,
    and the torch CPU thread count (CPU float results and CPU-core-hour accounting depend
    on it, so the manifest, freeze, confirmatory run and report use one thread count)."""
    import torch
    import yaml

    deps = np.show_config(mode="dicts")
    return {
        "python": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "system": platform.system(),
        "machine": platform.machine(),
        "cpu_model": cpu_model(),
        "byteorder": sys.byteorder,
        "numpy": np.__version__,
        "numpy_blas": _linalg_library(deps, "blas"),
        "numpy_lapack": _linalg_library(deps, "lapack"),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "pyyaml": yaml.__version__,
    }


def atomic_write_json(path: str | Path, obj: Any) -> None:
    """Write JSON to ``<path>.tmp``, fsync, then ``os.replace`` onto ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def _stream_record(ep: EpisodeData) -> dict[str, Any]:
    kinds = ep.kind
    return {
        "episode_id": ep.episode_id,
        "length": ep.length,
        "num_observe": int(np.sum(kinds == EventKind.OBSERVE)),
        "num_query_current": int(np.sum(kinds == EventKind.QUERY_CURRENT)),
        "num_query_stable": int(np.sum(kinds == EventKind.QUERY_STABLE)),
        "public_stream_hash": public_stream_hash(ep),
        "target_stream_hash": target_stream_hash(ep),
    }


def _natural_record(ep: EpisodeData, prefix_horizons: Iterable[int]) -> dict[str, Any]:
    record = {
        "episode_index": ep.episode_index,
        "seeds": EpisodeStreams(ep.master_seed, ep.split, ep.env_name, ep.episode_index).seeds(),
        **_stream_record(ep),
    }
    prefixes = {}
    for h in prefix_horizons:
        if h < ep.length:
            prefixes[str(h)] = _stream_record(ep.prefix(h))
    if prefixes:
        record["prefixes"] = prefixes
    return record


def _case_record(master_seed: int, split: str, env_name: str, episode_index: str, extra: dict[str, Any], streams: dict[str, EpisodeData]) -> dict[str, Any]:
    return {
        "episode_index": episode_index,
        "seeds": EpisodeStreams(master_seed, split, env_name, episode_index).seeds(),
        **extra,
        "streams": {name: _stream_record(ep) for name, ep in streams.items()},
    }


# ---------------------------------------------------------------------------
# Section builders
# ---------------------------------------------------------------------------


def _natural_section(config: ExperimentConfig, name: str, split: str, env_name: str, indices: Iterable[int | str], horizons: tuple[int, ...]) -> dict[str, Any]:
    env = config.env(env_name)
    horizon = max(horizons)
    episodes = [
        _natural_record(
            generate_episode(env, horizon, master_seed=config.master_seed, split=split, episode_index=idx), horizons
        )
        for idx in indices
    ]
    return {
        "name": name,
        "kind": "natural",
        "split": split,
        "environment": env_name,
        "horizon": horizon,
        "prefix_horizons": list(horizons),
        "episodes": episodes,
    }


def _section_specs(config: ExperimentConfig) -> Iterator[tuple[str, str]]:
    """(section name, split) for every fixed-episode section of the configuration."""
    ev = config.evaluation
    yield "validation", "validation"
    if ev.has_validation_long:
        yield "validation_long", "validation_long"
    yield "test", ev.split
    for env_name in ev.ood_environments:
        yield f"ood/{env_name}", f"{ev.ood_split_prefix}_{env_name}"
    if ev.orthogonal_environment is not None:
        yield "diagnostic/orthogonal", ev.diagnostic_split
    yield "diagnostic/paired_prefix", ev.diagnostic_split
    yield "diagnostic/targeted", ev.diagnostic_split
    yield "diagnostic/idle_gap", ev.diagnostic_split


def manifest_sections(config: ExperimentConfig) -> list[tuple[str, str]]:
    """``(section name, split)`` of every fixed-episode section, in manifest order."""
    return list(_section_specs(config))


def _build_section(config: ExperimentConfig, name: str, split: str) -> dict[str, Any]:
    ev = config.evaluation
    seed = config.master_seed
    validate_split_name(split)
    if name == "validation":
        return _natural_section(config, name, split, config.environment, range(ev.validation_episodes), (ev.validation_length,))
    if name == "validation_long":
        assert ev.validation_long_length is not None
        return _natural_section(config, name, split, config.environment, range(ev.validation_long_episodes), (ev.validation_long_length,))
    if name == "test":
        return _natural_section(config, name, split, config.environment, range(ev.episodes), ev.horizons)
    if name.startswith("ood/"):
        env_name = name.split("/", 1)[1]
        return _natural_section(config, name, split, env_name, range(ev.ood_episodes), ev.ood_horizons)
    if name == "diagnostic/orthogonal":
        assert ev.orthogonal_environment is not None
        indices = [orthogonal_episode_index(j) for j in range(ev.orthogonal_episodes)]
        return _natural_section(config, name, split, ev.orthogonal_environment, indices, ev.orthogonal_horizons)

    env = config.env(ev.diagnostic_environment)
    cases: list[dict[str, Any]] = []
    if name == "diagnostic/paired_prefix":
        for case in iter_paired_prefix_suite(env, master_seed=seed, split=split, num_cases=ev.paired_prefix_cases):
            extra = {"m": case.m, "divergence_event_index": case.divergence_event_index}
            cases.append(_case_record(seed, split, env.name, case.episode_index, extra, {"permanent": case.permanent, "temporary": case.temporary}))
    elif name == "diagnostic/targeted":
        for case in iter_targeted_suite(env, master_seed=seed, split=split, num_cases=ev.targeted_cases):
            extra = {"burst_length": case.burst_length, "distractor_count": case.distractor_count}
            cases.append(_case_record(seed, split, env.name, case.episode_index, extra, {"permanent": case.permanent, "temporary": case.temporary}))
    elif name == "diagnostic/idle_gap":
        for case in iter_idle_gap_suite(env, master_seed=seed, split=split, num_cases=ev.idle_gap_cases, gaps=ev.idle_gap_lengths):
            s = case.spec
            extra = {"key_mode": s.key_mode, "write_count": s.write_count, "pre_gap_override": s.pre_gap_override}
            cases.append(_case_record(seed, split, env.name, s.episode_index, extra, {f"G{G}": ep for G, ep in case.episodes.items()}))
    else:
        raise ManifestError(f"unknown manifest section {name!r}")
    return {"name": name, "kind": name.split("/", 1)[1], "split": split, "environment": env.name, "episodes": cases}


def _train_namespaces(config: ExperimentConfig) -> list[dict[str, Any]]:
    tr = config.training
    out = []
    for train_seed in tr.seeds:
        split = train_split_name(train_seed)
        validate_split_name(split)
        first = generate_train_batch(
            config.main_environment,
            master_seed=config.master_seed,
            train_seed=train_seed,
            batch_idx=0,
            batch_size=tr.batch_size,
            lengths=tr.train_lengths,
        )
        out.append(
            {
                "split": split,
                "train_seed": train_seed,
                "environment": config.environment,
                "episode_index_format": "{batch_idx}:{slot_idx}",
                "batch_size": tr.batch_size,
                "lengths": list(tr.train_lengths),
                "first_batch": [_natural_record(ep, ()) for ep in first],
            }
        )
    return out


# ---------------------------------------------------------------------------
# Collision checks
# ---------------------------------------------------------------------------


def _iter_cases(manifest: dict[str, Any]) -> Iterator[tuple[str, str, dict[str, Any]]]:
    for section in manifest["sections"]:
        for record in section["episodes"]:
            yield section["split"], section["environment"], record
    for ns in manifest["train_namespaces"]:
        for record in ns["first_batch"]:
            yield ns["split"], ns["environment"], record


def check_collisions(manifest: dict[str, Any]) -> None:
    """Assert unique (split, env, episode_index), episode IDs, and derived seeds."""
    keys: set[tuple[str, str, str]] = set()
    episode_ids: set[str] = set()
    seeds: set[str] = set()
    for split, env_name, record in _iter_cases(manifest):
        validate_split_name(split)
        key = (split, env_name, record["episode_index"])
        if key in keys:
            raise ManifestError(f"duplicate episode namespace key {key}")
        keys.add(key)
        for seed in record["seeds"].values():
            if seed in seeds:
                raise ManifestError(f"derived seed collision at {key}")
            seeds.add(seed)
        ids = [s["episode_id"] for s in record["streams"].values()] if "streams" in record else [record["episode_id"]]
        for episode_id in ids:
            if episode_id in episode_ids:
                raise ManifestError(f"duplicate episode_id {episode_id!r}")
            episode_ids.add(episode_id)


# ---------------------------------------------------------------------------
# Build, verify, persist
# ---------------------------------------------------------------------------


def _content_hash(manifest: dict[str, Any]) -> str:
    return sha256_hex(canonical_json({k: v for k, v in manifest.items() if k != "manifest_sha256"}))


def build_manifest(config: ExperimentConfig, *, sections: Iterable[str] | None = None) -> dict[str, Any]:
    """Generate every (or the selected) fixed-episode section and hash it."""
    specs = list(_section_specs(config))
    if sections is not None:
        wanted = set(sections)
        unknown = wanted - {name for name, _ in specs}
        if unknown:
            raise ManifestError(f"unknown section(s) {sorted(unknown)}")
        specs = [(name, split) for name, split in specs if name in wanted]
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": config.protocol_version,
        "config_name": config.name,
        "config_hash": config.config_hash(),
        "master_seed": config.master_seed,
        "platform": platform_fingerprint(),
        "train_namespaces": _train_namespaces(config),
        "sections": [_build_section(config, name, split) for name, split in specs],
    }
    check_collisions(manifest)
    manifest["manifest_sha256"] = _content_hash(manifest)
    return manifest


def verify_manifest(manifest: dict[str, Any], config: ExperimentConfig) -> None:
    """Regenerate every stream and raise ``ManifestError`` on any mismatch."""
    if manifest.get("manifest_sha256") != _content_hash(manifest):
        raise ManifestError("manifest_sha256 does not match manifest content")
    if manifest["config_hash"] != config.config_hash():
        raise ManifestError("manifest config_hash does not match the configuration")
    current = platform_fingerprint()
    if manifest["platform"] != current:
        diff = {k: (manifest["platform"].get(k), current.get(k)) for k in set(manifest["platform"]) | set(current) if manifest["platform"].get(k) != current.get(k)}
        raise ManifestError(f"platform fingerprint mismatch: {diff}")
    check_collisions(manifest)
    rebuilt = build_manifest(config, sections=[s["name"] for s in manifest["sections"]])
    if rebuilt["train_namespaces"] != manifest["train_namespaces"]:
        raise ManifestError("training namespace records do not match regeneration")
    for stored, fresh in zip(manifest["sections"], rebuilt["sections"], strict=True):
        if stored != fresh:
            raise ManifestError(f"section {stored['name']!r} does not match regeneration")


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> bool:
    """Atomically write a new manifest. An existing file must be identical.

    Returns ``True`` if written, ``False`` if an identical manifest already exists.
    """
    path = Path(path)
    if manifest.get("manifest_sha256") != _content_hash(manifest):
        raise ManifestError("refusing to write a manifest whose hash does not match its content")
    if path.exists():
        existing = load_manifest(path)
        if existing["manifest_sha256"] != manifest["manifest_sha256"]:
            raise ManifestError(f"{path} exists with different content; manifests are immutable")
        return False
    atomic_write_json(path, manifest)
    return True


def load_manifest(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    if manifest.get("manifest_sha256") != _content_hash(manifest):
        raise ManifestError(f"{path}: manifest_sha256 does not match content")
    return manifest
