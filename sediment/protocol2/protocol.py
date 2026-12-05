"""Freeze and protocol checks of protocol 2.0.0.

``freeze`` writes the sealed ``protocol.json`` and the validation manifest
(``validation_manifest.json``, beside it) before any test stream exists. It refuses a
dirty git tree (unless ``allow_dirty``, non-confirmatory use only) and a projected cost
above the cap. It records the commit, the research.md and amendment hashes, the
configuration hash, the registered design (methods, rule pool, seeds, namespaces), the
decision rules, the statistics seed, the platform fingerprint, the projected cost and
the cap. ``protocol_problems`` lists every field that no longer matches; ``run`` and
``report`` call it.

The 1.x freeze and protocol checks (``sediment.pipeline``) are separate and unchanged.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sediment import SCHEMA_VERSION
from sediment.data.manifests import platform_fingerprint
from sediment.evaluate import seal, verify_sealed
from sediment.io import write_json_immutable
from sediment.pipeline import (
    REPO_ROOT,
    BudgetError,
    ProtocolError,
    git_state,
    research_md_sha256,
    sha256_file,
)
from sediment.protocol2.config import Protocol2Config
from sediment.protocol2.design import (
    decision_rules,
    design_record,
    projected_core_hours,
)
from sediment.protocol2.streams import build_validation_manifest
from sediment.rng import STATISTICS_SEED

PROTOCOL_FILE = "protocol.json"
VALIDATION_MANIFEST_FILE = "validation_manifest.json"
PLATFORM_RULE = ("single platform: freeze, every run stage and the report run on one platform (Della genoa CPU, one thread "
                 "per unit); the platform fingerprint is frozen and checked by every stage")


def utc_now() -> str:
    return _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def amendment_sha256(config: Protocol2Config, repo_root: str | Path = REPO_ROOT) -> str:
    path = Path(repo_root) / config.amendment
    if not path.is_file():
        raise ProtocolError(f"amendment file {path} does not exist")
    return sha256_file(path)


def budget_record(config: Protocol2Config) -> dict[str, Any]:
    projection = projected_core_hours(config)
    return {"projected_cpu_core_hours": projection, "cpu_core_hours_cap": config.cpu_core_hours_cap,
            "measure": "sum over every unit invocation of wall time x torch threads (cost/ records of the run directory)",
            "enforcement": "a stage refuses to start a unit when the measured total reaches the cap (run --override-cap is "
                           "recorded)"}


def freeze(config: Protocol2Config, *, out_path: str | Path, allow_dirty: bool = False,
           repo_root: str | Path = REPO_ROOT) -> dict[str, Any]:
    git = git_state(repo_root)
    if git["git_commit"] is None:
        raise ProtocolError(f"{repo_root} is not a git checkout; freeze needs a commit")
    if git["git_dirty"] and not allow_dirty:
        raise ProtocolError("git working tree is dirty; commit first or pass --allow-dirty (non-confirmatory use only)")
    budget = budget_record(config)
    if budget["projected_cpu_core_hours"]["total"] > config.cpu_core_hours_cap:
        raise BudgetError(f"projected cost {budget['projected_cpu_core_hours']['total']:.2f} CPU core-hours exceeds the cap "
                          f"{config.cpu_core_hours_cap}")
    out_path = Path(out_path)
    manifest = build_validation_manifest(config)
    write_json_immutable(out_path.parent / VALIDATION_MANIFEST_FILE, manifest)
    protocol = seal({
        "schema_version": SCHEMA_VERSION,
        "protocol_version": config.protocol_version,
        "created_utc": utc_now(),
        "git_commit": git["git_commit"],
        "git_dirty": git["git_dirty"],
        "allow_dirty": bool(allow_dirty),
        "research_md_sha256": research_md_sha256(repo_root),
        "amendment": {"path": config.amendment, "sha256": amendment_sha256(config, repo_root)},
        "config_name": config.name,
        "config_sha256": config.config_hash(),
        "validation_manifest_sha256": manifest["manifest_sha256"],
        "platform_fingerprint": platform_fingerprint(),
        "platform_rule": PLATFORM_RULE,
        "statistics_seed": STATISTICS_SEED,
        "thresholds": decision_rules(),
        "design": design_record(config),
        "budget": budget,
    }, "protocol_sha256")
    write_json_immutable(out_path, protocol)
    return protocol


def protocol_problems(protocol: Mapping[str, Any], config: Protocol2Config, *, repo_root: str | Path = REPO_ROOT) -> list[str]:
    """Fields of a sealed 2.0.0 protocol that do not match the current code commit, tree
    state, research.md, amendment, configuration, platform, design, decision rules,
    budget or statistics seed (empty if none)."""
    problems = []
    if protocol.get("protocol_version") != config.protocol_version:
        problems.append("protocol_version")
    if protocol.get("config_sha256") != config.config_hash():
        problems.append("config_sha256")
    if protocol.get("research_md_sha256") != research_md_sha256(repo_root):
        problems.append("research_md_sha256")
    recorded = protocol.get("amendment") or {}
    if recorded.get("path") != config.amendment:
        problems.append("amendment_path")
    else:
        path = Path(repo_root) / recorded["path"]
        if not path.is_file() or sha256_file(path) != recorded.get("sha256"):
            problems.append("amendment_sha256")
    git = git_state(repo_root)
    if protocol.get("git_commit") != git["git_commit"]:
        problems.append("git_commit")
    if git["git_dirty"] and not protocol.get("allow_dirty"):
        problems.append("git working tree is dirty")
    if protocol.get("platform_fingerprint") != platform_fingerprint():
        problems.append("platform_fingerprint")
    if protocol.get("design") != design_record(config):
        problems.append("design")
    if protocol.get("thresholds") != decision_rules():
        problems.append("thresholds")
    if protocol.get("budget") != budget_record(config):
        problems.append("budget")
    if protocol.get("statistics_seed") != STATISTICS_SEED:
        problems.append("statistics_seed")
    return problems


def verify_protocol(protocol: Mapping[str, Any], config: Protocol2Config, *, repo_root: str | Path = REPO_ROOT) -> None:
    verify_sealed(protocol, "protocol_sha256", "protocol")
    problems = protocol_problems(protocol, config, repo_root=repo_root)
    if problems:
        raise ProtocolError(f"protocol does not match the current state: {problems}")


__all__ = ["PROTOCOL_FILE", "VALIDATION_MANIFEST_FILE", "budget_record", "freeze", "protocol_problems", "verify_protocol"]
