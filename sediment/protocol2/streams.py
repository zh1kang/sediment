"""Streams and manifests of protocol 2.0.0.

Every stream is generated from the 2.0.0 master seed in a ``v2_`` namespace
(``sediment.protocol2.design``): ``v2_validation_long`` (checkpoint choice, natural
environment), ``v2_rule_validation`` (rule selection and learned choices, every
environment), ``v2_confirm_test`` (test streams, every environment) and
``v2_confirm_targeted`` (natural targeted suite). Orthogonal-key streams carry the same
events with an orthogonal QR codebook drawn for the same split and episode index.

The validation manifest is written by ``freeze``. The test manifest is written by the
selection stage after ``selection.json`` is sealed, so no test stream exists before the
rules are chosen. Each stage regenerates the streams it uses and checks them against the
manifest before use.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from sediment import SCHEMA_VERSION
from sediment.config import canonical_json, sha256_hex
from sediment.data.events import EpisodeData
from sediment.data.generator import (
    generate_episode,
    orthogonal_qr_codebook,
    public_stream_hash,
    target_stream_hash,
)
from sediment.data.manifests import ManifestError
from sediment.data.schedules import TargetedCase, generate_targeted_suite
from sediment.protocol2.config import Protocol2Config
from sediment.protocol2.design import (
    CHECKPOINT_VALIDATION_SPLIT,
    RULE_VALIDATION_SPLIT,
    TARGETED_SPLIT,
    TEST_SPLIT,
)
from sediment.rng import numpy_generator


def episodes(config: Protocol2Config, env_name: str, split: str, n: int) -> list[EpisodeData]:
    env = config.env(env_name)
    return [generate_episode(env, config.horizon, master_seed=config.master_seed, split=split, episode_index=i) for i in range(n)]


def checkpoint_validation_episodes(config: Protocol2Config) -> list[EpisodeData]:
    return episodes(config, config.natural_environment, CHECKPOINT_VALIDATION_SPLIT, config.streams.checkpoint_validation)


def rule_validation_episodes(config: Protocol2Config, env_name: str) -> list[EpisodeData]:
    return episodes(config, env_name, RULE_VALIDATION_SPLIT, config.rule_validation_episodes(env_name))


def test_episodes(config: Protocol2Config, env_name: str) -> list[EpisodeData]:
    return episodes(config, env_name, TEST_SPLIT, config.test_episodes(env_name))


def with_orthogonal_keys(ep: EpisodeData) -> EpisodeData:
    """The same events with an orthogonal QR codebook drawn from
    ``(master seed, split, '<environment>_orthogonal', episode index, 'codebook')``."""
    rng = numpy_generator(ep.master_seed, ep.split, f"{ep.env_name}_orthogonal", ep.episode_index, "codebook")
    return dataclasses.replace(ep, codebook=orthogonal_qr_codebook(rng, ep.num_keys, ep.d_k))


def keyed(eps: Sequence[EpisodeData], keys: str) -> list[EpisodeData]:
    if keys == "random":
        return list(eps)
    if keys == "orthogonal":
        return [with_orthogonal_keys(ep) for ep in eps]
    raise ValueError(f"unknown key condition {keys!r}")


def targeted_cases(config: Protocol2Config) -> list[TargetedCase]:
    return generate_targeted_suite(config.main_environment, master_seed=config.master_seed, split=TARGETED_SPLIT,
                                   num_cases=config.streams.targeted_cases)


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------


def _record(ep: EpisodeData) -> dict[str, Any]:
    return {"episode_id": ep.episode_id, "episode_index": ep.episode_index, "length": ep.length,
            "public_stream_hash": public_stream_hash(ep), "target_stream_hash": target_stream_hash(ep)}


def _section(name: str, split: str, env_name: str, keys: str, eps: Iterable[EpisodeData]) -> dict[str, Any]:
    return {"name": name, "split": split, "environment": env_name, "keys": keys, "episodes": [_record(ep) for ep in eps]}


def section_name(kind: str, env_name: str, keys: str = "random") -> str:
    return f"{kind}/{env_name}" if keys == "random" else f"{kind}/{env_name}/{keys}"


def content_sha256(manifest: Mapping[str, Any]) -> str:
    return sha256_hex(canonical_json({k: v for k, v in manifest.items() if k != "manifest_sha256"}))


def _finish(manifest: dict[str, Any]) -> dict[str, Any]:
    names = [s["name"] for s in manifest["sections"]]
    if len(set(names)) != len(names):
        raise ManifestError("duplicate manifest section")
    ids = [(s["keys"], r["episode_id"]) for s in manifest["sections"] for r in s.get("episodes", [])]
    if len(set(ids)) != len(ids):
        raise ManifestError("duplicate episode id within a key condition")
    manifest["manifest_sha256"] = content_sha256(manifest)
    return manifest


def build_validation_manifest(config: Protocol2Config) -> dict[str, Any]:
    """Hashes of the checkpoint-validation and rule-validation streams (written by freeze)."""
    sections = [_section(section_name("checkpoint_validation", config.natural_environment), CHECKPOINT_VALIDATION_SPLIT,
                         config.natural_environment, "random", checkpoint_validation_episodes(config))]
    for e in config.evaluation_environments:
        sections.append(_section(section_name("rule_validation", e), RULE_VALIDATION_SPLIT, e, "random",
                                 rule_validation_episodes(config, e)))
    return _finish({"schema_version": SCHEMA_VERSION, "kind": "validation", "protocol_version": config.protocol_version,
                    "config_hash": config.config_hash(), "master_seed": config.master_seed, "sections": sections})


def build_test_manifest(config: Protocol2Config, selection_sha256: str) -> dict[str, Any]:
    """Hashes of every test stream (each key condition) and of the natural targeted suite.
    Built only after ``selection.json`` is sealed; records its hash."""
    sections = []
    for e in config.evaluation_environments:
        eps = test_episodes(config, e)
        for keys in config.key_conditions(e):
            sections.append(_section(section_name("test", e, keys), TEST_SPLIT, e, keys, keyed(eps, keys)))
    cases = targeted_cases(config)
    sections.append({"name": section_name("targeted", config.natural_environment), "split": TARGETED_SPLIT,
                     "environment": config.natural_environment, "keys": "random",
                     "cases": [{"episode_index": c.episode_index, "streams": {b: _record(getattr(c, b)) for b in ("permanent", "temporary")}}
                               for c in cases]})
    return _finish({"schema_version": SCHEMA_VERSION, "kind": "test", "protocol_version": config.protocol_version,
                    "config_hash": config.config_hash(), "master_seed": config.master_seed, "selection_sha256": selection_sha256,
                    "sections": sections})


def verify_manifest_content(manifest: Mapping[str, Any], config: Protocol2Config, kind: str) -> None:
    if manifest.get("manifest_sha256") != content_sha256(manifest):
        raise ManifestError(f"{kind} manifest: manifest_sha256 does not match its content")
    if manifest.get("kind") != kind or manifest.get("config_hash") != config.config_hash():
        raise ManifestError(f"{kind} manifest: written for another configuration or kind")


def manifest_section(manifest: Mapping[str, Any], name: str) -> dict[str, Any]:
    for s in manifest["sections"]:
        if s["name"] == name:
            return s
    raise ManifestError(f"manifest has no section {name!r}")


def check_episodes(eps: Sequence[EpisodeData], section: Mapping[str, Any]) -> None:
    """Regenerated streams must match the manifest section exactly (ids and both hashes)."""
    stored = [(r["episode_id"], r["public_stream_hash"], r["target_stream_hash"]) for r in section["episodes"]]
    fresh = [(ep.episode_id, public_stream_hash(ep), target_stream_hash(ep)) for ep in eps]
    if stored != fresh:
        raise ManifestError(f"section {section['name']!r}: regenerated streams do not match the manifest")


def check_cases(cases: Sequence[TargetedCase], section: Mapping[str, Any]) -> None:
    stored = [(c["episode_index"], {b: (s["public_stream_hash"], s["target_stream_hash"]) for b, s in c["streams"].items()})
              for c in section["cases"]]
    fresh = [(c.episode_index, {b: (public_stream_hash(getattr(c, b)), target_stream_hash(getattr(c, b)))
                                for b in ("permanent", "temporary")}) for c in cases]
    if stored != fresh:
        raise ManifestError(f"section {section['name']!r}: regenerated targeted cases do not match the manifest")


def stream_hashes(manifest: Mapping[str, Any]) -> dict[tuple[str, str, str], str]:
    """``(environment, keys, episode_id) -> public stream hash`` of every natural stream."""
    out = {}
    for s in manifest["sections"]:
        for r in s.get("episodes", []):
            out[(s["environment"], s["keys"], r["episode_id"])] = r["public_stream_hash"]
    return out


__all__ = [
    "build_test_manifest",
    "build_validation_manifest",
    "check_cases",
    "check_episodes",
    "checkpoint_validation_episodes",
    "keyed",
    "manifest_section",
    "rule_validation_episodes",
    "section_name",
    "stream_hashes",
    "targeted_cases",
    "test_episodes",
    "verify_manifest_content",
    "with_orthogonal_keys",
]
