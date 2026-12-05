"""Shared setup of the protocol 2.0.0 development stage D1 (development splits only).

Controllers, checkpoint loading, natural development streams, and the orthogonal-key
substitution used by ``run.py`` and ``analyze.py``.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from sediment.config import (
    EnvironmentConfig,
    ExperimentConfig,
    load_environments,
    load_experiment_config,
)
from sediment.data.events import EpisodeData
from sediment.data.generator import generate_episode, orthogonal_qr_codebook
from sediment.evaluate import is_protected_split
from sediment.models import MODEL_ROSTER, build_model_for_env, config_id
from sediment.rng import numpy_generator
from sediment.train import learned_config_id, load_checkpoint

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts" / "dev-2.0.0"
RAW = OUT / "raw"
DEV_CONFIG = REPO / "configs" / "dev2.yaml"
PILOT_CONFIG = REPO / "configs" / "pilot.yaml"
CHECKPOINT_RUN = REPO / "artifacts" / "pilot-1.1.0"
TUNING = OUT / "baselines" / "tuning.json"

LEARNED_SEEDS = (11, 23)
HORIZON = 16_384
NATURAL_EPISODES = 24
LOAD_EPISODES = 12
TARGETED_CASES = 128
DEV_NATURAL_INDEX = "dev2/natural/{i}"
DEV_LOAD_INDEX = "dev2/load/{i}"
ORTHOGONAL_KEY_SOURCE = "id_orthogonal"
KEY_CONDITIONS = ("random", "orthogonal")
NATURAL_SPLITS = ("pilot_eval", "diagnostic_dev")
LOAD_ENVIRONMENTS = tuple(f"dev_load_k{K}_d{d}" for d in (64, 128) for K in (d // 4, d // 2, d, 2 * d))
LEARNED_DUAL_METHODS = (
    "sediment", "dual_instant", "sediment_no_slow_features", "sediment_reset_trace", "dual_trainable_constant",
    "sediment_twopath", "sediment_twopath_nomix", "sediment_twopath_nofeat", "sediment_twopath_noevid",
)


@dataclass(frozen=True)
class Controller:
    method_id: str
    params: tuple[tuple[str, Any], ...] = ()
    seed: int | None = None

    @property
    def config_id(self) -> str:
        return config_id(self.method_id, dict(self.params) or None)

    @property
    def label(self) -> str:
        return self.config_id if self.seed is None else f"{self.config_id}@{self.seed}"

    @property
    def learned(self) -> bool:
        return MODEL_ROSTER[self.method_id].learned


def controller(method_id: str, seed: int | None = None, **params: Any) -> Controller:
    return Controller(method_id, tuple(sorted(params.items())), seed)


def dev_config() -> ExperimentConfig:
    return load_experiment_config(DEV_CONFIG)


def pilot_config() -> ExperimentConfig:
    return load_experiment_config(PILOT_CONFIG)


def environments() -> dict[str, EnvironmentConfig]:
    return load_environments(REPO / "configs" / "environments.yaml")


def guard_split(split: str) -> str:
    if is_protected_split(split):
        raise PermissionError(f"development stage D1 never touches protected split {split!r}")
    return split


def build_controller(c: Controller, env: EnvironmentConfig, pilot: ExperimentConfig):
    """Deterministic controllers from the registry; learned ones from the pilot 1.1.0
    ``best.pt`` (the gate does not depend on ``d_k``, so it runs at any key dimension)."""
    if not c.learned:
        return build_model_for_env(c.method_id, env, params=dict(c.params) or None)
    cid = learned_config_id(c.method_id, pilot.training)
    path = CHECKPOINT_RUN / "models" / c.method_id / cid / f"seed_{c.seed}" / "checkpoints" / "best.pt"
    ckpt = load_checkpoint(path, method_id=c.method_id, config_id=cid)
    if ckpt["seed"] != c.seed or ckpt["config_hash"] != pilot.config_hash():
        raise RuntimeError(f"{path}: checkpoint does not belong to the pilot 1.1.0 configuration and seed {c.seed}")
    model = build_model_for_env(c.method_id, env, seed=c.seed)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def natural_episodes(env: EnvironmentConfig, split: str, n: int, *, master_seed: int, index: str | None = None) -> list[EpisodeData]:
    guard_split(split)
    return [
        generate_episode(env, HORIZON, master_seed=master_seed, split=split, episode_index=i if index is None else index.format(i=i))
        for i in range(n)
    ]


def with_orthogonal_keys(ep: EpisodeData) -> EpisodeData:
    """The same events with the orthogonal codebook that the ``id_orthogonal``
    environment draws for the same split and episode index."""
    rng = numpy_generator(ep.master_seed, ep.split, ORTHOGONAL_KEY_SOURCE, ep.episode_index, "codebook")
    return dataclasses.replace(ep, codebook=orthogonal_qr_codebook(rng, ep.num_keys, ep.d_k))


def state_bytes(model) -> dict[str, int]:
    report = model.initial_state(1, "cpu").byte_report()
    logical = int(model.logical_bytes_per_stream()) if hasattr(model, "logical_bytes_per_stream") else report["logical_used_bytes_per_stream"]
    return {"allocated_bytes_per_stream": report["allocated_bytes_per_stream"], "logical_used_bytes_per_stream": logical}


def best_challenger_h() -> float:
    """``h`` of ``dual_challenger_rule`` selected on ``validation_long`` by ``tune``."""
    tuning = json.loads(TUNING.read_text())
    best = tuning["family_best"]["validation_long"]["dual_challenger_rule"]
    row = next(c for c in tuning["candidates"] if c["config_id"] == best and c["split"] == "validation_long")
    return row["params"]["h"]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    tmp.replace(path)


def set_threads() -> None:
    torch.set_num_threads(1)
