"""Typed configuration of protocol 2.0.0 (amendment 2.0.0): strict YAML loading and hashing.

The registered 2.0.0 configuration names ``amendments/2.0.0.md``. A YAML file of version
2.0.0 without an ``amendment`` is a development ``ExperimentConfig`` (``configs/dev2.yaml``)
and is loaded by ``sediment.config``; ``is_protocol2_file`` tells the two apart.

Schema (every field required unless marked)::

    schema_version, name, protocol_version: "2.0.0", amendment: amendments/2.0.0.md
    master_seed
    horizon                      length of every validation and test stream (divisible by 4)
    natural_environment          the training environment and the H1 (b) cell
    load_environments            the load sweep (K and d_k differ; every other field equals the natural one)
    orthogonal_environments      also evaluated with an orthogonal codebook (K <= d_k)
    h1_primary, h1_replication   load environments with K = d_k (h1_primary at the natural d_k)
    streams: checkpoint_validation, rule_validation, rule_validation_h1, test, test_h1, targeted_cases
    training: seeds, batch_size, lr, betas, eps, weight_decay, grad_clip, checkpoint_checks
    recipes: <name>: {steps, seg_len, lengths, burn_in, keys (optional)}
    budget: cpu_core_hours_cap

Environments resolve from ``environments.yaml`` beside the file.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sediment import PROTOCOL_2_VERSION, SCHEMA_VERSION
from sediment.config import (
    ConfigError,
    EnvironmentConfig,
    TrainingConfig,
    _float,
    _int,
    _int_tuple,
    _load_yaml,
    _name,
    _require_mapping,
    _str_tuple,
    _strictly_increasing,
    canonical_json,
    environment_from_dict,
    load_environments,
    sha256_hex,
)
from sediment.rng import protocol2_split_name

AMENDMENT_PATH = "amendments/2.0.0.md"
# Recipes every protocol 2.0.0 configuration defines (the registered arms use them).
REQUIRED_RECIPES: tuple[str, ...] = ("burnin_steps", "loadmix_steps", "tbptt")
# Fields of the transition law and query process that every load environment shares
# with the natural environment (the load sweep changes K and d_k only).
SHARED_LAW_FIELDS: tuple[str, ...] = ("V", "p_perm", "p_temp", "duration_min", "duration_max", "p_query", "visitation")


def _exact_keys(data: Any, where: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> Mapping[str, Any]:
    data = _require_mapping(data, where)
    missing = sorted(set(required) - set(data))
    if missing:
        raise ConfigError(f"{where}: missing required field(s) {missing}")
    unknown = sorted(set(data) - set(required) - set(optional))
    if unknown:
        raise ConfigError(f"{where}: unknown field(s) {unknown}")
    return data


@dataclass(frozen=True)
class Recipe:
    """Training stream law and schedule of a learned arm. Each batch holds ``batch_size``
    streams of ``burn_in + length`` events (``length`` drawn uniformly from ``lengths``);
    the first ``burn_in`` events run without gradient; then one optimizer update per
    ``seg_len`` scored events. ``keys``: the key count K of each batch is drawn uniformly
    from it (``None``: the natural environment)."""

    name: str
    steps: int
    seg_len: int
    lengths: tuple[int, ...]
    burn_in: int = 0
    keys: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        w = f"recipes.{self.name}"
        _name(self.name, f"{w}.name")
        _int(self.steps, f"{w}.steps", minimum=1)
        _int(self.seg_len, f"{w}.seg_len", minimum=1)
        lengths = _int_tuple(self.lengths, f"{w}.lengths", minimum=1)
        _strictly_increasing(lengths, f"{w}.lengths")
        object.__setattr__(self, "lengths", lengths)
        _int(self.burn_in, f"{w}.burn_in", minimum=0)
        if self.keys is not None:
            keys = _int_tuple(self.keys, f"{w}.keys", minimum=2)
            _strictly_increasing(keys, f"{w}.keys")
            object.__setattr__(self, "keys", keys)

    def val_steps(self, checks: int) -> tuple[int, ...]:
        """``checks`` evenly spaced validation steps ending at ``steps``."""
        return tuple(sorted({max(1, round(self.steps * i / checks)) for i in range(1, checks + 1)}))

    def events_per_row(self) -> float:
        """Events per batch row over the whole run, burn-in included (one update per
        ``seg_len`` scored events; mean scored length for a length mix)."""
        scored = self.steps * self.seg_len
        return scored + scored / (sum(self.lengths) / len(self.lengths)) * self.burn_in

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["lengths"] = list(self.lengths)
        out["keys"] = None if self.keys is None else list(self.keys)
        return out


@dataclass(frozen=True)
class StreamCounts:
    checkpoint_validation: int  # natural environment, checkpoint choice of every learned arm
    rule_validation: int  # per environment, rule selection
    rule_validation_h1: int  # the two H1 cells
    test: int  # per environment
    test_h1: int  # the two H1 cells
    targeted_cases: int  # natural targeted suite, cases per (burst, distractor) cell

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            _int(getattr(self, f.name), f"streams.{f.name}", minimum=1)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Protocol2Training:
    seeds: tuple[int, ...]
    batch_size: int
    lr: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    grad_clip: float
    checkpoint_checks: int

    def __post_init__(self) -> None:
        seeds = _int_tuple(self.seeds, "training.seeds", minimum=0)
        _strictly_increasing(seeds, "training.seeds")
        object.__setattr__(self, "seeds", seeds)
        _int(self.batch_size, "training.batch_size", minimum=1)
        _int(self.checkpoint_checks, "training.checkpoint_checks", minimum=1)
        betas = tuple(_float(b, f"training.betas[{i}]") for i, b in enumerate(self.betas))
        if len(betas) != 2:
            raise ConfigError("training.betas: expected two numbers")
        object.__setattr__(self, "betas", betas)
        for field in ("lr", "eps", "weight_decay", "grad_clip"):
            object.__setattr__(self, field, _float(getattr(self, field), f"training.{field}"))

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["seeds"], out["betas"] = list(self.seeds), list(self.betas)
        return out


@dataclass(frozen=True)
class Protocol2Config:
    name: str
    protocol_version: str
    amendment: str
    master_seed: int
    horizon: int
    natural_environment: str
    load_environments: tuple[str, ...]
    orthogonal_environments: tuple[str, ...]
    h1_primary: str
    h1_replication: str
    streams: StreamCounts
    training: Protocol2Training
    recipes: Mapping[str, Recipe]
    cpu_core_hours_cap: float
    environments: tuple[EnvironmentConfig, ...]

    # A registered configuration is never a development configuration.
    development = False

    def __post_init__(self) -> None:
        _name(self.name, "name")
        if self.protocol_version != PROTOCOL_2_VERSION:
            raise ConfigError(f"protocol_version: expected {PROTOCOL_2_VERSION!r}, got {self.protocol_version!r}")
        if self.amendment != AMENDMENT_PATH:
            raise ConfigError(f"amendment: protocol {PROTOCOL_2_VERSION} requires {AMENDMENT_PATH!r}, got {self.amendment!r}")
        _int(self.master_seed, "master_seed", minimum=0)
        _int(self.horizon, "horizon", minimum=4)
        if self.horizon % 4:
            raise ConfigError("horizon: must be divisible by 4 (final-quarter window)")
        envs = tuple(sorted(self.environments, key=lambda e: e.name))
        object.__setattr__(self, "environments", envs)
        names = {e.name for e in envs}
        loads = _str_tuple(self.load_environments, "load_environments")
        object.__setattr__(self, "load_environments", loads)
        orth = _str_tuple(self.orthogonal_environments, "orthogonal_environments")
        object.__setattr__(self, "orthogonal_environments", orth)
        if len(set(loads)) != len(loads) or not loads:
            raise ConfigError("load_environments: must be non-empty and unique")
        if self.natural_environment in loads:
            raise ConfigError("load_environments: must not contain the natural environment")
        if names != {self.natural_environment, *loads}:
            raise ConfigError(f"environments: expected exactly the natural and load environments, got {sorted(names)}")
        natural = self.env(self.natural_environment)
        for e in envs:
            if e.key_mode != "random_unit":
                raise ConfigError(f"environment {e.name!r}: protocol 2.0.0 uses random keys (orthogonal keys are a substitution)")
            differs = [f for f in SHARED_LAW_FIELDS if getattr(e, f) != getattr(natural, f)]
            if differs:
                raise ConfigError(f"environment {e.name!r}: {differs} differ from the natural environment")
            e.validate_horizon(self.horizon)
        if len(set(orth)) != len(orth) or not set(orth) <= names:
            raise ConfigError("orthogonal_environments: must be unique environments of the protocol")
        for name in orth:
            e = self.env(name)
            if e.K > e.d_k:
                raise ConfigError(f"orthogonal_environments: {name!r} has K > d_k")
        for role in ("h1_primary", "h1_replication"):
            name = getattr(self, role)
            if name not in loads or self.keys_per_dim(name) != 1.0:
                raise ConfigError(f"{role}: {name!r} must be a load environment with K = d_k")
        if self.env(self.h1_primary).d_k != natural.d_k or self.env(self.h1_replication).d_k == natural.d_k:
            raise ConfigError("h1_primary must have the natural d_k and h1_replication another d_k")
        if not self.scope_limit_environments or not self.pooled_environments:
            raise ConfigError("load_environments: need loads with K/d_k = 2 (scope limit) and K/d_k <= 1 (load-blind pool)")
        missing = sorted(set(REQUIRED_RECIPES) - set(self.recipes))
        if missing:
            raise ConfigError(f"recipes: missing {missing}")
        for r in self.recipes.values():
            for length in r.lengths:
                natural.validate_horizon(r.burn_in + length)
                for K in r.keys or ():
                    dataclasses.replace(natural, name=f"{natural.name}_k{K}", K=K).validate_horizon(r.burn_in + length)
        cap = _float(self.cpu_core_hours_cap, "budget.cpu_core_hours_cap")
        if cap <= 0:
            raise ConfigError("budget.cpu_core_hours_cap: must be > 0")
        object.__setattr__(self, "cpu_core_hours_cap", cap)

    # -- environments ------------------------------------------------------

    def env(self, name: str) -> EnvironmentConfig:
        for e in self.environments:
            if e.name == name:
                return e
        raise KeyError(name)

    @property
    def main_environment(self) -> EnvironmentConfig:
        return self.env(self.natural_environment)

    @property
    def evaluation_environments(self) -> tuple[str, ...]:
        """The natural environment, then the load environments in registered order."""
        return (self.natural_environment, *self.load_environments)

    def keys_per_dim(self, name: str) -> float:
        e = self.env(name)
        return e.K / e.d_k

    @property
    def scope_limit_environments(self) -> tuple[str, ...]:
        """Load environments with K/d_k = 2 (registered prediction: M minus R*(L) < 0)."""
        return tuple(e for e in self.load_environments if self.keys_per_dim(e) == 2.0)

    @property
    def pooled_environments(self) -> tuple[str, ...]:
        """Load environments with K/d_k <= 1: the pool of the load-blind rule and of the
        learned hyper-parameter choices."""
        return tuple(e for e in self.load_environments if self.keys_per_dim(e) <= 1.0)

    def key_conditions(self, name: str) -> tuple[str, ...]:
        return ("random", "orthogonal") if name in self.orthogonal_environments else ("random",)

    def is_h1_cell(self, name: str) -> bool:
        return name in (self.natural_environment, self.h1_primary)

    def rule_validation_episodes(self, name: str) -> int:
        return self.streams.rule_validation_h1 if self.is_h1_cell(name) else self.streams.rule_validation

    def test_episodes(self, name: str) -> int:
        return self.streams.test_h1 if self.is_h1_cell(name) else self.streams.test

    # -- namespaces ----------------------------------------------------------

    @staticmethod
    def train_split(seed: int) -> str:
        return protocol2_split_name(f"train_seed_{int(seed)}")

    # -- training ------------------------------------------------------------

    def training_config(self, recipe: Recipe) -> TrainingConfig:
        """The ``TrainingConfig`` the shared ``Trainer`` reads for ``recipe``."""
        t = self.training
        return TrainingConfig(batch_size=t.batch_size, train_lengths=recipe.lengths, max_optimizer_steps=recipe.steps,
                              seg_len=recipe.seg_len, seeds=t.seeds, val_eval_steps=recipe.val_steps(t.checkpoint_checks),
                              lr=t.lr, betas=t.betas, eps=t.eps, weight_decay=t.weight_decay, grad_clip=t.grad_clip)

    # -- serialization -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "protocol_version": self.protocol_version,
            "amendment": self.amendment,
            "master_seed": self.master_seed,
            "horizon": self.horizon,
            "natural_environment": self.natural_environment,
            "load_environments": list(self.load_environments),
            "orthogonal_environments": list(self.orthogonal_environments),
            "h1_primary": self.h1_primary,
            "h1_replication": self.h1_replication,
            "streams": self.streams.to_dict(),
            "training": self.training.to_dict(),
            "recipes": {k: {f: v for f, v in r.to_dict().items() if f != "name"} for k, r in sorted(self.recipes.items())},
            "budget": {"cpu_core_hours_cap": self.cpu_core_hours_cap},
            "environments": {e.name: e.to_dict() for e in self.environments},
        }

    def config_hash(self) -> str:
        return sha256_hex(canonical_json(self.to_dict()))


_TOP_LEVEL = ("schema_version", "name", "protocol_version", "amendment", "master_seed", "horizon", "natural_environment",
              "load_environments", "orthogonal_environments", "h1_primary", "h1_replication", "streams", "training", "recipes",
              "budget")
_TRAINING = ("seeds", "batch_size", "lr", "betas", "eps", "weight_decay", "grad_clip", "checkpoint_checks")
_RECIPE = ("steps", "seg_len", "lengths")


def is_protocol2_data(data: Mapping[str, Any]) -> bool:
    """A registered protocol 2.0.0 configuration (version 2.0.0 with an amendment)."""
    return data.get("protocol_version") == PROTOCOL_2_VERSION and "amendment" in data


def is_protocol2_file(path: str | Path) -> bool:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return isinstance(data, Mapping) and is_protocol2_data(data)


def protocol2_config_from_dict(data: Mapping[str, Any], environments: Mapping[str, EnvironmentConfig]) -> Protocol2Config:
    data = _exact_keys(data, "experiment", _TOP_LEVEL, ("environments",))
    if data["schema_version"] != SCHEMA_VERSION:
        raise ConfigError(f"schema_version must be {SCHEMA_VERSION!r}")
    streams = StreamCounts(**_exact_keys(data["streams"], "streams", tuple(f.name for f in dataclasses.fields(StreamCounts))))
    training = Protocol2Training(**_exact_keys(data["training"], "training", _TRAINING))
    recipes = {}
    for name, body in _require_mapping(data["recipes"], "recipes").items():
        body = _exact_keys(body, f"recipes.{name}", _RECIPE, ("burn_in", "keys"))
        recipes[str(name)] = Recipe(name=str(name), **body)
    budget = _exact_keys(data["budget"], "budget", ("cpu_core_hours_cap",))
    natural = _name(data["natural_environment"], "natural_environment")
    loads = _str_tuple(data["load_environments"], "load_environments")
    missing = sorted({natural, *loads} - set(environments))
    if missing:
        raise ConfigError(f"unknown environment(s) referenced: {missing}")
    return Protocol2Config(
        name=data["name"], protocol_version=data["protocol_version"], amendment=data["amendment"],
        master_seed=data["master_seed"], horizon=data["horizon"], natural_environment=natural, load_environments=loads,
        orthogonal_environments=data["orthogonal_environments"], h1_primary=data["h1_primary"],
        h1_replication=data["h1_replication"], streams=streams, training=training, recipes=recipes,
        cpu_core_hours_cap=budget["cpu_core_hours_cap"], environments=tuple(environments[n] for n in (natural, *loads)),
    )


def load_protocol2_config(path: str | Path, environments_path: str | Path | None = None) -> Protocol2Config:
    """Load a protocol 2.0.0 YAML; environments default to ``environments.yaml`` beside it."""
    path = Path(path)
    env_path = Path(environments_path) if environments_path is not None else path.parent / "environments.yaml"
    data = _load_yaml(path)
    if "environments" in data:
        raise ConfigError(f"{path}: environments resolve from {env_path.name}; use the resolved form only in run directories")
    return protocol2_config_from_dict(data, load_environments(env_path))


def resolved_protocol2_yaml(config: Protocol2Config) -> str:
    return yaml.safe_dump(config.to_dict(), sort_keys=True, default_flow_style=False)


def load_resolved_protocol2_config(path: str | Path) -> Protocol2Config:
    """Rebuild a configuration from its ``config.resolved.yaml`` (environments included)."""
    data = dict(_load_yaml(Path(path)))
    envs_raw = _require_mapping(data.pop("environments", None), "environments")
    envs = {}
    for name, body in envs_raw.items():
        body = dict(_require_mapping(body, f"environments.{name}"))
        if body.pop("name", name) != name:
            raise ConfigError(f"environments.{name}: name does not match its key")
        envs[str(name)] = environment_from_dict(str(name), body)
    return protocol2_config_from_dict(data, envs)


__all__ = [
    "AMENDMENT_PATH",
    "Protocol2Config",
    "Protocol2Training",
    "Recipe",
    "StreamCounts",
    "is_protocol2_data",
    "is_protocol2_file",
    "load_protocol2_config",
    "load_resolved_protocol2_config",
    "protocol2_config_from_dict",
    "resolved_protocol2_yaml",
]
