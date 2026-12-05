"""Typed experiment configuration, strict YAML loading, and canonical hashing.

Every dataclass validates itself in ``__post_init__`` so that values built in code
(for example via ``dataclasses.replace``) obey the same rules as values loaded from
YAML. Loading rejects missing fields, unknown fields, and wrongly typed values.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from sediment import DEVELOPMENT_PROTOCOL_VERSION, ORIGINAL_PROTOCOL_VERSION, SCHEMA_VERSION, SUPPORTED_PROTOCOL_VERSIONS

KEY_MODES = ("random_unit", "orthogonal_qr", "clustered")
# Idle-gap lengths G of research.md 8.3 (gap 0 is the paired no-gap control).
DEFAULT_IDLE_GAP_LENGTHS: tuple[int, ...] = (0, 32, 128, 512, 2048, 8192)
_ZIPF_PATTERN = re.compile(r"^zipf_([0-9]+(?:\.[0-9]+)?)$")
_NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]*$")

# Evaluation split -> (OOD split prefix, permitted diagnostic splits).
_EVAL_SPLIT_FAMILIES: dict[str, tuple[str, tuple[str, ...]]] = {
    "pilot_eval": ("pilot_ood", ("diagnostic_pilot", "diagnostic_dev")),
    "confirm_test": ("confirm_ood", ("diagnostic_confirm",)),
}


class ConfigError(ValueError):
    """Raised when a configuration is missing fields, malformed, or inconsistent."""


# ---------------------------------------------------------------------------
# Strict scalar validators
# ---------------------------------------------------------------------------


def _int(value: Any, where: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{where}: expected int, got {type(value).__name__} ({value!r})")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{where}: must be >= {minimum}, got {value}")
    return value


def _float(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{where}: expected number, got {type(value).__name__} ({value!r})")
    out = float(value)
    if not math.isfinite(out):
        raise ConfigError(f"{where}: must be finite, got {value!r}")
    return out


def _str(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ConfigError(f"{where}: expected non-empty string, got {value!r}")
    return value


def _name(value: Any, where: str) -> str:
    name = _str(value, where)
    if not _NAME_PATTERN.match(name):
        raise ConfigError(f"{where}: {name!r} must match {_NAME_PATTERN.pattern}")
    return name


def _probability(value: Any, where: str) -> float:
    p = _float(value, where)
    if not 0.0 <= p <= 1.0:
        raise ConfigError(f"{where}: probability must be in [0, 1], got {p}")
    return p


def _int_tuple(value: Any, where: str, *, minimum: int | None = None) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"{where}: expected list of ints, got {value!r}")
    return tuple(_int(v, f"{where}[{i}]", minimum=minimum) for i, v in enumerate(value))


def _str_tuple(value: Any, where: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ConfigError(f"{where}: expected list of strings, got {value!r}")
    return tuple(_name(v, f"{where}[{i}]") for i, v in enumerate(value))


def _strictly_increasing(values: tuple[int, ...], where: str, *, allow_empty: bool = False) -> None:
    if not values and not allow_empty:
        raise ConfigError(f"{where}: must not be empty")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ConfigError(f"{where}: must be strictly increasing, got {list(values)}")


def _check_keys(data: Any, cls: type, where: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected mapping, got {type(data).__name__}")
    fields = {f.name: f for f in dataclasses.fields(cls)}
    required = {
        name
        for name, f in fields.items()
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    missing = sorted(required - set(data))
    if missing:
        raise ConfigError(f"{where}: missing required field(s) {missing}")
    unknown = sorted(set(data) - set(fields))
    if unknown:
        raise ConfigError(f"{where}: unknown field(s) {unknown}")
    return data


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EnvironmentConfig:
    """Latent transition law and key representation of one streaming environment."""

    name: str
    K: int
    V: int
    d_k: int
    p_perm: float
    p_temp: float
    duration_min: int
    duration_max: int
    p_query: float
    visitation: str
    key_mode: str
    eval_horizons: tuple[int, ...]
    cluster_corr: float | None = None
    num_clusters: int | None = None

    def __post_init__(self) -> None:
        w = f"environment {self.name!r}"
        _name(self.name, f"{w}.name")
        # K >= 2 so that distractor keys (!= designated key) exist.
        _int(self.K, f"{w}.K", minimum=2)
        _int(self.V, f"{w}.V", minimum=2)
        _int(self.d_k, f"{w}.d_k", minimum=1)
        p_perm = _probability(self.p_perm, f"{w}.p_perm")
        p_temp = _probability(self.p_temp, f"{w}.p_temp")
        if p_perm + p_temp >= 1.0:
            raise ConfigError(f"{w}: p_perm + p_temp must be < 1, got {p_perm + p_temp}")
        _probability(self.p_query, f"{w}.p_query")
        _int(self.duration_min, f"{w}.duration_min", minimum=1)
        _int(self.duration_max, f"{w}.duration_max", minimum=1)
        if self.duration_max < self.duration_min:
            raise ConfigError(f"{w}: duration_max < duration_min")
        _str(self.visitation, f"{w}.visitation")
        if self.visitation != "uniform":
            match = _ZIPF_PATTERN.match(self.visitation)
            if match is None or float(match.group(1)) <= 0.0:
                raise ConfigError(f"{w}.visitation: expected 'uniform' or 'zipf_<exponent>' (>0), got {self.visitation!r}")
        if self.key_mode not in KEY_MODES:
            raise ConfigError(f"{w}.key_mode: expected one of {KEY_MODES}, got {self.key_mode!r}")
        if self.key_mode == "orthogonal_qr" and self.K > self.d_k:
            raise ConfigError(f"{w}: key_mode 'orthogonal_qr' requires K <= d_k, got K={self.K}, d_k={self.d_k}")
        if self.key_mode == "clustered":
            if self.cluster_corr is None or self.num_clusters is None:
                raise ConfigError(f"{w}: key_mode 'clustered' requires cluster_corr and num_clusters")
            rho = _float(self.cluster_corr, f"{w}.cluster_corr")
            if not 0.0 <= rho < 1.0:
                raise ConfigError(f"{w}.cluster_corr: must be in [0, 1), got {rho}")
            _int(self.num_clusters, f"{w}.num_clusters", minimum=1)
            if self.num_clusters > self.K:
                raise ConfigError(f"{w}.num_clusters: must be <= K")
        elif self.cluster_corr is not None or self.num_clusters is not None:
            raise ConfigError(f"{w}: cluster_corr/num_clusters are only valid for key_mode 'clustered'")
        horizons = _int_tuple(self.eval_horizons, f"{w}.eval_horizons")
        object.__setattr__(self, "eval_horizons", horizons)
        _strictly_increasing(horizons, f"{w}.eval_horizons")
        for h in horizons:
            self.validate_horizon(h)

    @property
    def warmup_length(self) -> int:
        return 2 * self.K

    @property
    def zipf_exponent(self) -> float | None:
        if self.visitation == "uniform":
            return None
        match = _ZIPF_PATTERN.match(self.visitation)
        assert match is not None
        return float(match.group(1))

    def validate_horizon(self, horizon: int) -> None:
        """Reject horizons that cannot hold the full warm-up plus a scored query."""
        _int(horizon, f"environment {self.name!r} horizon")
        if horizon <= 2 * self.K + 1:
            raise ConfigError(
                f"environment {self.name!r}: horizon {horizon} <= 2*K + 1 = {2 * self.K + 1} "
                "cannot hold the warm-up plus a scored query"
            )

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        out["eval_horizons"] = list(self.eval_horizons)
        return out


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int
    train_lengths: tuple[int, ...]
    max_optimizer_steps: int
    seg_len: int
    seeds: tuple[int, ...]
    val_eval_steps: tuple[int, ...]
    lr: float
    betas: tuple[float, float]
    eps: float
    weight_decay: float
    grad_clip: float

    def __post_init__(self) -> None:
        w = "training"
        _int(self.batch_size, f"{w}.batch_size", minimum=1)
        lengths = _int_tuple(self.train_lengths, f"{w}.train_lengths", minimum=1)
        _strictly_increasing(lengths, f"{w}.train_lengths")
        object.__setattr__(self, "train_lengths", lengths)
        _int(self.max_optimizer_steps, f"{w}.max_optimizer_steps", minimum=1)
        _int(self.seg_len, f"{w}.seg_len", minimum=1)
        seeds = _int_tuple(self.seeds, f"{w}.seeds", minimum=0)
        _strictly_increasing(seeds, f"{w}.seeds")
        object.__setattr__(self, "seeds", seeds)
        steps = _int_tuple(self.val_eval_steps, f"{w}.val_eval_steps", minimum=1)
        _strictly_increasing(steps, f"{w}.val_eval_steps")
        if steps[-1] != self.max_optimizer_steps:
            raise ConfigError(f"{w}.val_eval_steps: must end at max_optimizer_steps={self.max_optimizer_steps}")
        object.__setattr__(self, "val_eval_steps", steps)
        if isinstance(self.betas, (str, bytes)) or not isinstance(self.betas, Sequence) or len(self.betas) != 2:
            raise ConfigError(f"{w}.betas: expected two numbers, got {self.betas!r}")
        betas = tuple(_float(b, f"{w}.betas[{i}]") for i, b in enumerate(self.betas))
        if not all(0.0 <= b < 1.0 for b in betas):
            raise ConfigError(f"{w}.betas: must be in [0, 1)")
        object.__setattr__(self, "betas", betas)
        for field in ("lr", "eps", "weight_decay", "grad_clip"):
            object.__setattr__(self, field, _float(getattr(self, field), f"{w}.{field}"))
        if self.lr <= 0 or self.eps <= 0 or self.grad_clip <= 0 or self.weight_decay < 0:
            raise ConfigError(f"{w}: lr, eps, and grad_clip must be > 0 and weight_decay >= 0")

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        for key in ("train_lengths", "seeds", "val_eval_steps", "betas"):
            out[key] = list(out[key])
        return out


@dataclass(frozen=True)
class EvalConfig:
    validation_episodes: int
    validation_length: int
    split: str
    episodes: int
    horizons: tuple[int, ...]
    ood_split_prefix: str
    ood_environments: tuple[str, ...]
    ood_episodes: int
    ood_horizons: tuple[int, ...]
    orthogonal_environment: str | None
    orthogonal_episodes: int
    orthogonal_horizons: tuple[int, ...]
    diagnostic_split: str
    diagnostic_environment: str
    paired_prefix_cases: int
    targeted_cases: int
    idle_gap_cases: int
    idle_gap_lengths: tuple[int, ...] = DEFAULT_IDLE_GAP_LENGTHS
    # Evaluate every principal-family grid configuration on the targeted suite to trace
    # the retention vs adaptation-delay trade-off curve.
    tradeoff_grid: bool = True
    # Long validation streams (amendment 1.1.0, section 4): split ``validation_long``,
    # main environment. 0 episodes means the section does not exist (protocol 1.0.0).
    validation_long_episodes: int = 0
    validation_long_length: int | None = None

    def __post_init__(self) -> None:
        w = "evaluation"
        _int(self.validation_episodes, f"{w}.validation_episodes", minimum=1)
        _int(self.validation_length, f"{w}.validation_length", minimum=1)
        if self.split not in _EVAL_SPLIT_FAMILIES:
            raise ConfigError(f"{w}.split: expected one of {sorted(_EVAL_SPLIT_FAMILIES)}, got {self.split!r}")
        ood_prefix, diag_splits = _EVAL_SPLIT_FAMILIES[self.split]
        if self.ood_split_prefix != ood_prefix:
            raise ConfigError(f"{w}.ood_split_prefix: split {self.split!r} requires {ood_prefix!r}")
        if self.diagnostic_split not in diag_splits:
            raise ConfigError(f"{w}.diagnostic_split: split {self.split!r} requires one of {diag_splits}")
        _int(self.episodes, f"{w}.episodes", minimum=1)
        horizons = _int_tuple(self.horizons, f"{w}.horizons", minimum=1)
        _strictly_increasing(horizons, f"{w}.horizons")
        object.__setattr__(self, "horizons", horizons)

        ood_envs = _str_tuple(self.ood_environments, f"{w}.ood_environments")
        if len(set(ood_envs)) != len(ood_envs):
            raise ConfigError(f"{w}.ood_environments: duplicates")
        object.__setattr__(self, "ood_environments", ood_envs)
        _int(self.ood_episodes, f"{w}.ood_episodes", minimum=0)
        ood_h = _int_tuple(self.ood_horizons, f"{w}.ood_horizons", minimum=1)
        _strictly_increasing(ood_h, f"{w}.ood_horizons", allow_empty=True)
        object.__setattr__(self, "ood_horizons", ood_h)
        if bool(ood_envs) != (self.ood_episodes > 0) or bool(ood_envs) != bool(ood_h):
            raise ConfigError(f"{w}: ood_environments, ood_episodes > 0, and ood_horizons must be set together")

        if self.orthogonal_environment is not None:
            _name(self.orthogonal_environment, f"{w}.orthogonal_environment")
        _int(self.orthogonal_episodes, f"{w}.orthogonal_episodes", minimum=0)
        orth_h = _int_tuple(self.orthogonal_horizons, f"{w}.orthogonal_horizons", minimum=1)
        _strictly_increasing(orth_h, f"{w}.orthogonal_horizons", allow_empty=True)
        object.__setattr__(self, "orthogonal_horizons", orth_h)
        has_orth = self.orthogonal_environment is not None
        if has_orth != (self.orthogonal_episodes > 0) or has_orth != bool(orth_h):
            raise ConfigError(
                f"{w}: orthogonal_environment, orthogonal_episodes > 0, and orthogonal_horizons must be set together"
            )
        _name(self.diagnostic_environment, f"{w}.diagnostic_environment")
        for field in ("paired_prefix_cases", "targeted_cases", "idle_gap_cases"):
            _int(getattr(self, field), f"{w}.{field}", minimum=1)
        gaps = _int_tuple(self.idle_gap_lengths, f"{w}.idle_gap_lengths", minimum=0)
        _strictly_increasing(gaps, f"{w}.idle_gap_lengths")
        if gaps[0] != 0:
            raise ConfigError(f"{w}.idle_gap_lengths: must start with the no-gap control 0")
        object.__setattr__(self, "idle_gap_lengths", gaps)
        if not isinstance(self.tradeoff_grid, bool):
            raise ConfigError(f"{w}.tradeoff_grid: expected bool, got {self.tradeoff_grid!r}")
        _int(self.validation_long_episodes, f"{w}.validation_long_episodes", minimum=0)
        if (self.validation_long_episodes > 0) != (self.validation_long_length is not None):
            raise ConfigError(f"{w}: validation_long_episodes > 0 and validation_long_length must be set together")
        if self.validation_long_length is not None:
            _int(self.validation_long_length, f"{w}.validation_long_length", minimum=4)
            if self.validation_long_length % 4:
                raise ConfigError(f"{w}.validation_long_length: must be divisible by 4 (final-quarter window)")

    @property
    def has_validation_long(self) -> bool:
        return self.validation_long_episodes > 0

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        for key in ("horizons", "ood_environments", "ood_horizons", "orthogonal_horizons", "idle_gap_lengths"):
            out[key] = list(out[key])
        # Absent under protocol 1.0.0: omitting them keeps the hashes of 1.0.0 configurations.
        if not self.has_validation_long:
            del out["validation_long_episodes"], out["validation_long_length"]
        return out


@dataclass(frozen=True)
class BudgetConfig:
    gpu_hours_cap: float
    cpu_core_hours_cap: float

    def __post_init__(self) -> None:
        for field in ("gpu_hours_cap", "cpu_core_hours_cap"):
            value = _float(getattr(self, field), f"budget.{field}")
            if value <= 0:
                raise ConfigError(f"budget.{field}: must be > 0")
            object.__setattr__(self, field, value)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    protocol_version: str
    master_seed: int
    environment: str
    training: TrainingConfig
    evaluation: EvalConfig
    budget: BudgetConfig
    environments: tuple[EnvironmentConfig, ...]
    # Repository-relative path of the registered protocol amendment; required for every
    # protocol after 1.0.0 except the development protocol, and equal to
    # ``amendments/<protocol_version>.md``.
    amendment: str | None = None

    def __post_init__(self) -> None:
        _name(self.name, "name")
        if self.protocol_version not in SUPPORTED_PROTOCOL_VERSIONS:
            raise ConfigError(f"protocol_version: expected one of {SUPPORTED_PROTOCOL_VERSIONS}, got {self.protocol_version!r}")
        amended = self.protocol_version != ORIGINAL_PROTOCOL_VERSION
        if self.protocol_version == DEVELOPMENT_PROTOCOL_VERSION:
            if self.amendment is not None:
                raise ConfigError(f"amendment: development protocol {self.protocol_version} registers no amendment")
            if not self.evaluation.has_validation_long:
                raise ConfigError(f"evaluation: protocol {self.protocol_version} requires validation_long_episodes and validation_long_length")
            if self.evaluation.split != "pilot_eval":
                raise ConfigError(f"evaluation.split: development protocol {self.protocol_version} evaluates on 'pilot_eval' only")
        elif amended:
            expected = f"amendments/{self.protocol_version}.md"
            if self.amendment != expected:
                raise ConfigError(f"amendment: protocol {self.protocol_version} requires {expected!r}, got {self.amendment!r}")
            if not self.evaluation.has_validation_long:
                raise ConfigError(f"evaluation: protocol {self.protocol_version} requires validation_long_episodes and validation_long_length")
        else:
            if self.amendment is not None:
                raise ConfigError(f"amendment: protocol {self.protocol_version} has no amendment")
            if self.evaluation.has_validation_long:
                raise ConfigError(f"evaluation: protocol {self.protocol_version} has no validation_long section")
        _int(self.master_seed, "master_seed", minimum=0)
        _name(self.environment, "environment")
        envs = tuple(sorted(self.environments, key=lambda e: e.name))
        names = [e.name for e in envs]
        if len(set(names)) != len(names):
            raise ConfigError("environments: duplicate environment names")
        object.__setattr__(self, "environments", envs)

        ev = self.evaluation
        referenced = {self.environment, ev.diagnostic_environment, *ev.ood_environments}
        if ev.orthogonal_environment is not None:
            referenced.add(ev.orthogonal_environment)
        missing = sorted(referenced - set(names))
        if missing:
            raise ConfigError(f"unknown environment(s) referenced: {missing}")
        unused = sorted(set(names) - referenced)
        if unused:
            raise ConfigError(f"resolved environments include unreferenced entries: {unused}")

        main = self.env(self.environment)
        for length in self.training.train_lengths:
            main.validate_horizon(length)
        main.validate_horizon(ev.validation_length)
        if ev.validation_long_length is not None:
            main.validate_horizon(ev.validation_long_length)
        for h in ev.horizons:
            main.validate_horizon(h)
        for name in ev.ood_environments:
            if name == self.environment:
                raise ConfigError(f"evaluation.ood_environments: {name!r} is the training environment")
            for h in ev.ood_horizons:
                self.env(name).validate_horizon(h)
        if ev.orthogonal_environment is not None:
            orth = self.env(ev.orthogonal_environment)
            if orth.key_mode != "orthogonal_qr":
                raise ConfigError("evaluation.orthogonal_environment: key_mode must be 'orthogonal_qr'")
            for h in ev.orthogonal_horizons:
                orth.validate_horizon(h)

    def env(self, name: str) -> EnvironmentConfig:
        for env in self.environments:
            if env.name == name:
                return env
        raise KeyError(name)

    @property
    def main_environment(self) -> EnvironmentConfig:
        return self.env(self.environment)

    @property
    def development(self) -> bool:
        """A development configuration (protocol 2.0.0 without an amendment): it trains on
        the development training namespaces only."""
        return self.protocol_version == DEVELOPMENT_PROTOCOL_VERSION

    def to_dict(self) -> dict[str, Any]:
        out = {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "protocol_version": self.protocol_version,
            "master_seed": self.master_seed,
            "environment": self.environment,
            "training": self.training.to_dict(),
            "evaluation": self.evaluation.to_dict(),
            "budget": self.budget.to_dict(),
            "environments": {e.name: e.to_dict() for e in self.environments},
        }
        if self.amendment is not None:  # absent under protocol 1.0.0 (hash unchanged)
            out["amendment"] = self.amendment
        return out

    def config_hash(self) -> str:
        return sha256_hex(canonical_json(self.to_dict()))


# ---------------------------------------------------------------------------
# Canonical serialization
# ---------------------------------------------------------------------------


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, ASCII, finite floats only."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha256_hex(text: str | bytes) -> str:
    data = text.encode("utf-8") if isinstance(text, str) else text
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _load_yaml(path: Path) -> Mapping[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise ConfigError(f"{path}: schema_version must be {SCHEMA_VERSION!r}, got {data.get('schema_version')!r}")
    return data


def environment_from_dict(name: str, data: Any) -> EnvironmentConfig:
    where = f"environments.{name}"
    if isinstance(data, Mapping) and "name" in data:
        raise ConfigError(f"{where}: 'name' is implied by the mapping key")
    payload = {"name": name, **_require_mapping(data, where)}
    _check_keys(payload, EnvironmentConfig, where)
    return EnvironmentConfig(**payload)


def _require_mapping(data: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ConfigError(f"{where}: expected mapping, got {type(data).__name__}")
    return data


def environments_from_dict(data: Mapping[str, Any]) -> dict[str, EnvironmentConfig]:
    if set(data) != {"schema_version", "environments"}:
        raise ConfigError(f"environments file: expected keys ['environments', 'schema_version'], got {sorted(data)}")
    envs = _require_mapping(data["environments"], "environments")
    if not envs:
        raise ConfigError("environments: must not be empty")
    return {str(name): environment_from_dict(str(name), body) for name, body in envs.items()}


def load_environments(path: str | Path) -> dict[str, EnvironmentConfig]:
    return environments_from_dict(_load_yaml(Path(path)))


_EXPERIMENT_TOP_LEVEL = ("schema_version", "name", "protocol_version", "master_seed", "environment", "training", "evaluation", "budget")
_EXPERIMENT_OPTIONAL = ("amendment",)


def experiment_config_from_dict(
    data: Mapping[str, Any], environments: Mapping[str, EnvironmentConfig]
) -> ExperimentConfig:
    """Build a validated config, resolving referenced environments from the registry."""
    missing = sorted(set(_EXPERIMENT_TOP_LEVEL) - set(data))
    if missing:
        raise ConfigError(f"experiment: missing required field(s) {missing}")
    unknown = sorted(set(data) - set(_EXPERIMENT_TOP_LEVEL) - set(_EXPERIMENT_OPTIONAL))
    if unknown:
        raise ConfigError(f"experiment: unknown field(s) {unknown}")
    if data["schema_version"] != SCHEMA_VERSION:
        raise ConfigError(f"schema_version must be {SCHEMA_VERSION!r}")

    training = TrainingConfig(**_check_keys(data["training"], TrainingConfig, "training"))
    evaluation = EvalConfig(**_check_keys(data["evaluation"], EvalConfig, "evaluation"))
    budget = BudgetConfig(**_check_keys(data["budget"], BudgetConfig, "budget"))

    main = _name(data["environment"], "environment")
    referenced = {main, evaluation.diagnostic_environment, *evaluation.ood_environments}
    if evaluation.orthogonal_environment is not None:
        referenced.add(evaluation.orthogonal_environment)
    missing_envs = sorted(referenced - set(environments))
    if missing_envs:
        raise ConfigError(f"unknown environment(s) referenced: {missing_envs}")

    return ExperimentConfig(
        name=data["name"],
        protocol_version=data["protocol_version"],
        master_seed=data["master_seed"],
        environment=main,
        training=training,
        evaluation=evaluation,
        budget=budget,
        environments=tuple(environments[name] for name in sorted(referenced)),
        amendment=data.get("amendment"),
    )


def load_experiment_config(path: str | Path, environments_path: str | Path | None = None) -> ExperimentConfig:
    """Load an experiment YAML; environments default to ``environments.yaml`` beside it."""
    path = Path(path)
    env_path = Path(environments_path) if environments_path is not None else path.parent / "environments.yaml"
    return experiment_config_from_dict(_load_yaml(path), load_environments(env_path))


def resolved_config_yaml(config: ExperimentConfig) -> str:
    """``config.resolved.yaml`` text: the fully resolved configuration, environments included."""
    return yaml.safe_dump(config.to_dict(), sort_keys=True, default_flow_style=False)


def load_resolved_config(path: str | Path) -> ExperimentConfig:
    """Rebuild an ``ExperimentConfig`` from ``config.resolved.yaml`` (see ``to_dict``)."""
    data = dict(_load_yaml(Path(path)))
    envs_raw = _require_mapping(data.pop("environments", None), "environments")
    envs = {}
    for name, body in envs_raw.items():
        body = dict(_require_mapping(body, f"environments.{name}"))
        if body.pop("name", name) != name:
            raise ConfigError(f"environments.{name}: name does not match its key")
        envs[str(name)] = environment_from_dict(str(name), body)
    return experiment_config_from_dict(data, envs)
