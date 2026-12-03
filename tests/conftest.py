from __future__ import annotations

from pathlib import Path

import pytest

from sediment.config import EnvironmentConfig, ExperimentConfig, load_environments, load_experiment_config
from sediment.models import MODEL_ROSTER, build_model_for_env

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="session")
def environments() -> dict[str, EnvironmentConfig]:
    return load_environments(CONFIG_DIR / "environments.yaml")


@pytest.fixture(scope="session")
def smoke_config() -> ExperimentConfig:
    return load_experiment_config(CONFIG_DIR / "smoke.yaml")


@pytest.fixture(scope="session")
def id_env(environments: dict[str, EnvironmentConfig]) -> EnvironmentConfig:
    return environments["id"]


# Representative parameters for methods that need them (any grid point is valid).
DEFAULT_MODEL_PARAMS = {
    "dual_fixed": {"c": 0.25},
    "dual_surprise": {"c0": 0.25, "b": 2},
    "dual_evidence": {"h": 2.5, "a": 4},
    "dual_threshold": {"h": 2},
    "table_threshold": {"h": 2},
    "sediment_mean_write_matched": {"mean_g": 0.3},
}
MODEL_SEED = 11


def make_model(method_id: str, env: EnvironmentConfig, **overrides):
    """Build a method with default test parameters; learned methods use MODEL_SEED."""
    spec = MODEL_ROSTER[method_id]
    kwargs = {"params": DEFAULT_MODEL_PARAMS.get(method_id)}
    if spec.learned or method_id == "sediment_shuffle_evidence":
        kwargs["seed"] = MODEL_SEED
    kwargs.update(overrides)
    return build_model_for_env(method_id, env, **kwargs)


@pytest.fixture(scope="session")
def model_factory():
    return make_model


@pytest.fixture(scope="session")
def orth_env(environments: dict[str, EnvironmentConfig]) -> EnvironmentConfig:
    return environments["id_orthogonal"]
