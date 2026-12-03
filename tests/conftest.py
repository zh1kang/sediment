from __future__ import annotations

from pathlib import Path

import pytest

from sediment.config import EnvironmentConfig, ExperimentConfig, load_environments, load_experiment_config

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
