from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from sediment import rng
from sediment.config import EnvironmentConfig, ExperimentConfig, load_environments, load_experiment_config
from sediment.evaluate import is_protected_split
from sediment.models import MODEL_ROSTER, build_model_for_env

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

# Master seeds of the registered configurations. No test derives a seed of a protected
# split (``confirm_test``, ``confirm_ood_*``, ``diagnostic_confirm``) from them: such
# a seed would build a registered confirmatory stream (amendment 1.1.0, section 7.2).
REAL_MASTER_SEEDS = frozenset(
    yaml.safe_load(path.read_text())["master_seed"] for path in CONFIG_DIR.glob("*.yaml") if path.name != "environments.yaml"
)
# Master seed of test fixtures that use protected split names.
FIXTURE_MASTER_SEED = 7100003
assert FIXTURE_MASTER_SEED not in REAL_MASTER_SEEDS


class ConfirmatoryStreamAccess(AssertionError):
    """A test derived a protected-split seed from a registered master seed."""


def _guarded_seed_preimage(original):
    def guarded(master_seed, split, *args, **kwargs):
        if master_seed in REAL_MASTER_SEEDS and isinstance(split, str) and is_protected_split(split):
            raise ConfirmatoryStreamAccess(f"a test derived a {split!r} seed from the registered master seed {master_seed}; "
                                           f"use FIXTURE_MASTER_SEED ({FIXTURE_MASTER_SEED})")
        return original(master_seed, split, *args, **kwargs)

    return guarded


@pytest.fixture(scope="session", autouse=True)
def _no_confirmatory_streams_from_registered_master_seeds():
    """Every seed derivation (episodes, suites, manifests) goes through
    ``rng.seed_preimage``; the guard refuses protected splits with a registered seed."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(rng, "seed_preimage", _guarded_seed_preimage(rng.seed_preimage))
        yield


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
    "dual_novelty": {"g_hi": 0.35, "g_lo": 0.03},
    "dual_twopath_rule": {"h": 9},
    "table_refute": {"h": 9},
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
