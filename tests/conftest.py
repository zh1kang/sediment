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
# split (``confirm_test``, ``confirm_ood_*``, ``diagnostic_confirm``, ``v2_confirm_*``)
# from them: such a seed would build a registered confirmatory stream (amendment 1.1.0,
# section 7.2). No test derives any protocol 2.0.0 (``v2_``) stream from them either
# (amendment 2.0.0, section 4.2).
REAL_MASTER_SEEDS = frozenset(
    yaml.safe_load(path.read_text())["master_seed"] for path in CONFIG_DIR.glob("*.yaml") if path.name != "environments.yaml"
)
# Master seed of test fixtures that use protected split names.
FIXTURE_MASTER_SEED = 7100003
assert FIXTURE_MASTER_SEED not in REAL_MASTER_SEEDS


def write_tiny_protocol2_config(root: Path, **overrides) -> Path:
    """A valid 2.0.0 configuration with five small environments and the fixture seed."""
    law = {"V": 8, "p_perm": 0.04, "p_temp": 0.12, "duration_min": 1, "duration_max": 8, "p_query": 0.5,
           "visitation": "uniform", "key_mode": "random_unit", "eval_horizons": [256]}
    envs = {"tiny": (8, 16), "tiny_k4_d16": (4, 16), "tiny_k16_d16": (16, 16), "tiny_k32_d16": (32, 16), "tiny_k8_d8": (8, 8)}
    root.mkdir(parents=True, exist_ok=True)
    (root / "environments.yaml").write_text(yaml.safe_dump(
        {"schema_version": "1.0.0", "environments": {n: {"K": K, "d_k": d, **law} for n, (K, d) in envs.items()}}))
    cfg = {
        "schema_version": "1.0.0", "name": "tiny2", "protocol_version": "2.0.0", "amendment": "amendments/2.0.0.md",
        "master_seed": FIXTURE_MASTER_SEED, "horizon": 256, "natural_environment": "tiny",
        "load_environments": ["tiny_k4_d16", "tiny_k16_d16", "tiny_k32_d16", "tiny_k8_d8"],
        "orthogonal_environments": ["tiny", "tiny_k16_d16", "tiny_k8_d8"], "h1_primary": "tiny_k16_d16",
        "h1_replication": "tiny_k8_d8",
        "streams": {"checkpoint_validation": 2, "rule_validation": 2, "rule_validation_h1": 3, "test": 2, "test_h1": 3,
                    "targeted_cases": 2},
        "training": {"seeds": [1, 2], "batch_size": 2, "lr": 3.0e-3, "betas": [0.9, 0.999], "eps": 1.0e-8,
                     "weight_decay": 1.0e-4, "grad_clip": 1.0, "checkpoint_checks": 2},
        "recipes": {"burnin_steps": {"steps": 4, "seg_len": 32, "lengths": [32], "burn_in": 32},
                    "loadmix_steps": {"steps": 4, "seg_len": 32, "lengths": [32], "burn_in": 32, "keys": [4, 8, 16]},
                    "tbptt": {"steps": 4, "seg_len": 32, "lengths": [32, 64], "burn_in": 0}},
        "budget": {"cpu_core_hours_cap": 5.0},
        **overrides,
    }
    path = root / "tiny2.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


class ConfirmatoryStreamAccess(AssertionError):
    """A test derived a protected-split seed from a registered master seed."""


def _guarded_seed_preimage(original):
    def guarded(master_seed, split, *args, **kwargs):
        if master_seed in REAL_MASTER_SEEDS and isinstance(split, str) and (
                is_protected_split(split) or split.startswith(rng.PROTOCOL2_PREFIX)):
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
    "dual_challenger_rule": {"h": 8.5},
    "dual_soft_challenger": {"h": 8.5, "c": 0.5, "b": 0.03},
    "table_refute": {"h": 9},
    "sediment_mean_write_matched": {"mean_g": 0.3},
    "sediment_twopath_fixmix": {"mix": 0.5},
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
