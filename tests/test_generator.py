"""Generator, codebook, configuration, and diagnostic-suite invariants (Phase 1)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from sediment.config import (
    ConfigError,
    EnvironmentConfig,
    canonical_json,
    experiment_config_from_dict,
    load_environments,
    load_experiment_config,
)
from sediment.data.events import EventKind, TransitionKind, collate_episodes, wide_codebook
from sediment.data.generator import (
    ORTHOGONALITY_TOL,
    clustered_codebook,
    generate_episode,
    generate_train_batch,
    orthogonal_qr_codebook,
    public_stream_hash,
    random_unit_codebook,
    target_stream_hash,
    zipf_key_probabilities,
)
from sediment.data.manifests import (
    ManifestError,
    build_manifest,
    check_collisions,
    load_manifest,
    validate_split_name,
    verify_manifest,
    write_manifest,
)
from sediment.data.schedules import (
    IDLE_GAP_LENGTHS,
    PAIRED_PREFIX_M,
    TARGETED_BURSTS,
    TARGETED_DISTRACTOR_COUNTS,
    TARGETED_PROBES,
    generate_idle_gap_suite,
    generate_orthogonal_suite,
    generate_paired_prefix_suite,
    generate_targeted_suite,
    idle_gap_episode,
)
from sediment.protocol2.config import load_protocol2_config
from sediment.rng import (
    EPISODE_SUBSTREAMS,
    STATISTICS_SEED,
    derive_seed,
    derive_seed_bytes,
    numpy_generator,
    torch_generator,
    train_episode_index,
    train_split_name,
)

from conftest import FIXTURE_MASTER_SEED, REAL_MASTER_SEEDS, ConfirmatoryStreamAccess

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

OBS = int(EventKind.OBSERVE)
QC = int(EventKind.QUERY_CURRENT)
QS = int(EventKind.QUERY_STABLE)
T_INITIAL = int(TransitionKind.INITIAL)
T_NORMAL = int(TransitionKind.NORMAL)
T_TEMP_START = int(TransitionKind.TEMP_START)
T_TEMP_CONTINUE = int(TransitionKind.TEMP_CONTINUE)
T_TEMP_END = int(TransitionKind.TEMP_END)
T_PERMANENT = int(TransitionKind.PERMANENT)
T_NONE = int(TransitionKind.NONE)

SEED = 1234
SPLIT = "diagnostic_dev"


def _gen(env: EnvironmentConfig, horizon: int, index: int | str = 0, split: str = SPLIT):
    return generate_episode(env, horizon, master_seed=SEED, split=split, episode_index=index)


def _all_arrays(ep) -> dict[str, np.ndarray]:
    out = {"kind": ep.kind, "key_id": ep.key_id, "value": ep.value}
    out.update({k: ep.private[k] for k in ep.private})
    return out


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_environment_table_matches_plan(environments):
    expected = {
        # name: (K, V, d_k, p_perm, p_temp, Dmin, Dmax, p_query, visitation, key_mode, horizons)
        "smoke": (8, 8, 16, 0.04, 0.12, 1, 8, 0.5, "uniform", "random_unit", (64, 128)),
        "id": (32, 16, 64, 0.04, 0.12, 1, 8, 0.5, "uniform", "random_unit", (512, 1024, 4096, 16384)),
        "id_orthogonal": (32, 16, 64, 0.04, 0.12, 1, 8, 0.5, "uniform", "orthogonal_qr", (512, 4096, 16384)),
        "long_bursts": (32, 16, 64, 0.04, 0.12, 4, 16, 0.5, "uniform", "random_unit", (4096, 16384)),
        "high_drift": (32, 16, 64, 0.10, 0.20, 1, 8, 0.5, "uniform", "random_unit", (4096, 16384)),
        "low_drift": (32, 16, 64, 0.01, 0.04, 1, 8, 0.5, "uniform", "random_unit", (4096, 16384)),
        "sparse_visitation": (64, 16, 64, 0.04, 0.12, 1, 8, 0.5, "uniform", "random_unit", (4096, 16384)),
        "capacity_pressure": (128, 16, 64, 0.04, 0.12, 1, 8, 0.5, "uniform", "random_unit", (4096, 16384)),
        "skewed_visitation": (32, 16, 64, 0.04, 0.12, 1, 8, 0.5, "zipf_1.2", "random_unit", (4096, 16384)),
    }
    # Development load-sweep environments of protocol 2.0.0: ID law, keys per dimension
    # K / d_k in {0.25, 0.5, 1, 2} at d_k in {64, 128}. No registered configuration uses them.
    for d in (64, 128):
        for K in (d // 4, d // 2, d, 2 * d):
            expected[f"dev_load_k{K}_d{d}"] = (K, 16, d, 0.04, 0.12, 1, 8, 0.5, "uniform", "random_unit", (16384,))
            # The same load sweep under the protocol 2.0.0 names (configs/confirm2.yaml).
            expected[f"load_k{K}_d{d}"] = (K, 16, d, 0.04, 0.12, 1, 8, 0.5, "uniform", "random_unit", (16384,))
    assert set(environments) == set(expected)
    for name, row in expected.items():
        e = environments[name]
        got = (e.K, e.V, e.d_k, e.p_perm, e.p_temp, e.duration_min, e.duration_max, e.p_query, e.visitation, e.key_mode, e.eval_horizons)
        assert got == row, name
    assert environments["skewed_visitation"].zipf_exponent == 1.2
    assert environments["id"].zipf_exponent is None


AMENDED_VAL_STEPS = tuple(range(256, 4097, 256))  # amendment 1.1.0, section 3


@pytest.mark.parametrize(
    "name, K, V, d_k, batch, lengths, steps, seg, seeds, val, val_long, evals, val_steps, caps",
    [
        ("smoke", 8, 8, 16, 4, (64,), 4, 64, (11,), (4, 64), (2, 256), (4, (64, 128)), (4,), (0.25, 0.5)),
        (
            "pilot", 32, 16, 64, 16, (256, 512), 4096, 128, (11, 23), (32, 512), (8, 16384),
            (24, (512, 4096, 16384)), AMENDED_VAL_STEPS, (3.0, 12.0),
        ),
        (
            "confirm", 32, 16, 64, 16, (256, 512), 4096, 128, (11, 23, 37, 41, 53), (64, 512), (16, 16384),
            (64, (512, 1024, 4096, 16384)), AMENDED_VAL_STEPS, (12.0, 48.0),
        ),
    ],
)
def test_experiment_configs_match_plan(name, K, V, d_k, batch, lengths, steps, seg, seeds, val, val_long, evals, val_steps, caps):
    c = load_experiment_config(CONFIG_DIR / f"{name}.yaml")
    assert (c.protocol_version, c.amendment) == ("1.1.0", "amendments/1.1.0.md")
    env = c.main_environment
    assert (env.K, env.V, env.d_k) == (K, V, d_k)
    tr = c.training
    assert (tr.batch_size, tr.train_lengths, tr.max_optimizer_steps, tr.seg_len, tr.seeds) == (batch, lengths, steps, seg, seeds)
    assert tr.val_eval_steps == val_steps
    assert (tr.lr, tr.betas, tr.eps, tr.weight_decay, tr.grad_clip) == (3e-3, (0.9, 0.999), 1e-8, 1e-4, 1.0)
    ev = c.evaluation
    assert (ev.validation_episodes, ev.validation_length) == val
    assert (ev.validation_long_episodes, ev.validation_long_length) == val_long
    assert (ev.episodes, ev.horizons) == evals
    assert (c.budget.gpu_hours_cap, c.budget.cpu_core_hours_cap) == caps
    if name != "smoke":
        assert ev.diagnostic_environment == "id"
        assert (ev.paired_prefix_cases, ev.targeted_cases, ev.idle_gap_cases) == (128, 128, 64)
        assert ev.ood_horizons == (4096, 16384)
        assert ev.orthogonal_environment == "id_orthogonal"
    assert {"pilot": "pilot_eval", "confirm": "confirm_test", "smoke": "pilot_eval"}[name] == ev.split


def test_config_hash_is_canonical_and_sensitive(smoke_config):
    again = load_experiment_config(CONFIG_DIR / "smoke.yaml")
    assert again.config_hash() == smoke_config.config_hash()
    expected = hashlib.sha256(canonical_json(smoke_config.to_dict()).encode()).hexdigest()
    assert smoke_config.config_hash() == expected
    assert json.loads(canonical_json(smoke_config.to_dict())) == smoke_config.to_dict()
    changed = dataclasses.replace(smoke_config, master_seed=smoke_config.master_seed + 1)
    assert changed.config_hash() != smoke_config.config_hash()
    env = dataclasses.replace(smoke_config.main_environment, p_query=0.25)
    changed_env = dataclasses.replace(smoke_config, environments=(env,))
    assert changed_env.config_hash() != smoke_config.config_hash()


def _raw(name: str) -> dict:
    with (CONFIG_DIR / f"{name}.yaml").open() as fh:
        return yaml.safe_load(fh)


def test_invalid_experiment_configs_rejected(environments):
    raw = _raw("pilot")
    experiment_config_from_dict(raw, environments)  # baseline is valid

    missing_top = {k: v for k, v in raw.items() if k != "master_seed"}
    with pytest.raises(ConfigError, match="missing"):
        experiment_config_from_dict(missing_top, environments)

    missing_nested = json.loads(json.dumps(raw))
    del missing_nested["training"]["seg_len"]
    with pytest.raises(ConfigError, match="missing"):
        experiment_config_from_dict(missing_nested, environments)

    unknown = json.loads(json.dumps(raw))
    unknown["evaluation"]["episode"] = 3
    with pytest.raises(ConfigError, match="unknown"):
        experiment_config_from_dict(unknown, environments)

    short = json.loads(json.dumps(raw))
    short["training"]["train_lengths"] = [64, 512]  # 64 <= 2*32 + 1
    with pytest.raises(ConfigError, match="2\\*K"):
        experiment_config_from_dict(short, environments)

    bad_type = json.loads(json.dumps(raw))
    bad_type["training"]["batch_size"] = True
    with pytest.raises(ConfigError, match="expected int"):
        experiment_config_from_dict(bad_type, environments)

    bad_env = json.loads(json.dumps(raw))
    bad_env["environment"] = "nonexistent"
    with pytest.raises(ConfigError, match="unknown environment"):
        experiment_config_from_dict(bad_env, environments)

    bad_steps = json.loads(json.dumps(raw))
    bad_steps["training"]["val_eval_steps"] = [32, 64]
    with pytest.raises(ConfigError, match="max_optimizer_steps"):
        experiment_config_from_dict(bad_steps, environments)

    bad_split = json.loads(json.dumps(raw))
    bad_split["evaluation"]["diagnostic_split"] = "diagnostic_confirm"
    with pytest.raises(ConfigError, match="diagnostic_split"):
        experiment_config_from_dict(bad_split, environments)


def _env(**overrides) -> EnvironmentConfig:
    base = dict(
        name="t", K=32, V=16, d_k=64, p_perm=0.04, p_temp=0.12, duration_min=1, duration_max=8,
        p_query=0.5, visitation="uniform", key_mode="random_unit", eval_horizons=(512,),
    )
    base.update(overrides)
    return EnvironmentConfig(**base)


def test_invalid_environment_configs_rejected(tmp_path: Path):
    with pytest.raises(ConfigError, match="orthogonal_qr"):
        _env(K=65, key_mode="orthogonal_qr", eval_horizons=(4096,))
    with pytest.raises(ConfigError, match="p_perm \\+ p_temp"):
        _env(p_perm=0.5, p_temp=0.5)
    with pytest.raises(ConfigError, match="p_perm \\+ p_temp"):
        _env(p_perm=0.6, p_temp=0.7)
    with pytest.raises(ConfigError, match="probability"):
        _env(p_query=1.5)
    with pytest.raises(ConfigError, match="duration_max"):
        _env(duration_min=5, duration_max=4)
    with pytest.raises(ConfigError, match="2\\*K"):
        _env(eval_horizons=(65,))
    with pytest.raises(ConfigError, match="visitation"):
        _env(visitation="zipf")
    with pytest.raises(ConfigError, match="key_mode"):
        _env(key_mode="gaussian")
    with pytest.raises(ConfigError, match="clustered"):
        _env(key_mode="clustered")
    with pytest.raises(ConfigError, match="only valid"):
        _env(cluster_corr=0.5, num_clusters=2)

    env = _env()
    for bad in (64, 65):  # 2*K = 64, 2*K + 1 = 65
        with pytest.raises(ConfigError, match="2\\*K"):
            generate_episode(env, bad, master_seed=SEED, split=SPLIT, episode_index=0)
    assert generate_episode(env, 66, master_seed=SEED, split=SPLIT, episode_index=0).length == 66

    # Missing field in an environments file.
    data = {"schema_version": "1.0.0", "environments": {"x": {k: v for k, v in dataclasses.asdict(_env()).items() if k not in ("name", "p_temp")}}}
    data["environments"]["x"]["eval_horizons"] = [512]
    path = tmp_path / "environments.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ConfigError, match="missing required field"):
        load_environments(path)


def test_random_unit_allows_k_greater_than_d_k():
    env = _env(K=128, d_k=64, eval_horizons=(4096,))
    ep = generate_episode(env, 1024, master_seed=SEED, split=SPLIT, episode_index=0)
    assert ep.codebook.shape == (128, 64)
    assert np.max(np.abs(np.linalg.norm(ep.codebook.astype(np.float64), axis=1) - 1)) < 1e-6


# ---------------------------------------------------------------------------
# RNG
# ---------------------------------------------------------------------------


def test_seed_derivation_is_blake2b_and_field_sensitive():
    digest = hashlib.blake2b(b"7|validation|id|3|codebook", digest_size=16).digest()
    assert derive_seed_bytes(7, "validation", "id", 3, "codebook") == digest
    assert derive_seed(7, "validation", "id", 3, "codebook") == int.from_bytes(digest, "little")
    base = (7, "validation", "id", 3, "codebook")
    variants = [
        (8, "validation", "id", 3, "codebook"),
        (7, "pilot_eval", "id", 3, "codebook"),
        (7, "validation", "high_drift", 3, "codebook"),
        (7, "validation", "id", 4, "codebook"),
        (7, "validation", "id", 3, "transition"),
    ]
    seeds = {derive_seed(*base)} | {derive_seed(*v) for v in variants}
    assert len(seeds) == 6
    assert len({derive_seed(7, "validation", "id", 0, c) for c in EPISODE_SUBSTREAMS}) == len(EPISODE_SUBSTREAMS)
    with pytest.raises(ValueError):
        derive_seed(7, "a|b", "id", 0, "codebook")
    with pytest.raises(ValueError):
        derive_seed(7, "validation", "id", 0, "not_a_component")
    with pytest.raises(ValueError):
        derive_seed(-1, "validation", "id", 0, "codebook")
    assert STATISTICS_SEED == 20260101


def test_numpy_and_torch_generators_are_reproducible():
    a = numpy_generator(1, "validation", "id", 0, "query").random(8)
    b = numpy_generator(1, "validation", "id", 0, "query").random(8)
    c = numpy_generator(1, "validation", "id", 1, "query").random(8)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    ta = torch.rand(8, generator=torch_generator(1, "validation", "id", 0, "query"))
    tb = torch.rand(8, generator=torch_generator(1, "validation", "id", 0, "query"))
    assert torch.equal(ta, tb)


def test_training_episode_indices_are_collision_free(id_env):
    assert train_split_name(11) == "train_seed_11"
    assert train_episode_index(12, 3) == "12:3"
    # "1:23" and "12:3" stay distinct (no ambiguous concatenation).
    assert train_episode_index(1, 23) != train_episode_index(12, 3)
    seeds = set()
    for b in range(40):
        for s in range(16):
            seeds.add(derive_seed(SEED, train_split_name(11), "id", train_episode_index(b, s), "codebook"))
    assert len(seeds) == 40 * 16
    a = generate_train_batch(id_env, master_seed=SEED, train_seed=11, batch_idx=2, batch_size=3, lengths=(256, 512))
    b = generate_train_batch(id_env, master_seed=SEED, train_seed=11, batch_idx=2, batch_size=3, lengths=(256, 512))
    assert [public_stream_hash(x) for x in a] == [public_stream_hash(x) for x in b]
    assert len({x.length for x in a}) == 1 and a[0].length in (256, 512)
    lengths = {
        generate_train_batch(id_env, master_seed=SEED, train_seed=11, batch_idx=i, batch_size=1, lengths=(256, 512))[0].length
        for i in range(16)
    }
    assert lengths == {256, 512}


# ---------------------------------------------------------------------------
# Natural-stream generator
# ---------------------------------------------------------------------------


def test_warmup_observes_every_key_twice_before_first_query(environments):
    for name in ("smoke", "id", "capacity_pressure", "skewed_visitation"):
        env = environments[name]
        ep = _gen(env, max(env.eval_horizons[0], 2 * env.K + 2))
        K = env.K
        assert np.all(ep.kind[: 2 * K] == OBS)
        assert np.all(ep.private["transition"][: 2 * K] == T_INITIAL)
        assert sorted(ep.key_id[:K]) == list(range(K))
        assert sorted(ep.key_id[K : 2 * K]) == list(range(K))
        assert not np.array_equal(ep.key_id[:K], ep.key_id[K : 2 * K])  # independent shuffles
        assert np.all(ep.value[: 2 * K] == ep.private["stable_value"][: 2 * K])
        queries = np.flatnonzero(ep.kind != OBS)
        assert queries.size > 0 and queries[0] >= 2 * K
        assert not np.any(ep.private["transition"][2 * K :] == T_INITIAL)


def test_initial_values_and_events_independent_of_codebook(id_env):
    orth = dataclasses.replace(id_env, key_mode="orthogonal_qr")
    a, b = _gen(id_env, 2048), _gen(orth, 2048)
    assert not np.array_equal(a.codebook, b.codebook)
    for name, arr in _all_arrays(a).items():
        assert np.array_equal(arr, _all_arrays(b)[name]), name


def test_episode_length_exact_and_reproducible(id_env):
    for horizon in (66, 67, 100, 513, 1000):
        assert _gen(id_env, horizon).length == horizon
    a, b = _gen(id_env, 1024, 5), _gen(id_env, 1024, 5)
    assert public_stream_hash(a) == public_stream_hash(b)
    assert target_stream_hash(a) == target_stream_hash(b)
    c = _gen(id_env, 1024, 6)
    assert public_stream_hash(a) != public_stream_hash(c)


@pytest.mark.parametrize("env_name", ["id", "skewed_visitation", "long_bursts", "capacity_pressure"])
def test_prefix_consistency(environments, env_name):
    env = environments[env_name]
    long = _gen(env, 16384, 3)
    for short_len in (300, 512, 4096):
        short = _gen(env, short_len, 3)
        assert np.array_equal(short.codebook, long.codebook)
        assert np.array_equal(short.codebook_wide, long.codebook_wide)
        for name, arr in _all_arrays(short).items():
            assert np.array_equal(arr, _all_arrays(long)[name][:short_len]), name
        assert public_stream_hash(short) == public_stream_hash(long.prefix(short_len))
        assert target_stream_hash(short) == target_stream_hash(long.prefix(short_len))


def _replay_check(ep, env: EnvironmentConfig) -> None:
    """Independent re-derivation of every private field from FINAL_PLAN.md 4.1-4.2."""
    K = env.K
    p = ep.private
    stable = [-1] * K
    current = [-1] * K
    temp = [False] * K
    remaining = [0] * K
    phase = [0] * K
    obs = [0] * K
    last = [-1] * K
    perm_age = [-1] * K
    interv = [False] * K
    rev = [-1] * K
    for t in range(ep.length):
        i = int(ep.key_id[t])
        kind = int(ep.kind[t])
        tr = int(p["transition"][t])
        esl = t - last[i] - 1 if last[i] >= 0 else -1
        if kind == OBS:
            y = int(ep.value[t])
            if tr == T_INITIAL:
                assert t < 2 * K
                if stable[i] == -1:
                    stable[i] = current[i] = y
                assert y == stable[i]
            elif tr == T_NORMAL:
                assert not temp[i] and y == stable[i]
                if rev[i] >= 0:
                    rev[i] += 1
            elif tr == T_PERMANENT:
                assert not temp[i] and y != stable[i]
                stable[i] = y
                phase[i] += 1
                perm_age[i] = 1
                interv[i] = False
                rev[i] = -1
            elif tr == T_TEMP_START:
                assert not temp[i] and y != stable[i]
                temp[i] = True
                remaining[i] = int(p["remaining_temp"][t])
                assert env.duration_min - 1 <= remaining[i] <= env.duration_max - 1
                rev[i] = -1
                if perm_age[i] >= 1:
                    interv[i] = True
            elif tr == T_TEMP_CONTINUE:
                assert temp[i] and remaining[i] > 0 and y == current[i]
                remaining[i] -= 1
            elif tr == T_TEMP_END:
                assert temp[i] and remaining[i] == 0 and y == stable[i]
                temp[i] = False
                rev[i] = 0
            else:
                raise AssertionError(f"bad transition {tr}")
            current[i] = y
            obs[i] += 1
            if tr != T_PERMANENT and perm_age[i] >= 1:
                perm_age[i] += 1
            last[i] = t
            assert int(p["target"][t]) == -1
        else:
            assert kind in (QC, QS) and tr == T_NONE and int(ep.value[t]) == -1
            assert int(p["target"][t]) == (current[i] if kind == QC else stable[i])
        expected = {
            "stable_value": stable[i], "current_value": current[i], "in_temp_mode": temp[i],
            "remaining_temp": remaining[i], "phase_id": phase[i], "local_observation_count": obs[i],
            "events_since_last_obs": esl, "perm_change_obs_age": perm_age[i],
            "intervening_temp_since_perm": interv[i], "reversion_obs_age": rev[i],
        }
        for name, value in expected.items():
            assert p[name][t] == value, (t, name, p[name][t], value)


@pytest.mark.parametrize("env_name", ["smoke", "id", "high_drift", "long_bursts"])
def test_private_metadata_matches_independent_replay(environments, env_name):
    env = environments[env_name]
    for idx in range(2):
        _replay_check(_gen(env, 4096, idx), env)


def test_immediate_query_has_zero_event_age(id_env):
    ep = _gen(id_env, 4096)
    p = ep.private
    found = 0
    for t in range(1, ep.length):
        if ep.kind[t] != OBS and ep.kind[t - 1] == OBS and ep.key_id[t] == ep.key_id[t - 1]:
            assert p["events_since_last_obs"][t] == 0
            found += 1
    assert found > 100


def test_temporary_duration_exact_with_interleaving(environments):
    for env_name in ("id", "long_bursts"):
        env = environments[env_name]
        durations = set()
        interleaved = bursts = 0
        for idx in range(2):
            ep = _gen(env, 16384, idx)
            obs = np.flatnonzero(ep.kind == OBS)
            tr = ep.private["transition"]
            for t in obs[tr[obs] == T_TEMP_START]:
                i = ep.key_id[t]
                D = int(ep.private["remaining_temp"][t]) + 1
                later = [u for u in obs[obs > t] if ep.key_id[u] == i][:D]
                if len(later) < D:
                    continue  # stream ended before reversion
                durations.add(D)
                assert all(tr[u] == T_TEMP_CONTINUE and ep.value[u] == ep.value[t] for u in later[: D - 1])
                assert all(ep.private["stable_value"][u] == ep.private["stable_value"][t] for u in later)
                end = later[D - 1]
                assert tr[end] == T_TEMP_END and ep.value[end] == ep.private["stable_value"][t]
                assert ep.private["reversion_obs_age"][end] == 0
                # Unrelated observations between burst emissions did not consume D.
                interleaved += int(np.any((ep.kind[t + 1 : end] == OBS) & (ep.key_id[t + 1 : end] != i)))
                bursts += 1
        assert durations == set(range(env.duration_min, env.duration_max + 1)), env_name
        assert bursts > 100 and interleaved / bursts > 0.9


def test_permanent_change_persists(id_env):
    ep = _gen(id_env, 16384, 1)
    obs = np.flatnonzero(ep.kind == OBS)
    tr = ep.private["transition"]
    perms = obs[tr[obs] == T_PERMANENT]
    assert perms.size > 50
    for t in perms:
        i, v = ep.key_id[t], ep.value[t]
        assert ep.private["stable_value"][t] == v == ep.private["current_value"][t]
        rows = np.flatnonzero((ep.key_id == i) & (np.arange(ep.length) > t))
        for u in rows:
            if ep.kind[u] == OBS and tr[u] == T_PERMANENT:
                break
            assert ep.private["stable_value"][u] == v
            if ep.kind[u] == OBS and tr[u] == T_NORMAL:
                assert ep.value[u] == v


def test_transition_and_query_frequencies(id_env):
    counts = {k: 0 for k in ("normal", "perm", "temp", "same", "q", "qc", "obs")}
    for idx in range(4):
        ep = _gen(id_env, 16384, idx)
        tr = ep.private["transition"]
        counts["normal"] += int(np.sum(tr == T_NORMAL))
        counts["perm"] += int(np.sum(tr == T_PERMANENT))
        counts["temp"] += int(np.sum(tr == T_TEMP_START))
        q = np.flatnonzero(ep.kind != OBS)
        counts["q"] += q.size
        counts["qc"] += int(np.sum(ep.kind == QC))
        counts["same"] += int(np.sum(ep.key_id[q] == ep.key_id[q - 1]))
        counts["obs"] += int(np.sum(ep.kind == OBS)) - 2 * id_env.K
    decisions = counts["normal"] + counts["perm"] + counts["temp"]
    assert abs(counts["perm"] / decisions - 0.04) < 0.01
    assert abs(counts["temp"] / decisions - 0.12) < 0.015
    assert abs(counts["qc"] / counts["q"] - 0.5) < 0.02
    assert abs(counts["same"] / counts["q"] - (0.5 + 0.5 / id_env.K)) < 0.02
    assert abs(counts["q"] / counts["obs"] - 0.5) < 0.02


def test_skewed_visitation_follows_zipf(environments):
    env = environments["skewed_visitation"]
    rank_sets = []
    for idx in range(2):
        ep = _gen(env, 16384, idx)
        ranks = np.array(ep.metadata["visitation_ranks"])
        rank_sets.append(tuple(ranks))
        assert sorted(ranks) == list(range(1, env.K + 1))
        obs = ep.key_id[2 * env.K :][ep.kind[2 * env.K :] == OBS]
        freq = np.bincount(obs, minlength=env.K) / obs.size
        expected = zipf_key_probabilities(ranks, 1.2)
        assert np.max(np.abs(freq - expected)) < 0.02
        assert int(np.argmax(freq)) == int(np.argmin(ranks))
    assert rank_sets[0] != rank_sets[1]
    uniform = _gen(environments["id"], 16384)
    assert "visitation_ranks" not in uniform.metadata


def test_smoke_fixture_has_both_query_kinds(smoke_config):
    env = smoke_config.main_environment
    ev, tr = smoke_config.evaluation, smoke_config.training
    seed = smoke_config.master_seed
    episodes = [generate_episode(env, ev.validation_length, master_seed=seed, split="validation", episode_index=i) for i in range(ev.validation_episodes)]
    for i in range(ev.episodes):
        long = generate_episode(env, max(ev.horizons), master_seed=seed, split=ev.split, episode_index=i)
        episodes += [long.prefix(h) for h in ev.horizons]
    for train_seed in tr.seeds:
        for b in range(2 * tr.max_optimizer_steps):
            episodes += generate_train_batch(env, master_seed=seed, train_seed=train_seed, batch_idx=b, batch_size=tr.batch_size, lengths=tr.train_lengths)
    assert len(episodes) == 4 + 8 + 32
    for ep in episodes:
        assert np.any(ep.kind == QC) and np.any(ep.kind == QS), ep.episode_id


def test_hashes_cover_public_and_private_fields(id_env):
    ep = _gen(id_env, 512)
    pub, tgt = public_stream_hash(ep), target_stream_hash(ep)
    value = ep.value.copy()
    obs_t = int(np.flatnonzero(ep.kind == OBS)[-1])
    value[obs_t] = (value[obs_t] + 1) % id_env.V
    assert public_stream_hash(dataclasses.replace(ep, value=value)) != pub
    private = dict(ep.private)
    phase = private["phase_id"].copy()
    phase[-1] += 1
    private["phase_id"] = phase
    mutated = dataclasses.replace(ep, private=private)
    assert target_stream_hash(mutated) != tgt
    assert public_stream_hash(mutated) == pub
    cb = ep.codebook.copy()
    cb[0, 0] = np.nextafter(cb[0, 0], np.float32(2))
    assert public_stream_hash(dataclasses.replace(ep, codebook=cb)) != pub


# ---------------------------------------------------------------------------
# Codebooks
# ---------------------------------------------------------------------------


def test_random_unit_codebook_norms():
    for K, d in ((32, 64), (128, 64), (8, 16)):
        C = random_unit_codebook(np.random.default_rng(0), K, d)
        assert C.dtype == np.float32 and C.shape == (K, d)
        assert np.max(np.abs(np.linalg.norm(C.astype(np.float64), axis=1) - 1)) < 1e-6


def test_orthogonal_codebook_orthonormal_with_sign_convention():
    for K, d in ((32, 64), (64, 64), (8, 16)):
        C = orthogonal_qr_codebook(np.random.default_rng(K), K, d)
        C64 = C.astype(np.float64)
        assert C.dtype == np.float32 and C.shape == (K, d)
        assert np.max(np.abs(C64 @ C64.T - np.eye(K))) < ORTHOGONALITY_TOL
        assert np.max(np.abs(np.linalg.norm(C64, axis=1) - 1)) < 1e-6
        A = np.random.default_rng(K).standard_normal((d, K))
        R = C64 @ A  # Q^T A with the sign convention applied
        assert np.all(np.diag(R) >= 0)
        assert np.max(np.abs(np.tril(R, -1))) < 1e-5
        assert np.array_equal(C, orthogonal_qr_codebook(np.random.default_rng(K), K, d))
    with pytest.raises(ValueError):
        orthogonal_qr_codebook(np.random.default_rng(0), 65, 64)


def test_clustered_codebook_correlation():
    rho = 0.6
    C = clustered_codebook(np.random.default_rng(0), 64, 1024, rho, 4).astype(np.float64)
    assert np.max(np.abs(np.linalg.norm(C, axis=1) - 1)) < 1e-6
    G = C @ C.T
    groups = np.arange(64) % 4
    same = (groups[:, None] == groups[None, :]) & ~np.eye(64, dtype=bool)
    assert abs(G[same].mean() - rho) < 0.03
    assert abs(G[~same & ~np.eye(64, dtype=bool)].mean()) < 0.03
    env = _env(key_mode="clustered", cluster_corr=rho, num_clusters=4)
    assert _gen(env, 128).codebook.shape == (32, 64)


def test_wide_codebook_is_independent_and_unit_norm(environments):
    for env_name in ("id", "id_orthogonal"):
        ep = _gen(environments[env_name], 128)
        assert not np.allclose(ep.codebook, ep.codebook_wide)
        W = wide_codebook(ep.codebook, ep.codebook_wide).astype(np.float64)
        assert W.shape == (32, 128)
        assert np.max(np.abs(np.linalg.norm(W, axis=1) - 1)) < 1e-6
        if env_name == "id_orthogonal":
            assert np.max(np.abs(W @ W.T - np.eye(32))) < ORTHOGONALITY_TOL


def test_orthogonal_suite(environments):
    env = environments["id_orthogonal"]
    eps = generate_orthogonal_suite(env, master_seed=SEED, split="diagnostic_pilot", num_episodes=2, horizon=512)
    assert [e.episode_index for e in eps] == ["orthogonal/0", "orthogonal/1"]
    for ep in eps:
        C = ep.codebook.astype(np.float64)
        assert np.max(np.abs(C @ C.T - np.eye(32))) < ORTHOGONALITY_TOL
    with pytest.raises(ValueError):
        generate_orthogonal_suite(environments["id"], master_seed=SEED, split="diagnostic_pilot", num_episodes=1, horizon=512)


# ---------------------------------------------------------------------------
# Diagnostic suites
# ---------------------------------------------------------------------------


def _designated_obs(ep, k):
    return np.flatnonzero((ep.kind == OBS) & (ep.key_id == k))


def test_paired_prefix_suite(id_env):
    cases = generate_paired_prefix_suite(id_env, master_seed=SEED, split="diagnostic_pilot", num_cases=3)
    assert len(cases) == 3 * len(PAIRED_PREFIX_M)
    K = id_env.K
    for case in cases:
        m, k = case.m, case.designated_key
        P, T = case.permanent, case.temporary
        assert case.v_new != case.v_old
        assert P.length == T.length == 2 * K + 4 * 5 + (m + 4) * 6
        div = case.divergence_event_index
        # Public events are bit-identical strictly before divergence and differ at it.
        for arr in ("kind", "key_id", "value"):
            assert np.array_equal(getattr(P, arr)[:div], getattr(T, arr)[:div])
        assert np.array_equal(P.codebook, T.codebook)
        assert P.value[div] == case.v_new and T.value[div] == case.v_old
        assert np.array_equal(P.kind, T.kind) and np.array_equal(P.key_id, T.key_id)
        # Distractors match across branches everywhere (schedule identical).
        not_k = P.key_id != k
        assert np.array_equal(P.value[not_k], T.value[not_k])

        probes = np.array(case.probe_event_indices)
        assert probes.size == m + 4
        assert np.array_equal(np.flatnonzero(P.kind != OBS), probes)
        assert np.all(P.kind[probes] == QS) and np.all(P.key_id[probes] == k)
        assert np.all(P.kind[probes - 1] == OBS) and np.all(P.key_id[probes - 1] == k)
        d_obs = _designated_obs(P, k)[2:]  # skip warm-up
        assert d_obs.size == 4 + m + 4
        assert d_obs[4 + m] == div
        assert d_obs[0] == 2 * K + 4
        assert np.array_equal(np.diff(d_obs), [5] * 4 + [6] * (m + 3))
        assert np.all(P.private["transition"][d_obs[:4]] == T_NORMAL)
        assert np.all(P.value[d_obs[:4]] == case.v_old)

        # Stable targets differ at every probe (pre- and post-divergence).
        assert np.all(P.private["target"][probes] == case.v_new)
        assert np.all(T.private["target"][probes] == case.v_old)
        tt = T.private["transition"][d_obs[4:]]
        assert list(tt) == [T_TEMP_START] + [T_TEMP_CONTINUE] * (m - 1) + [T_TEMP_END] + [T_NORMAL] * 3
        pt = P.private["transition"][d_obs[4:]]
        assert list(pt) == [T_PERMANENT] + [T_NORMAL] * (m + 3)
        assert list(P.value[d_obs[4:]]) == [case.v_new] * (m + 4)
        assert list(T.value[d_obs[4:]]) == [case.v_new] * m + [case.v_old] * 4
    again = generate_paired_prefix_suite(id_env, master_seed=SEED, split="diagnostic_pilot", num_cases=3)
    assert [public_stream_hash(c.temporary) for c in again] == [public_stream_hash(c.temporary) for c in cases]


def test_targeted_suite_schedule_identical_across_branches_and_bursts(id_env):
    cases = generate_targeted_suite(id_env, master_seed=SEED, split="diagnostic_pilot", num_cases=2)
    assert len(cases) == 2 * len(TARGETED_BURSTS) * len(TARGETED_DISTRACTOR_COUNTS)
    K = id_env.K
    schedule: dict[int, tuple] = {}
    for case in cases:
        D, dc, k = case.burst_length, case.distractor_count, case.designated_key
        P, T = case.permanent, case.temporary
        length = 2 * K + 4 * (dc + 1) + TARGETED_PROBES * (dc + 2)
        assert P.length == T.length == length
        probes = np.array(case.probe_event_indices)
        assert probes.size == TARGETED_PROBES
        key = (tuple(probes), tuple(P.kind))
        assert schedule.setdefault(dc, key) == key  # identical across D and cases
        for ep in (P, T):
            assert np.array_equal(np.flatnonzero(ep.kind != OBS), probes)
            assert np.all(ep.kind[probes] == QS) and np.all(ep.key_id[probes] == k)
            assert np.all(ep.key_id[probes - 1] == k) and np.all(ep.kind[probes - 1] == OBS)
        assert np.array_equal(P.key_id, T.key_id) and np.array_equal(P.codebook, T.codebook)
        not_k = P.key_id != k
        assert np.array_equal(P.value[not_k], T.value[not_k])
        assert np.array_equal(P.private["transition"][not_k], T.private["transition"][not_k])

        d_obs = _designated_obs(P, k)[2:]
        assert d_obs.size == 4 + TARGETED_PROBES
        assert np.all(P.value[d_obs[:4]] == case.v_old) and np.all(T.value[d_obs[:4]] == case.v_old)
        post = d_obs[4:]
        assert np.array_equal(post + 1, probes)
        assert list(P.value[post]) == [case.v_new] * TARGETED_PROBES
        assert list(P.private["transition"][post]) == [T_PERMANENT] + [T_NORMAL] * (TARGETED_PROBES - 1)
        assert np.all(P.private["target"][probes] == case.v_new)
        assert list(T.value[post]) == [case.v_new] * D + [case.v_old] * (TARGETED_PROBES - D)
        expected_tr = [T_TEMP_START] + [T_TEMP_CONTINUE] * (D - 1) + [T_TEMP_END] + [T_NORMAL] * (TARGETED_PROBES - D - 1)
        assert list(T.private["transition"][post]) == expected_tr
        assert np.all(T.private["target"][probes] == case.v_old)
        assert list(T.private["in_temp_mode"][probes]) == [True] * D + [False] * (TARGETED_PROBES - D)
        if D == 16:
            assert np.sum(~T.private["in_temp_mode"][probes]) == 16  # recovery probes 17..32


def test_idle_gap_suite(id_env):
    cases = generate_idle_gap_suite(id_env, master_seed=SEED, split="diagnostic_pilot", num_cases=2)
    assert len(cases) == 2 * 2 * 2 * 2
    K = id_env.K
    for case in cases:
        s, k, v0 = case.spec, case.designated_key, case.v0
        full = case.episodes[8192]
        md = full.metadata
        assert v0 == md["v_initial"]
        gs = case.gap_start
        all_pre = slice(0, gs)
        pre = slice(2 * K, gs)
        k_obs_all = np.flatnonzero((full.kind[all_pre] == OBS) & (full.key_id[all_pre] == k))
        k_obs = np.flatnonzero((full.kind[pre] == OBS) & (full.key_id[pre] == k)) + 2 * K
        writes_all = k_obs_all[full.value[k_obs_all] == v0]
        writes_post = k_obs[full.value[k_obs] == v0]
        assert writes_all.size == s.write_count  # exact total stable write count (2 warm-up + W-2)
        assert writes_post.size == s.write_count - 2
        assert np.all(full.private["transition"][writes_post] == T_NORMAL)
        assert np.all(np.diff(writes_post) == 5)
        assert writes_post[0] == 2 * K + 4
        if s.pre_gap_override:
            temps = k_obs[full.value[k_obs] != v0]
            assert temps.size == 4 and np.all(full.value[temps] == md["v_temp"]) and md["v_temp"] != v0
            assert list(full.private["transition"][temps]) == [T_TEMP_START] + [T_TEMP_CONTINUE] * 3
            assert temps[-1] == gs - 1
            assert np.all(np.diff(np.concatenate([[writes_post[-1]], temps])) == 5)
        else:
            assert k_obs.size == s.write_count - 2 and writes_post[-1] == gs - 1
        assert not np.any(full.kind[:gs] != OBS)
        for G, ep in case.episodes.items():
            assert ep.length == gs + G + 1
            gap = slice(gs, gs + G)
            assert np.all(ep.kind[gap] == OBS) and not np.any(ep.key_id[gap] == k)  # zero queries, no k*
            assert ep.kind[-1] == QS and ep.key_id[-1] == k and ep.private["target"][-1] == v0
            assert bool(ep.private["in_temp_mode"][-1]) == s.pre_gap_override
            # Shorter gaps are exact prefixes of the 8192-event gap stream.
            for name, arr in _all_arrays(ep).items():
                assert np.array_equal(arr[:-1], _all_arrays(full)[name][: gs + G]), (G, name)
            assert np.array_equal(ep.codebook, full.codebook)
        if s.key_mode == "orthogonal_qr":
            C = full.codebook.astype(np.float64)
            assert np.max(np.abs(C @ C.T - np.eye(K))) < ORTHOGONALITY_TOL

        multi = idle_gap_episode(id_env, s, master_seed=SEED, split="diagnostic_pilot", probe_gaps=IDLE_GAP_LENGTHS)
        q = np.flatnonzero(multi.kind != OBS)
        assert q.size == len(IDLE_GAP_LENGTHS)
        assert np.all(multi.key_id[q] == k) and np.all(multi.private["target"][q] == v0)
        assert np.array_equal(q - np.arange(q.size), gs + np.array(IDLE_GAP_LENGTHS))
        keep = multi.kind == OBS
        assert np.array_equal(multi.key_id[keep], full.key_id[:-1])
        assert np.array_equal(multi.value[keep], full.value[:-1])


def test_diagnostic_branches_collate_with_identical_inputs_before_divergence(id_env):
    case = generate_targeted_suite(id_env, master_seed=SEED, split="diagnostic_pilot", num_cases=1, burst_lengths=(4,), distractor_counts=(8,))[0]
    batch = collate_episodes([case.permanent, case.temporary]).public_neural
    assert torch.equal(batch.kind[0], batch.kind[1])
    assert torch.equal(batch.key_vector[0], batch.key_vector[1])
    diverge = case.probe_event_indices[4] - 1  # D + 1 = 5th changed observation: TEMP_END
    assert torch.equal(batch.value[0, :diverge], batch.value[1, :diverge])
    assert batch.value[0, diverge] != batch.value[1, diverge]


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------


def test_split_names():
    for ok in ("train_seed_11", "validation", "pilot_eval", "pilot_ood_high_drift", "diagnostic_dev",
               "diagnostic_pilot", "confirm_test", "confirm_ood_long_bursts", "diagnostic_confirm"):
        assert validate_split_name(ok) == ok
    for bad in ("test", "train", "confirm_ood_", "pilot_ood_X"):
        with pytest.raises(ManifestError):
            validate_split_name(bad)


def test_smoke_manifest_build_verify_and_immutability(smoke_config, tmp_path):
    manifest = build_manifest(smoke_config)
    names = [s["name"] for s in manifest["sections"]]
    assert names == ["validation", "validation_long", "test", "diagnostic/paired_prefix", "diagnostic/targeted", "diagnostic/idle_gap"]
    long_section = manifest["sections"][1]
    assert (long_section["split"], long_section["horizon"], len(long_section["episodes"])) == ("validation_long", 256, 2)
    test_section = manifest["sections"][2]
    assert test_section["horizon"] == 128 and set(test_section["episodes"][0]["prefixes"]) == {"64"}
    assert all("public_stream_hash" in r and "target_stream_hash" in r for r in test_section["episodes"])
    path = tmp_path / "manifest.json"
    assert write_manifest(path, manifest) is True
    assert not (tmp_path / "manifest.json.tmp").exists()
    assert write_manifest(path, manifest) is False  # identical rewrite is a no-op
    loaded = load_manifest(path)
    verify_manifest(loaded, smoke_config)

    other = build_manifest(dataclasses.replace(smoke_config, master_seed=smoke_config.master_seed + 1), sections=["validation"])
    with pytest.raises(ManifestError, match="immutable"):
        write_manifest(path, other)

    tampered = json.loads(json.dumps(loaded))
    tampered["sections"][0]["episodes"][0]["target_stream_hash"] = "0" * 64
    with pytest.raises(ManifestError, match="manifest_sha256"):
        verify_manifest(tampered, smoke_config)
    from sediment.data.manifests import _content_hash

    tampered["manifest_sha256"] = _content_hash(tampered)
    with pytest.raises(ManifestError, match="regeneration"):
        verify_manifest(tampered, smoke_config)

    foreign = json.loads(json.dumps(loaded))
    foreign["platform"]["numpy"] = "0.0.0"
    foreign["manifest_sha256"] = _content_hash(foreign)
    with pytest.raises(ManifestError, match="platform"):
        verify_manifest(foreign, smoke_config)

    with pytest.raises(ManifestError, match="config_hash"):
        verify_manifest(loaded, dataclasses.replace(smoke_config, master_seed=1))


def test_manifest_collision_detection(smoke_config):
    manifest = build_manifest(smoke_config, sections=["validation", "test"])
    check_collisions(manifest)
    dup = json.loads(json.dumps(manifest))
    dup["sections"][1]["split"] = "validation"
    dup["sections"][1]["environment"] = dup["sections"][0]["environment"]
    with pytest.raises(ManifestError, match="duplicate"):
        check_collisions(dup)
    seed_dup = json.loads(json.dumps(manifest))
    rec = seed_dup["sections"][1]["episodes"][0]
    rec["seeds"]["codebook"] = seed_dup["sections"][0]["episodes"][0]["seeds"]["codebook"]
    with pytest.raises(ManifestError, match="seed collision"):
        check_collisions(seed_dup)


def test_pilot_namespaces_disjoint_from_confirm():
    pilot = load_experiment_config(CONFIG_DIR / "pilot.yaml")
    confirm = load_experiment_config(CONFIG_DIR / "confirm.yaml")
    assert pilot.evaluation.split != confirm.evaluation.split
    assert pilot.evaluation.diagnostic_split != confirm.evaluation.diagnostic_split
    assert pilot.evaluation.ood_split_prefix != confirm.evaluation.ood_split_prefix
    # Seeds of the fixture master seed: no test derives a confirmatory seed from the
    # registered master seed (conftest guard).
    p = {derive_seed(FIXTURE_MASTER_SEED, pilot.evaluation.split, "id", i, "codebook") for i in range(64)}
    c = {derive_seed(FIXTURE_MASTER_SEED, confirm.evaluation.split, "id", i, "codebook") for i in range(64)}
    assert not p & c


def test_tests_never_derive_confirmatory_seeds_from_the_registered_master_seed(environments, smoke_config):
    env = environments["id"]
    assert REAL_MASTER_SEEDS == {load_experiment_config(CONFIG_DIR / f"{n}.yaml").master_seed for n in ("smoke", "pilot", "confirm")} | {
        load_protocol2_config(CONFIG_DIR / "confirm2.yaml").master_seed}
    for split in ("confirm_test", "confirm_ood_long_bursts", "diagnostic_confirm"):
        with pytest.raises(ConfirmatoryStreamAccess):
            generate_episode(env, 128, master_seed=next(iter(REAL_MASTER_SEEDS)), split=split, episode_index=0)
        assert generate_episode(env, 128, master_seed=FIXTURE_MASTER_SEED, split=split, episode_index=0).length == 128
    with pytest.raises(ConfirmatoryStreamAccess):  # manifests and diagnostic suites derive seeds the same way
        build_manifest(load_experiment_config(CONFIG_DIR / "confirm.yaml"), sections=["test"])
    with pytest.raises(ConfirmatoryStreamAccess):
        generate_paired_prefix_suite(env, master_seed=next(iter(REAL_MASTER_SEEDS)), split="diagnostic_confirm", num_cases=1)
    assert generate_episode(env, 128, master_seed=smoke_config.master_seed, split="pilot_eval", episode_index=0).length == 128
