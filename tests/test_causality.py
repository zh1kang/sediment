"""Generator and collator causality tests (Phase 1).

Queries never change latent state; neural inputs carry no key identities, targets,
timestamps, or private metadata; paired-prefix branches have bit-identical public
inputs strictly before divergence while their private stable targets differ.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from sediment.data.events import (
    PRIVATE_FIELDS,
    EpisodeData,
    EventKind,
    PublicEvent,
    PublicEventBatch,
    TransitionKind,
    collate_episodes,
)
from sediment.data.generator import generate_episode, start_episode
from sediment.data.schedules import PAIRED_PREFIX_M, generate_paired_prefix_suite
from sediment.rng import EpisodeStreams

OBS = int(EventKind.OBSERVE)
PAD = int(EventKind.PAD)
SEED = 4321
SPLIT = "diagnostic_dev"
NEURAL_FIELDS = {"kind", "key_vector", "value"}


def _gen(env, horizon, index=0):
    return generate_episode(env, horizon, master_seed=SEED, split=SPLIT, episode_index=index)


# ---------------------------------------------------------------------------
# Query causality in the environment
# ---------------------------------------------------------------------------


def test_query_never_mutates_latent_state(id_env):
    streams = EpisodeStreams(SEED, SPLIT, id_env.name, 0)
    sim, _, _ = start_episode(id_env, streams)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        i = int(rng.integers(0, id_env.K))
        sim.observe_natural(i)
        before = sim.latent_snapshot()
        q = int(rng.integers(0, id_env.K))
        kind = int(EventKind.QUERY_CURRENT) if rng.random() < 0.5 else int(EventKind.QUERY_STABLE)
        sim.query(kind, q)
        assert sim.latent_snapshot() == before
        expected = sim.current[q] if kind == EventKind.QUERY_CURRENT else sim.stable[q]
        assert sim._log["target"][-1] == expected


def test_query_stream_does_not_alter_observation_stream(id_env):
    """Removing every query leaves the observation subsequence unchanged: queries consume
    only the query substream and never touch latent state."""
    no_query = dataclasses.replace(id_env, p_query=0.0)
    with_q = _gen(id_env, 8192, 2)
    without = _gen(no_query, 8192, 2)
    assert np.all(without.kind == OBS)
    obs = with_q.kind == OBS
    n = int(obs.sum())
    assert n < 8192
    assert np.array_equal(with_q.key_id[obs], without.key_id[:n])
    assert np.array_equal(with_q.value[obs], without.value[:n])
    for name in PRIVATE_FIELDS:
        if name in ("event_index", "events_since_last_obs"):
            continue  # event positions shift when queries are removed
        assert np.array_equal(with_q.private_array(name)[obs], without.private_array(name)[:n]), name


def test_query_targets_match_latent_state_at_event(id_env):
    ep = _gen(id_env, 4096, 1)
    p = ep.private
    q = np.flatnonzero(ep.kind != OBS)
    curr = ep.kind[q] == EventKind.QUERY_CURRENT
    assert np.array_equal(p["target"][q][curr], p["current_value"][q][curr])
    assert np.array_equal(p["target"][q][~curr], p["stable_value"][q][~curr])
    assert np.all(p["transition"][q] == TransitionKind.NONE)
    # A query reports the state left by the key's latest observation.
    for t in q[:300]:
        k = ep.key_id[t]
        prev = np.flatnonzero((ep.kind[:t] == OBS) & (ep.key_id[:t] == k))[-1]
        for name in ("stable_value", "current_value", "in_temp_mode", "phase_id", "perm_change_obs_age", "reversion_obs_age"):
            assert p[name][t] == p[name][prev], name


# ---------------------------------------------------------------------------
# Collator firewall
# ---------------------------------------------------------------------------


def _set_fields(batch: PublicEventBatch) -> set[str]:
    return {f.name for f in dataclasses.fields(batch) if getattr(batch, f.name) is not None}


def test_neural_view_contains_only_public_fields(id_env):
    eps = [_gen(id_env, 600, i) for i in range(3)]
    col = collate_episodes(eps)
    neural = col.public_neural
    assert _set_fields(neural) == NEURAL_FIELDS
    assert neural.opaque_key_id is None and neural.key_vector_wide is None
    assert neural.kind.dtype == torch.int64 and neural.value.dtype == torch.int64
    assert neural.key_vector.dtype == torch.float32
    assert neural.key_vector.shape == (3, 600, id_env.d_k)
    # Query rows carry no answer: value is -1 for every non-OBSERVE event.
    assert torch.all(neural.value[neural.kind != OBS] == -1)
    assert _set_fields(col.public_wide) == NEURAL_FIELDS | {"key_vector_wide"}
    assert _set_fields(col.public_symbolic) == NEURAL_FIELDS | {"opaque_key_id"}
    assert {f.name for f in dataclasses.fields(PublicEvent)} == NEURAL_FIELDS
    # Per-event public view for an episode exposes the same three fields.
    ev = eps[0].public_event(70)
    assert torch.equal(ev.key_vector, neural.key_vector[0, 70]) and ev.value == int(neural.value[0, 70])


def test_neural_view_matches_codebook_rows(id_env):
    ep = _gen(id_env, 300)
    col = collate_episodes([ep])
    expected = torch.from_numpy(ep.codebook[ep.key_id])
    assert torch.equal(col.public_neural.key_vector[0], expected)
    wide = col.public_wide.key_vector_wide[0]
    ref = torch.cat([expected, torch.from_numpy(ep.codebook_wide[ep.key_id])], dim=-1) / np.float32(np.sqrt(2.0))
    assert torch.equal(wide, ref)
    assert torch.equal(col.public_symbolic.opaque_key_id[0], torch.from_numpy(ep.key_id.copy()))


def _mutate_private(ep: EpisodeData, seed: int) -> EpisodeData:
    rng = np.random.default_rng(seed)
    private = {}
    for name, arr in ep.private.items():
        mutated = rng.permutation(arr)
        if arr.dtype == np.int64:
            mutated = mutated + rng.integers(1, 5, size=arr.shape)
        private[name] = mutated
    return dataclasses.replace(
        ep, private=private, metadata={"suite": "mutated", "secret": 7}, episode_id="other", episode_index="999"
    )


def test_private_metadata_mutation_leaves_neural_inputs_unchanged(id_env):
    eps = [_gen(id_env, 512, i) for i in range(2)]
    mutated = [_mutate_private(ep, i) for i, ep in enumerate(eps)]
    a, b = collate_episodes(eps), collate_episodes(mutated)
    for name in NEURAL_FIELDS:
        assert torch.equal(getattr(a.public_neural, name), getattr(b.public_neural, name)), name
    assert torch.equal(a.public_wide.key_vector_wide, b.public_wide.key_vector_wide)
    assert not torch.equal(a.private.target, b.private.target)


def test_neural_view_invariant_to_key_relabeling(id_env):
    """Relabeling opaque key ids (with matching codebook rows) cannot change neural inputs."""
    ep = _gen(id_env, 512, 3)
    perm = np.random.default_rng(1).permutation(id_env.K)
    cb = np.empty_like(ep.codebook)
    cbw = np.empty_like(ep.codebook_wide)
    cb[perm] = ep.codebook
    cbw[perm] = ep.codebook_wide
    relabeled = dataclasses.replace(ep, key_id=perm[ep.key_id], codebook=cb, codebook_wide=cbw)
    a, b = collate_episodes([ep]), collate_episodes([relabeled])
    for name in NEURAL_FIELDS:
        assert torch.equal(getattr(a.public_neural, name), getattr(b.public_neural, name)), name
    assert torch.equal(a.public_wide.key_vector_wide, b.public_wide.key_vector_wide)
    assert not torch.equal(a.public_symbolic.opaque_key_id, b.public_symbolic.opaque_key_id)


def test_neural_view_carries_no_timestamps(id_env):
    """Windows are plain slices: the same events give the same tensors at any offset."""
    ep = _gen(id_env, 1024, 4)
    col = collate_episodes([ep])
    full = col.public_neural
    for start, end in ((0, 128), (128, 256), (700, 1024)):
        win = col.window(start, end).public_neural
        assert _set_fields(win) == NEURAL_FIELDS
        for name in NEURAL_FIELDS:
            assert torch.equal(getattr(win, name), getattr(full, name)[:, start:end])
    # Identical public content at different stream positions yields identical tensors.
    shifted = collate_episodes([ep.prefix(512)], pad_to=600).window(0, 512).public_neural
    for name in NEURAL_FIELDS:
        assert torch.equal(getattr(shifted, name), getattr(full, name)[:, :512])


def test_padding_rows_are_inert(id_env):
    short, long = _gen(id_env, 300, 0), _gen(id_env, 500, 1)
    col = collate_episodes([short, long])
    assert col.lengths == (300, 500)
    neural = col.public_neural
    assert torch.all(neural.kind[0, 300:] == PAD)
    assert torch.all(neural.key_vector[0, 300:] == 0)
    assert torch.all(neural.value[0, 300:] == -1)
    for name in PRIVATE_FIELDS:
        tail = getattr(col.private, name)[0, 300:]
        assert torch.all(tail == (False if tail.dtype == torch.bool else -1)), name
    assert torch.all(col.public_symbolic.opaque_key_id[0, 300:] == -1)
    assert torch.equal(neural.key_vector[0, :300], collate_episodes([short]).public_neural.key_vector[0])
    with pytest.raises(ValueError):
        collate_episodes([short], pad_to=200)
    with pytest.raises(ValueError):
        collate_episodes([short, _gen(dataclasses.replace(id_env, K=16, eval_horizons=(512,)), 300)])


def test_episode_arrays_are_read_only(id_env):
    ep = _gen(id_env, 300)
    for arr in (ep.kind, ep.value, ep.key_id, ep.codebook, ep.private["target"]):
        with pytest.raises(ValueError):
            arr[0] = 1
    with pytest.raises(TypeError):
        ep.private["target"] = np.zeros(300, dtype=np.int64)  # type: ignore[index]


# ---------------------------------------------------------------------------
# Paired-prefix identity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", PAIRED_PREFIX_M)
def test_paired_prefix_public_identity_before_divergence(id_env, m):
    cases = generate_paired_prefix_suite(id_env, master_seed=SEED, split="diagnostic_pilot", num_cases=4, m_values=(m,))
    for case in cases:
        col = collate_episodes([case.permanent, case.temporary])
        div = case.divergence_event_index
        neural = col.public_neural
        for name in NEURAL_FIELDS:
            x = getattr(neural, name)
            assert torch.equal(x[0, :div], x[1, :div]), name
        assert torch.equal(neural.kind[0], neural.kind[1])
        assert torch.equal(neural.key_vector[0], neural.key_vector[1])
        assert neural.value[0, div] != neural.value[1, div]
        assert torch.equal(col.public_wide.key_vector_wide[0, :div], col.public_wide.key_vector_wide[1, :div])
        # Private stable targets already differ at every pre-divergence probe.
        pre = [t for t in case.probe_event_indices if t < div]
        assert len(pre) == m
        targets = col.private.target
        assert torch.all(targets[0, pre] == case.v_new) and torch.all(targets[1, pre] == case.v_old)
        assert torch.all(col.private.stable_value[0, pre] != col.private.stable_value[1, pre])
        # Branch-specific private labels exist before divergence yet public inputs match.
        transition = col.private.transition
        assert not torch.equal(transition[0, :div], transition[1, :div])
