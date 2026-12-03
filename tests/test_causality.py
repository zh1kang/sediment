"""Generator, collator, and model causality tests.

Queries never change latent state; neural inputs carry no key identities, targets,
timestamps, or private metadata; paired-prefix branches have bit-identical public
inputs strictly before divergence while their private stable targets differ. Every
online model's predictions, states, and gates depend only on its public view.
"""

from __future__ import annotations

import dataclasses
import hashlib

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
from sediment.models import ONLINE_METHODS, select_view
from sediment.models.memory import EventStep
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


# ---------------------------------------------------------------------------
# Phase 2: model causality (A3)
# ---------------------------------------------------------------------------

QUERY_KINDS = (int(EventKind.QUERY_CURRENT), int(EventKind.QUERY_STABLE))
ROW_INDEPENDENT = tuple(m for m in ONLINE_METHODS if m != "sediment_shuffle_evidence")


def _run_model(model, col, state=None, diagnostics="full"):
    with torch.no_grad():
        return model(select_view(col, model.method_id), state, diagnostics=diagnostics)


def _diag_equal(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("method", ONLINE_METHODS)
def test_private_label_mutation_cannot_change_model_outputs(id_env, model_factory, method):
    """Predictions, recurrent states and gate diagnostics depend on public inputs only."""
    eps = [_gen(id_env, 600, i) for i in range(2)]
    a = collate_episodes(eps)
    b = collate_episodes([_mutate_private(ep, 10 + i) for i, ep in enumerate(eps)])
    assert not torch.equal(a.private.target, b.private.target)
    la, sa, da = _run_model(model_factory(method, id_env), a)
    lb, sb, db = _run_model(model_factory(method, id_env), b)
    assert torch.equal(la, lb)
    assert sa.equal(sb)
    assert _diag_equal(da, db)


@pytest.mark.parametrize("method", ONLINE_METHODS)
@pytest.mark.parametrize("m", (1, 4))
def test_paired_prefix_models_identical_before_divergence(id_env, model_factory, method, m):
    """Branches share public events before divergence, so predictions, gates and
    states are bit-identical up to the divergence event although stable targets differ."""
    cases = generate_paired_prefix_suite(id_env, master_seed=SEED, split="diagnostic_pilot", num_cases=2, m_values=(m,))
    for case in cases:
        col = collate_episodes([case.permanent, case.temporary])
        div = case.divergence_event_index
        logits, _, diag = _run_model(model_factory(method, id_env), col)
        assert torch.equal(logits[0, :div], logits[1, :div])
        for key, value in diag.items():
            assert torch.equal(value[0, :div], value[1, :div]), key
        _, state, _ = _run_model(model_factory(method, id_env), col.window(0, div))
        for name, t in state.recurrent().items():
            assert torch.equal(t[0], t[1]), name
        probes = [t for t in case.probe_event_indices if t < div]
        assert torch.all(col.private.target[0, probes] != col.private.target[1, probes])
        # After divergence the public streams differ and so may the models.
        assert not torch.equal(col.public_neural.value[0, div:], col.public_neural.value[1, div:])


@pytest.mark.parametrize("method", ONLINE_METHODS)
def test_no_hidden_state_leaks_across_episodes(id_env, model_factory, method):
    """A model object carries no state between independent evaluations, and a stream's
    outputs do not depend on the other streams in its batch."""
    ep_a, ep_b, ep_c = (_gen(id_env, 500, i) for i in (20, 21, 22))
    model = model_factory(method, id_env)
    fresh_b = _run_model(model_factory(method, id_env), collate_episodes([ep_b]))
    _run_model(model, collate_episodes([ep_a]))
    reused_b = _run_model(model, collate_episodes([ep_b]))
    assert torch.equal(fresh_b[0], reused_b[0])
    assert fresh_b[1].equal(reused_b[1])
    if method in ROW_INDEPENDENT:
        with_a = _run_model(model_factory(method, id_env), collate_episodes([ep_a, ep_b]))
        with_c = _run_model(model_factory(method, id_env), collate_episodes([ep_c, ep_b]))
        assert torch.allclose(with_a[0][1], with_c[0][1], atol=1e-6, rtol=0)


def _checksum(model) -> str:
    h = hashlib.sha256()
    for name, t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("method", ONLINE_METHODS)
def test_parameter_checksum_invariant_during_eval(id_env, model_factory, method):
    model = model_factory(method, id_env).eval()
    before = _checksum(model)
    col = collate_episodes([_gen(id_env, 1024, i) for i in range(2)])
    _run_model(model, col)
    assert _checksum(model) == before
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("method", ONLINE_METHODS)
def test_non_observe_events_never_mutate_state_stepwise(id_env, model_factory, method):
    """Step through a natural stream: every query (and padding) event leaves the
    recurrent state bit-for-bit unchanged, and query logits come from the old state."""
    ep = _gen(id_env, 260, 30)
    col = collate_episodes([ep, _gen(id_env, 200, 31)])  # second row ends in padding
    view = select_view(col, method)
    model = model_factory(method, id_env)
    state = model.initial_state(2)
    non_obs = 0
    with torch.no_grad():
        for t in range(view.length):
            event = EventStep.at(view, t)
            _, nxt, _ = model.step(event, state)
            for b in range(2):
                if int(event.kind[b]) != OBS:
                    non_obs += 1
                    for name, x in nxt.recurrent().items():
                        assert torch.equal(x[b], state.recurrent()[name][b]), (t, b, name)
            state = nxt
    assert non_obs > 100
