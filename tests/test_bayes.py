"""Causal Bayesian filter (research.md 5.3, 10; FINAL_PLAN M8, A9)."""

from __future__ import annotations

import dataclasses
import itertools
from collections import defaultdict

import pytest
import torch

from sediment.data import EventKind, PublicEventBatch, collate_episodes, generate_episode
from sediment.models import build_model_for_env
from sediment.models.bayes import (
    ID_PRIOR,
    PROBABILITY_FLOOR,
    BayesPrior,
    CausalBayesianFilter,
    ZeroSupportError,
    bytes_per_stream,
    floor_renormalize,
)
from sediment.models.memory import EventStep

OBS, QC, QS, PAD = (int(k) for k in EventKind)
EPS_MODES = (0.0, 1e-6)


# ---------------------------------------------------------------------------
# Brute-force reference: enumerate every latent trajectory of one key
# ---------------------------------------------------------------------------


def _transitions(state, V, prior: BayesPrior):
    """Simulator semantics (generator.LatentSimulator) for one observation:
    yields (probability, emitted value, next state). State = (stable, current, temp, remaining)."""
    stable, current, temp, remaining = state
    if temp:
        if remaining > 0:
            yield 1.0, current, (stable, current, True, remaining - 1)
        else:
            yield 1.0, stable, (stable, stable, False, 0)
        return
    yield 1.0 - prior.p_perm - prior.p_temp, stable, state
    for u in range(V):
        if u == stable:
            continue
        yield prior.p_perm / (V - 1), u, (u, u, False, 0)
        for d in range(prior.duration_min, prior.duration_max + 1):
            yield prior.p_temp / ((V - 1) * prior.num_durations), u, (stable, u, True, d - 1)


def brute_force_posteriors(y0, observations, V, prior, eps):
    """Posterior over latent states after each post-warm-up observation, by explicit
    depth-first enumeration of trajectories (no state merging)."""
    joint = [defaultdict(float) for _ in observations]

    def likelihood(y, e):
        return (1.0 - eps) * (y == e) + eps / V

    def recurse(t, state, weight):
        if t == len(observations):
            return
        y = observations[t]
        for p, emitted, nxt in _transitions(state, V, prior):
            w = weight * p * likelihood(y, emitted)
            if w == 0.0:
                continue
            joint[t][nxt] += w
            recurse(t + 1, nxt, w)

    recurse(0, (y0, y0, False, 0), 1.0)
    out = []
    for dist in joint:
        Z = sum(dist.values())
        out.append({s: w / Z for s, w in dist.items()})
    return out


def _to_arrays(post, V, D):
    N = torch.zeros(V, dtype=torch.float64)
    T = torch.zeros(V, V, D, dtype=torch.float64)
    for (stable, current, temp, remaining), p in post.items():
        if temp:
            T[stable, current, remaining] += p
        else:
            assert stable == current
            N[stable] += p
    return N, T


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _event(kind: int, key: int, value: int, B: int = 1) -> EventStep:
    return EventStep(
        kind=torch.full((B,), kind, dtype=torch.int64),
        key_vector=torch.zeros(B, 1),
        value=torch.full((B,), value, dtype=torch.int64),
        opaque_key_id=torch.full((B,), key, dtype=torch.int64),
    )


def _batch(kinds, keys, values) -> PublicEventBatch:
    T = len(kinds)
    return PublicEventBatch(
        kind=torch.tensor([kinds]),
        key_vector=torch.zeros(1, T, 1),
        value=torch.tensor([values]),
        opaque_key_id=torch.tensor([keys]),
    )


def _sequences(V: int, n: int, count: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    seqs = [[int(x) for x in torch.randint(0, V, (n,), generator=gen)] for _ in range(count)]
    # Structured sequences: a temporary-looking burst and reversion, and long runs.
    seqs.append([1] * (n - 1) + [0])
    seqs.append([1, 1, 0, 0] + [V - 1] * (n - 4))
    return seqs


CASES = [(2, 1), (2, 2), (3, 2), (3, 3)]
PRIORS = [(0.04, 0.12), (0.2, 0.3)]


@pytest.mark.parametrize("eps", EPS_MODES)
@pytest.mark.parametrize("p_perm,p_temp", PRIORS)
@pytest.mark.parametrize("V,D", CASES)
def test_filter_matches_brute_force_enumeration(V, D, p_perm, p_temp, eps):
    prior = BayesPrior(p_perm=p_perm, p_temp=p_temp, duration_min=1, duration_max=D)
    filt = CausalBayesianFilter(K=1, V=V, prior=prior, eps=eps)
    n = 5 if (eps > 0 and V == 3) else 7
    for seq in _sequences(V, n, count=4, seed=V * 10 + D):
        y0 = seq[0]
        obs = seq[1:]
        state = filt.initial_state(1)
        for y in (y0, y0):  # warm-up: 2 * K events
            _, state, _ = filt.step(_event(OBS, 0, y), state)
        reference = brute_force_posteriors(y0, obs, V, prior, eps)
        for t, y in enumerate(obs):
            # A stable and a current query before the observation never change the state
            # and report the brute-force marginals of the previous posterior.
            for kind in (QS, QC):
                logits, after, _ = filt.step(_event(kind, 0, -1), state)
                assert after.equal(state)
                if t > 0:
                    idx = 0 if kind == QS else 1
                    marg = torch.zeros(V, dtype=torch.float64)
                    for s, p in reference[t - 1].items():
                        marg[s[idx]] += p
                    assert torch.allclose(torch.softmax(logits[0], -1), floor_renormalize(marg), atol=1e-12, rtol=0)
            _, state, _ = filt.step(_event(OBS, 0, y), state)
            N, T = filt.posterior(state, 0, 0)
            N_ref, T_ref = _to_arrays(reference[t], V, D)
            assert float((N - N_ref).abs().max()) < 1e-12
            assert float((T - T_ref).abs().max()) < 1e-12
            assert abs(float(N.sum() + T.sum()) - 1.0) < 1e-12
            assert torch.count_nonzero(T[torch.arange(V), torch.arange(V)]) == 0


def test_brute_force_enumerates_trajectories():
    """Sanity check of the reference itself on a hand-computed case (V=2, D=1)."""
    prior = BayesPrior(p_perm=0.1, p_temp=0.2, duration_min=1, duration_max=1)
    (post,) = brute_force_posteriors(0, [1], 2, prior, 0.0)
    # From N(0), emitting 1: permanent (0.1) -> N(1); temporary d=1 (0.2) -> T(0,1,0).
    assert post == pytest.approx({(1, 1, False, 0): 1 / 3, (0, 1, True, 0): 2 / 3}, abs=1e-15)
    (_, post2) = brute_force_posteriors(0, [1, 0], 2, prior, 0.0)
    # Emitting 0: N(1) -> permanent N(0) (0.1) or temporary T(1,0,0) (0.2);
    # T(0,1,0) -> reverts to N(0) (1.0).
    w_perm, w_temp, w_rev = (1 / 3) * 0.1, (1 / 3) * 0.2, (2 / 3) * 1.0
    Z = w_perm + w_temp + w_rev
    assert post2 == pytest.approx({(0, 0, False, 0): (w_perm + w_rev) / Z, (1, 0, True, 0): w_temp / Z}, abs=1e-15)


def test_warmup_convention_and_first_observation():
    K, V = 3, 4
    filt = CausalBayesianFilter(K=K, V=V)
    state = filt.initial_state(1)
    # Warm-up (first 2K events): N(y) without hazards, even for a changed value.
    for key, y in [(0, 1), (1, 2), (2, 3), (0, 1), (1, 0), (2, 3)]:
        _, state, _ = filt.step(_event(OBS, key, y), state)
        N, T = filt.posterior(state, 0, key)
        assert torch.equal(N, torch.nn.functional.one_hot(torch.tensor(y), V).double())
        assert torch.count_nonzero(T) == 0
    assert int(state.aux["observe_count"][0]) == 2 * K
    # After warm-up the transition hazards apply.
    _, state, _ = filt.step(_event(OBS, 0, 2), state)
    N, T = filt.posterior(state, 0, 0)
    assert float(N[2]) > 0 and float(T.sum()) > 0
    # Queries and padding leave the whole state unchanged.
    before = state.clone()
    for kind in (QS, QC, PAD):
        _, state, _ = filt.step(_event(kind, 1, -1), state)
    assert state.equal(before)
    assert int(state.aux["observe_count"][0]) == 2 * K + 1
    # A key first observed after warm-up starts at N(y).
    filt5 = CausalBayesianFilter(K=5, V=V)
    st = filt5.initial_state(1)
    for key in (0, 1, 0, 1, 0, 1, 0, 1, 0, 1):
        _, st, _ = filt5.step(_event(OBS, key, 1), st)
    _, st, _ = filt5.step(_event(OBS, 4, 3), st)
    N, T = filt5.posterior(st, 0, 4)
    assert torch.equal(N, torch.nn.functional.one_hot(torch.tensor(3), V).double()) and torch.count_nonzero(T) == 0


def test_state_bytes_and_diagonal(id_env):
    filt = build_model_for_env("bayes_known_exact", id_env)
    state = filt.initial_state(4)
    assert state.allocated_bytes_per_stream() == 528_384 == bytes_per_stream(32, 16, 8)
    assert state.logical_used_bytes_per_stream() == 528_384
    assert state.symbolic["temp"].shape == (4, 32, 16, 16, 8)
    assert state.symbolic["normal"].dtype == torch.float64
    ep = generate_episode(id_env, 1024, master_seed=3, split="diagnostic_dev", episode_index=0)
    _, final, _ = filt(collate_episodes([ep]).public_symbolic)
    temp = final.symbolic["temp"]
    diag = temp[:, :, torch.arange(16), torch.arange(16)]
    assert torch.count_nonzero(diag) == 0


@pytest.mark.parametrize("method", ["bayes_known_exact", "bayes_known_smoothed"])
def test_posterior_normalizes_on_natural_stream(id_env, method):
    filt = build_model_for_env(method, id_env)
    eps = [generate_episode(id_env, 2048, master_seed=5, split="diagnostic_dev", episode_index=i) for i in range(3)]
    col = collate_episodes(eps)
    logits, final, _ = filt(col.public_symbolic)
    mass = final.symbolic["normal"].sum(-1) + final.symbolic["temp"].sum((-3, -2, -1))
    assert torch.allclose(mass, torch.ones_like(mass), atol=1e-12)
    assert int(final.aux["zero_support_count"].sum()) == 0
    q = (col.kind == QC) | (col.kind == QS)
    probs = torch.softmax(logits[q], -1)
    assert torch.isfinite(logits).all()
    assert torch.allclose(probs.sum(-1), torch.ones(int(q.sum()), dtype=torch.float64), atol=1e-12)
    assert torch.all(logits[~q] == 0)
    # Current queries in the noiseless environment return the latest observed value.
    qc = col.kind == QC
    assert torch.equal(logits[qc].argmax(-1), col.private.current_value[qc])


def test_exact_and_smoothed_agree_on_id(id_env):
    ep = generate_episode(id_env, 2048, master_seed=6, split="diagnostic_dev", episode_index=0)
    view = collate_episodes([ep]).public_symbolic
    a, _, _ = build_model_for_env("bayes_known_exact", id_env)(view)
    b, _, _ = build_model_for_env("bayes_known_smoothed", id_env)(view)
    q = view.kind != OBS
    assert torch.equal(a[q].argmax(-1), b[q].argmax(-1))
    # Epsilon-level hypotheses can grow under later evidence, so agreement is loose.
    assert float((torch.softmax(a[q], -1) - torch.softmax(b[q], -1)).abs().max()) < 1e-3


def test_ood_long_bursts_zero_support_and_smoothed_stability(environments):
    """D up to 16 exceeds the ID duration support (D_max = 8). Under the frozen ID
    prior a permanent change can explain any emission, so no observation has zero
    likelihood: the count is 0 and both filters stay normalized and finite."""
    env = environments["long_bursts"]
    eps = [generate_episode(env, 4096, master_seed=7, split="pilot_ood_long_bursts", episode_index=i) for i in range(2)]
    col = collate_episodes(eps)
    assert int(col.private.remaining_temp.max()) >= 8  # bursts longer than D_max occur
    for method in ("bayes_known_smoothed", "bayes_known_exact"):
        filt = build_model_for_env(method, env)
        assert filt.prior == ID_PRIOR and filt.D == 8
        logits, final, diag = filt(col.public_symbolic, diagnostics="full")
        mass = final.symbolic["normal"].sum(-1) + final.symbolic["temp"].sum((-3, -2, -1))
        assert torch.allclose(mass, torch.ones_like(mass), atol=1e-12)
        assert torch.isfinite(logits).all()
        assert int(final.aux["zero_support_count"].sum()) == int(diag["zero_support"].sum()) == 0


def test_zero_support_counting_with_excluded_transitions():
    """With p_perm = 0 and D_max = 2, a third consecutive changed value is impossible:
    the exact filter raises, the smoothed filter counts it and stays normalized. After
    the count the shadow support restarts at every state emitting the value (including
    N(1)), so the later run of 1s is supported."""
    prior = BayesPrior(p_perm=0.0, p_temp=0.2, duration_min=1, duration_max=2)
    seq = [0, 0, 1, 1, 1, 0, 1, 1, 1]
    kinds = [OBS] * len(seq)
    with pytest.raises(ZeroSupportError):
        CausalBayesianFilter(K=1, V=2, prior=prior, eps=0.0)(_batch(kinds, [0] * len(seq), seq))
    smoothed = CausalBayesianFilter(K=1, V=2, prior=prior, eps=1e-6)
    _, final, diag = smoothed(_batch(kinds, [0] * len(seq), seq), diagnostics="full")
    assert int(final.aux["zero_support_count"][0]) == 1
    assert diag["zero_support"][0].tolist() == [False, False, False, False, True, False, False, False, False]
    # Two violations separated by a reset of the stream are both counted, per row.
    two = _batch(kinds + kinds, [0] * 18, seq + seq)
    filt2 = CausalBayesianFilter(K=1, V=2, prior=prior, eps=1e-6)
    _, st_a, _ = filt2(two.window(0, 9))
    _, st_b, _ = filt2(two.window(9, 18))
    assert int(st_a.aux["zero_support_count"][0]) == int(st_b.aux["zero_support_count"][0]) == 1
    N, T = smoothed.posterior(final, 0, 0)
    assert abs(float(N.sum() + T.sum()) - 1.0) < 1e-12 and torch.isfinite(N).all()


def test_floor_renormalize_helper():
    p = torch.tensor([[1.0, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=torch.float64)
    q = floor_renormalize(p)
    assert torch.allclose(q.sum(-1), torch.ones(2, dtype=torch.float64))
    assert float(q.min()) > 0 and float(q[0, 1]) == pytest.approx(PROBABILITY_FLOOR, rel=1e-6)


def test_batched_filter_equals_independent_runs(id_env):
    eps = [generate_episode(id_env, 700, master_seed=8, split="diagnostic_dev", episode_index=i) for i in range(3)]
    col = collate_episodes(eps)
    filt = build_model_for_env("bayes_known_smoothed", id_env)
    batched, final, _ = filt(col.public_symbolic)
    for b, ep in enumerate(eps):
        single, fin1, _ = filt(collate_episodes([ep]).public_symbolic)
        assert torch.equal(batched[b], single[0])
        assert torch.equal(final.symbolic["temp"][b], fin1.symbolic["temp"][0])


def test_prior_validation():
    with pytest.raises(ValueError):
        BayesPrior(p_perm=0.6, p_temp=0.5)
    with pytest.raises(ValueError):
        BayesPrior(duration_min=3, duration_max=2)
    assert dataclasses.astuple(ID_PRIOR) == (0.04, 0.12, 1, 8)
    assert list(itertools.islice(_transitions((0, 0, False, 0), 2, BayesPrior(duration_max=1)), 1))[0][0] == pytest.approx(0.84)
