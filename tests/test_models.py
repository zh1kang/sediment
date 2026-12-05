"""Neural memories, baselines, registry, masks, equivalences and accounting (research.md 4-5, 10)."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from sediment.data import EventKind, PublicEventBatch, collate_episodes, generate_episode
from sediment.models import (
    AMENDMENT_METHODS,
    DEVELOPMENT_GRIDS,
    DEVELOPMENT_LEARNED,
    DEVELOPMENT_METHODS,
    EVAL_INTERVENTIONS,
    GRIDS,
    LEARNED_METHODS,
    MODEL_ROSTER,
    ONLINE_METHODS,
    ORIGINAL_GRIDS,
    ORIGINAL_PRINCIPAL_FAMILIES,
    PRINCIPAL_BASELINE_FAMILIES,
    build_model,
    config_id,
    make_intervention,
    protocol_roster,
    select_view,
)
from sediment.models.baselines import ChanceReference, GatedDeltaSingleMemory, OracleBaseline
from sediment.models.delta import read
from sediment.models.gates import (
    THRESHOLD_TOL,
    LearnedGateMLP,
    NoveltyGate,
    ThresholdGate,
    TwoPathGate,
    TwoPathMLP,
    logit,
)
from sediment.models.memory import EventStep, TwoPathMemory

OBS, QC, QS, PAD = (int(k) for k in EventKind)
DUAL_METHODS = tuple(m for m in ONLINE_METHODS if MODEL_ROSTER[m].family == "dual_bank")
# The shuffled-evidence intervention permutes features across the rows of a batch by
# design, so per-row batch isolation does not apply to it.
ROW_INDEPENDENT_METHODS = tuple(m for m in ONLINE_METHODS if m != "sediment_shuffle_evidence")
SPLIT = "diagnostic_dev"


def _episodes(env, horizon, n, seed=0, lengths=None):
    lengths = lengths or [horizon] * n
    return [generate_episode(env, L, master_seed=seed, split=SPLIT, episode_index=i) for i, L in enumerate(lengths)]


@pytest.fixture(scope="module")
def id_batch(id_env):
    return collate_episodes(_episodes(id_env, 700, 3, seed=1))


def _run(model, col, state=None, diagnostics="none"):
    with torch.no_grad():
        return model(select_view(col, model.method_id), state, diagnostics=diagnostics)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


ORIGINAL_LEARNED = {"sediment", "dual_instant", "sediment_no_slow_features", "sediment_reset_trace", "dual_trainable_constant", "gated_delta_single"}
TWO_PATH_LEARNED = {"sediment_twopath", "sediment_twopath_nomix", "sediment_twopath_nofeat", "sediment_twopath_noevid"}


def test_registry_grids_and_roster():
    # Protocol 1.0.0 (the ``original`` selection uses exactly these).
    assert ORIGINAL_PRINCIPAL_FAMILIES == ("dual_fixed", "dual_surprise", "dual_evidence", "dual_threshold", "dual_trainable_constant")
    assert {k: len(v) for k, v in ORIGINAL_GRIDS.items()} == {
        "dual_fixed": 5, "dual_surprise": 12, "dual_evidence": 8, "dual_threshold": 4, "table_threshold": 8,
    }
    assert [g["c"] for g in ORIGINAL_GRIDS["dual_fixed"]] == [0.03, 0.1, 0.25, 0.5, 1.0]
    # Protocol 1.1.0 (amendment sections 2.3 and 4).
    assert PRINCIPAL_BASELINE_FAMILIES == (*ORIGINAL_PRINCIPAL_FAMILIES, "dual_novelty")
    assert {k: len(v) for k, v in GRIDS.items()} == {
        "dual_fixed": 7, "dual_surprise": 12, "dual_evidence": 8, "dual_threshold": 4, "dual_novelty": 30,
        "table_threshold": 8, "table_refute": 5, "dual_twopath_rule": 4,
    }
    assert [g["c"] for g in GRIDS["dual_fixed"]] == [0.03, 0.05, 0.07, 0.1, 0.25, 0.5, 1.0]
    assert {(g["c0"], g["b"]) for g in GRIDS["dual_surprise"]} == {(c, b) for c in (0.1, 0.25, 0.5) for b in (-8, -2, 2, 8)}
    assert {(g["h"], g["a"]) for g in GRIDS["dual_evidence"]} == {(h, a) for h in (1.5, 2.5, 4.5, 8.5) for a in (1, 4)}
    assert [g["h"] for g in GRIDS["table_threshold"]] == [1, 2, 3, 4, 6, 8, 12, 16]
    assert {(g["g_hi"], g["g_lo"]) for g in GRIDS["dual_novelty"]} == {
        (hi, lo) for hi in (0.1, 0.15, 0.2, 0.25, 0.35, 0.5) for lo in (0.01, 0.02, 0.03, 0.05, 0.08)
    }
    assert [g["h"] for g in GRIDS["table_refute"]] == [7, 8, 9, 10, 12]
    assert [g["h"] for g in GRIDS["dual_twopath_rule"]] == [7, 8, 9, 10]
    for family, grid in ORIGINAL_GRIDS.items():
        assert all(g in GRIDS[family] for g in grid), family
    assert set(LEARNED_METHODS) == ORIGINAL_LEARNED | TWO_PATH_LEARNED | set(DEVELOPMENT_LEARNED)
    assert set(DEVELOPMENT_LEARNED) <= set(DEVELOPMENT_METHODS)
    assert set(EVAL_INTERVENTIONS) == {"sediment_shuffle_evidence", "sediment_mean_write_matched"}
    assert len(ONLINE_METHODS) == 34
    for m in TWO_PATH_LEARNED | {"dual_novelty", "dual_twopath_rule"}:
        spec = MODEL_ROSTER[m]
        assert spec.family == "dual_bank" and spec.state_matched and spec.input_view == "neural" and spec.probabilistic
    spec = MODEL_ROSTER["table_refute"]
    assert (spec.family, spec.input_view, spec.probabilistic, spec.params) == ("symbolic", "symbolic", False, ("h",))
    assert config_id("dual_surprise", {"c0": 0.1, "b": -8}) == "dual_surprise__b=-8__c0=0.1"
    assert config_id("dual_fixed", {"c": 1.0}) == "dual_fixed__c=1"
    assert config_id("dual_novelty", {"g_hi": 0.15, "g_lo": 0.02}) == "dual_novelty__g_hi=0.15__g_lo=0.02"
    assert config_id("sediment") == "sediment"
    ids = [config_id(m, g) for m, grid in GRIDS.items() for g in grid]
    assert len(ids) == len(set(ids))


def test_protocol_rosters():
    current, original = protocol_roster("1.1.0"), protocol_roster("1.0.0")
    assert set(current.learned) == ORIGINAL_LEARNED | TWO_PATH_LEARNED
    assert set(original.learned) == ORIGINAL_LEARNED
    assert not set(AMENDMENT_METHODS) & set(original.methods)
    assert original.grids == ORIGINAL_GRIDS and original.principal_families == ORIGINAL_PRINCIPAL_FAMILIES
    assert current.grids == GRIDS and current.principal_families == PRINCIPAL_BASELINE_FAMILIES
    assert not set(DEVELOPMENT_METHODS) & (set(current.methods) | set(original.methods))
    development = protocol_roster("2.0.0")
    assert set(development.methods) == set(MODEL_ROSTER)
    assert development.grids == DEVELOPMENT_GRIDS and development.principal_families == PRINCIPAL_BASELINE_FAMILIES
    assert set(development.tuned_families) - set(current.tuned_families) == {"dual_challenger_rule", "dual_challenger_nocount"}
    with pytest.raises(KeyError):
        protocol_roster("0.9.0")


def test_build_model_validation(id_env):
    with pytest.raises(ValueError):
        build_model("dual_fixed", V=16, d_k=64)  # missing params
    with pytest.raises(ValueError):
        build_model("sediment", V=16, d_k=64)  # learned without seed
    with pytest.raises(ValueError):
        build_model("table_threshold", V=16, d_k=64, params={"h": 2})  # symbolic without K
    with pytest.raises(KeyError):
        build_model("nope", V=16, d_k=64)
    assert isinstance(build_model("oracle", V=16, d_k=64), OracleBaseline)


def test_seeded_initialization_is_reproducible_and_isolated(id_env, model_factory):
    torch.manual_seed(123)
    expected_next = torch.rand(3)
    torch.manual_seed(123)
    a = model_factory("sediment", id_env)
    after = torch.rand(3)
    assert torch.equal(after, expected_next), "building a model must not consume the global RNG"
    b = model_factory("sediment", id_env)
    for (na, pa), (nb, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert na == nb and torch.equal(pa, pb)
    c = model_factory("sediment", id_env, seed=23)
    assert not torch.equal(a.gate.net[0].weight, c.gate.net[0].weight)


def test_learned_gate_initialization(id_env, model_factory):
    m = model_factory("sediment", id_env)
    gate = m.gate
    assert isinstance(gate, LearnedGateMLP)
    assert [type(x).__name__ for x in gate.net] == ["Linear", "SiLU", "Linear"]
    assert gate.net[0].weight.shape == (32, 7) and gate.net[2].weight.shape == (1, 32)
    assert float(gate.net[2].bias.detach()) == pytest.approx(logit(0.25))
    assert float(gate.net[2].weight.detach().std()) < 0.03
    g = gate(torch.rand(64, 7), None)
    assert torch.allclose(g, torch.full_like(g, 0.25), atol=0.02)


@pytest.mark.parametrize(
    "method,count",
    [
        ("sediment", 289), ("dual_instant", 289), ("sediment_no_slow_features", 289), ("sediment_reset_trace", 289),
        ("dual_trainable_constant", 1), ("gated_delta_single", 194), ("dual_fixed", 0), ("dual_surprise", 0),
        ("dual_evidence", 0), ("dual_threshold", 0), ("delta_single", 0), ("delta_wide", 0), ("table_threshold", 0),
        ("bayes_known_exact", 0), ("sediment_shuffle_evidence", 289), ("sediment_mean_write_matched", 0),
        ("sediment_twopath", 354), ("sediment_twopath_nomix", 321), ("sediment_twopath_nofeat", 354),
        ("sediment_twopath_noevid", 354), ("dual_novelty", 0), ("dual_twopath_rule", 0), ("table_refute", 0),
    ],
)
def test_parameter_counts(id_env, model_factory, method, count):
    assert model_factory(method, id_env).parameter_count() == count


def test_feature_masks(id_env, model_factory):
    assert model_factory("dual_instant", id_env).gate.feature_mask.tolist() == [1, 1, 1, 1, 0, 1, 1]
    assert model_factory("sediment_no_slow_features", id_env).gate.feature_mask.tolist() == [1, 0, 1, 0, 1, 1, 0]
    assert model_factory("sediment", id_env).gate.feature_mask.tolist() == [1] * 7


def test_chance_reference():
    c = ChanceReference(16)
    assert c.accuracy == 1 / 16 and c.nll == pytest.approx(math.log(16)) and c.brier == pytest.approx(15 / 16)
    p = torch.full((16,), 1 / 16)
    assert float(((p - torch.eye(16)[3]) ** 2).sum()) == pytest.approx(c.brier)


def test_oracle_reads_private_targets(id_batch):
    oracle = OracleBaseline(16)
    logits = oracle.predict(id_batch.kind, id_batch.private.target)
    q = (id_batch.kind == QC) | (id_batch.kind == QS)
    assert torch.equal(logits[q].argmax(-1), id_batch.private.target[q])
    assert torch.all(logits[~q] == 0)
    assert float(torch.nn.functional.cross_entropy(logits[q], id_batch.private.target[q])) < 1e-6


# ---------------------------------------------------------------------------
# Firewall and masks
# ---------------------------------------------------------------------------


def test_models_reject_wrong_public_view(id_env, id_batch, model_factory):
    with pytest.raises(ValueError):
        model_factory("sediment", id_env)(id_batch.public_symbolic)
    with pytest.raises(ValueError):
        model_factory("sediment", id_env)(id_batch.public_wide)
    with pytest.raises(ValueError):
        model_factory("delta_wide", id_env)(id_batch.public_neural)
    with pytest.raises(ValueError):
        model_factory("table_threshold", id_env)(id_batch.public_neural)
    with pytest.raises(ValueError):
        select_view(id_batch, "oracle")


def _single_event(col, method, b, t, kind):
    view = select_view(col, method)
    ev = EventStep.at(view, t)
    sl = slice(b, b + 1)
    key_vec = ev.key_vector[sl] if kind != PAD else torch.zeros_like(ev.key_vector[sl])
    return EventStep(
        kind=torch.tensor([kind]),
        key_vector=key_vec,
        value=torch.tensor([-1 if kind != OBS else int(ev.value[b])]),
        key_vector_wide=None if ev.key_vector_wide is None else (ev.key_vector_wide[sl] if kind != PAD else torch.zeros_like(ev.key_vector_wide[sl])),
        opaque_key_id=None if ev.opaque_key_id is None else torch.tensor([int(ev.opaque_key_id[b]) if kind != PAD else -1]),
    )


@pytest.mark.parametrize("method", ONLINE_METHODS)
def test_event_masks_leave_state_unchanged(id_env, model_factory, method):
    """QUERY_CURRENT, QUERY_STABLE and PAD leave every recurrent tensor bit-for-bit
    unchanged; non-query rows emit exact zeros. Bookkeeping in ``aux`` is unchanged too,
    except the shuffled-evidence stream position, which advances on every event."""
    position_counter = method == "sediment_shuffle_evidence"
    ep = _episodes(id_env, 400, 1, seed=2)[0]
    col = collate_episodes([ep])
    model = model_factory(method, id_env)
    _, state, _ = _run(model, col.window(0, 300))
    obs_t = next(t for t in range(300, 400) if int(col.kind[0, t]) == OBS)
    with torch.no_grad():
        for kind in (QC, QS, PAD):
            before = state.clone()
            logits, after, _ = model.step(_single_event(col, method, 0, obs_t, kind), state)
            assert after.equal(before, include_aux=not position_counter), EventKind(kind).name
            assert state.equal(before)
            if kind == PAD:
                assert torch.all(logits == 0)
        logits, after, _ = model.step(_single_event(col, method, 0, obs_t, OBS), state)
        assert torch.all(logits == 0)
        assert not after.equal(state)
        assert state.equal(before), "step must not mutate its input state"


@pytest.mark.parametrize("method", ONLINE_METHODS)
def test_non_query_logits_are_zero_and_finite(id_env, id_batch, model_factory, method):
    logits, state, _ = _run(model_factory(method, id_env), id_batch)
    assert logits.shape == (3, 700, 16)
    q = (id_batch.kind == QC) | (id_batch.kind == QS)
    assert torch.all(logits[~q] == 0)
    assert torch.isfinite(logits).all()
    assert all(torch.isfinite(t.to(torch.float64)).all() for t in state.recurrent().values())


# ---------------------------------------------------------------------------
# Equivalences
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", ROW_INDEPENDENT_METHODS)
def test_batch_isolation_with_padding(id_env, model_factory, method):
    """Batched outputs equal independent per-stream runs; padding is inert."""
    eps = _episodes(id_env, 0, 3, seed=3, lengths=[500, 380, 450])
    model = model_factory(method, id_env)
    batched, bstate, _ = _run(model, collate_episodes(eps))
    for b, ep in enumerate(eps):
        single, sstate, _ = _run(model_factory(method, id_env), collate_episodes([ep]))
        n = ep.length
        assert torch.allclose(batched[b, :n], single[0], atol=1e-5, rtol=0)
        assert torch.all(batched[b, n:] == 0)
        for name, t in sstate.recurrent().items():
            assert torch.allclose(bstate.recurrent()[name][b].to(torch.float64), t[0].to(torch.float64), atol=1e-5, rtol=0), name


@pytest.mark.parametrize("method", ONLINE_METHODS)
def test_chunked_equals_uninterrupted(id_env, id_batch, model_factory, method):
    full, fstate, _ = _run(model_factory(method, id_env), id_batch)
    model = model_factory(method, id_env)
    state, parts = None, []
    for start, end in ((0, 64), (64, 65), (65, 333), (333, 700)):
        lg, state, _ = _run(model, id_batch.window(start, end), state)
        parts.append(lg)
    assert torch.equal(torch.cat(parts, dim=1), full)
    assert state.equal(fstate)


def test_step_equals_forward(id_env, model_factory):
    col = collate_episodes(_episodes(id_env, 200, 2, seed=4))
    for method in ("sediment", "gated_delta_single", "table_threshold", "bayes_known_smoothed"):
        model = model_factory(method, id_env)
        full, fstate, _ = _run(model, col)
        view = select_view(col, method)
        state = model.initial_state(2)
        with torch.no_grad():
            for t in range(view.length):
                lg, state, _ = model.step(EventStep.at(view, t), state)
                assert torch.equal(lg, full[:, t])
        assert state.equal(fstate)


@pytest.fixture(scope="module")
def long_run(id_env, model_factory):
    """One 16,384-event single pass of sediment with full diagnostics."""
    eps = _episodes(id_env, 16_384, 2, seed=5)
    col = collate_episodes(eps)
    model = model_factory("sediment", id_env)
    logits, state, diag = _run(model, col, diagnostics="full")
    return col, model, logits, state, diag


@pytest.mark.parametrize("horizon", [512, 4096])
def test_single_pass_prefix_equals_standalone_run(id_env, long_run, horizon):
    """M16: shorter horizons are exact prefix windows of the 16,384-event pass."""
    col, model, logits, _, diag = long_run
    eps = _episodes(id_env, horizon, 2, seed=5)
    short = collate_episodes(eps)
    assert torch.equal(short.kind, col.kind[:, :horizon])
    s_logits, _, s_diag = _run(model, short, diagnostics="full")
    assert torch.equal(s_logits, logits[:, :horizon])
    assert torch.equal(s_diag["gate"], diag["gate"][:, :horizon])


def test_long_stability_16384(long_run):
    col, _, logits, state, diag = long_run
    assert logits.shape == (2, 16_384, 16)
    assert torch.isfinite(logits).all()
    for t in state.recurrent().values():
        assert torch.isfinite(t).all()
    obs = diag["observe"]
    assert torch.isfinite(diag["z"]).all() and torch.isfinite(diag["gate"]).all()
    z = diag["z"][obs]
    assert float(z.min()) >= 0 and float(z.max()) <= 1
    g = diag["gate"][obs]
    assert float(g.min()) >= 0 and float(g.max()) <= 1
    assert float(state.S.norm()) < 1e3


@pytest.mark.parametrize("method", ["gated_delta_single", "delta_wide"])
def test_long_stability_single_banks(id_env, model_factory, method):
    col = collate_episodes(_episodes(id_env, 16_384, 1, seed=6))
    logits, state, diag = _run(model_factory(method, id_env), col, diagnostics="summary")
    assert torch.isfinite(logits).all() and torch.isfinite(state.M).all()
    if method == "gated_delta_single":
        for key in ("alpha_sum", "beta_sum"):
            assert torch.isfinite(diag[key]).all()


def test_zero_query_batches(id_env, model_factory):
    col = collate_episodes(_episodes(id_env, 300, 2, seed=7))
    warm = col.window(0, 2 * id_env.K)  # warm-up: observations only
    assert not ((warm.kind == QC) | (warm.kind == QS)).any()
    for method in ONLINE_METHODS:
        logits, state, _ = _run(model_factory(method, id_env), warm)
        assert torch.all(logits == 0)
    empty = PublicEventBatch(kind=torch.zeros(2, 0, dtype=torch.long), key_vector=torch.zeros(2, 0, 64), value=torch.zeros(2, 0, dtype=torch.long))
    model = model_factory("sediment", id_env)
    logits, state, diag = model(empty, diagnostics="full")
    assert logits.shape == (2, 0, 16) and state.equal(model.initial_state(2)) and diag == {}


# ---------------------------------------------------------------------------
# Dual-bank invariants
# ---------------------------------------------------------------------------


def test_gate_bounds_and_feature_bounds(id_env, id_batch, model_factory):
    for method in DUAL_METHODS:
        _, _, diag = _run(model_factory(method, id_env), id_batch, diagnostics="full")
        obs = diag["observe"]
        assert torch.equal(obs, id_batch.kind == OBS)
        g, z = diag["gate"][obs], diag["z"][obs]
        assert torch.isfinite(g).all() and float(g.min()) >= 0 and float(g.max()) <= 1, method
        assert torch.isfinite(z).all() and float(z.min()) >= 0 and float(z.max()) <= 1, method
        r = diag["r_new"][obs]
        assert float(r.min()) >= 1 and float(r.max()) <= 16


def test_shared_fast_state_invariant(id_env, id_batch, model_factory):
    """All dual-bank variants share F (and E, except reset_trace) and current logits."""
    runs = {m: _run(model_factory(m, id_env), id_batch) for m in DUAL_METHODS}
    ref_logits, ref_state, _ = runs["sediment"]
    qc = id_batch.kind == QC
    qs = id_batch.kind == QS
    stable_differs = 0
    for method, (logits, state, _) in runs.items():
        assert torch.equal(logits[qc], ref_logits[qc]), method
        assert torch.equal(state.F, ref_state.F), method
        # reset_trace and the challenger rules and traces write their own evidence recurrence.
        if method not in ("sediment_reset_trace", "dual_challenger_rule", "dual_challenger_nocount", "dual_soft_challenger",
                          "sediment_denoised", "sediment_denoised_nofeat", "sediment_denoised_nocleanup"):
            assert torch.equal(state.E, ref_state.E), method
        stable_differs += int(not torch.equal(logits[qs], ref_logits[qs]))
    assert stable_differs >= len(DUAL_METHODS) - 3  # the gate matters for stable queries


def test_summary_diagnostics_match_full(id_env, id_batch, model_factory):
    model = model_factory("dual_evidence", id_env)
    _, _, full = _run(model, id_batch, diagnostics="full")
    _, _, summ = _run(model, id_batch, diagnostics="summary")
    obs = full["observe"]
    g = full["gate"].to(torch.float64)
    assert torch.equal(summ["observe_count"], obs.sum(1))
    assert torch.allclose(summ["gate_sum"], torch.where(obs, g, 0).sum(1), atol=1e-9)
    assert torch.equal(summ["gate_low_count"], (obs & (g < 0.01)).sum(1))
    assert torch.equal(summ["gate_high_count"], (obs & (g > 0.99)).sum(1))
    with pytest.raises(ValueError):
        _run(model, id_batch, diagnostics="verbose")


def test_threshold_gate_tolerance():
    gate = ThresholdGate(4)
    r = torch.tensor([[4 - 1.5e-5], [4 - 2 * THRESHOLD_TOL], [4.0], [3.0]])
    assert gate(torch.zeros(4, 7), r)[:, 0].tolist() == [1.0, 0.0, 1.0, 0.0]


@pytest.mark.parametrize("h", [1, 2, 4, 8])
def test_dual_threshold_matches_table_threshold_on_orthogonal_keys(orth_env, model_factory, h):
    """A6: on orthonormal keys, round(r_new) equals the table's run count on every
    observation and the threshold decision equals run_count >= h. Stable predictions
    agree for h in {1, 2} after warm-up; for h in {4, 8} they agree on keys whose run
    reached h at least once (before that, dual_threshold keeps S = 0)."""
    col = collate_episodes(_episodes(orth_env, 3000, 2, seed=8))
    dual = model_factory("dual_threshold", orth_env, params={"h": h})
    table = model_factory("table_threshold", orth_env, params={"h": h})
    d_logits, _, d_diag = _run(dual, col, diagnostics="full")
    t_logits, _, t_diag = _run(table, col, diagnostics="full")
    obs = d_diag["observe"]
    r_new = d_diag["r_new"][obs]
    run = t_diag["run_count"][obs].to(torch.float32)
    assert torch.equal(torch.round(r_new), run)
    assert float((r_new - run).abs().max()) < THRESHOLD_TOL
    assert torch.equal(d_diag["gate"][obs], (run >= h).to(torch.float32))

    keys = col.opaque_key_id
    compared = 0
    for b in range(2):
        committed = set()
        for t in range(col.length):
            k, kind = int(keys[b, t]), int(col.kind[b, t])
            if kind == OBS and int(t_diag["run_count"][b, t]) >= h:
                committed.add(k)
            if kind == QS and t >= 2 * orth_env.K and (h <= 2 or k in committed):
                assert int(d_logits[b, t].argmax()) == int(t_logits[b, t].argmax()), (b, t)
                compared += 1
            if kind == QC:
                assert int(d_logits[b, t].argmax()) == int(t_logits[b, t].argmax())
    assert compared > 100


# ---------------------------------------------------------------------------
# Single-bank baselines
# ---------------------------------------------------------------------------


def test_gated_delta_single_observation_only_decay_and_init(id_env, model_factory):
    model = model_factory("gated_delta_single", id_env)
    assert isinstance(model, GatedDeltaSingleMemory)
    assert model.net[2].bias.detach().tolist() == pytest.approx([logit(0.99), logit(0.75)])
    assert float(model.net[2].weight.detach().std()) < 0.03
    col = collate_episodes(_episodes(id_env, 300, 1, seed=9))
    _, state, diag = _run(model, col, diagnostics="full")
    obs = diag["observe"]
    assert torch.allclose(diag["alpha"][obs], torch.full_like(diag["alpha"][obs], 0.99), atol=0.02)
    assert float(state.M.abs().sum()) > 0
    # Decay never applies on queries or padding, even though alpha < 1.
    with torch.no_grad():
        for kind in (QC, QS, PAD):
            _, after, d = model.step(_single_event(col, "gated_delta_single", 0, 250, kind), state, diagnostics="full")
            assert float(d["alpha"]) < 1.0
            assert torch.equal(after.M, state.M)


def test_gated_delta_single_zero_residual_finite_gradient(id_env, model_factory):
    model = model_factory("gated_delta_single", id_env).double()
    model.state_dtype = torch.float64
    k = torch.nn.functional.one_hot(torch.tensor([3]), 64).double()
    v = torch.nn.functional.one_hot(torch.tensor([5]), 16).double()
    M = (v[:, :, None] * k[:, None, :]).clone().requires_grad_(True)
    assert torch.equal(read(M, k), v)
    state = model.initial_state(1).replace(M=M)
    event = EventStep(kind=torch.tensor([OBS]), key_vector=k, value=torch.tensor([5]))
    _, nxt, _ = model.step(event, state)
    query = EventStep(kind=torch.tensor([QS]), key_vector=k, value=torch.tensor([-1]))
    logits, _, _ = model.step(query, nxt)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([2]))
    grads = torch.autograd.grad(loss, [M, *model.parameters()])
    assert all(torch.isfinite(g).all() for g in grads)
    assert float(model.features(read(M, k), v)[0, 1].detach()) == 0.0


def test_delta_single_and_wide_read_one_bank_for_both_queries(id_env, id_batch, model_factory):
    for method in ("delta_single", "delta_wide"):
        logits, _, _ = _run(model_factory(method, id_env), id_batch)
        view = select_view(id_batch, method)
        # Current and stable queries of the same key at the same state give the same read.
        model = model_factory(method, id_env)
        _, state, _ = _run(model, id_batch.window(0, 400))
        ev = EventStep.at(view, 400)
        a, _, _ = model.step(ev._replace(kind=torch.full_like(ev.kind, QC)), state)
        b, _, _ = model.step(ev._replace(kind=torch.full_like(ev.kind, QS)), state)
        assert torch.equal(a, b)


def test_delta_single_exact_recall_on_orthogonal_keys(orth_env, model_factory):
    col = collate_episodes(_episodes(orth_env, 1500, 2, seed=10))
    for method in ("delta_single", "delta_wide"):
        logits, _, _ = _run(model_factory(method, orth_env), col)
        qc = col.kind == QC
        if method == "delta_single":
            assert torch.equal(logits[qc].argmax(-1), col.private.current_value[qc])
            assert torch.allclose(logits[qc].max(-1).values, torch.full((int(qc.sum()),), 8.0), atol=1e-4)


# ---------------------------------------------------------------------------
# Byte accounting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,allocated,unused",
    [
        ("sediment", 8448, 0), ("sediment_no_slow_features", 8448, 0), ("dual_evidence", 8448, 0),
        ("dual_threshold", 8448, 0), ("sediment_shuffle_evidence", 8448, 0),
        ("dual_fixed", 8448, 256), ("dual_surprise", 8448, 256), ("dual_trainable_constant", 8448, 256),
        ("dual_instant", 8448, 256), ("sediment_reset_trace", 8448, 256), ("sediment_mean_write_matched", 8448, 256),
        ("delta_single", 4096, 0), ("gated_delta_single", 4096, 0), ("delta_wide", 8192, 0),
        ("table_threshold", 416, 0), ("bayes_known_exact", 528_384, 0), ("bayes_known_smoothed", 528_384, 0),
        ("sediment_twopath", 8448, 0), ("sediment_twopath_nomix", 8448, 0), ("sediment_twopath_nofeat", 8448, 0),
        ("sediment_twopath_noevid", 8448, 256), ("dual_novelty", 8448, 256), ("dual_twopath_rule", 8448, 0),
        ("table_refute", 416, 0), ("dual_challenger_rule", 8448, 0), ("dual_challenger_nocount", 8448, 256),
        ("oracle_prev_or_current", 8448 + 528_384, 256), ("oracle_persistence", 8448, 256),
    ],
)
def test_persistent_byte_accounting(id_env, model_factory, method, allocated, unused):
    model = model_factory(method, id_env)
    state = model.initial_state(5)
    assert state.allocated_bytes_per_stream() == allocated
    assert state.unused_state_bytes_per_stream() == unused
    assert state.logical_used_bytes_per_stream() == allocated - unused
    if MODEL_ROSTER[method].state_matched:
        assert 2 * 16 * 64 + 64 == 2112 and allocated == 2112 * 4
        assert state.F.dtype == state.S.dtype == state.E.dtype == torch.float32
        assert state.unused == (frozenset({"E"}) if unused else frozenset())
    if method in ("table_threshold", "table_refute"):
        assert model.logical_bytes_per_stream() == 13 * 32
    report = state.byte_report()
    assert report["allocated_bytes_per_stream"] == allocated
    # Accounting survives a step, detach, clone and device moves.
    col = collate_episodes(_episodes(id_env, 200, 5, seed=11))
    _, after, _ = _run(model, col.window(0, 100), state)
    for s in (after, after.detach(), after.clone(), after.to("cpu")):
        assert s.allocated_bytes_per_stream() == allocated and s.unused_state_bytes_per_stream() == unused


def test_detach_preserves_values_and_cuts_gradients(id_env, model_factory):
    model = model_factory("sediment", id_env)
    col = collate_episodes(_episodes(id_env, 300, 2, seed=12))
    view = col.public_neural
    _, state, _ = model(view.window(0, 150))
    assert state.S.requires_grad
    det = state.detach()
    assert not det.S.requires_grad and torch.equal(det.S, state.S) and torch.equal(det.F, state.F)
    logits, _, _ = model(view.window(150, 300), det)
    qs = view.kind[:, 150:300] == QS
    loss = torch.nn.functional.cross_entropy(logits[qs], col.private.target[:, 150:300][qs])
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)


def test_stable_query_loss_gives_gate_gradient(id_env, model_factory):
    for method in ("sediment", "dual_instant", "sediment_no_slow_features", "sediment_reset_trace", "dual_trainable_constant"):
        model = model_factory(method, id_env)
        col = collate_episodes(_episodes(id_env, 300, 4, seed=13))
        logits, _, _ = model(col.public_neural)
        qs = col.kind == QS
        loss = torch.nn.functional.cross_entropy(logits[qs], col.private.target[qs])
        loss.backward()
        total = sum(float(p.grad.abs().sum()) for p in model.parameters())
        assert math.isfinite(total) and total > 0, method


# ---------------------------------------------------------------------------
# Evaluation-only interventions
# ---------------------------------------------------------------------------


def _trained_like_sediment(env, model_factory):
    model = model_factory("sediment", env)
    with torch.no_grad():
        model.gate.net[2].weight.normal_(0.0, 1.0, generator=torch.Generator().manual_seed(0))
    return model


def test_shuffle_evidence_determinism_and_coverage(id_env, model_factory):
    base = _trained_like_sediment(id_env, model_factory)
    eps = _episodes(id_env, 0, 4, seed=14, lengths=[600, 600, 520, 600])
    col = collate_episodes(eps)
    a = make_intervention("sediment_shuffle_evidence", base, seed=11)
    b = make_intervention("sediment_shuffle_evidence", base, seed=11)
    c = make_intervention("sediment_shuffle_evidence", base, seed=23)
    la, sa, da = _run(a, col, diagnostics="full")
    lb, sb, _ = _run(b, col)
    lc, _, _ = _run(c, col)
    ls, ss, ds = _run(base, col, diagnostics="full")
    assert torch.equal(la, lb) and sa.equal(sb)
    assert not torch.equal(la, lc)
    assert not torch.equal(la, ls)
    # Only z[4] supplied to the gate changes; F and E updates are untouched.
    assert torch.equal(sa.F, ss.F) and torch.equal(sa.E, ss.E) and not torch.equal(sa.S, ss.S)
    obs = ds["observe"]
    assert torch.equal(da["r_new"], ds["r_new"])
    # F-derived features match; S-derived features differ once the shuffled gate has
    # written a different S.
    assert torch.equal(da["z"][..., [0, 2, 5]], ds["z"][..., [0, 2, 5]])
    assert not torch.equal(da["z"][..., 4][obs], ds["z"][..., 4][obs])
    # Every event had the same multiset of evidence values across observing rows.
    for t in range(col.length):
        rows = obs[:, t]
        assert torch.equal(da["z"][rows, t, 4].sort().values, ds["z"][rows, t, 4].sort().values)
    cov = a.shuffle.coverage()
    n_obs = int(obs.sum())
    eligible = int(sum(int(obs[:, t].sum()) for t in range(col.length) if int(obs[:, t].sum()) >= 2))
    assert cov["observe_count"] == n_obs and cov["active_obs_count"] == eligible
    assert 0 < cov["rows_value_changed_count"] <= cov["rows_moved_count"] <= cov["active_obs_count"]
    assert cov["active_obs_fraction"] == pytest.approx(eligible / n_obs)
    # The gate parameters are copied, not shared.
    assert torch.equal(a.gate.net[2].weight, base.gate.net[2].weight)
    assert a.gate.net[2].weight.data_ptr() != base.gate.net[2].weight.data_ptr()


def test_shuffle_is_keyed_by_event_index_across_chunks(id_env, model_factory):
    base = _trained_like_sediment(id_env, model_factory)
    col = collate_episodes(_episodes(id_env, 400, 3, seed=15))
    full, fstate, _ = _run(make_intervention("sediment_shuffle_evidence", base, seed=11), col)
    model = make_intervention("sediment_shuffle_evidence", base, seed=11)
    l1, st, _ = _run(model, col.window(0, 170))
    l2, st, _ = _run(model, col.window(170, 400), st)
    assert torch.equal(torch.cat([l1, l2], 1), full) and st.equal(fstate)
    assert torch.equal(st.aux["event_index"], torch.full((3,), 400))


def test_mean_write_matched_constant_gate(id_env, model_factory):
    base = _trained_like_sediment(id_env, model_factory)
    model = make_intervention("sediment_mean_write_matched", base, mean_g=0.37)
    col = collate_episodes(_episodes(id_env, 300, 2, seed=16))
    _, state, diag = _run(model, col, diagnostics="full")
    obs = diag["observe"]
    assert torch.allclose(diag["gate"][obs], torch.full((int(obs.sum()),), 0.37))
    assert state.unused == frozenset({"E"}) and model.parameter_count() == 0
    with pytest.raises(ValueError):
        make_intervention("sediment_mean_write_matched", model_factory("dual_instant", id_env), mean_g=0.3)


def test_cross_method_load_preserves_feature_mask(id_env, model_factory):
    """Audit M1: feature_mask must be non-persistent so state_dict load cannot overwrite an ablation mask."""
    sed = _trained_like_sediment(id_env, model_factory)
    inst = model_factory("dual_instant", id_env)
    no_slow = model_factory("sediment_no_slow_features", id_env)
    assert "gate.feature_mask" not in sed.state_dict()
    assert "gate.feature_mask" not in inst.state_dict()
    inst.load_state_dict(sed.state_dict())
    no_slow.load_state_dict(sed.state_dict())
    assert torch.equal(inst.gate.feature_mask, torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0]))
    assert torch.equal(no_slow.gate.feature_mask, torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0]))
    assert not inst.gate.reads_evidence



# ---------------------------------------------------------------------------
# Amendment 1.1.0: two-path memory, two-path gates, hand rules, table_refute
# ---------------------------------------------------------------------------


class _ZeroMixGate(TwoPathGate):
    """Two-path gate that applies a registered 7-feature gate and fixes ``a = 0``."""

    def __init__(self, gate) -> None:
        super().__init__()
        self.inner = gate
        self.reads_evidence = gate.reads_evidence

    def forward(self, z, r_new):
        g = self.inner(z[:, :7], r_new)
        return g, torch.zeros_like(g)


def test_two_path_with_zero_mix_is_bit_identical_to_dual_bank(id_env, id_batch, model_factory):
    sed = _trained_like_sediment(id_env, model_factory)
    two = TwoPathMemory("sediment_twopath", _ZeroMixGate(copy.deepcopy(sed.gate)), V=id_env.V, d_k=id_env.d_k)
    a_logits, a_state, a_diag = _run(sed, id_batch, diagnostics="full")
    b_logits, b_state, b_diag = _run(two, id_batch, diagnostics="full")
    assert torch.equal(a_logits, b_logits)
    assert a_state.equal(b_state)
    assert torch.equal(a_diag["gate"], b_diag["gate"]) and torch.equal(a_diag["z"], b_diag["z"][..., :7])
    assert torch.all(b_diag["mix"] == 0)
    # Under autograd too: the same loss and the same gradient of the shared gate.
    col = collate_episodes(_episodes(id_env, 300, 2, seed=21))
    qs = col.kind == QS
    grads = []
    for model in (sed, two):
        model.zero_grad(set_to_none=True)
        logits, _, _ = model(col.public_neural)
        torch.nn.functional.cross_entropy(logits[qs], col.private.target[qs]).backward()
        gate = model.gate if model is sed else model.gate.inner
        grads.append([p.grad.clone() for p in gate.parameters()])
    assert all(torch.equal(x, y) for x, y in zip(*grads))


def test_two_path_gate_shapes_init_and_masks(id_env, model_factory):
    m = model_factory("sediment_twopath", id_env)
    gate = m.gate
    assert isinstance(m, TwoPathMemory) and isinstance(gate, TwoPathMLP)
    assert [type(x).__name__ for x in gate.net] == ["Linear", "SiLU", "Linear"]
    assert gate.net[0].weight.shape == (32, 8) and gate.net[2].weight.shape == (2, 32)
    assert gate.net[2].bias.detach().tolist() == pytest.approx([logit(0.25), logit(0.05)])
    assert float(gate.net[2].weight.detach().std()) < 0.03
    g, a = gate(torch.rand(64, 8), torch.ones(64, 1))
    assert g.shape == a.shape == (64, 1)
    assert torch.allclose(g, torch.full_like(g, 0.25), atol=0.02) and torch.allclose(a, torch.full_like(a, 0.05), atol=0.01)
    assert gate.feature_mask.tolist() == [1] * 8 and gate.reads_evidence and m.summary_keys == ("gate", "mix")

    nomix = model_factory("sediment_twopath_nomix", id_env).gate
    assert nomix.net[2].weight.shape == (1, 32) and nomix.net[2].bias.detach().tolist() == pytest.approx([logit(0.25)])
    g, a = nomix(torch.rand(16, 8), torch.ones(16, 1))
    assert torch.all(a == 0) and nomix.feature_mask.tolist() == [1] * 8
    assert model_factory("sediment_twopath_nofeat", id_env).gate.feature_mask.tolist() == [1, 1, 1, 1, 1, 1, 1, 0]
    noevid = model_factory("sediment_twopath_noevid", id_env)
    assert noevid.gate.feature_mask.tolist() == [1, 1, 1, 1, 0, 1, 1, 1] and not noevid.gate.reads_evidence
    assert noevid.initial_state(1).unused == frozenset({"E"})
    # The masks are not checkpoint state: loading the full model's weights keeps them.
    noevid.load_state_dict(m.state_dict())
    assert noevid.gate.feature_mask.tolist() == [1, 1, 1, 1, 0, 1, 1, 1]
    with pytest.raises(TypeError):
        TwoPathMemory("x", LearnedGateMLP(), V=16, d_k=64)


def test_two_path_feature_and_gradients(id_env, model_factory):
    model = model_factory("sediment_twopath", id_env)
    col = collate_episodes(_episodes(id_env, 300, 2, seed=22))
    _, _, diag = _run(model, col, diagnostics="full")
    obs = diag["observe"]
    z = diag["z"]
    assert z.shape == (2, 300, 8) and float(z[obs].min()) >= 0 and float(z[obs].max()) <= 1
    assert float(z[obs][:, 7].max()) > 0.5  # the previous fast winner often equals the slow winner
    assert torch.all((diag["mix"][obs] > 0) & (diag["mix"][obs] < 1))
    # Both outputs receive a gradient from the stable-query loss (s stays in autograd).
    logits, _, _ = model(col.public_neural)
    qs = col.kind == QS
    torch.nn.functional.cross_entropy(logits[qs], col.private.target[qs]).backward()
    bias_grad = model.gate.net[2].bias.grad
    assert torch.isfinite(bias_grad).all() and float(bias_grad[0].abs()) > 0 and float(bias_grad[1].abs()) > 0


def test_novelty_gate():
    gate = NoveltyGate(0.35, 0.03)
    z = torch.zeros(4, 7)
    z[:, 0] = torch.tensor([0.0, 0.49, 0.5, 1.0])
    assert gate(z, torch.ones(4, 1))[:, 0].tolist() == pytest.approx([0.35, 0.35, 0.03, 0.03])
    assert not gate.reads_evidence
    with pytest.raises(ValueError):
        NoveltyGate(1.5, 0.03)


def _one_key_stream(values, *, V=4, d_k=8, key=0):
    """Observations of one orthonormal key, each followed by a stable query."""
    kinds, vals = [], []
    for v in values:
        kinds += [OBS, QS]
        vals += [v, -1]
    T = len(kinds)
    k = torch.zeros(1, T, d_k)
    k[0, :, key] = 1.0
    return PublicEventBatch(kind=torch.tensor([kinds]), key_vector=k, value=torch.tensor([vals]))


def test_dual_novelty_on_hand_built_events():
    model = build_model("dual_novelty", V=4, d_k=8, params={"g_hi": 0.5, "g_lo": 0.05})
    batch = _one_key_stream([1, 1, 2, 2])
    _, state, diag = _run_batch(model, batch)
    obs = diag["observe"][0]
    # Changed value (m_f < 0.5) on the first observation and the first 2; repeats get g_lo.
    assert diag["gate"][0][obs].tolist() == pytest.approx([0.5, 0.05, 0.5, 0.05])
    s = state.S[0, :, 0]
    expected = torch.zeros(4)
    for v, g in ((1, 0.5), (1, 0.05), (2, 0.5), (2, 0.05)):
        expected = expected + g * (torch.nn.functional.one_hot(torch.tensor(v), 4).float() - expected)
    assert torch.allclose(s, expected, atol=1e-6)


def _run_batch(model, batch):
    with torch.no_grad():
        return model(batch, diagnostics="full")


def test_dual_twopath_rule_on_hand_built_events():
    """A (cold) A A, B (temporary: hold), C (commit the previous value B), C C (hold
    below h), C (run reaches h = 4: commit C), A (differs from both; previous C is the
    slow winner: hold)."""
    model = build_model("dual_twopath_rule", V=4, d_k=8, params={"h": 4})
    A, B, C = 1, 2, 3
    values = [A, A, A, B, C, C, C, C, A]
    logits, _, diag = _run_batch(model, _one_key_stream(values))
    obs = diag["observe"][0]
    gate, mix = diag["gate"][0][obs].tolist(), diag["mix"][0][obs].tolist()
    assert gate == [1, 1, 1, 0, 1, 0, 0, 1, 0]
    assert mix == [0, 0, 0, 0, 1, 0, 0, 0, 0]
    stable = logits[0][~obs].argmax(-1).tolist()  # stable query after each observation
    assert stable == [A, A, A, A, B, B, B, C, C]
    assert torch.allclose(diag["z"][0][obs][:, 7], torch.tensor([0, 1, 1, 1, 0, 0, 0, 0, 1.0]))


def _refute_reference(kind, key, value, h, K):
    """Pure-Python three-rule policy on exact keys: stable predictions at QS rows."""
    last, run, stable = [-1] * K, [0] * K, [-1] * K
    out = []
    for t in range(len(kind)):
        i = int(key[t])
        if kind[t] == OBS:
            y = int(value[t])
            prev, top = last[i], stable[i]
            run[i] = run[i] + 1 if prev == y else 1
            last[i] = y
            if top < 0:
                stable[i] = y
            elif y == top:
                pass
            elif prev != y:
                if prev != top:
                    stable[i] = prev
            elif run[i] >= h:
                stable[i] = y
        elif kind[t] == QS:
            out.append(stable[i])
    return out


@pytest.mark.parametrize("h", [7, 9, 12])
def test_table_refute_matches_reference(id_env, model_factory, h):
    eps = _episodes(id_env, 3000, 2, seed=23)
    col = collate_episodes(eps)
    logits, _, _ = _run(model_factory("table_refute", id_env, params={"h": h}), col)
    for b, ep in enumerate(eps):
        ref = _refute_reference(ep.kind, ep.key_id, ep.value, h, id_env.K)
        qs = col.kind[b] == QS
        got = logits[b][qs]
        known = got.max(-1).values > 0
        pred = torch.where(known, got.argmax(-1), torch.full_like(known, -1, dtype=torch.long))
        assert pred.tolist() == ref
    assert any(r != t for r, t in zip(_refute_reference(eps[0].kind, eps[0].key_id, eps[0].value, h, id_env.K),
                                      _refute_reference(eps[0].kind, eps[0].key_id, eps[0].value, 16, id_env.K)))


@pytest.mark.parametrize("h", [7, 10])
def test_dual_twopath_rule_matches_table_refute_on_orthogonal_keys(orth_env, model_factory, h):
    """On orthonormal keys every rule write is exact (g = 1), so the two-path hand rule
    and the symbolic table make the same stable prediction at every query."""
    col = collate_episodes(_episodes(orth_env, 3000, 2, seed=24))
    d_logits, _, _ = _run(model_factory("dual_twopath_rule", orth_env, params={"h": h}), col)
    t_logits, _, _ = _run(model_factory("table_refute", orth_env, params={"h": h}), col)
    qs = (col.kind == QS) & (torch.arange(col.length) >= 2 * orth_env.K)
    assert torch.equal(d_logits[qs].argmax(-1), t_logits[qs].argmax(-1))
