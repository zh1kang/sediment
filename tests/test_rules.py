"""Challenger rules, privileged oracle gates, and the development protocol 2.0.0."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from sediment.config import (
    ConfigError,
    canonical_json,
    experiment_config_from_dict,
    load_experiment_config,
    sha256_hex,
)
from sediment.data import (
    EventKind,
    PublicEventBatch,
    TransitionKind,
    collate_episodes,
    generate_episode,
)
from sediment.evaluate import (
    SelectionGateError,
    rank_candidates,
    select_baselines_from_validation,
    validation_candidate,
)
from sediment.models import (
    DEVELOPMENT_METHODS,
    MODEL_ROSTER,
    PRIVILEGED_METHODS,
    ProtocolRoster,
    build_model,
    protocol_roster,
    select_view,
)
from sediment.models.bayes import CausalBayesianFilter
from sediment.models.memory import EventStep
from sediment.pipeline import (
    ProtocolError,
    hypothesis_thresholds,
    method_roster,
    require_current_protocol,
    selection_rules,
)

OBS, QC, QS, PAD = (int(k) for k in EventKind)
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
R = 16


def _one_key_stream(values, *, V=4, d_k=8, key=0, transitions=None):
    """Observations of one orthonormal key, each followed by a stable query."""
    kinds, vals, trans = [], [], []
    for i, v in enumerate(values):
        kinds += [OBS, QS]
        vals += [v, -1]
        trans += [int(TransitionKind.NORMAL) if transitions is None else int(transitions[i]), int(TransitionKind.NONE)]
    T = len(kinds)
    k = torch.zeros(1, T, d_k)
    k[0, :, key] = 1.0
    return PublicEventBatch(
        kind=torch.tensor([kinds]), key_vector=k, value=torch.tensor([vals]),
        opaque_key_id=None if transitions is None else torch.zeros(1, T, dtype=torch.long),
        privileged_transition=None if transitions is None else torch.tensor([trans]),
    )


def _run(model, batch):
    with torch.no_grad():
        return model(batch, diagnostics="full")


# ---------------------------------------------------------------------------
# dual_challenger_rule
# ---------------------------------------------------------------------------

A, B, C, D = 0, 1, 2, 3
# 1 A cold: write A.  2 A agrees with the slow winner: refresh, E <- 0.
# 3 B challenger, previous fast winner A is the slow winner: hold, run 1.
# 4 C differs from slow A and previous B, B is not the slow winner: defer, write B.
# 5-6 C repeats as a challenger of slow B: runs 2, 3, hold.  7 C run 4 = h: commit C.
# 8 D challenger after the slow winner C: hold, run 1.  9 C agrees: refresh, E <- 0.
# 10 D challenger after the slow winner C: hold, run 1.  11 D repeat: run 2, hold.
CHALLENGER_VALUES = [A, A, B, C, C, C, C, D, C, D, D]
CHALLENGER_WRITE = [1, 1, 0, 1, 0, 0, 1, 0, 1, 0, 0]
CHALLENGER_DEFER = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
CHALLENGER_RUN = [1, 1, 1, 1, 2, 3, 4, 1, 1, 1, 2]
CHALLENGER_STABLE = [A, A, A, B, B, B, C, C, C, C, C]
# E after each observation: the run of a challenger, 0 when the observation agrees with
# the slow winner or the key is cold.
CHALLENGER_TRACE = [0, 0, 1, 1, 2, 3, 4, 1, 0, 1, 2]


def test_challenger_rule_on_hand_built_events():
    model = build_model("dual_challenger_rule", V=4, d_k=8, params={"h": 4})
    batch = _one_key_stream(CHALLENGER_VALUES)
    logits, state, diag = _run(model, batch)
    obs = diag["observe"][0]
    assert diag["gate"][0][obs].tolist() == CHALLENGER_WRITE
    assert diag["mix"][0][obs].tolist() == CHALLENGER_DEFER
    assert diag["r_new"][0][obs].tolist() == pytest.approx(CHALLENGER_RUN)
    assert logits[0][~obs].argmax(-1).tolist() == CHALLENGER_STABLE
    # Exact keys: S holds the committed one-hot value, E the challenger run / R.
    assert torch.allclose(state.S[0, :, 0], torch.nn.functional.one_hot(torch.tensor(C), 4).float())
    trace = []
    view = model.initial_state(1)
    with torch.no_grad():
        for t in range(batch.length):
            _, view, _ = model.step(EventStep.at(batch, t), view)
            if int(batch.kind[0, t]) == OBS:
                trace.append(float(view.E[0, 0, 0]) * R)
    assert trace == pytest.approx(CHALLENGER_TRACE, abs=1e-5)


def test_challenger_threshold_and_no_count_variant():
    batch = _one_key_stream(CHALLENGER_VALUES)
    _, _, late = _run(build_model("dual_challenger_rule", V=4, d_k=8, params={"h": 4.5}), batch)
    obs = late["observe"][0]
    assert late["gate"][0][obs].tolist()[6] == 0  # run 4 < 4.5: C is not committed
    # Without the run commit, C stays a challenger of slow B until D arrives (step 8):
    # then the previous winner C outlasted B and is committed by the deferred write.
    no_run_write = [1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0]
    no_run_defer = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]
    assert late["gate"][0][obs].tolist() == no_run_write and late["mix"][0][obs].tolist() == no_run_defer
    _, _, nocount = _run(build_model("dual_challenger_nocount", V=4, d_k=8), batch)
    assert nocount["gate"][0][obs].tolist() == no_run_write
    assert nocount["mix"][0][obs].tolist() == no_run_defer
    assert build_model("dual_challenger_nocount", V=4, d_k=8).initial_state(1).unused == frozenset({"E"})
    with pytest.raises(ValueError):
        build_model("dual_challenger_rule", V=4, d_k=8, params={"h": 17})


def test_challenger_deferred_write_is_one_hot_cleanup(id_env):
    """With random keys the deferred commit writes onehot(argmax f_old), not f_old."""
    from sediment.models.rules import ChallengerRuleMemory

    ep = generate_episode(id_env, 3000, master_seed=3, split="diagnostic_dev", episode_index=0)
    view = collate_episodes([ep]).public_neural
    clean = ChallengerRuleMemory("dual_challenger_rule", h=8.5, V=id_env.V, d_k=id_env.d_k)
    raw = ChallengerRuleMemory("dual_challenger_rule", h=8.5, V=id_env.V, d_k=id_env.d_k, cleanup=False)
    lc, sc, dc = _run(clean, view)
    lr, sr, dr = _run(raw, view)
    assert torch.equal(lc[view.kind == QC], lr[view.kind == QC])  # the fast bank is shared
    first_defer = int(torch.nonzero(dc["mix"][0] > 0)[0])
    assert torch.equal(dc["gate"][0, : first_defer + 1], dr["gate"][0, : first_defer + 1])
    assert not torch.equal(sc.S, sr.S)


def test_soft_challenger_with_unit_commit_and_no_background_is_the_challenger_rule(id_env):
    ep = generate_episode(id_env, 3000, master_seed=3, split="diagnostic_dev", episode_index=0)
    view = collate_episodes([ep]).public_neural
    for cold in (0.25, 0.35, 0.45):
        hard = build_model("dual_challenger_rule", V=id_env.V, d_k=id_env.d_k, params={"h": 8.5, "cold": cold})
        soft = build_model("dual_soft_challenger", V=id_env.V, d_k=id_env.d_k, params={"h": 8.5, "c": 1, "b": 0, "cold": cold})
        lh, sh, dh = _run(hard, view)
        ls, ss, ds = _run(soft, view)
        assert torch.equal(lh, ls)
        for bank in ("F", "S", "E"):
            assert torch.equal(getattr(sh, bank), getattr(ss, bank)), (cold, bank)
        for key in ("gate", "mix", "r_new"):
            assert torch.equal(dh[key], ds[key]), (cold, key)
    lower = build_model("dual_soft_challenger", V=id_env.V, d_k=id_env.d_k, params={"h": 8.5, "c": 0.5, "b": 0})
    assert not torch.equal(_run(lower, view)[1].S, sh.S)


def test_soft_challenger_gains_on_hand_built_events():
    """Rule 1 writes with gain 1, a held challenger with ``b``, a deferred commit with ``c``."""
    model = build_model("dual_soft_challenger", V=4, d_k=8, params={"h": 4, "c": 0.5, "b": 0.1})
    _, state, diag = _run(model, _one_key_stream([A, A, B, C]))
    obs = diag["observe"][0]
    assert diag["gate"][0][obs].tolist() == pytest.approx([1.0, 1.0, 0.1, 0.5])
    assert diag["mix"][0][obs].tolist() == [0, 0, 0, 1]
    # S <- S + g (target - S k) k^T on an orthonormal key: A, A, then 0.1 toward B, then 0.5 toward B.
    expected = torch.tensor([0.9, 0.1, 0.0, 0.0])
    expected = expected + 0.5 * (torch.tensor([0.0, 1.0, 0.0, 0.0]) - expected)
    assert torch.allclose(state.S[0, :, 0], expected)
    for bad in ({"h": 4, "c": 1.5, "b": 0}, {"h": 4, "c": 1, "b": -0.1}, {"h": 0.5, "c": 1, "b": 0}):
        with pytest.raises(ValueError):
            build_model("dual_soft_challenger", V=4, d_k=8, params=bad)


def test_challenger_cold_cut_is_an_optional_parameter(id_env):
    from sediment.models import config_id

    assert config_id("dual_challenger_rule", {"h": 9, "cold": 0.35}) == config_id("dual_challenger_rule", {"h": 9}) == "dual_challenger_rule__h=9"
    assert config_id("dual_challenger_rule", {"h": 9, "cold": 0.25}) == "dual_challenger_rule__cold=0.25__h=9"
    assert config_id("dual_challenger_nocount", {"cold": 0.45}) == "dual_challenger_nocount__cold=0.45"
    assert build_model("dual_challenger_rule", V=4, d_k=8, params={"h": 9}).cold == 0.35
    for bad in ({"h": 9, "cold": 0.0}, {"h": 9, "cold": 1.0}):
        with pytest.raises(ValueError):
            build_model("dual_challenger_rule", V=4, d_k=8, params=bad)
    with pytest.raises(ValueError, match="needs params"):
        build_model("dual_challenger_rule", V=4, d_k=8, params={"h": 9, "c": 1})
    with pytest.raises(ValueError, match="needs params"):
        build_model("dual_challenger_rule", V=4, d_k=8, params={"cold": 0.25})
    # A higher cut treats more keys as cold: more rule-1 writes on the same stream.
    ep = generate_episode(id_env, 3000, master_seed=3, split="diagnostic_dev", episode_index=0)
    view = collate_episodes([ep]).public_neural
    writes = [float(_run(build_model("dual_challenger_rule", V=id_env.V, d_k=id_env.d_k, params={"h": 9, "cold": c}), view)[2]["gate"].sum())
              for c in (0.25, 0.45)]
    assert writes[0] != writes[1]


def test_in_memory_rules_read_what_the_learned_gates_read():
    from sediment.models import IN_MEMORY_RULES

    assert set(IN_MEMORY_RULES) == {
        "dual_fixed", "dual_surprise", "dual_evidence", "dual_threshold", "dual_novelty", "dual_twopath_rule",
        "dual_challenger_rule", "dual_challenger_nocount", "dual_soft_challenger",
    }
    assert not set(IN_MEMORY_RULES) & set(PRIVILEGED_METHODS)
    for m in IN_MEMORY_RULES:
        spec = MODEL_ROSTER[m]
        assert spec.input_view == MODEL_ROSTER["sediment_denoised"].input_view == "neural" and spec.state_matched
    for m in ("table_refute", "bayes_known_smoothed", "sediment_mean_write_matched", "sediment_denoised", "dual_trainable_constant"):
        assert not MODEL_ROSTER[m].in_memory_rule


# ---------------------------------------------------------------------------
# Privileged oracle gates
# ---------------------------------------------------------------------------


def test_persistence_oracle_writes_on_the_permanent_label():
    P, N = TransitionKind.PERMANENT, TransitionKind.NORMAL
    model = build_model("oracle_persistence", V=4, d_k=8)
    values = [A, A, B, B, C, C, C]
    transitions = [N, N, P, N, N, N, N]  # B is a permanent change; C is not labelled
    logits, _, diag = _run(model, _one_key_stream(values, transitions=transitions))
    obs = diag["observe"][0]
    assert diag["gate"][0][obs].tolist() == [1, 1, 1, 1, 0, 0, 0]
    assert diag["mix"][0][obs].tolist() == [0] * 7
    assert logits[0][~obs].argmax(-1).tolist() == [A, A, B, B, B, B, B]


def test_privileged_view_firewall(id_env, model_factory):
    col = collate_episodes([generate_episode(id_env, 300, master_seed=1, split="diagnostic_dev", episode_index=0)])
    view = col.privileged_view
    assert torch.equal(view.privileged_transition, col.private.transition)
    for public in (col.public_neural, col.public_symbolic, col.public_wide):
        assert public.privileged_transition is None
        with pytest.raises(ValueError):
            model_factory("oracle_persistence", id_env)(public)
    for method in ("sediment", "dual_challenger_rule", "table_refute", "oracle_prev_or_current", "bayes_known_smoothed"):
        with pytest.raises(ValueError):
            model_factory(method, id_env)(view)
    assert MODEL_ROSTER["oracle_persistence"].input_view == "privileged"
    assert select_view(col, "oracle_persistence") is col.privileged_view


def test_posterior_oracle_writes_the_map_of_previous_or_current(orth_env, model_factory):
    """On orthonormal keys the previous fast winner is the last observed value; the
    oracle writes iff the posterior MAP after the observation is that value or ``y``."""
    ep = generate_episode(orth_env, 800, master_seed=4, split="diagnostic_dev", episode_index=0)
    col = collate_episodes([ep])
    model = model_factory("oracle_prev_or_current", orth_env)
    _, _, diag = _run(model, col.public_symbolic)
    bayes = CausalBayesianFilter(K=orth_env.K, V=orth_env.V, eps=model.posterior.eps)
    state = bayes.initial_state(1)
    view = col.public_symbolic
    last = {}
    for t in range(col.length):
        event = EventStep.at(view, t)
        with torch.no_grad():
            _, state, _ = bayes.step(event, state)
        if int(col.kind[0, t]) != OBS:
            continue
        key, y = int(col.opaque_key_id[0, t]), int(col.value[0, t])
        N, T = bayes.posterior(state, 0, key)
        best = int(CausalBayesianFilter.stable_marginal(N[None], T[None]).argmax(-1))
        prev = last.get(key, 0)
        assert float(diag["gate"][0, t]) == float(best in (y, prev)), t
        assert float(diag["mix"][0, t]) == float(best != y and best == prev), t
        last[key] = y
    assert float(diag["mix"][0].sum()) > 0


def test_privileged_methods_are_refused_in_comparator_pools(id_env, model_factory):
    assert set(PRIVILEGED_METHODS) == {"oracle_prev_or_current", "oracle_persistence"}
    assert set(PRIVILEGED_METHODS) <= set(DEVELOPMENT_METHODS)
    for version in ("1.0.0", "1.1.0", "2.0.0"):
        roster = protocol_roster(version)
        assert not set(PRIVILEGED_METHODS) & (set(roster.grids) | set(roster.principal_families))
    with pytest.raises(ValueError, match="privileged"):
        ProtocolRoster("2.0.0", ("oracle_prev_or_current",), {"oracle_prev_or_current": ({},)}, ())
    with pytest.raises(ValueError, match="privileged"):
        ProtocolRoster("2.0.0", ("oracle_persistence",), {}, ("oracle_persistence",))
    row = {"method_id": "oracle_prev_or_current", "config_id": "oracle_prev_or_current", "seed": None,
           "split": "validation_long", "stable_accuracy_macro": 0.9, "stable_nll_macro": 0.3}
    with pytest.raises(SelectionGateError):
        rank_candidates([row], probabilistic=True)
    with pytest.raises(SelectionGateError):
        select_baselines_from_validation([row], out_path=Path("/nonexistent/selection.json"), expected_seeds=[11])
    col = collate_episodes([generate_episode(id_env, 200, master_seed=1, split="validation", episode_index=0)])
    with pytest.raises(SelectionGateError):
        validation_candidate(model_factory("oracle_persistence", id_env), col, method_id="oracle_persistence",
                             config_id="oracle_persistence", seed=None)


# ---------------------------------------------------------------------------
# Development protocol 2.0.0 leaves the registered protocols unchanged
# ---------------------------------------------------------------------------

# Values at commit 60724ce (protocol 1.1.0 freeze); artifacts/confirm/protocol.json records
# the same confirm roster.
FROZEN = {
    "confirm.yaml": ("1377b66e43ef6f5a929798b3cb4fb0a48365f46c86c0822b01c70a9bf5307d14",
                     "acde0f0d676ea52438e0a935c3010ce05cf6a3bbfc39bfb59bfc19b221bdd797"),
    "pilot.yaml": ("b8d5068c8d7549b8e5ab2b91eac30b3e6846bce09a0a95d9b659336635bb4998",
                   "e973b960de7ff1d454e5bcb17e6136b22dc5916f14303ae5c4199cb904d60add"),
    "smoke.yaml": ("80ebb4bcada495c72e4afee3f1752e6573f5c9fe6e4986ca8b4cd3f6f7aa79ac",
                   "5101b526c528de989709c68dccf80be5d7156ac151b20b099b1b0efa9d149900"),
}
FROZEN_SELECTION_RULES = "c65c06b483df56b08d6129a949f69a6ea855f6ebf7897b54bad92805678299aa"
FROZEN_THRESHOLDS = "001c75e5d788b9ce42979ac8c1337d4ee67f8c3ea379395d6f2382997f285274"


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_registered_config_and_roster_hashes_are_unchanged(name):
    cfg = load_experiment_config(CONFIG_DIR / name)
    config_hash, roster_hash = FROZEN[name]
    assert cfg.config_hash() == config_hash
    assert sha256_hex(canonical_json(method_roster(cfg))) == roster_hash
    assert not set(DEVELOPMENT_METHODS) & set(protocol_roster(cfg.protocol_version).methods)


def test_frozen_selection_rules_and_thresholds_are_unchanged():
    assert sha256_hex(canonical_json(selection_rules())) == FROZEN_SELECTION_RULES
    assert sha256_hex(canonical_json(hypothesis_thresholds("1.1.0"))) == FROZEN_THRESHOLDS


def test_development_config_tunes_but_never_runs_or_freezes():
    cfg = load_experiment_config(CONFIG_DIR / "dev2.yaml")
    assert cfg.protocol_version == "2.0.0" and cfg.amendment is None
    assert cfg.evaluation.split == "pilot_eval" and cfg.evaluation.diagnostic_split == "diagnostic_dev"
    require_current_protocol(cfg, "tune", allow_development=True)
    for action in ("run", "freeze"):
        with pytest.raises(ProtocolError):
            require_current_protocol(cfg, action)
    with pytest.raises(ProtocolError):
        hypothesis_thresholds("2.0.0")
    roster = method_roster(cfg)
    assert roster["grids"]["dual_challenger_rule"] == [f"dual_challenger_rule__h={h}" for h in ("7.5", "8", "8.5", "9", "9.5", "10")]
    assert roster["grids"]["dual_challenger_nocount"] == ["dual_challenger_nocount"]
    assert not set(PRIVILEGED_METHODS) & set(roster["grids"])
    data = {k: v for k, v in cfg.to_dict().items() if k != "environments"}
    envs = {e.name: e for e in cfg.environments}
    assert experiment_config_from_dict(data, envs).config_hash() == cfg.config_hash()
    confirm_split = {**data["evaluation"], "split": "confirm_test", "ood_split_prefix": "confirm_ood",
                     "diagnostic_split": "diagnostic_confirm"}
    for bad, message in (({**data, "amendment": "amendments/1.1.0.md"}, "registers no amendment"),
                         ({**data, "evaluation": confirm_split}, "pilot_eval")):
        with pytest.raises(ConfigError, match=message):
            experiment_config_from_dict(bad, envs)
