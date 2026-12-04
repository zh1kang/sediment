"""Metrics, strata, suite aggregates, bootstrap statistics, and prefix evaluation (research.md 8-10)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from sediment.data import EventKind, TransitionKind, generate_episode
from sediment.data.events import STORED_PRIVATE_FIELDS, EpisodeData
from sediment.data.schedules import generate_paired_prefix_suite, generate_targeted_suite
from sediment.evaluate import (
    EvalContext,
    build_idle_gap_episodes,
    evaluate_idle_gap_suite,
    evaluate_natural_episodes,
    evaluate_paired_prefix_suite,
    evaluate_targeted_suite,
)
from sediment.metrics import (
    CONDITIONAL_STRATA,
    GATE_CLASSES,
    EpisodeQueries,
    RecordContext,
    adaptation_delay,
    aggregate_temporary_retention,
    chance_scores,
    ece_parts,
    gate_classes,
    idle_gap_summary,
    make_record,
    metric_parts,
    mixture_metrics,
    natural_episode_records,
    neural_vs_bayes_ceiling_check,
    previous_stable_values,
    restricted_mean_delay,
    score_logits,
    slow_state_parts,
    temp_start_vs_permanent_gate_gap,
    temporary_retention,
)
from sediment.models import config_id
from sediment.models.baselines import ChanceReference
from sediment.models.bayes import floor_renormalize
from sediment.statistics import (
    DECISION_STATUSES,
    EpisodeMatrix,
    describe_difference,
    evaluate_equivalence,
    evaluate_h1,
    evaluate_h2,
    evaluate_h3,
    evaluate_h4,
    paired_bootstrap,
    per_seed_differences,
)

OBS, QC, QS = int(EventKind.OBSERVE), int(EventKind.QUERY_CURRENT), int(EventKind.QUERY_STABLE)
NONE, NORMAL, PERM = int(TransitionKind.NONE), int(TransitionKind.NORMAL), int(TransitionKind.PERMANENT)
CTX = RecordContext("run", "m", "m", None, "diagnostic_dev", "id")


def synthetic_episode(kind, *, key_id=None, value=None, target=None, episode_id="ep", **private) -> EpisodeData:
    """Hand-built episode: defaults are a normal key 0 with stable value 0."""
    kind = np.asarray(kind, dtype=np.int64)
    T = kind.size
    is_obs = kind == OBS
    fields = {
        "target": np.where(is_obs, -1, 0) if target is None else np.asarray(target),
        "transition": np.where(is_obs, NORMAL, NONE),
        "stable_value": np.zeros(T),
        "current_value": np.zeros(T),
        "in_temp_mode": np.zeros(T, dtype=bool),
        "remaining_temp": np.zeros(T),
        "phase_id": np.zeros(T),
        "local_observation_count": np.ones(T),
        "events_since_last_obs": np.zeros(T),
        "perm_change_obs_age": np.full(T, -1),
        "intervening_temp_since_perm": np.zeros(T, dtype=bool),
        "reversion_obs_age": np.full(T, -1),
    }
    fields.update({k: np.asarray(v) for k, v in private.items()})
    assert set(fields) == set(STORED_PRIVATE_FIELDS)
    code = np.eye(2, 4, dtype=np.float32)
    return EpisodeData(
        episode_id=episode_id, split="diagnostic_dev", env_name="id", episode_index=episode_id, master_seed=0,
        codebook=code, codebook_wide=code, kind=kind,
        key_id=np.zeros(T, dtype=np.int64) if key_id is None else np.asarray(key_id),
        value=np.where(is_obs, 0, -1) if value is None else np.asarray(value),
        private=fields,
    )


def one_hot_logits(pred, V=4, scale=5.0):
    out = np.zeros((len(pred), V))
    out[np.arange(len(pred)), pred] = scale
    return out


def by(records, **match):
    rows = [r for r in records if all(r[k] == v for k, v in match.items())]
    assert len(rows) == 1, (match, len(rows))
    return rows[0]


# ---------------------------------------------------------------------------
# Query scoring
# ---------------------------------------------------------------------------


def test_score_logits_accuracy_ties_nll_brier_ece():
    logits = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 3.0, 1.0]])
    target = np.array([0, 1, 2, 1])
    s = score_logits(logits, target, probabilistic=True)
    p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.eye(3)[target]
    assert s.pred.tolist() == [0, 0, 0, 1]  # deterministic first-max argmax
    assert s.correct.tolist() == [1, 0, 0, 1]
    assert s.tie.tolist() == [0, 1, 1, 0]
    np.testing.assert_allclose(s.nll, -np.log(p[np.arange(4), target]), rtol=1e-12)
    np.testing.assert_allclose(s.brier, ((p - y) ** 2).sum(1), rtol=1e-12)
    conf = p.max(1)
    bins = np.minimum((conf * 10).astype(int), 9)
    expected_ece = sum(abs(s.correct[bins == b].sum() - conf[bins == b].sum()) for b in set(bins)) / 4
    num, den = metric_parts(s, "ece")
    assert den == 4 and num / den == pytest.approx(expected_ece, abs=1e-12)
    assert metric_parts(s, "accuracy") == (2.0, 4)
    assert metric_parts(s, "tie_frequency") == (2.0, 4)


def test_ece_bin_edges_and_perfect_calibration():
    num, den = ece_parts(np.array([1.0, 1.0, 0.05, 0.05]), np.array([1.0, 1.0, 0.0, 0.0]))
    assert den == 4 and num == pytest.approx(0.1)  # confidence 1.0 falls in the last bin
    assert ece_parts(np.array([0.5, 0.5]), np.array([1.0, 0.0]))[0] == 0.0


def test_neural_logits_are_not_rescaled_by_tau(id_env, model_factory):
    """Neural logits already include tau: NLL equals cross-entropy of the raw logits."""
    model = model_factory("sediment", id_env)
    ep = generate_episode(id_env, 200, master_seed=3, split="diagnostic_dev", episode_index=0)
    from sediment.data import collate_episodes
    from sediment.models import select_view

    col = collate_episodes([ep])
    with torch.no_grad():
        logits, _, _ = model(select_view(col, "sediment"))
    rows = (col.kind[0] == QS).nonzero().flatten()
    lg, tg = logits[0, rows], col.private.target[0, rows]
    s = score_logits(lg.numpy(), tg.numpy(), probabilistic=True)
    ce = torch.nn.functional.cross_entropy(lg.double(), tg, reduction="sum")
    assert math.fsum(s.nll) == pytest.approx(float(ce), rel=1e-9)


def test_bayes_log_probabilities_are_used_directly():
    p = floor_renormalize(torch.tensor([[0.7, 0.3, 0.0, 0.0]], dtype=torch.float64))
    s = score_logits(torch.log(p).numpy(), np.array([1]), probabilistic=True)
    np.testing.assert_allclose(np.exp(s.log_probs), p.numpy(), rtol=1e-12)
    assert s.nll[0] == pytest.approx(-math.log(float(p[0, 1])), rel=1e-12)


def test_table_threshold_probability_metrics_not_applicable():
    s = score_logits(one_hot_logits([1, 2], scale=1.0), np.array([1, 0]), probabilistic=False)
    assert metric_parts(s, "accuracy") == (1.0, 2)
    assert metric_parts(s, "tie_frequency") == (0.0, 2)
    for name in ("nll", "brier", "ece"):
        num, den = metric_parts(s, name)
        assert num is None and den == 2
        assert make_record(**_rec_fields(), metric_name=name, numerator=num, denominator=den)["value"] is None


def test_chance_analytical_reference():
    s = chance_scores(8, 16)
    assert metric_parts(s, "accuracy")[0] / 8 == pytest.approx(1 / 16)
    assert metric_parts(s, "nll")[0] / 8 == pytest.approx(math.log(16))
    assert metric_parts(s, "brier")[0] / 8 == pytest.approx(1 - 1 / 16)
    assert metric_parts(s, "ece")[0] == pytest.approx(0.0, abs=1e-15)
    assert metric_parts(s, "tie_frequency")[0] is None
    ref = ChanceReference(16)
    assert (ref.accuracy, ref.nll, ref.brier) == (pytest.approx(1 / 16), pytest.approx(math.log(16)), pytest.approx(1 - 1 / 16))


# ---------------------------------------------------------------------------
# Records, windows and strata
# ---------------------------------------------------------------------------


def _rec_fields():
    return dict(run_id="r", method_id="m", config_id="m", seed=None, split="s", environment="id", episode_id="e",
                horizon=8, window_start=0, window_end=8, stratum="all_stable", stream_hash="h")


def test_record_schema_and_validation():
    rec = make_record(**_rec_fields(), metric_name="accuracy", numerator=3.0, denominator=4)
    assert rec["schema_version"] == "1.0.0" and rec["value"] == 0.75
    assert make_record(**_rec_fields(), metric_name="accuracy", numerator=0.0, denominator=0)["value"] is None
    with pytest.raises(ValueError):
        make_record(**_rec_fields(), metric_name="accuracy", numerator=float("nan"), denominator=1)
    with pytest.raises(ValueError):
        make_record(**_rec_fields(), metric_name="adaptation_delay", numerator=1.0, denominator=1, censored=False)
    targeted = make_record(**_rec_fields(), metric_name="adaptation_delay", numerator=16.0, denominator=1, censored=True,
                           probe_count=18, burst_length=4, distractor_count=8, branch="permanent")
    assert targeted["censored"] is True and targeted["probe_count"] == 18


def test_terminal_window_and_exact_denominators():
    T = 16384
    kind = np.full(T, OBS)
    stable_q = [100, 12287, 12288, 13000, 16383]
    kind[stable_q] = QS
    kind[12300] = QC
    ep = synthetic_episode(kind)
    preds = [0, 1, 0, 0, 1]  # stable queries; target 0
    logits = np.zeros((6, 4))
    order = sorted(stable_q + [12300])
    for i, t in enumerate(order):
        logits[i] = one_hot_logits([preds[stable_q.index(t)] if t in stable_q else 0])[0]
    q = EpisodeQueries.build(ep, "h", logits=logits, probabilistic=True, num_values=4)
    eps, strata = natural_episode_records(CTX, q, horizons=(512, 16384), quarter_horizon=16384)
    fq = by(eps, stratum="final_quarter_stable", metric_name="accuracy", horizon=16384)
    assert (fq["window_start"], fq["window_end"]) == (12288, 16384)
    assert (fq["numerator"], fq["denominator"]) == (2.0, 3)  # 12288, 13000, 16383
    assert by(eps, stratum="all_stable", metric_name="accuracy", horizon=16384)["denominator"] == 5
    fq512 = by(eps, stratum="final_quarter_stable", metric_name="accuracy", horizon=512)
    assert (fq512["window_start"], fq512["window_end"], fq512["denominator"], fq512["value"]) == (384, 512, 0, None)
    assert by(eps, stratum="Q3_stable", metric_name="accuracy")["denominator"] == 1  # 12287
    assert by(eps, stratum="Q4_stable", metric_name="accuracy")["denominator"] == 3
    assert by(eps, stratum="Q4_current", metric_name="accuracy")["denominator"] == 1
    assert not [r for r in eps if r["stratum"].startswith("Q") and r["horizon"] == 512]


def test_ordinary_stable_versus_recent_permanent_and_bins():
    ages = [-1, 1, 2, 4, 8, 16, 17, 40, 3]
    n = len(ages)
    kind = np.full(n, QS)
    temp = np.zeros(n, dtype=bool)
    temp[-1] = True  # active temporary: excluded from the stable regime
    ep = synthetic_episode(kind, perm_change_obs_age=ages, in_temp_mode=temp,
                           events_since_last_obs=[0, 15, 16, 63, 64, 255, 256, 1000, 5],
                           reversion_obs_age=[-1, 0, 1, 2, 3, 4, 5, 9, -1])
    q = EpisodeQueries.build(ep, "h", logits=one_hot_logits([0] * n), probabilistic=True, num_values=4)
    _, strata = natural_episode_records(CTX, q, horizons=(n,), quarter_horizon=None)

    def den(stratum):
        return by(strata, stratum=stratum, metric_name="accuracy")["denominator"]

    assert den("stable_regime") == 8
    assert den("ordinary_stable") == 3  # ages -1, 17, 40
    assert den("recent_permanent") == 5  # ages 1..16
    assert den("active_temporary") == 1
    assert [den(f"post_permanent_all/{b}") for b in ("1", "2", "3-4", "5-8", "9-16", "17+")] == [1, 1, 2, 1, 1, 2]
    assert [den(f"post_reversion/{b}") for b in ("0", "1", "2", "3-4", "5+")] == [1, 1, 1, 2, 2]
    assert [den(f"global_event_age/{b}") for b in ("0-15", "16-63", "64-255", "256+")] == [3, 2, 2, 2]
    # The report reads the strata by the published name list; it must match the emitted strata.
    emitted = list(dict.fromkeys(r["stratum"] for r in strata))
    assert emitted == [name for name, _ in CONDITIONAL_STRATA]
    with_wrong_old = {r["stratum"] for r in strata if r["metric_name"] == "wrong_old_value_rate"}
    assert with_wrong_old == {name for name, wrong_old in CONDITIONAL_STRATA if wrong_old}


def test_post_permanent_clean_and_wrong_old_value():
    # key 0: stable 3 -> PERMANENT 5 -> stable query (prev 3) -> PERMANENT 7 -> query (prev 5)
    kind = [OBS, OBS, QS, OBS, QS, QS]
    transition = [NORMAL, PERM, NONE, PERM, NONE, NONE]
    stable = [3, 5, 5, 7, 7, 7]
    ages = [-1, 1, 1, 1, 1, 1]
    interv = [False, False, False, False, False, True]
    ep = synthetic_episode(kind, transition=transition, stable_value=stable, target=[-1, -1, 5, -1, 7, 7],
                           perm_change_obs_age=ages, intervening_temp_since_perm=interv)
    assert previous_stable_values(ep).tolist() == [-1, 3, 3, 5, 5, 5]
    q = EpisodeQueries.build(ep, "h", logits=one_hot_logits([3, 5, 7], V=8), probabilistic=True, num_values=8)
    _, strata = natural_episode_records(CTX, q, horizons=(6,), quarter_horizon=None)
    wrong = by(strata, stratum="post_permanent_all/1", metric_name="wrong_old_value_rate")
    assert (wrong["numerator"], wrong["denominator"]) == (2.0, 3)
    clean = by(strata, stratum="post_permanent_clean/1", metric_name="wrong_old_value_rate")
    assert (clean["numerator"], clean["denominator"]) == (2.0, 2)
    assert by(strata, stratum="post_permanent_clean/1", metric_name="accuracy")["numerator"] == 0.0


def test_previous_stable_values_match_bruteforce(id_env):
    ep = generate_episode(id_env, 3000, master_seed=5, split="diagnostic_dev", episode_index=0)
    fast = previous_stable_values(ep)
    stable, trans, key = ep.private_array("stable_value"), ep.private_array("transition"), ep.key_id
    for t in np.flatnonzero(trans == PERM)[:50]:
        prior = [s for s, k in zip(stable[:t], key[:t]) if k == key[t]][-1]
        assert fast[t] == prior != stable[t]


def test_macro_versus_micro_accuracy():
    m = EpisodeMatrix(np.array([[1.0, 8.0]]), np.array([[1.0, 10.0]]), (None,), ("a", "b"))
    assert m.macro_mean() == pytest.approx((1.0 + 0.8) / 2)
    assert m.micro_mean() == pytest.approx(9.0 / 11.0)
    r = paired_bootstrap(m, n_boot=50)
    assert r.mean_a == pytest.approx(0.9) and r.micro_a == pytest.approx(9 / 11)


def test_gate_classes_mapping():
    INIT, TS, TC, TE = (int(TransitionKind.INITIAL), int(TransitionKind.TEMP_START), int(TransitionKind.TEMP_CONTINUE), int(TransitionKind.TEMP_END))
    tr = np.array([INIT, NORMAL, NORMAL, NORMAL, NORMAL, TS, TC, TE, PERM, NONE])
    age = np.array([-1, -1, 2, 16, 17, -1, -1, -1, 1, -1])
    names = [GATE_CLASSES[c] if c >= 0 else None for c in gate_classes(tr, age)]
    assert names == ["initial", "ordinary", "permanent_continue", "permanent_continue", "ordinary",
                     "temp_start", "temp_continue", "temp_end", "permanent", None]


def test_slow_state_residuals_exact_on_orthogonal_keys():
    code = np.eye(3, 5)
    stable = np.array([1, 0, -1])
    bank = np.zeros((2, 5))
    bank[1, 0] = 1.0  # key 0 -> value 1
    bank[0, 1] = 0.5  # key 1 -> half of value 0
    norm, res = slow_state_parts(bank, code, stable)
    assert norm == pytest.approx(math.sqrt(1.25))
    np.testing.assert_allclose(res, [0.0, 0.5])  # key 2 (unknown) excluded


# ---------------------------------------------------------------------------
# Targeted suite aggregates
# ---------------------------------------------------------------------------


def _probes(correct_at):
    c = np.zeros(32, dtype=bool)
    c[[p - 1 for p in correct_at]] = True
    return c


def test_adaptation_delay_censoring_and_late_confirmation():
    assert adaptation_delay(_probes(range(1, 33))) == (1.0, False)
    assert adaptation_delay(_probes([2, 4, 5, 6])) == (4.0, False)
    assert adaptation_delay(_probes([15, 16, 17])) == (15.0, False)  # probe 17 confirms d = 15
    assert adaptation_delay(_probes([16, 17, 18])) == (16.0, False)  # probes 17, 18 confirm d = 16
    assert adaptation_delay(_probes([16, 17, 19, 20, 21])) == (16.0, True)  # never confirmed: censored
    assert adaptation_delay(_probes([17, 18, 19])) == (16.0, True)  # onset beyond the window
    stats = restricted_mean_delay([1.0, 15.0, 16.0, 16.0], [False, False, False, True])
    assert stats["restricted_mean_delay"] == pytest.approx(12.0)
    assert stats["censoring_fraction"] == pytest.approx(0.25)
    with pytest.raises(ValueError):
        restricted_mean_delay([3.0], [True])  # censored cases must be capped at 16


def test_h2_unweighted_twelve_cell_retention():
    per_case = {(D, dc): [1.0] for D in (1, 2, 4, 8) for dc in (0, 8, 32)}
    per_case[(8, 32)] = [0.0] * 9  # 9 failing cases in one cell
    per_case[(16, 0)] = [0.25, 0.75]
    agg = aggregate_temporary_retention(per_case)
    assert agg["h2_temporary_retention"] == pytest.approx(11 / 12)  # not the pooled 11/20
    assert agg["out_of_range_D16"] == pytest.approx(0.5)
    assert temporary_retention(_probes([1, 2, 5]), 4) == pytest.approx(0.5)
    del per_case[(1, 0)]
    assert aggregate_temporary_retention(per_case)["h2_temporary_retention"] is None


def test_paired_prefix_mixture_metrics():
    lp = np.log(np.array([[0.5, 0.25, 0.25, 0.0 + 1e-300], [0.1, 0.6, 0.2, 0.1]]))
    s = score_logits(lp, np.array([0, 1]), probabilistic=True)
    mix = mixture_metrics(s, np.array([0, 0]), np.array([1, 1]))
    assert mix["nll_mix"][1] == pytest.approx(-0.5 * math.log(0.1) - 0.5 * math.log(0.6))
    assert mix["acc_mix"].tolist() == [0.5, 0.5]
    assert mix["confidence"][1] == pytest.approx(0.6)
    p = np.array([0.1, 0.6, 0.2, 0.1])
    assert mix["entropy"][1] == pytest.approx(-(p * np.log(p)).sum())
    table = score_logits(one_hot_logits([2, 0]), np.array([0, 0]), probabilistic=False)
    tmix = mixture_metrics(table, np.array([0, 0]), np.array([1, 1]))
    assert tmix["acc_mix"].tolist() == [0.0, 0.5] and tmix["nll_mix"] is None


def test_idle_gap_conditional_retention_and_persistence():
    correct = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    pred = np.array([[3, 3, 2], [3, 1, 1], [5, 5, 3]])
    stats = idle_gap_summary(correct, pred, None, (0, 32, 128))
    assert stats[32]["accuracy"] == (1.0, 3)
    assert stats[128]["conditional_retention"] == (0.0, 2)
    assert stats[32]["conditional_retention"] == (1.0, 2)
    assert stats[32]["conditional_coverage"] == (2.0, 3)
    assert stats[32]["persistence"] == (2.0, 3)
    assert stats[128]["persistence"] == (0.0, 3)
    assert stats[0]["nll"] == (None, 3)


# ---------------------------------------------------------------------------
# Leak checks
# ---------------------------------------------------------------------------


def test_gate_gap_check():
    rng = np.random.default_rng(0)
    same = temp_start_vs_permanent_gate_gap(rng.uniform(size=400), rng.uniform(size=400))
    assert not same["warning"] and abs(same["z"]) < 3
    shifted = temp_start_vs_permanent_gate_gap(rng.uniform(size=400) * 0.5, rng.uniform(size=400) * 0.5 + 0.5)
    assert shifted["warning"]
    const = temp_start_vs_permanent_gate_gap(np.full(5, 0.3), np.full(5, 0.3))
    assert const["z"] == 0.0 and not const["warning"]


def test_ceiling_check_only_on_id_natural_streams():
    neural = EpisodeMatrix.from_values(np.full((2, 4), 0.9), seeds=(11, 23))
    bayes = EpisodeMatrix.from_values(np.full((1, 4), 0.8))
    assert neural_vs_bayes_ceiling_check(neural, bayes, suite="natural", environment="id", id_environment="id")["warning"]
    for suite, env in (("targeted", "id"), ("idle_gap", "id"), ("natural", "long_bursts")):
        with pytest.raises(ValueError):
            neural_vs_bayes_ceiling_check(neural, bayes, suite=suite, environment=env, id_environment="id")


# ---------------------------------------------------------------------------
# Two-way paired bootstrap
# ---------------------------------------------------------------------------


def test_bootstrap_determinism_and_seed():
    rng = np.random.default_rng(1)
    a = EpisodeMatrix.from_values(rng.uniform(size=(3, 20)), seeds=(11, 23, 37))
    b = EpisodeMatrix.from_values(rng.uniform(size=(1, 20)))
    r1, r2 = paired_bootstrap(a, b), paired_bootstrap(a, b)
    assert r1.to_dict() == r2.to_dict()
    assert r1.n_boot == 5000 and r1.statistics_seed == 20260101
    r3 = paired_bootstrap(a, b, seed=7)
    assert (r3.ci_low, r3.ci_high) != (r1.ci_low, r1.ci_high)
    assert r1.estimate == pytest.approx(r1.mean_a - r1.mean_b)


def test_bootstrap_empty_stratum_masking():
    values = np.array([[0.5, np.nan]])  # episode 1 has an empty stratum
    a = EpisodeMatrix.from_values(values)
    r = paired_bootstrap(a, n_boot=2000)
    assert r.estimate == 0.5 and r.ci_low == r.ci_high == 0.5
    assert 300 < r.dropped_draws < 700  # draws resampling only the empty episode (p = 1/4)
    assert r.valid_episodes == 1 and r.coverage == 0.5
    assert np.isnan(a.value[0, 1]) and a.numerator[0, 1] == 0.0
    empty = EpisodeMatrix.from_values(np.full((1, 3), np.nan))
    r_empty = paired_bootstrap(empty, n_boot=10)
    assert r_empty.estimate is None and r_empty.ci_low is None and r_empty.dropped_draws == 10


def test_bootstrap_pairing_learned_and_fixed():
    rng = np.random.default_rng(2)
    base = rng.uniform(size=(2, 15))
    a = EpisodeMatrix.from_values(base + 0.1, seeds=(11, 23), label="sediment")
    learned = EpisodeMatrix.from_values(base, seeds=(11, 23), label="dual_instant")
    r = paired_bootstrap(a, learned)
    assert r.pairing == "seed_matched"
    assert r.estimate == pytest.approx(0.1) and r.ci_low == pytest.approx(0.1) and r.ci_high == pytest.approx(0.1)
    with pytest.raises(ValueError):
        paired_bootstrap(a, EpisodeMatrix.from_values(base, seeds=(23, 37)))
    fixed = EpisodeMatrix.from_values(base[:1])
    rb = paired_bootstrap(a, fixed)
    assert rb.pairing == "broadcast"
    assert rb.estimate == pytest.approx((base + 0.1 - base[:1]).mean())
    with pytest.raises(ValueError):
        paired_bootstrap(a, EpisodeMatrix.from_values(base[:1], episode_ids=[f"x{i}" for i in range(15)]))


def test_bootstrap_from_records_and_stratified():
    recs = [
        {"seed": s, "episode_id": e, "numerator": float(n), "denominator": d, "method_id": "m", "metric_name": "accuracy"}
        for s, e, n, d in ((11, "a", 1, 2), (11, "b", 3, 3), (23, "a", 0, 0), (23, "b", 1, 1))
    ]
    m = EpisodeMatrix.from_records(recs, episode_ids=("a", "b"), method_id="m", metric_name="accuracy")
    assert m.seeds == (11, 23) and m.valid.tolist() == [[True, True], [False, True]]
    assert m.micro_mean() == pytest.approx(5 / 6)
    na = [dict(recs[0], numerator=None)]
    with pytest.raises(ValueError):
        EpisodeMatrix.from_records(na, episode_ids=("a",))
    vals = np.array([[1.0, 1.0, 1.0, 0.0]])
    strat = paired_bootstrap(EpisodeMatrix.from_values(vals), episode_strata=["x", "x", "x", "y"], n_boot=200)
    assert strat.stratified and strat.estimate == pytest.approx(0.5)  # unweighted mean of strata


def test_hypothesis_decisions():
    def result(values, seeds):
        return paired_bootstrap(EpisodeMatrix.from_values(values, seeds=seeds), EpisodeMatrix.from_values(np.zeros((1, values.shape[1]))), n_boot=500)

    good = result(np.full((2, 10), 0.05), (11, 23))
    assert evaluate_h1(good, expected_seeds=(11, 23), missing_records=())["status"] == "supported"
    assert evaluate_h1(good, expected_seeds=(11, 23, 37), missing_records=())["status"] == "incomplete"
    small = result(np.full((2, 10), 0.01), (11, 23))
    assert evaluate_h1(small, expected_seeds=(11, 23), missing_records=())["status"] == "not_supported"
    assert evaluate_h3(small, expected_seeds=(11, 23), missing_records=())["status"] == "supported"
    delay = paired_bootstrap(EpisodeMatrix.from_values(np.full((2, 10), 5.5), seeds=(11, 23)),
                             EpisodeMatrix.from_values(np.full((1, 10), 5.0)), n_boot=100)
    assert evaluate_h2(good, delay, expected_seeds=(11, 23), missing_records=())["status"] == "supported"
    slow = paired_bootstrap(EpisodeMatrix.from_values(np.full((2, 10), 7.0), seeds=(11, 23)),
                            EpisodeMatrix.from_values(np.full((1, 10), 5.0)), n_boot=100)
    assert evaluate_h2(good, slow, expected_seeds=(11, 23), missing_records=())["status"] == "not_supported"


def test_hypothesis_incomplete_when_a_paired_seed_is_missing_or_partial():
    seeds = (11, 23, 41)
    a = np.full((3, 10), 0.6)
    b = np.full((3, 10), 0.5)
    full = paired_bootstrap(EpisodeMatrix.from_values(a, seeds=seeds), EpisodeMatrix.from_values(b, seeds=seeds), n_boot=200)
    assert full.pairing == "seed_matched" and full.valid_episodes_per_seed == {"11": 10, "23": 10, "41": 10}
    assert evaluate_h1(full, expected_seeds=seeds, missing_records=())["status"] == "supported"

    b_missing = b.copy()
    b_missing[2] = np.nan  # the comparator has no record for seed 41
    r = paired_bootstrap(EpisodeMatrix.from_values(a, seeds=seeds), EpisodeMatrix.from_values(b_missing, seeds=seeds), n_boot=200)
    v = evaluate_h1(r, expected_seeds=seeds, missing_records=())
    assert v["status"] == "incomplete" and v["missing_seeds"] == [41]

    a_partial = a.copy()
    a_partial[1, 1:] = np.nan  # seed 23 has 1 of 10 episodes
    r = paired_bootstrap(EpisodeMatrix.from_values(a_partial, seeds=seeds), EpisodeMatrix.from_values(b, seeds=seeds), n_boot=200)
    assert r.valid_episodes_per_seed["23"] == 1 and r.coverage == 1.0
    assert evaluate_h1(r, expected_seeds=seeds, missing_records=())["missing_seeds"] == [23]
    assert evaluate_h3(r, expected_seeds=seeds, missing_records=())["status"] == "incomplete"

    # An episode without a relevant query is invalid for every seed: not a missing seed.
    a_gap, b_gap = a.copy(), b.copy()
    a_gap[:, 0] = b_gap[:, 0] = np.nan
    r = paired_bootstrap(EpisodeMatrix.from_values(a_gap, seeds=seeds), EpisodeMatrix.from_values(b_gap, seeds=seeds), n_boot=200)
    assert evaluate_h1(r, expected_seeds=seeds, missing_records=())["missing_seeds"] == []


def _diff_result(diffs, seeds=(11, 23)):
    """A paired result whose per-episode differences are ``diffs`` for every seed."""
    values = np.tile(np.asarray(diffs, dtype=float), (len(seeds), 1))
    return paired_bootstrap(EpisodeMatrix.from_values(values, seeds=seeds),
                            EpisodeMatrix.from_values(np.zeros((1, values.shape[1]))), n_boot=300)


def test_amended_h3_minimum_effect_and_equivalence_margin():
    seeds = (11, 23)
    tiny, large, mixed = _diff_result([0.005] * 10), _diff_result([0.02] * 10), _diff_result([0.1, -0.1] * 5)
    h3 = lambda r, **kw: evaluate_h3(r, expected_seeds=seeds, missing_records=(), **kw)  # noqa: E731
    assert h3(tiny)["status"] == "supported"  # protocol 1.0.0: no minimum effect
    assert "min_effect_pp" not in h3(tiny)
    assert h3(tiny, min_effect_pp=1.0)["status"] == "practically_inconclusive"
    assert h3(large, min_effect_pp=1.0)["status"] == "supported" and h3(large, min_effect_pp=1.0)["min_effect_pp"] == 1.0
    assert h3(mixed, min_effect_pp=1.0)["status"] == "not_supported"  # the CI includes 0

    h1 = lambda r, **kw: evaluate_h1(r, expected_seeds=seeds, missing_records=(), **kw)  # noqa: E731
    small = _diff_result([0.01] * 10)  # CI above 0, estimate 1 pp < 2 pp
    assert h1(small)["status"] == "not_supported"  # protocol 1.0.0 is unchanged
    assert h1(small, practically_inconclusive=True)["status"] == "practically_inconclusive"
    assert h1(large, practically_inconclusive=True)["status"] == "supported"
    assert h1(mixed, practically_inconclusive=True)["status"] == "not_supported"  # the CI includes 0
    assert h1(_diff_result([-0.01] * 10), practically_inconclusive=True)["status"] == "not_supported"
    assert "practically_inconclusive" in DECISION_STATUSES

    eq = lambda r: evaluate_equivalence(r, expected_seeds=seeds, missing_records=(), margin_pp=2.0)  # noqa: E731
    assert eq(_diff_result([0.01] * 10))["status"] == "practically_equivalent"
    assert eq(_diff_result([-0.015] * 10))["status"] == "practically_equivalent"
    assert eq(_diff_result([0.03] * 10))["status"] == "not_shown_equivalent"
    assert eq(_diff_result([0.3, -0.3] * 5))["status"] == "not_shown_equivalent"  # centred on 0 but too wide
    assert eq(tiny)["margin_pp"] == 2.0


def test_amended_h4_requires_every_horizon_and_is_conditional_on_h1():
    seeds = (11, 23)
    good, zero, neg = _diff_result([0.05] * 10), _diff_result([0.1, -0.1] * 5), _diff_result([-0.01] * 10)
    windows = {"Q2": good, "Q3": good, "Q4": good}

    def h4(fq=good, later=windows, others=None, h1="supported", missing=()):
        return evaluate_h4(fq, later, expected_seeds=seeds, missing_records=missing,
                           other_final_quarters={"4096": good} if others is None else others, h1_status=h1)

    assert h4()["status"] == "supported" and h4()["criteria_met"] and h4()["conditional_on_h1"]
    assert h4(others={"4096": zero})["status"] == "not_supported"  # the 4,096 CI includes 0
    assert h4(others={"4096": zero})["holds_at_other_horizons"] == {"4096": False}
    assert h4(fq=zero)["status"] == "not_supported"
    assert h4(later={**windows, "Q3": neg})["status"] == "not_supported"

    blocked = h4(h1="not_supported")
    assert blocked["status"] == "not_evaluated_h1_not_supported"
    assert blocked["criteria_met"] is True and blocked["h1_status"] == "not_supported"  # numbers are still reported
    assert h4(h1="incomplete")["status"] == "incomplete"

    # Protocol 1.0.0: no other horizon and no condition; the verdict has no 1.1.0 keys.
    plain = evaluate_h4(good, windows, expected_seeds=seeds, missing_records=())
    assert plain["status"] == "supported" and "criteria_met" not in plain and "h1_status" not in plain


def test_absent_record_for_every_seed_makes_each_decision_incomplete():
    """An episode absent for every seed leaves the per-seed counts equal, so only the
    manifest-based ``missing_records`` listing can detect it."""
    seeds = (11, 23)
    good = _diff_result([0.05] * 10)
    absent = [{"method_id": "sediment_twopath", "seed": s, "stratum": "final_quarter_stable", "episode_id": "e3"} for s in seeds]
    verdicts = [
        evaluate_h1(good, expected_seeds=seeds, missing_records=absent),
        evaluate_h2(good, good, expected_seeds=seeds, missing_records=absent, retention_threshold_pp=2.0, delay_margin=1.0),
        evaluate_h3(good, expected_seeds=seeds, missing_records=absent, min_effect_pp=1.0),
        evaluate_h4(good, {"Q2": good}, expected_seeds=seeds, missing_records=absent, h1_status="supported"),
        evaluate_equivalence(good, expected_seeds=seeds, missing_records=absent, margin_pp=2.0),
    ]
    for v in verdicts:
        assert v["status"] == "incomplete", v["hypothesis"]
        assert v["missing_seeds"] == [] and v["missing_records"] == absent
    assert "missing_records" not in evaluate_h1(good, expected_seeds=seeds, missing_records=())
    assert {v["status"] for v in verdicts} <= set(DECISION_STATUSES)


# ---------------------------------------------------------------------------
# Evaluation engine: prefix equivalence (M16) and suites
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def eval_ctx(tmp_path_factory):
    return EvalContext("run", tmp_path_factory.mktemp("eval"), "diagnostic_dev", "id")


def _non_pooled(records, horizon):
    """Per-episode records of one horizon (``horizon_drop`` needs both horizons and
    exists only in single-pass mode)."""
    return sorted((r for r in records if r["horizon"] == horizon and r["episode_id"] != "pooled" and r["stratum"] != "horizon_drop"),
                  key=lambda r: (r["episode_id"], r["stratum"], r["metric_name"]))


@pytest.mark.parametrize("method", ["sediment", "bayes_known_smoothed", "table_threshold", "gated_delta_single"])
def test_single_pass_prefix_equals_standalone_evaluation(id_env, eval_ctx, method, model_factory):
    episodes = [generate_episode(id_env, 768, master_seed=9, split="diagnostic_dev", episode_index=i) for i in range(2)]
    model = model_factory(method, id_env)
    seed = 11 if method in ("sediment", "gated_delta_single") else None
    cid = config_id(method, {"h": 2} if method == "table_threshold" else None)
    kw = dict(ctx=eval_ctx, method_id=method, config_id=cid, seed=seed, horizons=(256, 768), max_chunk=200)
    single = evaluate_natural_episodes(model, episodes, **kw)
    standalone = evaluate_natural_episodes(model, episodes, standalone=True, **kw)
    for H in (256, 768):
        for field in ("episode_records", "stratum_records", "gate_records"):
            a, b = _non_pooled(getattr(single, field), H), _non_pooled(getattr(standalone, field), H)
            assert a == b and (a or field == "gate_records")
    assert any(r["stratum"] == "horizon_drop" for r in single.episode_records)
    assert any(r["stratum"] == "Q4_stable" and r["horizon"] == 768 for r in single.episode_records)


def test_natural_evaluation_metric_invariants(id_env, eval_ctx, model_factory):
    episodes = [generate_episode(id_env, 512, master_seed=4, split="diagnostic_dev", episode_index=i) for i in range(2)]
    oracle = evaluate_natural_episodes(model_factory("oracle", id_env), episodes, ctx=eval_ctx, method_id="oracle",
                                       config_id="oracle", seed=None, horizons=(512,))
    for r in oracle.episode_records:
        if r["metric_name"] == "accuracy" and r["denominator"]:
            assert r["value"] == 1.0
    sed = evaluate_natural_episodes(model_factory("sediment", id_env), episodes, ctx=eval_ctx, method_id="sediment",
                                    config_id="sediment", seed=11, horizons=(512,))
    # exact denominators agree across methods on the same streams
    key = lambda r: (r["episode_id"], r["stratum"], r["metric_name"])  # noqa: E731
    dens = {key(r): r["denominator"] for r in oracle.episode_records + oracle.stratum_records}
    assert all(dens[key(r)] == r["denominator"] for r in sed.episode_records + sed.stratum_records if key(r) in dens)
    gate = by(sed.gate_records, stratum="observe/all", metric_name="gate_mean", episode_id=episodes[0].episode_id)
    assert gate["denominator"] == int((episodes[0].kind == OBS).sum())
    assert any(r.get("pre_mask_features") for r in sed.gate_records)
    assert "temp_start_vs_permanent_gate_gap" in sed.summary
    slow = [r for r in sed.stratum_records if r["stratum"].startswith("slow_state/")]
    assert {r["horizon"] for r in slow} == {128, 256, 512}
    chance = evaluate_natural_episodes(ChanceReference(id_env.V), episodes, ctx=eval_ctx, method_id="chance",
                                       config_id="chance", seed=None, horizons=(512,))
    acc = by(chance.episode_records, stratum="all_stable", metric_name="accuracy", episode_id=episodes[0].episode_id)
    assert acc["value"] == pytest.approx(1 / 16)


def test_shuffle_intervention_constraints(id_env, eval_ctx, model_factory):
    episodes = [generate_episode(id_env, 256, master_seed=4, split="diagnostic_dev", episode_index=i) for i in range(2)]
    model = model_factory("sediment_shuffle_evidence", id_env)
    kw = dict(ctx=eval_ctx, method_id="sediment_shuffle_evidence", config_id="sediment_shuffle_evidence", seed=11, horizons=(256,))
    res = evaluate_natural_episodes(model, episodes, **kw)
    assert res.summary["shuffle_coverage"]["active_obs_fraction"] > 0
    with pytest.raises(ValueError):
        evaluate_natural_episodes(model, episodes[:1], **kw)
    cases = generate_targeted_suite(id_env, master_seed=1, split="diagnostic_dev", num_cases=1, burst_lengths=(1,), distractor_counts=(0,))
    with pytest.raises(ValueError):
        evaluate_targeted_suite(model, cases, **{k: v for k, v in kw.items() if k != "horizons"})


def test_targeted_suite_records(id_env, eval_ctx, model_factory):
    cases = generate_targeted_suite(id_env, master_seed=1, split="diagnostic_dev", num_cases=1, distractor_counts=(0, 8))
    res = evaluate_targeted_suite(model_factory("table_threshold", id_env), cases, ctx=eval_ctx, method_id="table_threshold",
                                  config_id="table_threshold__h=2", seed=None)
    delays = [r for r in res.stratum_records if r["metric_name"] == "adaptation_delay"]
    assert len(delays) == 10 and all(r["branch"] == "permanent" for r in delays)
    assert all(r["value"] == 2.0 and not r["censored"] for r in delays)  # h = 2 commits on the second observation
    summary = res.summary["targeted"]
    assert summary["delay_pooled"]["restricted_mean_delay"] == 2.0
    assert summary["h2_temporary_retention"] is None  # dc = 32 cells absent
    assert set(summary["delay_by_distractor_count"]) == {"0", "8"}
    ret = [r for r in res.stratum_records if r["metric_name"] == "temporary_retention" and r["episode_id"] != "pooled"]
    assert len(ret) == 10 and all(r["probe_count"] == r["burst_length"] == r["denominator"] for r in ret)
    assert not any(r["metric_name"] == "stable_nll" for r in res.stratum_records)  # N/A for the table
    recovery = [r for r in res.stratum_records if r["metric_name"] == "recovery_accuracy"]
    assert len(recovery) == 10 and all(r["denominator"] == 32 - int(r["stratum"].split("/")[1][1:]) for r in recovery)
    compact = evaluate_targeted_suite(model_factory("table_threshold", id_env), cases, ctx=eval_ctx, method_id="table_threshold",
                                      config_id="table_threshold__h=2", seed=None, per_case=False)
    assert all(r["episode_id"] == "pooled" and r["stratum"].startswith("targeted_summary") for r in compact.stratum_records)
    assert compact.summary["targeted"] == summary


def test_paired_prefix_suite_records(id_env, eval_ctx, model_factory):
    cases = generate_paired_prefix_suite(id_env, master_seed=1, split="diagnostic_dev", num_cases=1)
    res = evaluate_paired_prefix_suite(model_factory("bayes_known_smoothed", id_env), cases, ctx=eval_ctx,
                                       method_id="bayes_known_smoothed", config_id="bayes_known_smoothed", seed=None)
    pre = [r for r in res.stratum_records if r["stratum"].endswith("pre_divergence") and r["metric_name"] == "nll_mix"]
    assert sorted(r["denominator"] for r in pre) == [1, 2, 4, 8]
    assert all(r["value"] is not None and r["value"] > 0 for r in pre)
    curves = [r for r in res.stratum_records if r["stratum"].startswith("paired_prefix_curve/m1/")]
    assert {r["probe"] for r in curves} == {1, 2, 3, 4, 5}


def test_idle_gap_suite_verified_and_scored(id_env, eval_ctx, model_factory):
    episodes = build_idle_gap_episodes(id_env, master_seed=2, split="diagnostic_dev", num_cases=1, gaps=(0, 32, 128))
    assert len(episodes) == 8 and all(e.gaps == (0, 32, 128) for e in episodes)
    res = evaluate_idle_gap_suite(model_factory("table_threshold", id_env), episodes, ctx=eval_ctx, method_id="table_threshold",
                                  config_id="table_threshold__h=2", seed=None)
    summary = res.summary["idle_gap"]
    assert len(summary) == 8
    for cell in summary.values():
        assert cell["128"]["conditional_coverage"][1] == 1
        assert cell["0"]["persistence"] == (1.0, 1)
    bad_manifest = {"episodes": [{"episode_index": e.spec.episode_index, "streams": {"G128": {"public_stream_hash": "0"}}} for e in episodes]}
    with pytest.raises(AssertionError):
        build_idle_gap_episodes(id_env, master_seed=2, split="diagnostic_dev", num_cases=1, gaps=(0, 32, 128), manifest_section=bad_manifest)


def test_diagnostic_suites_refuse_streams_of_another_split_or_environment(id_env, eval_ctx, model_factory, tmp_path):
    """Every suite checks each stream's split and environment against the context
    before inference."""
    model = model_factory("table_threshold", id_env)
    kw = dict(method_id="table_threshold", config_id="table_threshold__h=2", seed=None)
    targeted = generate_targeted_suite(id_env, master_seed=1, split="diagnostic_pilot", num_cases=1, burst_lengths=(1,), distractor_counts=(0,))
    paired = generate_paired_prefix_suite(id_env, master_seed=1, split="diagnostic_pilot", num_cases=1)
    idle = build_idle_gap_episodes(id_env, master_seed=2, split="diagnostic_pilot", num_cases=1, gaps=(0, 32))
    other_env = EvalContext("run", tmp_path, "diagnostic_pilot", "id_orthogonal")
    for ctx in (eval_ctx, other_env):  # wrong split; right split but wrong environment
        with pytest.raises(ValueError, match="targeted"):
            evaluate_targeted_suite(model, targeted, ctx=ctx, **kw)
        with pytest.raises(ValueError, match="paired_prefix"):
            evaluate_paired_prefix_suite(model, paired, ctx=ctx, **kw)
        with pytest.raises(ValueError, match="idle_gap"):
            evaluate_idle_gap_suite(model, idle, ctx=ctx, **kw)
    matching = EvalContext("run", tmp_path, "diagnostic_pilot", "id")
    assert evaluate_targeted_suite(model, targeted, ctx=matching, **kw).stratum_records


def test_two_path_natural_evaluation_writes_mix_records(id_env, eval_ctx, model_factory):
    episodes = [generate_episode(id_env, 512, master_seed=4, split="diagnostic_dev", episode_index=i) for i in range(2)]
    res = evaluate_natural_episodes(model_factory("sediment_twopath", id_env), episodes, ctx=eval_ctx, method_id="sediment_twopath",
                                    config_id="sediment_twopath", seed=11, horizons=(512,))
    mix = by(res.gate_records, stratum="observe/all", metric_name="mix_mean", episode_id=episodes[0].episode_id)
    assert mix["denominator"] == int((episodes[0].kind == OBS).sum()) and 0 < mix["value"] < 1
    assert by(res.gate_records, stratum="observe/all", metric_name="gate_mean", episode_id=episodes[0].episode_id)
    dual = evaluate_natural_episodes(model_factory("sediment", id_env), episodes, ctx=eval_ctx, method_id="sediment",
                                     config_id="sediment", seed=11, horizons=(512,))
    assert not any(r["metric_name"] == "mix_mean" for r in dual.gate_records)


def test_h1_rule_rows_are_descriptive_and_per_seed_differences_pair_like_the_bootstrap():
    seeds = (11, 23)
    for diffs in ([0.005] * 10, [0.1, -0.1] * 5, [-0.03] * 10):
        r = _diff_result(diffs)
        v = describe_difference(r, expected_seeds=seeds, missing_records=(), hypothesis="H1-rule/dual_twopath_rule")
        assert v["status"] == "descriptive" and "threshold_pp" not in v
        assert v["estimate_pp"] == pytest.approx(100 * np.mean(diffs)) and v["ci_pp"] == list(r.ci_pp)
    assert describe_difference(_diff_result([0.01] * 10), expected_seeds=(11, 23, 37), missing_records=(),
                               hypothesis="H1-rule/table_refute")["status"] == "incomplete"
    assert "descriptive" in DECISION_STATUSES

    a = EpisodeMatrix.from_values(np.array([[0.6, 0.8, np.nan], [0.5, 0.5, 0.5]]), seeds=seeds)
    b = EpisodeMatrix.from_values(np.array([[0.5, 0.5, 0.5]]))
    assert per_seed_differences(a, b) == pytest.approx({"11": 0.2, "23": 0.0})
    paired = EpisodeMatrix.from_values(np.array([[0.6, 0.6, 0.6], [0.4, 0.4, 0.4]]), seeds=seeds)
    assert per_seed_differences(a, paired) == pytest.approx({"11": 0.1, "23": 0.1})
    with pytest.raises(ValueError, match="pair"):
        per_seed_differences(a, EpisodeMatrix.from_values(np.zeros((2, 3)), seeds=(11, 41)))
