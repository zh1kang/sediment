"""TBPTT training, checkpoints, resume, validation helpers, and the selection gate (research.md 6, 10)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

from sediment.data import EventKind, PublicEventBatch, collate_episodes, generate_episode
from sediment.evaluate import (
    EvalContext,
    SelectionGateError,
    build_sediment_interventions,
    compute_validation_mean_gate,
    evaluate_natural_episodes,
    load_verified_selection,
    record_failure,
    seal,
    select_baselines_from_validation,
    selected_config_ids,
    selection_pool,
)
from sediment.io import read_json, read_jsonl, write_json_atomic
from sediment.models import GRIDS, MODEL_ROSTER, ORIGINAL_PRINCIPAL_FAMILIES, select_view
from sediment.models import config_id as make_config_id
from sediment.train import (
    CheckpointError,
    deterministic_algorithms,
    evaluate_validation,
    full_episode_bptt,
    learned_config_id,
    load_checkpoint,
    load_trained_model,
    parameter_checksum,
    query_loss,
    resolve_device,
    final_quarter_window,
    train_model,
    validation_episodes,
    validation_long_episodes,
)

OBS, QC, QS = int(EventKind.OBSERVE), int(EventKind.QUERY_CURRENT), int(EventKind.QUERY_STABLE)


@pytest.fixture(scope="module")
def smoke4(smoke_config):
    """Smoke configuration with validation after steps 2 and 4."""
    return dataclasses.replace(smoke_config, training=dataclasses.replace(smoke_config.training, val_eval_steps=(2, 4)))


def _delayed_query_batch(d_k=4, V=4):
    """obs(k0, 1), obs(k1, 2), obs(k1, 2), QUERY_STABLE(k0) with orthonormal keys."""
    keys = torch.eye(d_k)[:2]
    kind = torch.tensor([[OBS, OBS, OBS, QS]])
    key_vector = torch.stack([keys[0], keys[1], keys[1], keys[0]])[None]
    value = torch.tensor([[1, 2, 2, -1]])
    return PublicEventBatch(kind=kind, key_vector=key_vector, value=value), torch.tensor([[-1, -1, -1, 1]])


def test_resolve_device_never_auto_selects_mps():
    dev = resolve_device("auto")
    assert dev.type == ("cuda" if torch.cuda.is_available() else "cpu")
    assert resolve_device("cpu").type == "cpu"
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_deterministic_mode_is_scoped():
    prev = torch.are_deterministic_algorithms_enabled()
    with deterministic_algorithms() as det:
        assert torch.are_deterministic_algorithms_enabled()
    assert det["enabled"] and det["exceptions"] == []
    assert torch.are_deterministic_algorithms_enabled() == prev


def test_delayed_stable_query_gives_finite_nonzero_gate_gradient(environments, model_factory):
    env = dataclasses.replace(environments["smoke"], V=4, d_k=4)
    model = model_factory("sediment", env)
    batch, target = _delayed_query_batch()
    logits, _, _ = model(batch)
    q = query_loss(logits, batch.kind, target)
    assert (q.n_current, q.n_stable) == (0, 1) and q.ce_current is None
    q.loss.backward()
    grads = [p.grad for p in model.gate.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0


def test_query_loss_weighting():
    logits = torch.randn(1, 4, 3)
    kind = torch.tensor([[QC, QS, QS, OBS]])
    target = torch.tensor([[0, 1, 2, -1]])
    q = query_loss(logits, kind, target)
    ce = torch.nn.functional.cross_entropy
    expected = 0.5 * ce(logits[0, :1], target[0, :1]) + 0.5 * ce(logits[0, 1:3], target[0, 1:3])
    assert torch.allclose(q.loss, expected)
    assert query_loss(logits, torch.full((1, 4), OBS), target).loss is None


def test_private_labels_never_enter_forward(smoke_config, model_factory):
    env = smoke_config.main_environment
    model = model_factory("sediment", env)
    eps = [generate_episode(env, 64, master_seed=1, split="diagnostic_dev", episode_index=i) for i in range(2)]
    col = collate_episodes(eps)
    view = select_view(col, "sediment")
    assert view.opaque_key_id is None and view.key_vector_wide is None
    logits_a, state_a, _ = model(view)
    scrambled = dataclasses.replace(
        col, private=dataclasses.replace(col.private, target=torch.randint_like(col.private.target, 0, env.V),
                                         stable_value=torch.zeros_like(col.private.stable_value)),
    )
    logits_b, state_b, _ = model(select_view(scrambled, "sediment"))
    assert torch.equal(logits_a, logits_b) and state_a.equal(state_b)
    # Only the loss reads targets: the loss changes, the logits do not.
    la = query_loss(logits_a, col.kind, col.private.target).loss
    lb = query_loss(logits_b, col.kind, scrambled.private.target).loss
    assert not torch.equal(la, lb)


def test_tbptt_detach_blocks_gradient_across_segments(environments, model_factory):
    env = dataclasses.replace(environments["smoke"], V=4, d_k=4)
    model = model_factory("sediment", env)
    batch, target = _delayed_query_batch()
    seg1, seg2 = batch.window(0, 1), batch.window(1, 4)
    for detach, expect_grad in ((True, False), (False, True)):
        model.zero_grad()
        state0 = model.initial_state(1)
        S0 = torch.zeros_like(state0.S, requires_grad=True)
        _, state1, _ = model(seg1, state0.replace(S=S0))
        carried = state1.detach() if detach else state1
        if detach:
            assert carried.equal(state1)  # values preserved
        logits, _, _ = model(seg2, carried)
        query_loss(logits, seg2.kind, target[:, 1:]).loss.backward()
        assert (S0.grad is not None and bool(S0.grad.abs().sum() > 0)) == expect_grad
        first_layer = model.gate.net[0].weight.grad
        # With detach, the only gate gradient path is through the segment-2 writes,
        # which never touch the queried key: the gate receives zero gradient.
        assert (first_layer is not None and bool(first_layer.abs().sum() > 0)) == expect_grad


def test_tiny_overfit_reduces_stable_nll(environments, model_factory, smoke_config):
    """Repeated (observe, stable query) pairs on orthonormal keys: the stable-query NLL
    strictly decreases under the default optimizer (sanity check, not evidence for H1)."""
    env = dataclasses.replace(environments["smoke"], V=4, d_k=4)
    model = model_factory("sediment", env)
    keys = torch.eye(4)
    seq = [(kind, k, v) for _ in range(4) for k, v in ((0, 1), (1, 2), (2, 3)) for kind in (OBS, QS)]
    batch = PublicEventBatch(
        kind=torch.tensor([[e[0] for e in seq]]),
        key_vector=torch.stack([keys[e[1]] for e in seq])[None],
        value=torch.tensor([[e[2] if e[0] == OBS else -1 for e in seq]]),
    )
    target = torch.tensor([[e[2] for e in seq]])
    t = smoke_config.training
    opt = torch.optim.AdamW(model.parameters(), lr=t.lr, betas=t.betas, eps=t.eps, weight_decay=t.weight_decay)
    losses = []
    for _ in range(20):
        logits, _, _ = model(batch)
        loss = query_loss(logits, batch.kind, target).loss
        losses.append(float(loss.detach()))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert all(b < a for a, b in zip(losses, losses[1:]))
    assert losses[-1] < 0.8 * losses[0]


def test_training_run_artifacts_and_weights_only_checkpoints(smoke4, tmp_path):
    out = tmp_path / "sediment"
    res = train_model(smoke4, "sediment", 11, out)
    assert res.completed and res.steps == 4 and res.best_step in (2, 4)
    assert res.counters["skipped_steps"] == 0 and res.determinism["enabled"]
    for name in ("initial", "best", "final"):
        ckpt = torch.load(out / "checkpoints" / f"{name}.pt", map_location="cpu", weights_only=True)
        assert ckpt["method_id"] == "sediment" and ckpt["config_id"] == "sediment" and ckpt["seed"] == 11
        assert ckpt["config_hash"] == smoke4.config_hash()
        assert {"step", "batch_idx", "episode_counter", "model_state_dict", "optimizer_state_dict", "val_manifest_hash",
                "best_val_nll", "best_step", "rng_state"} <= set(ckpt)
    assert load_checkpoint(out / "checkpoints/initial.pt", method_id="sediment", config_id="sediment")["step"] == 0
    with pytest.raises(CheckpointError):
        load_checkpoint(out / "checkpoints/best.pt", method_id="dual_instant", config_id="sediment")
    with pytest.raises(CheckpointError):
        load_checkpoint(out / "checkpoints/best.pt", method_id="sediment", config_id="sediment__lr=0.01")
    done = read_json(out / ".done")
    assert done["config_hash"] == smoke4.config_hash() and done["schema_version"] == "1.0.0"
    assert done["provenance"] == res.provenance
    assert {"git_commit", "git_dirty", "torch_threads", "device", "wall_s", "finished_utc"} <= set(done["provenance"])
    val = read_jsonl(out / "validation_metrics.jsonl")
    assert [r["step"] for r in val] == [2, 4]
    best = min(val, key=lambda r: (r["stable_nll_macro"], r["step"]))
    assert best["step"] == res.best_step
    train = read_jsonl(out / "train_metrics.jsonl")
    assert [r["step"] for r in train] == [1, 2, 3, 4] and all(np.isfinite(r["loss"]) for r in train)
    # Completed runs are not retrained or overwritten.
    again = train_model(smoke4, "sediment", 11, out)
    assert again.completed and again.steps == 4
    model = load_trained_model(out / "checkpoints/best.pt", method_id="sediment", config_id="sediment", seed=11, config=smoke4)
    assert not model.training and not any(p.requires_grad for p in model.parameters())


def test_batch_boundary_resume_matches_uninterrupted(smoke4, tmp_path):
    full = tmp_path / "full"
    part = tmp_path / "part"
    train_model(smoke4, "sediment", 11, full)
    first = train_model(smoke4, "sediment", 11, part, max_batches=2)
    assert not first.completed and first.steps == 2
    with pytest.raises(CheckpointError):
        train_model(smoke4, "sediment", 11, part)  # refuses to overwrite without resume
    with pytest.raises(CheckpointError, match="batch"):
        train_model(smoke4, "sediment", 11, part, resume_from=part / "checkpoints/best.pt")  # saved inside a batch
    resumed = train_model(smoke4, "sediment", 11, part, resume_from=part / "checkpoints/last.pt")
    assert resumed.completed and resumed.steps == 4
    a = torch.load(full / "checkpoints/final.pt", weights_only=True)
    b = torch.load(part / "checkpoints/final.pt", weights_only=True)
    for k in a["model_state_dict"]:
        assert torch.equal(a["model_state_dict"][k], b["model_state_dict"][k])
    sa, sb = a["optimizer_state_dict"]["state"], b["optimizer_state_dict"]["state"]
    assert all(torch.equal(sa[i][k], sb[i][k]) for i in sa for k in sa[i])
    assert (a["best_step"], a["best_val_nll"], a["batch_idx"], a["episode_counter"]) == (
        b["best_step"], b["best_val_nll"], b["batch_idx"], b["episode_counter"])
    for name in ("train_metrics.jsonl", "validation_metrics.jsonl"):
        assert read_jsonl(full / name) == read_jsonl(part / name)


def test_lr_override_config_id_and_full_bptt(smoke_config, tmp_path):
    t = smoke_config.training
    assert learned_config_id("sediment", t) == "sediment"
    assert learned_config_id("sediment", t, lr=1e-2) == "sediment__lr=0.01"
    full = full_episode_bptt(t, 64)
    assert full.seg_len == 64 and full.train_lengths == (64,)
    cfg = dataclasses.replace(smoke_config, training=full)
    res = train_model(cfg, "dual_trainable_constant", 11, tmp_path / "c", lr=1e-2)
    assert res.config_id == "dual_trainable_constant__lr=0.01" and res.lr == 1e-2 and res.completed
    ckpt = torch.load(tmp_path / "c/checkpoints/final.pt", weights_only=True)
    assert ckpt["optimizer_state_dict"]["param_groups"][0]["lr"] == 1e-2


def test_validation_is_frozen_and_from_zero_state(smoke_config, model_factory):
    env = smoke_config.main_environment
    eps = validation_episodes(smoke_config)
    assert len(eps) == 4 and all(ep.split == "validation" and ep.length == 64 for ep in eps)
    col = collate_episodes(eps)
    model = model_factory("sediment", env)
    model.train()
    before = parameter_checksum(model)
    a, b = evaluate_validation(model, col), evaluate_validation(model, col)
    assert a == b and parameter_checksum(model) == before and model.training
    assert a["stable_queries"] > 0 and a["stable_nll_macro"] is not None
    table = evaluate_validation(model_factory("table_threshold", env), col)
    assert table["stable_nll_macro"] is None and table["stable_accuracy_macro"] is not None


def test_validation_long_final_quarter_window(smoke_config, model_factory):
    env = smoke_config.main_environment
    eps = validation_long_episodes(smoke_config)
    assert len(eps) == 2 and all(ep.split == "validation_long" and ep.length == 256 for ep in eps)
    assert {ep.episode_id for ep in eps}.isdisjoint({ep.episode_id for ep in validation_episodes(smoke_config)})
    assert final_quarter_window(256) == (192, 256)
    col = collate_episodes(eps)
    model = model_factory("dual_fixed", env)
    window = evaluate_validation(model, col, window=(192, 256))
    whole = evaluate_validation(model, col)
    assert window["window"] == [192, 256] and whole["window"] == [0, 256]
    with torch.no_grad():
        logits, _, _ = model(col.public_neural)
    accs = []
    for b in range(2):
        rows = torch.nonzero(col.kind[b, 192:] == QS).flatten() + 192
        accs.append(float((logits[b, rows].argmax(-1) == col.private.target[b, rows]).double().mean()))
    assert window["stable_accuracy_macro"] == pytest.approx(sum(accs) / 2, rel=1e-12)
    assert window["stable_queries"] < whole["stable_queries"]
    with pytest.raises(ValueError):
        evaluate_validation(model, col, window=(192, 300))
    with pytest.raises(ValueError):
        final_quarter_window(250)


def test_validation_mean_gate_and_interventions(smoke_config, model_factory):
    env = smoke_config.main_environment
    eps = validation_episodes(smoke_config)
    model = model_factory("sediment", env)
    col = collate_episodes(eps)
    with torch.no_grad():
        _, _, diag = model(select_view(col, "sediment"), diagnostics="full")
    manual = float(diag["gate"][diag["observe"]].double().mean())
    assert compute_validation_mean_gate(model, eps) == pytest.approx(manual, rel=1e-12)
    iv = build_sediment_interventions(model, seed=11, val_episodes=eps)
    assert iv.validation_mean_gate == pytest.approx(manual, rel=1e-12)
    assert iv.mean_write_matched.gate.mean_g == pytest.approx(manual, rel=1e-12)
    assert iv.shuffle_evidence.method_id == "sediment_shuffle_evidence"
    for p_src, p_dst in zip(model.gate.parameters(), iv.shuffle_evidence.gate.parameters()):
        assert torch.equal(p_src, p_dst)
    with pytest.raises(ValueError):
        compute_validation_mean_gate(model_factory("dual_instant", env), eps)


def _cand(method_id, config_id, acc, nll, *, seed=None, split="validation"):
    return {"method_id": method_id, "config_id": config_id, "seed": seed, "split": split,
            "stable_accuracy_macro": acc, "stable_nll_macro": nll}


def _full_candidates(overrides=(), *, seeds=(11, 23), acc=0.1, nll=5.0):
    """Every registered validation candidate on both splits with a low filler score,
    then ``overrides`` (same split, config id and seed replace a filler row)."""
    rows = {}
    for split in ("validation", "validation_long"):
        for family, grid in GRIDS.items():
            for params in grid:
                cid = make_config_id(family, params)
                rows[(split, cid, None)] = _cand(family, cid, acc, nll if MODEL_ROSTER[family].probabilistic else None, split=split)
        for seed in seeds:
            rows[(split, "dual_trainable_constant", seed)] = _cand("dual_trainable_constant", "dual_trainable_constant", acc, nll,
                                                                   seed=seed, split=split)
    for c in overrides:
        rows[(c["split"], c["config_id"], c["seed"])] = c
    return list(rows.values())


def test_selection_rule_and_immutability(tmp_path):
    original = [
        _cand("dual_fixed", "dual_fixed__c=0.5", 0.8, 0.6),
        _cand("dual_fixed", "dual_fixed__c=0.25", 0.8, 0.6),
        _cand("dual_threshold", "dual_threshold__h=2", 0.8, 0.7),
        _cand("dual_surprise", "dual_surprise__b=2__c0=0.25", 0.7, 0.1),
        _cand("dual_trainable_constant", "dual_trainable_constant", 0.9, 0.5, seed=11),
        _cand("dual_trainable_constant", "dual_trainable_constant", 0.6, 0.5, seed=23),
        _cand("table_threshold", "table_threshold__h=3", 0.85, None),
        _cand("table_threshold", "table_threshold__h=2", 0.85, None),
        _cand("sediment", "sediment", 0.99, 0.01, seed=11),
        # Registered by amendment 1.1.0 only: never in the original pool.
        _cand("dual_novelty", "dual_novelty__g_hi=0.5__g_lo=0.08", 0.99, 0.01),
        _cand("dual_fixed", "dual_fixed__c=0.05", 0.95, 0.1),
        _cand("dual_fixed", "dual_fixed__c=0.07", 0.95, 0.1),
        _cand("table_refute", "table_refute__h=9", 0.99, None),
        _cand("dual_twopath_rule", "dual_twopath_rule__h=9", 0.99, 0.01),
    ]
    long = [
        _cand("dual_fixed", "dual_fixed__c=0.1", 0.7, 0.9, split="validation_long"),
        _cand("dual_fixed", "dual_fixed__c=0.07", 0.72, 0.8, split="validation_long"),
        _cand("dual_novelty", "dual_novelty__g_hi=0.35__g_lo=0.03", 0.72, 0.7, split="validation_long"),
        _cand("dual_trainable_constant", "dual_trainable_constant", 0.6, 0.5, seed=11, split="validation_long"),
        _cand("dual_trainable_constant", "dual_trainable_constant", 0.6, 0.5, seed=23, split="validation_long"),
        _cand("table_threshold", "table_threshold__h=12", 0.5, None, split="validation_long"),
        _cand("table_threshold", "table_threshold__h=1", 0.6, None, split="validation_long"),
        _cand("table_refute", "table_refute__h=9", 0.8, None, split="validation_long"),
        _cand("table_refute", "table_refute__h=8", 0.8, None, split="validation_long"),
        _cand("dual_twopath_rule", "dual_twopath_rule__h=9", 0.75, 0.6, split="validation_long"),
        _cand("dual_twopath_rule", "dual_twopath_rule__h=8", 0.75, 0.5, split="validation_long"),
        _cand("sediment_twopath", "sediment_twopath", 0.99, 0.01, seed=11, split="validation_long"),
    ]
    cands = _full_candidates(original + long)
    sel = select_baselines_from_validation(cands, out_path=tmp_path / "selection.json", expected_seeds=(11, 23))
    orig = sel["original"]
    # constant: mean 0.75 < 0.8; accuracy tie -> NLL tie -> lexicographic config id
    assert orig["principal"]["config_id"] == "dual_fixed__c=0.25"
    assert orig["table_threshold"]["config_id"] == "table_threshold__h=2"
    assert {c["method_id"] for c in orig["principal_ranking"]} == set(ORIGINAL_PRINCIPAL_FAMILIES)
    assert not {"dual_fixed__c=0.05", "dual_fixed__c=0.07"} & {c["config_id"] for c in orig["principal_ranking"]}
    assert orig["split"] == "validation" and "table_refute" not in orig and "dual_twopath_rule" not in orig
    lng = sel["long"]
    # accuracy tie at 0.72 -> NLL: dual_novelty wins; the extended dual_fixed grid is eligible
    assert lng["principal"]["config_id"] == "dual_novelty__g_hi=0.35__g_lo=0.03"
    assert [c["config_id"] for c in lng["principal_ranking"]][:2] == ["dual_novelty__g_hi=0.35__g_lo=0.03", "dual_fixed__c=0.07"]
    assert all(c["method_id"] != "sediment_twopath" for c in lng["principal_ranking"])
    assert lng["table_threshold"]["config_id"] == "table_threshold__h=1"
    assert lng["table_refute"]["config_id"] == "table_refute__h=8"  # accuracy tie -> config_id (no NLL)
    assert lng["dual_twopath_rule"]["config_id"] == "dual_twopath_rule__h=8"  # accuracy tie -> NLL
    assert lng["split"] == "validation_long" and lng["window"] == "final quarter [3L/4, L)"
    assert selected_config_ids(sel) == sorted({
        "dual_fixed__c=0.25", "table_threshold__h=2", "dual_novelty__g_hi=0.35__g_lo=0.03", "table_threshold__h=1",
        "table_refute__h=8", "dual_twopath_rule__h=8",
    })
    assert selection_pool(sel, "long") is sel["long"]
    assert select_baselines_from_validation(cands, out_path=tmp_path / "selection.json", expected_seeds=(11, 23)) == sel
    changed = [dict(c, stable_accuracy_macro=0.95) if c["config_id"] == "dual_threshold__h=2" else c for c in cands]
    with pytest.raises(FileExistsError):
        select_baselines_from_validation(changed, out_path=tmp_path / "selection.json", expected_seeds=(11, 23))
    with pytest.raises(SelectionGateError, match=r"validation\|dual_trainable_constant\|37"):
        select_baselines_from_validation(cands, out_path=tmp_path / "other.json", expected_seeds=(11, 23, 37))
    only_validation = [c for c in cands if c["split"] == "validation"]
    with pytest.raises(SelectionGateError, match="refusing to seal"):  # each selection needs its own validation scores
        select_baselines_from_validation(only_validation, out_path=tmp_path / "only_original.json", expected_seeds=(11, 23))
    with pytest.raises(ValueError, match="unknown split"):
        select_baselines_from_validation([dict(c, split="pilot_eval") for c in cands], out_path=tmp_path / "bad.json",
                                         expected_seeds=(11, 23))
    assert not (tmp_path / "other.json").exists() and not (tmp_path / "only_original.json").exists()


@pytest.mark.parametrize(("split", "config_id", "seed"), [
    ("validation", "dual_fixed__c=0.05", None),  # extended grid point, needed on both splits
    ("validation_long", "dual_novelty__g_hi=0.5__g_lo=0.08", None),
    ("validation", "table_refute__h=12", None),
    ("validation_long", "dual_twopath_rule__h=7", None),
    ("validation_long", "dual_trainable_constant", 23),
])
def test_selection_refuses_to_seal_an_incomplete_candidate_set(tmp_path, split, config_id, seed):
    full = _full_candidates()
    sel = select_baselines_from_validation(full, out_path=tmp_path / "full.json", expected_seeds=(11, 23))
    assert sel["long"]["principal"]["config_id"]
    partial = [c for c in full if (c["split"], c["config_id"], c["seed"]) != (split, config_id, seed)]
    assert len(partial) == len(full) - 1
    with pytest.raises(SelectionGateError, match="refusing to seal"):
        select_baselines_from_validation(partial, out_path=tmp_path / "partial.json", expected_seeds=(11, 23))
    assert not (tmp_path / "partial.json").exists()


def test_selection_pool_reads_protocol_1_0_0_selections():
    legacy = {"principal": {"config_id": "dual_fixed__c=0.03"}, "table_threshold": {"config_id": "table_threshold__h=12"}}
    assert selection_pool(legacy, "original") is legacy
    assert selected_config_ids(legacy) == ["dual_fixed__c=0.03", "table_threshold__h=12"]
    with pytest.raises(KeyError):
        selection_pool(legacy, "long")


def test_selection_gate_blocks_confirm_test_until_selection(environments, model_factory, tmp_path):
    env = environments["smoke"]
    eps = [generate_episode(env, 64, master_seed=1, split="confirm_test", episode_index=i) for i in range(2)]
    model = model_factory("dual_fixed", env)
    kw = dict(method_id="dual_fixed", config_id="dual_fixed__c=0.25", seed=None, horizons=(64,))
    ctx = EvalContext("run", tmp_path, "confirm_test", "smoke")
    with pytest.raises(SelectionGateError):
        evaluate_natural_episodes(model, eps, ctx=ctx, **kw)
    protocol = seal({"schema_version": "1.0.0", "statistics_seed": 20260101}, "protocol_sha256")
    write_json_atomic(tmp_path / "protocol.json", protocol)
    with pytest.raises(SelectionGateError):
        evaluate_natural_episodes(model, eps, ctx=ctx, **kw)  # protocol alone is not enough
    select_baselines_from_validation(_full_candidates(), out_path=tmp_path / "selection.json", expected_seeds=(11, 23),
                                     protocol=protocol)
    assert load_verified_selection(tmp_path)["protocol_sha256"] == protocol["protocol_sha256"]
    assert evaluate_natural_episodes(model, eps, ctx=ctx, **kw).episode_records
    for split in ("confirm_ood_long_bursts", "diagnostic_confirm"):
        with pytest.raises(SelectionGateError):
            evaluate_natural_episodes(model, eps, ctx=EvalContext("run", tmp_path / "empty", split, "smoke"), **kw)
    tampered = read_json(tmp_path / "selection.json")
    tampered["original"]["principal"]["config_id"] = "dual_fixed__c=1"
    write_json_atomic(tmp_path / "selection.json", tampered)
    with pytest.raises(SelectionGateError):
        evaluate_natural_episodes(model, eps, ctx=ctx, **kw)


def test_failure_recorder(tmp_path):
    try:
        raise FloatingPointError("nan loss")
    except FloatingPointError as exc:
        rec = record_failure(tmp_path, run_id="r", failure_class="numerical", method_id="sediment", config_id="sediment",
                             seed=11, stage="train", exc=exc)
    rows = read_jsonl(tmp_path / "failures.jsonl")
    assert rows == [rec] and rec["exception_type"] == "FloatingPointError" and "nan loss" in rec["traceback_tail"]
    with pytest.raises(ValueError):
        record_failure(tmp_path, run_id="r", failure_class="other", method_id=None, config_id=None, seed=None, stage="x", exc=ValueError())


def test_done_records_provenance_and_old_done_files_stay_valid(smoke4, tmp_path):
    out = tmp_path / "unit"
    source = {"git_commit": "0123abc", "git_dirty": False}
    res = train_model(smoke4, "dual_trainable_constant", 11, out, source=source)
    prov = read_json(out / ".done")["provenance"]
    assert prov["git_commit"] == "0123abc" and prov["git_dirty"] is False
    assert prov["torch_threads"] == torch.get_num_threads() and prov["device"] == "cpu" and prov["wall_s"] > 0
    assert res.provenance == prov
    assert train_model(smoke4, "dual_trainable_constant", 11, out).provenance == prov  # read back, not retrained

    done = read_json(out / ".done")
    write_json_atomic(out / ".done", {k: v for k, v in done.items() if k != "provenance"})  # written before provenance
    assert train_model(smoke4, "dual_trainable_constant", 11, out).provenance == {}
    write_json_atomic(out / ".done", dict(done, seed=23))
    with pytest.raises(CheckpointError, match="different configuration"):
        train_model(smoke4, "dual_trainable_constant", 11, out)


def test_resumed_training_sums_wall_time(smoke4, tmp_path):
    part = tmp_path / "part"
    train_model(smoke4, "sediment", 11, part, max_batches=2)
    first = torch.load(part / "checkpoints/last.pt", weights_only=True)["train_wall_s"]
    assert first > 0
    resumed = train_model(smoke4, "sediment", 11, part, resume_from=part / "checkpoints/last.pt")
    assert resumed.completed and resumed.provenance["wall_s"] > first
