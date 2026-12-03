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
)
from sediment.io import read_json, read_jsonl, write_json_atomic
from sediment.models import select_view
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
    train_model,
    validation_episodes,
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


def test_selection_rule_and_immutability(tmp_path):
    cands = [
        {"method_id": "dual_fixed", "config_id": "dual_fixed__c=0.5", "seed": None, "stable_accuracy_macro": 0.8, "stable_nll_macro": 0.6},
        {"method_id": "dual_fixed", "config_id": "dual_fixed__c=0.25", "seed": None, "stable_accuracy_macro": 0.8, "stable_nll_macro": 0.6},
        {"method_id": "dual_threshold", "config_id": "dual_threshold__h=2", "seed": None, "stable_accuracy_macro": 0.8, "stable_nll_macro": 0.7},
        {"method_id": "dual_surprise", "config_id": "dual_surprise__b=2__c0=0.25", "seed": None, "stable_accuracy_macro": 0.7, "stable_nll_macro": 0.1},
        {"method_id": "dual_trainable_constant", "config_id": "dual_trainable_constant", "seed": 11, "stable_accuracy_macro": 0.9, "stable_nll_macro": 0.5},
        {"method_id": "dual_trainable_constant", "config_id": "dual_trainable_constant", "seed": 23, "stable_accuracy_macro": 0.6, "stable_nll_macro": 0.5},
        {"method_id": "table_threshold", "config_id": "table_threshold__h=3", "seed": None, "stable_accuracy_macro": 0.85, "stable_nll_macro": None},
        {"method_id": "table_threshold", "config_id": "table_threshold__h=2", "seed": None, "stable_accuracy_macro": 0.85, "stable_nll_macro": None},
        {"method_id": "sediment", "config_id": "sediment", "seed": 11, "stable_accuracy_macro": 0.99, "stable_nll_macro": 0.01},
    ]
    sel = select_baselines_from_validation(cands, out_path=tmp_path / "selection.json", expected_seeds=(11, 23))
    # constant: mean 0.75 < 0.8; accuracy tie -> NLL tie -> lexicographic config id
    assert sel["principal"]["config_id"] == "dual_fixed__c=0.25"
    assert sel["table_threshold"]["config_id"] == "table_threshold__h=2"
    assert all(c["method_id"] != "sediment" for c in sel["principal_ranking"])
    assert select_baselines_from_validation(cands, out_path=tmp_path / "selection.json", expected_seeds=(11, 23)) == sel
    changed = [dict(c, stable_accuracy_macro=0.95) if c["config_id"] == "dual_threshold__h=2" else c for c in cands]
    with pytest.raises(FileExistsError):
        select_baselines_from_validation(changed, out_path=tmp_path / "selection.json", expected_seeds=(11, 23))
    with pytest.raises(ValueError):
        select_baselines_from_validation(cands, out_path=tmp_path / "other.json", expected_seeds=(11, 23, 37))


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
    cands = [{"method_id": "dual_fixed", "config_id": "dual_fixed__c=0.25", "seed": None, "stable_accuracy_macro": 0.5, "stable_nll_macro": 1.0}]
    select_baselines_from_validation(cands, out_path=tmp_path / "selection.json", protocol=protocol)
    assert load_verified_selection(tmp_path)["protocol_sha256"] == protocol["protocol_sha256"]
    assert evaluate_natural_episodes(model, eps, ctx=ctx, **kw).episode_records
    for split in ("confirm_ood_long_bursts", "diagnostic_confirm"):
        with pytest.raises(SelectionGateError):
            evaluate_natural_episodes(model, eps, ctx=EvalContext("run", tmp_path / "empty", split, "smoke"), **kw)
    tampered = read_json(tmp_path / "selection.json")
    tampered["principal"]["config_id"] = "dual_fixed__c=1"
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
