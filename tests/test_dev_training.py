"""Development protocol 2.0.0: training on development namespaces only, refused run and
freeze, and the learned development methods."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from sediment.cli import EXIT_REFUSED, main
from sediment.config import load_experiment_config
from sediment.data import collate_episodes, generate_episode
from sediment.data.generator import generate_train_batch, public_stream_hash
from sediment.io import read_json, read_jsonl
from sediment.models import build_model, build_model_for_env, config_id
from sediment.models.denoised import NUM_DENOISED_FEATURES, DenoisedTwoPathMemory
from sediment.models.gates import TwoPathGate
from sediment.models.rules import RULE_COLD_SLOW_MAX, ChallengerRuleMemory
from sediment.pipeline import ProtocolError, freeze_protocol, run_experiment, train_unit
from sediment.rng import is_development_train_split, is_train_split, train_split_name
from sediment.train import TRAIN_METRICS, Trainer, learned_config_id

from conftest import CONFIG_DIR

DEV_SEED = 101


@pytest.fixture(scope="module")
def dev_config():
    return load_experiment_config(CONFIG_DIR / "dev2.yaml")


@pytest.fixture(scope="module")
def tiny_dev(dev_config):
    """The development configuration with a two-update schedule and short validation."""
    training = dataclasses.replace(dev_config.training, batch_size=2, train_lengths=(128,), max_optimizer_steps=2, seg_len=64,
                                   seeds=(DEV_SEED,), val_eval_steps=(2,))
    evaluation = dataclasses.replace(dev_config.evaluation, validation_episodes=2, validation_length=128)
    return dataclasses.replace(dev_config, training=training, evaluation=evaluation)


def test_development_training_namespace():
    assert train_split_name(DEV_SEED) == "train_seed_101"
    assert train_split_name(DEV_SEED, development=True) == "dev_train_seed_101"
    assert is_train_split("dev_train_seed_101") and is_development_train_split("dev_train_seed_101")
    assert is_train_split("train_seed_11") and not is_development_train_split("train_seed_11")
    assert not is_train_split("dev_train_seed_x") and not is_development_train_split("validation")


def _registered_splits() -> tuple[set[str], tuple[str, ...]]:
    """Split names and split prefixes that the registered and development configs use."""
    from sediment.protocol2.config import is_protocol2_file, load_protocol2_config
    from sediment.protocol2.design import split_namespaces
    from sediment.train import VALIDATION_LONG_SPLIT, VALIDATION_SPLIT

    names, prefixes = {VALIDATION_SPLIT, VALIDATION_LONG_SPLIT}, []
    for path in sorted(CONFIG_DIR.glob("*.yaml")):
        if path.name == "environments.yaml":
            continue
        if is_protocol2_file(path):
            ns = split_namespaces(load_protocol2_config(path))
            names |= {ns["checkpoint_validation"], ns["rule_validation"], ns["test"], ns["targeted"], *ns["train"]}
            continue
        ev = load_experiment_config(path).evaluation
        names |= {ev.split, ev.diagnostic_split}
        prefixes.append(ev.ood_split_prefix)
    return names, tuple(prefixes)


def test_development_evaluation_namespaces_are_disjoint_from_registered_splits(id_env):
    from sediment.evaluate import is_protected_split
    from sediment.rng import development_split_name, is_development_split

    names, prefixes = _registered_splits()
    assert {"confirm_test", "diagnostic_confirm", "pilot_eval", "diagnostic_dev"} <= names
    assert not any(is_development_split(n) for n in names) and not any(is_development_split(p) for p in prefixes)
    d3 = [development_split_name("d3", p) for p in ("validation_long", "eval")]
    assert d3 == ["dev_d3_validation_long", "dev_d3_eval"]
    for split in d3:
        assert is_development_split(split) and split not in names and not split.startswith(prefixes)
        assert not is_protected_split(split) and not is_train_split(split)
    for bad in ("D3", "d3|x", "", "eval-x"):
        with pytest.raises(ValueError):
            development_split_name(bad, "eval")
    with pytest.raises(ValueError, match="training"):
        development_split_name("train", "seed_1")
    # Same environment and index, different namespace: different streams; same namespace: identical.
    kw = dict(master_seed=20261203, episode_index=0)
    dev = generate_episode(id_env, 256, split=d3[0], **kw)
    assert public_stream_hash(dev) == public_stream_hash(generate_episode(id_env, 256, split=d3[0], **kw))
    for split in ("validation_long", "pilot_eval", d3[1]):
        assert public_stream_hash(dev) != public_stream_hash(generate_episode(id_env, 256, split=split, **kw))


def test_validation_per_episode_scores_average_to_the_macro_score(id_env):
    from sediment.train import evaluate_validation, final_quarter_window

    eps = [generate_episode(id_env, 1024, master_seed=5, split="dev_d3_validation_long", episode_index=i) for i in range(3)]
    model = build_model_for_env("dual_challenger_rule", id_env, params={"h": 9})
    out = evaluate_validation(model, collate_episodes(eps), window=final_quarter_window(1024), per_episode=True)
    assert len(out["stable_accuracy_episodes"]) == 3
    assert sum(out["stable_accuracy_episodes"]) / 3 == pytest.approx(out["stable_accuracy_macro"])
    assert sum(out["stable_nll_episodes"]) / 3 == pytest.approx(out["stable_nll_macro"])
    assert "stable_accuracy_episodes" not in evaluate_validation(model, collate_episodes(eps))


def test_development_batches_differ_from_registered_batches(id_env):
    kw = dict(master_seed=20261203, train_seed=11, batch_idx=0, batch_size=2, lengths=(128,))
    registered = generate_train_batch(id_env, **kw)
    development = generate_train_batch(id_env, development=True, **kw)
    assert {ep.split for ep in registered} == {"train_seed_11"}
    assert {ep.split for ep in development} == {"dev_train_seed_11"}
    assert public_stream_hash(registered[0]) != public_stream_hash(development[0])


def test_development_protocol_trains_on_its_namespace(tiny_dev, tmp_path):
    trainer = Trainer(tiny_dev, "sediment_twopath", DEV_SEED, tmp_path / "t")
    assert trainer.development
    assert {ep.split for ep in trainer.batch_episodes(0)} == {"dev_train_seed_101"}
    res = train_unit(tiny_dev, "sediment_denoised", DEV_SEED, tmp_path / "u")
    assert res.completed and res.steps == 2
    assert read_json(tmp_path / "u" / ".done")["method_id"] == "sediment_denoised"


def test_current_protocol_keeps_the_registered_namespace(smoke_config, tmp_path):
    trainer = Trainer(smoke_config, "sediment", 11, tmp_path)
    assert not trainer.development
    assert {ep.split for ep in trainer.batch_episodes(0)} == {"train_seed_11"}


def test_development_protocol_cannot_run_or_freeze(dev_config, tmp_path):
    with pytest.raises(ProtocolError, match="run needs protocol 1.1.0"):
        run_experiment(dev_config, tmp_path / "run")
    with pytest.raises(ProtocolError, match="freeze needs protocol 1.1.0"):
        freeze_protocol(dev_config, pilot_dir=tmp_path, out_path=tmp_path / "protocol.json", allow_dirty=True)
    config = str(CONFIG_DIR / "dev2.yaml")
    assert main(["run", "--config", config, "--out", str(tmp_path / "cli"), "--device", "cpu"]) == EXIT_REFUSED
    assert main(["freeze", "--config", config, "--pilot", str(tmp_path), "--out", str(tmp_path / "p.json"), "--allow-dirty"]) == EXIT_REFUSED
    assert not (tmp_path / "run").exists() and not (tmp_path / "p.json").exists()


def test_earlier_protocol_cannot_train(smoke_config, tmp_path):
    evaluation = dataclasses.replace(smoke_config.evaluation, validation_long_episodes=0, validation_long_length=None)
    original = dataclasses.replace(smoke_config, protocol_version="1.0.0", amendment=None, evaluation=evaluation)
    with pytest.raises(ProtocolError, match="train needs protocol 1.1.0"):
        train_unit(original, "sediment", 11, tmp_path)


def test_burn_in_runs_before_the_first_scored_segment(tiny_dev, tmp_path):
    class BurnIn(Trainer):
        burn_in = 64

    res = BurnIn(tiny_dev, "sediment_twopath", DEV_SEED, tmp_path).run()
    assert res.completed
    starts = [r["segment_start"] for r in read_jsonl(tmp_path / TRAIN_METRICS)]
    assert starts == [64, 64]  # one 64-event scored segment per 128-event stream


def test_learned_config_ids_with_parameters(dev_config):
    t = dev_config.training
    assert learned_config_id("sediment_twopath_fixmix", t, params={"mix": 0.5}) == "sediment_twopath_fixmix__mix=0.5"
    assert learned_config_id("sediment_twopath_fixmix", t, params={"mix": 1.0}, lr=1e-3) == "sediment_twopath_fixmix__lr=0.001__mix=1"
    assert learned_config_id("sediment_twopath", t) == config_id("sediment_twopath")
    with pytest.raises(ValueError):
        learned_config_id("sediment_twopath_fixmix", t, params={"lr": 0.1})


def _natural_batch(env, n=2, length=512):
    return collate_episodes([generate_episode(env, length, master_seed=7100003, split="diagnostic_dev", episode_index=i) for i in range(n)])


def test_fixed_mix_zero_is_the_nomix_ablation(id_env):
    batch = _natural_batch(id_env).public_neural
    fix = build_model("sediment_twopath_fixmix", V=16, d_k=64, seed=11, params={"mix": 0.0})
    nomix = build_model("sediment_twopath_nomix", V=16, d_k=64, seed=11)
    assert fix.parameter_count() == nomix.parameter_count() == 321
    with torch.no_grad():
        (la, sa, _), (lb, sb, _) = fix(batch), nomix(batch)
    assert torch.equal(la, lb) and sa.equal(sb)
    half = build_model("sediment_twopath_fixmix", V=16, d_k=64, seed=11, params={"mix": 0.5})
    _, _, diag = half(batch, diagnostics="full")
    assert torch.all(diag["mix"] == 0.5)


class _ChallengerFromFeatures(TwoPathGate):
    """``dual_challenger_rule`` written over the 13 denoised inputs."""

    reads_evidence = True

    def __init__(self, h: float) -> None:
        super().__init__()
        self.h = h

    def forward(self, z, r_new):
        cold = z[:, 6:7] < RULE_COLD_SLOW_MAX
        y_is_prev, y_is_slow, prev_is_slow = z[:, 8:9] > 0.5, z[:, 9:10] > 0.5, z[:, 10:11] > 0.5
        challenger = ~cold & ~y_is_slow
        defer = challenger & ~y_is_prev & ~prev_is_slow & (z[:, 5:6] > 0.5)
        commit = challenger & y_is_prev & (z[:, 4:5] * 16 >= self.h - 1e-3)
        return (cold | y_is_slow | defer | commit).to(z.dtype), defer.to(z.dtype)


def test_denoised_inputs_express_the_challenger_rule_exactly(id_env):
    """With the rule as its gate, the denoised memory is bit-identical to
    ``dual_challenger_rule``: the learned gate's hypothesis class contains the rule."""
    batch = _natural_batch(id_env, length=1024).public_neural
    memory = DenoisedTwoPathMemory("sediment_denoised", V=16, d_k=64)
    memory.gate = _ChallengerFromFeatures(9.0)
    rule = ChallengerRuleMemory("dual_challenger_rule", h=9.0, V=16, d_k=64)
    with torch.no_grad():
        (la, sa, _), (lb, sb, _) = memory(batch), rule(batch)
    assert torch.equal(la, lb) and sa.equal(sb)


def test_denoised_ablations_share_the_gate_and_differ_in_one_switch(id_env):
    models = {m: build_model_for_env(m, id_env, seed=11) for m in
              ("sediment_denoised", "sediment_denoised_nofeat", "sediment_denoised_nocleanup", "sediment_denoised_notrace")}
    assert {m.parameter_count() for m in models.values()} == {514}
    flags = {m: (x.features, x.trace, x.cleanup) for m, x in models.items()}
    assert flags == {"sediment_denoised": (True, True, True), "sediment_denoised_nofeat": (False, True, True),
                     "sediment_denoised_nocleanup": (True, True, False), "sediment_denoised_notrace": (True, False, True)}
    batch = _natural_batch(id_env).public_neural
    _, _, diag = models["sediment_denoised_nofeat"](batch, diagnostics="full")
    assert diag["z"].shape[-1] == NUM_DENOISED_FEATURES
    with torch.no_grad():
        _, s_notrace, _ = models["sediment_denoised_notrace"](batch)
        _, s_twopath, _ = build_model_for_env("sediment_twopath", id_env, seed=11)(batch)
    assert torch.equal(s_notrace.E, s_twopath.E)  # the registered trace


def test_generic_two_bank_matches_the_dual_bank_state(id_env):
    generic = build_model_for_env("generic_twobank", id_env, seed=11)
    dual = build_model_for_env("sediment_twopath", id_env, seed=11)
    assert generic.parameter_count() == (3 * 16 + 1) * 64 + 64 + 64 * 6 + 6
    g, d = generic.initial_state(1).byte_report(), dual.initial_state(1).byte_report()
    assert g["allocated_bytes_per_stream"] == d["allocated_bytes_per_stream"] == 8448
    assert g["logical_used_bytes_per_stream"] == 8448
