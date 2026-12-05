"""Protocol 2.0.0: namespaces and seeds, the registered configuration, the rule pool,
the decision rules, selection sealing, freeze on a tiny configuration, CLI dispatch,
and that protocol 1.1.0 is unchanged."""

from __future__ import annotations

import itertools
import re
from pathlib import Path

import pytest
import yaml
from conftest import (
    CONFIG_DIR,
    FIXTURE_MASTER_SEED,
    ConfirmatoryStreamAccess,
    write_tiny_protocol2_config,
)

from sediment import rng
from sediment.cli import main
from sediment.config import load_experiment_config
from sediment.data.manifests import manifest_sections
from sediment.evaluate import (
    PROTECTED_SPLITS,
    SelectionGateError,
    is_protected_split,
    seal,
    verify_sealed,
)
from sediment.io import read_json, write_json_immutable
from sediment.models import GRIDS, MODEL_ROSTER, config_id
from sediment.pipeline import REPO_ROOT, BudgetError, ProtocolError
from sediment.pipeline import protocol_problems as protocol_problems_1x
from sediment.protocol2 import protocol as protocol2
from sediment.protocol2 import stages
from sediment.protocol2.config import is_protocol2_file, load_protocol2_config
from sediment.protocol2.decision import (
    ABOVE_ZERO_EQUIVALENT,
    BELOW_ZERO,
    BELOW_ZERO_EQUIVALENT,
    CONTRAST_LABELS,
    INCOMPLETE,
    INCONCLUSIVE,
    NOT_SUPPORTED,
    PRACTICALLY_INCONCLUSIVE,
    RULE_EQUIVALENT,
    SUPERIOR,
    SUPPORTED,
    classify_contrast,
    h1_decision,
)
from sediment.protocol2.design import (
    CHECKPOINT_VALIDATION_SPLIT,
    REFERENCES,
    ROLES,
    RULE_VALIDATION_SPLIT,
    TARGETED_SPLIT,
    TEST_SPLIT,
    RuleConfig,
    check_pool_families,
    eval_learned_units,
    pool_configs,
    pool_record,
    pool_sha256,
    projected_core_hours,
    split_namespaces,
    train_units,
    tune_units,
)
from sediment.protocol2.report import is_confirmatory
from sediment.protocol2.stages import (
    COMPLETE,
    FAILED,
    Run,
    incomplete_roles,
    learned_choices,
    load_test_manifest,
    rule_selection,
    run_select,
    run_stage,
    trained_arms,
)
from sediment.protocol2.streams import (
    build_test_manifest,
    check_episodes,
    manifest_section,
    rule_validation_episodes,
)

CONFIRM2 = CONFIG_DIR / "confirm2.yaml"
# Every training seed and master seed used before protocol 2.0.0 (configs, D2/D3, profile).
EARLIER_SEEDS = frozenset({11, 23, 37, 41, 53, 101, 103, 999})
EARLIER_MASTER_SEED = 20261203


@pytest.fixture(scope="module")
def confirm2():
    return load_protocol2_config(CONFIRM2)


# ---------------------------------------------------------------------------
# Namespaces and seeds
# ---------------------------------------------------------------------------


def test_split_namespaces_are_new_and_protected_where_registered(confirm2):
    names = split_namespaces(confirm2)
    splits = [names["checkpoint_validation"], names["rule_validation"], names["test"], names["targeted"], *names["train"]]
    assert len(set(splits)) == len(splits)
    assert all(s.startswith(rng.PROTOCOL2_PREFIX) for s in splits)
    earlier = {split for _, split in manifest_sections(load_experiment_config(CONFIG_DIR / "confirm.yaml"))}
    earlier |= set(PROTECTED_SPLITS) | {"validation", "validation_long", "pilot_eval", "diagnostic_dev"}
    assert not earlier & set(splits)
    assert is_protected_split(TEST_SPLIT) and is_protected_split(TARGETED_SPLIT)
    assert not is_protected_split(CHECKPOINT_VALIDATION_SPLIT) and not is_protected_split(RULE_VALIDATION_SPLIT)
    for s in names["train"]:
        assert rng.is_train_split(s) and not rng.is_development_train_split(s)
    assert confirm2.train_split(211) == "v2_train_seed_211"


def test_seeds_are_new(confirm2):
    seeds = set(confirm2.training.seeds)
    assert len(seeds) == 8 and not seeds & EARLIER_SEEDS
    for path in CONFIG_DIR.glob("*.yaml"):
        data = yaml.safe_load(path.read_text())
        if path.name in ("environments.yaml", CONFIRM2.name):
            continue
        assert data["master_seed"] != confirm2.master_seed
        assert not seeds & set(data["training"]["seeds"])
    assert confirm2.master_seed != EARLIER_MASTER_SEED


def test_namespaces_give_disjoint_streams_by_construction():
    """The split name and the environment name enter every seed preimage, so the 2.0.0
    streams differ from the 1.x and development streams of the same index."""
    splits = (CHECKPOINT_VALIDATION_SPLIT, RULE_VALIDATION_SPLIT, TEST_SPLIT, TARGETED_SPLIT, "v2_train_seed_211",
              "validation_long", "validation", "confirm_test", "dev_d3_eval", "train_seed_11")
    seeds = {(s, i): rng.derive_seed(FIXTURE_MASTER_SEED, s, "id", i, "codebook") for s in splits for i in range(4)}
    assert len(set(seeds.values())) == len(seeds)
    assert rng.derive_seed(FIXTURE_MASTER_SEED, TEST_SPLIT, "load_k32_d64", 0, "codebook") != seeds[(TEST_SPLIT, 0)]


def test_registered_v2_streams_cannot_be_generated_in_tests(confirm2, tmp_path):
    with pytest.raises(ConfirmatoryStreamAccess):
        rule_validation_episodes(confirm2, confirm2.natural_environment)
    with pytest.raises(ConfirmatoryStreamAccess):
        protocol2.freeze(confirm2, out_path=tmp_path / "protocol.json", allow_dirty=True)
    assert not (tmp_path / "validation_manifest.json").exists()


# ---------------------------------------------------------------------------
# Registered configuration
# ---------------------------------------------------------------------------


def test_confirm2_configuration(confirm2):
    c = confirm2
    assert is_protocol2_file(CONFIRM2)
    assert not any(is_protocol2_file(CONFIG_DIR / n) for n in ("confirm.yaml", "dev2.yaml", "pilot.yaml", "smoke.yaml"))
    assert c.natural_environment == "id" and (c.env("id").K, c.env("id").d_k) == (32, 64)
    assert sorted(c.keys_per_dim(e) for e in c.load_environments) == [0.25, 0.25, 0.5, 0.5, 1, 1, 2, 2]
    assert (c.h1_primary, c.h1_replication) == ("load_k64_d64", "load_k128_d128")
    assert c.orthogonal_environments == ("id", "load_k64_d64", "load_k128_d128")
    assert c.scope_limit_environments == ("load_k128_d64", "load_k256_d128")
    assert {c.test_episodes(e) for e in ("id", "load_k64_d64")} == {96}
    assert {c.test_episodes(e) for e in c.load_environments if e != "load_k64_d64"} == {64}
    assert {c.rule_validation_episodes(e) for e in ("id", "load_k64_d64")} == {32}
    assert c.streams.checkpoint_validation >= 16
    m = c.recipes["burnin_steps"]
    assert (m.steps, m.seg_len, m.lengths, m.burn_in, c.training.batch_size) == (2048, 512, (512,), 2048, 16)
    total = projected_core_hours(c)["total"]
    assert 1.5 * total <= c.cpu_core_hours_cap < 1.5 * total + 1


def test_della_arrays_match_the_unit_counts(confirm2):
    text = (REPO_ROOT / "scripts" / "della_confirm2_submit.sh").read_text()
    arrays = {stage: int(last) + 1 for last, stage in re.findall(r'--array=0-(\d+) .*?"\$S" ([a-z-]+)', text)}
    counts = {"tune": len(tune_units(confirm2)), "train": len(train_units(confirm2)),
              "eval-rules": len(confirm2.evaluation_environments), "eval-learned": len(eval_learned_units(confirm2))}
    assert arrays == counts == {"tune": 81, "train": 112, "eval-rules": 9, "eval-learned": 88}
    assert "--constraint=genoa" in (REPO_ROOT / "scripts" / "della_confirm2.slurm").read_text()


# ---------------------------------------------------------------------------
# Rule pool
# ---------------------------------------------------------------------------


def test_pool_is_registered_and_in_memory_only():
    configs = pool_configs()
    rec = pool_record()
    assert len(configs) == rec["configurations"] == 860
    assert rec["configurations_per_family"] == {
        "dual_challenger_rule": 114, "dual_challenger_nocount": 6, "dual_soft_challenger": 608, "dual_twopath_rule": 19,
        "dual_novelty": 82, "dual_fixed": 7, "dual_surprise": 12, "dual_evidence": 8, "dual_threshold": 4}
    assert len({rc.config_id for rc in configs}) == len(configs)
    assert all(MODEL_ROSTER[rc.method_id].in_memory_rule for rc in configs)
    ids = {rc.config_id for rc in configs}
    for family in ("dual_fixed", "dual_surprise", "dual_evidence", "dual_threshold", "dual_novelty", "dual_twopath_rule"):
        assert {config_id(family, p) for p in GRIDS[family]} <= ids
    for b in (0.2, 0.3, 0.5, 1):
        assert RuleConfig.of("dual_soft_challenger", {"h": 9.5, "c": 1, "b": b}).config_id in ids
    for cold in (0.55, 0.65, 0.75):
        assert RuleConfig.of("dual_challenger_rule", {"h": 9, "cold": cold}).config_id in ids
    # The frozen protocol records this hash; a change of the pool changes it.
    assert pool_sha256() == "25889e472d069a80e88aef7c9206627b7c87aba75d96f88518e9d6e22f3ee736"


@pytest.mark.parametrize("method_id", [rc.method_id for rc in REFERENCES])
def test_references_and_privileged_methods_cannot_enter_the_pool(method_id):
    with pytest.raises(ValueError, match="only in-memory rules"):
        check_pool_families((method_id, "dual_novelty"))


def _rows(config, *, extra=()):
    """Synthetic rule-validation rows: every pool configuration at every environment;
    ``dual_fixed__c=0.03`` is best everywhere."""
    rows = []
    for env in config.evaluation_environments:
        for i, rc in enumerate(pool_configs()):
            acc = 0.9 if rc.config_id == "dual_fixed__c=0.03" else 0.5 + 1e-4 * (i % 7)
            rows.append({"environment": env, "method_id": rc.method_id, "config_id": rc.config_id, "params": rc.params_dict,
                         "reference": False, "stable_accuracy_macro": acc, "stable_nll_macro": 1.0})
        for rc in REFERENCES:
            rows.append({"environment": env, "method_id": rc.method_id, "config_id": rc.config_id, "params": rc.params_dict,
                         "reference": True, "stable_accuracy_macro": 0.99, "stable_nll_macro": 0.1})
    return rows + list(extra)


def test_rule_selection_ignores_references_and_refuses_privileged_candidates(tmp_path):
    config = load_protocol2_config(write_tiny_protocol2_config(tmp_path))
    sel = rule_selection(config, _rows(config))
    assert sel["configurations"] == 860
    for env in config.evaluation_environments:
        assert sel["environments"][env]["selected"]["config_id"] == "dual_fixed__c=0.03"
    assert sel["load_blind"]["selected"]["config_id"] == "dual_fixed__c=0.03"
    assert sel["load_blind"]["environments"] == ["tiny_k4_d16", "tiny_k16_d16", "tiny_k8_d8"]
    oracle = {"environment": "tiny", "method_id": "oracle_prev_or_current", "config_id": "oracle_prev_or_current", "params": {},
              "reference": False, "stable_accuracy_macro": 1.0, "stable_nll_macro": 0.0}
    with pytest.raises(ValueError, match="only in-memory rules"):
        rule_selection(config, _rows(config, extra=[oracle]))
    missing = [r for r in _rows(config) if not (r["environment"] == "tiny" and r["config_id"] == "dual_fixed__c=0.03")]
    with pytest.raises(RuntimeError, match="differ from the registered pool"):
        rule_selection(config, missing)


# ---------------------------------------------------------------------------
# Decision rules
# ---------------------------------------------------------------------------


def _definition(e: float, lo: float, hi: float) -> set[str]:
    """Every label whose definition (amendment 2.0.0, section 6.2) holds."""
    inside = -2 <= lo and hi <= 2
    out = set()
    if lo > 0 and e >= 2:
        out.add(SUPERIOR)
    if lo > 0 and e < 2 and inside:
        out.add(ABOVE_ZERO_EQUIVALENT)
    if lo > 0 and e < 2 and hi > 2:
        out.add(PRACTICALLY_INCONCLUSIVE)
    if lo <= 0 <= hi and inside:
        out.add(RULE_EQUIVALENT)
    if lo <= 0 <= hi and not inside:
        out.add(INCONCLUSIVE)
    if hi < 0 and lo >= -2:
        out.add(BELOW_ZERO_EQUIVALENT)
    if hi < 0 and lo < -2:
        out.add(BELOW_ZERO)
    return out


def test_contrast_labels_partition_every_case():
    grid = (-16, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3, 16)
    seen = set()
    for lo, hi in itertools.combinations_with_replacement(grid, 2):
        for e in {lo, (lo + hi) / 2, hi}:
            labels = _definition(e, lo, hi)
            assert len(labels) == 1, (e, lo, hi, labels)
            assert classify_contrast(e, lo, hi) == labels.pop()
            seen.add(classify_contrast(e, lo, hi))
    assert seen == set(CONTRAST_LABELS)


@pytest.mark.parametrize(("e", "lo", "hi", "label"), [
    (2.46, 1.65, 3.25, SUPERIOR),
    (1.00, 0.40, 1.60, ABOVE_ZERO_EQUIVALENT),
    (1.80, 0.20, 3.40, PRACTICALLY_INCONCLUSIVE),
    (0.10, -0.50, 0.70, RULE_EQUIVALENT),
    (0.00, -3.00, 3.00, INCONCLUSIVE),
    (-0.31, -0.55, -0.07, BELOW_ZERO_EQUIVALENT),
    (-14.06, -15.93, -12.21, BELOW_ZERO),
    (None, None, None, INCOMPLETE),
])
def test_contrast_label_cases(e, lo, hi, label):
    assert classify_contrast(e, lo, hi) == label


def _c(e, lo, hi, complete=True):
    return {"estimate_pp": e, "ci_pp": [lo, hi], "complete": complete}


@pytest.mark.parametrize(("a", "b", "status", "a_passes", "b_passes", "label_a", "label_b"), [
    (_c(2.46, 1.65, 3.25), _c(1.0, 0.4, 1.6), SUPPORTED, True, True, SUPERIOR, ABOVE_ZERO_EQUIVALENT),
    (_c(2.0, 0.01, 4.0), _c(-0.5, -0.99, 0.0), SUPPORTED, True, True, SUPERIOR, RULE_EQUIVALENT),
    (_c(2.0, 0.0, 4.0), _c(1.0, 0.4, 1.6), NOT_SUPPORTED, False, True, INCONCLUSIVE, ABOVE_ZERO_EQUIVALENT),
    (_c(1.9, 0.5, 3.3), _c(1.0, 0.4, 1.6), NOT_SUPPORTED, False, True, PRACTICALLY_INCONCLUSIVE, ABOVE_ZERO_EQUIVALENT),
    (_c(1.0, 0.4, 1.6), _c(1.0, 0.4, 1.6), NOT_SUPPORTED, False, True, ABOVE_ZERO_EQUIVALENT, ABOVE_ZERO_EQUIVALENT),
    (_c(0.2, -0.6, 1.0), _c(0.0, -0.5, 0.5), NOT_SUPPORTED, False, True, RULE_EQUIVALENT, RULE_EQUIVALENT),
    (_c(3.0, 1.0, 5.0), _c(-0.5, -1.0, 0.0), NOT_SUPPORTED, True, False, SUPERIOR, RULE_EQUIVALENT),
    (_c(3.0, 1.0, 5.0), _c(-1.5, -2.5, -0.5), NOT_SUPPORTED, True, False, SUPERIOR, BELOW_ZERO),
    (_c(-1.0, -2.0, -0.1), _c(-1.5, -1.9, -1.1), NOT_SUPPORTED, False, False, BELOW_ZERO_EQUIVALENT, BELOW_ZERO_EQUIVALENT),
    (_c(3.0, 1.0, 5.0, complete=False), _c(1.0, 0.4, 1.6), INCOMPLETE, None, None, INCOMPLETE, INCOMPLETE),
    (_c(3.0, 1.0, 5.0), _c(None, None, None), INCOMPLETE, None, None, INCOMPLETE, INCOMPLETE),
])
def test_h1_decision(a, b, status, a_passes, b_passes, label_a, label_b):
    d = h1_decision(a, b)
    assert (d["status"], d["a_passes"], d["b_passes"], d["label_a"], d["label_b"]) == (
        status, a_passes, b_passes, label_a, label_b)


# ---------------------------------------------------------------------------
# Freeze, sealing and the selection gate (tiny configuration, fixture seed)
# ---------------------------------------------------------------------------


@pytest.fixture
def frozen_tiny(tmp_path):
    config = load_protocol2_config(write_tiny_protocol2_config(tmp_path / "configs"))
    proto = protocol2.freeze(config, out_path=tmp_path / "run" / "protocol.json", allow_dirty=True)
    return config, proto, tmp_path / "run"


def test_freeze_tiny_configuration(frozen_tiny):
    config, proto, run_dir = frozen_tiny
    verify_sealed(proto, "protocol_sha256", "protocol")
    assert read_json(run_dir / "protocol.json") == proto
    assert proto["protocol_version"] == "2.0.0" and proto["allow_dirty"] is True
    assert proto["amendment"] == {"path": "amendments/2.0.0.md", "sha256": protocol2.amendment_sha256(config)}
    assert proto["design"]["rule_pool"]["config_ids_sha256"] == pool_sha256()
    assert proto["thresholds"]["H1"]["a"]["cell"] == "h1_primary"
    assert protocol2.protocol_problems(proto, config) == []
    manifest = read_json(run_dir / "validation_manifest.json")
    assert manifest["manifest_sha256"] == proto["validation_manifest_sha256"]
    for env in config.evaluation_environments:
        check_episodes(rule_validation_episodes(config, env), manifest_section(manifest, f"rule_validation/{env}"))
    assert not any(TEST_SPLIT in s["split"] for s in manifest["sections"])
    # A changed configuration, amendment record or budget is reported.
    changed = load_protocol2_config(write_tiny_protocol2_config(run_dir.parent / "changed", budget={"cpu_core_hours_cap": 6.0}))
    assert {"config_sha256", "budget"} <= set(protocol2.protocol_problems(proto, changed))
    tampered = {**proto, "amendment": {**proto["amendment"], "sha256": "0" * 64}}
    assert "amendment_sha256" in protocol2.protocol_problems(tampered, config)


def test_freeze_refuses_a_dirty_tree_and_a_projection_above_the_cap(tmp_path, monkeypatch):
    config = load_protocol2_config(write_tiny_protocol2_config(tmp_path / "a"))
    monkeypatch.setattr(protocol2, "git_state", lambda repo_root=None: {"git_commit": "abc", "git_dirty": True})
    with pytest.raises(ProtocolError, match="dirty"):
        protocol2.freeze(config, out_path=tmp_path / "p.json")
    small = load_protocol2_config(write_tiny_protocol2_config(tmp_path / "b", budget={"cpu_core_hours_cap": 1e-6}))
    with pytest.raises(BudgetError):
        protocol2.freeze(small, out_path=tmp_path / "q.json", allow_dirty=True)
    assert not (tmp_path / "p.json").exists() and not (tmp_path / "q.json").exists()


def test_selection_is_sealed_before_any_test_stream(frozen_tiny):
    config, proto, run_dir = frozen_tiny
    run = Run(config, run_dir, proto, read_json(run_dir / "validation_manifest.json"))
    # A test manifest without a sealed selection is refused before any stream is built.
    (run_dir / "test_manifest.json").write_text("{}")
    with pytest.raises(SelectionGateError, match="must not precede the selection"):
        run_select(run)
    (run_dir / "test_manifest.json").unlink()
    # So is any evaluation output (eval/ or targeted/), before the tune and train outputs are read.
    for rel in ("eval/tiny/random/x.jsonl", "targeted/x.json"):
        (run_dir / rel).parent.mkdir(parents=True)
        (run_dir / rel).write_text("")
        with pytest.raises(SelectionGateError, match="evaluation outputs must not precede the selection"):
            run_select(run)
        (run_dir / rel).unlink()
    assert not (run_dir / "selection.json").exists()
    selection = seal({"schema_version": proto["schema_version"], "protocol_sha256": proto["protocol_sha256"],
                      "config_sha256": config.config_hash(), "rules": rule_selection(config, _rows(config))}, "selection_sha256")
    with pytest.raises(SelectionGateError):
        verify_sealed({**selection, "rules": {}}, "selection_sha256", "selection")
    write_json_immutable(run_dir / "selection.json", selection)
    write_json_immutable(run_dir / "test_manifest.json", build_test_manifest(config, "0" * 64))
    with pytest.raises(SelectionGateError, match="not written after the sealed selection"):
        load_test_manifest(run, selection)


def _outcomes(config, failed=()):
    """Synthetic training outcomes; ``failed`` holds (arm, seed) pairs that failed."""
    out = {}
    for i, arm in enumerate(trained_arms()):
        by_seed = {}
        for s in config.training.seeds:
            if (arm, s) in failed:
                by_seed[s] = (FAILED, {"error": "non-finite gradient norm"})
                continue
            pooled = {e: {"stable_accuracy_macro": 0.5 + 0.01 * i, "stable_nll_macro": 1.0} for e in config.pooled_environments}
            by_seed[s] = (COMPLETE, {"seed": s, "pooled_validation": pooled})
        out[arm.name(config)] = by_seed
    return out


def test_numerical_failure_rule(tmp_path):
    config = load_protocol2_config(write_tiny_protocol2_config(tmp_path))
    names = {r: [a.name(config) for a in arms] for r, arms in ROLES.items()}
    choices = learned_choices(config, _outcomes(config))
    assert choices["generic_twobank"]["chosen"] == names["generic_twobank"][-1]  # highest score
    assert incomplete_roles(config, _outcomes(config), choices) == {}
    # A candidate that fails on one seed leaves its group; the next best is chosen.
    twobank = ROLES["generic_twobank"]
    outcomes = _outcomes(config, failed={(twobank[-1], 2)})
    choices = learned_choices(config, outcomes)
    assert choices["generic_twobank"]["chosen"] == names["generic_twobank"][-2]
    assert choices["generic_twobank"]["excluded_failed"] == [names["generic_twobank"][-1]]
    assert incomplete_roles(config, outcomes, choices) == {}
    # Every candidate failed, a single-arm control failed, and M failed: those roles are incomplete.
    failed = {(a, 1) for a in twobank} | {(ROLES["tbptt"][0], 2), (ROLES["M"][0], 1)}
    outcomes = _outcomes(config, failed=failed)
    choices = learned_choices(config, outcomes)
    assert choices["generic_twobank"]["chosen"] is None and choices["generic_twobank"]["scores"] == {}
    assert set(incomplete_roles(config, outcomes, choices)) == {"generic_twobank", "tbptt", "M"}
    assert choices["sediment_twopath_fixmix"]["chosen"] is not None


def test_train_unit_records_a_numerical_failure_once(frozen_tiny, monkeypatch):
    config, proto, run_dir = frozen_tiny
    run = Run(config, run_dir, proto, read_json(run_dir / "validation_manifest.json"))
    calls = []

    def diverge(*args, **kwargs):
        calls.append(args[1])
        raise FloatingPointError("non-finite gradient norm at step 3")

    monkeypatch.setattr(stages, "train_arm", diverge)
    stages.run_train_unit(run, 0)
    stages.run_train_unit(run, 0)
    arm, seed = train_units(config)[0]
    rec = read_json(stages.unit_dir(run, arm, seed) / stages.FAILED_FILE)
    assert len(calls) == 1 and rec["failure_class"] == "numerical" and rec["retries"] == 0
    assert stages.train_outcome(run_dir, config, arm, seed)[0] == FAILED


@pytest.mark.parametrize(("exc", "outcome"), [(RuntimeError("boom"), "error"), (KeyboardInterrupt(), "interrupted")])
def test_failed_and_interrupted_units_count_against_the_cap(frozen_tiny, monkeypatch, exc, outcome):
    config, proto, run_dir = frozen_tiny
    run = Run(config, run_dir, proto, read_json(run_dir / "validation_manifest.json"))

    def unit(run, index):
        raise exc

    monkeypatch.setitem(stages._RUNNERS, "tune", unit)
    with pytest.raises(type(exc)):
        run_stage(run, "tune", 2)
    [cost] = (run_dir / "cost" / "tune" / "2").glob("*.json")
    [inv] = (run_dir / "invocations").glob("tune-2-*.json")
    assert read_json(cost)["outcome"] == outcome and read_json(inv)["outcome"] == outcome
    assert stages.measured_core_hours(run_dir) > 0


def test_resolved_config_temporary_name_has_host_and_pid(tmp_path, monkeypatch):
    seen = []
    real = stages.os.replace

    def replace(src, dst):
        seen.append(Path(src).name)
        real(src, dst)

    monkeypatch.setattr(stages.os, "replace", replace)
    stages._write_text_once(tmp_path / "config.resolved.yaml", "x: 1\n")
    assert seen == [f"config.resolved.yaml.{stages.socket.gethostname()}.{stages.os.getpid()}.tmp"]


def test_allow_dirty_freeze_is_never_confirmatory():
    clean = {"git_dirty": False, "allow_dirty": False}
    assert is_confirmatory(clean, [])
    assert not is_confirmatory({**clean, "allow_dirty": True}, [])
    assert not is_confirmatory({**clean, "git_dirty": True}, [])
    assert not is_confirmatory(clean, ["platform_fingerprint"])


# ---------------------------------------------------------------------------
# CLI dispatch and protocol 1.1.0
# ---------------------------------------------------------------------------


def test_cli_refuses_protocol2_outside_freeze_run_report(tmp_path):
    with pytest.raises(SystemExit, match="protocol 2.0.0 configuration"):
        main(["verify", "--config", str(CONFIRM2)])
    with pytest.raises(SystemExit, match="--pilot is required"):
        main(["freeze", "--config", str(CONFIG_DIR / "confirm.yaml"), "--out", str(tmp_path / "p.json")])
    with pytest.raises(SystemExit, match="takes no --pilot"):
        main(["freeze", "--config", str(CONFIRM2), "--pilot", str(tmp_path), "--out", str(tmp_path / "p.json")])
    with pytest.raises(SystemExit, match="needs --protocol"):
        main(["run", "--config", str(CONFIRM2), "--out", str(tmp_path / "run")])
    with pytest.raises(SystemExit, match="protocol 2.0.0 only"):
        main(["run", "--config", str(CONFIG_DIR / "smoke.yaml"), "--out", str(tmp_path / "run"), "--stage", "tune"])
    assert not (tmp_path / "p.json").exists() and not (tmp_path / "run").exists()


def test_protocol_1_1_0_is_unchanged():
    config = load_experiment_config(CONFIG_DIR / "confirm.yaml")
    assert config.protocol_version == "1.1.0" and not config.development
    path = REPO_ROOT / "artifacts" / "confirm" / "protocol.json"
    if not path.exists():
        pytest.skip("the 1.1.0 confirmatory protocol.json is not in this checkout (artifacts/ is not in git)")
    proto = read_json(path)
    assert proto["config_sha256"] == config.config_hash()
    # Only the code state and the machine may differ; every registered field still matches.
    assert set(protocol_problems_1x(proto, config)) <= {"git_commit", "git working tree is dirty", "platform_fingerprint"}
