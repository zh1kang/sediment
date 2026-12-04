"""Reproducibility, protocol gates, budget refusal, and the end-to-end smoke CLI path
(research.md 10, 11, 12; FINAL_PLAN.md 6.2, 7.3, 8.1 item 9)."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch
import yaml

from sediment import pipeline
from sediment.cli import EXIT_OK, EXIT_REFUSED, EXIT_RUN_FAILURES, main
from sediment.config import load_experiment_config
from sediment.data import manifests
from sediment.data.generator import generate_episode
from sediment.data.manifests import (
    ManifestError,
    build_manifest,
    check_collisions,
    load_manifest,
    verify_manifest,
    write_manifest,
)
from sediment.evaluate import (
    EvalContext,
    SelectionGateError,
    evaluate_natural_episodes,
    seal,
    verify_sealed,
)
from sediment.io import read_json, read_jsonl, write_json_atomic
from sediment.metrics import REQUIRED_FIELDS, TARGETED_FIELDS
from sediment.pipeline import ProtocolError, freeze_protocol, protocol_problems, train_unit
from sediment.report import FIGURES, DecisionRules, ReportError, build_report, development_gate_checks
from sediment.statistics import DECISION_STATUSES
from sediment.train import learned_config_id, load_trained_model

from conftest import FIXTURE_MASTER_SEED

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _variant(tmp_path: Path, name: str, *, environment: str = "smoke", evaluation=None, budget=None, training=None) -> Path:
    """A smoke-scale configuration file with overrides (environments.yaml copied beside it).
    It uses the fixture master seed, never the registered one: a variant with a
    confirmatory split name must not build a registered confirmatory stream."""
    data = yaml.safe_load((CONFIG_DIR / "smoke.yaml").read_text())
    data["name"] = name
    data["master_seed"] = FIXTURE_MASTER_SEED
    data["environment"] = environment
    data["evaluation"].update(evaluation or {})
    data["budget"].update(budget or {})
    data["training"].update(training or {})
    out_dir = tmp_path / f"cfg_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(CONFIG_DIR / "environments.yaml", out_dir / "environments.yaml")
    path = out_dir / f"{name}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return path


def _multi_section(tmp_path: Path, name: str, *, split: str, ood_prefix: str, diagnostic: str) -> Path:
    """ID environment with an OOD environment and the orthogonal-key diagnostic."""
    return _variant(tmp_path, name, environment="id", evaluation={
        "split": split, "validation_length": 128, "episodes": 2, "horizons": [128, 256],
        "ood_split_prefix": ood_prefix, "ood_environments": ["long_bursts"], "ood_episodes": 2, "ood_horizons": [256],
        "orthogonal_environment": "id_orthogonal", "orthogonal_episodes": 2, "orthogonal_horizons": [256],
        "diagnostic_split": diagnostic, "diagnostic_environment": "id", "validation_episodes": 2,
    }, training={"train_lengths": [128], "seg_len": 64})


def _derived_seeds(manifest) -> list[str]:
    seeds = []
    for sec in manifest["sections"]:
        for rec in sec["episodes"]:
            seeds += list(rec["seeds"].values())
    return seeds


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------


def test_manifest_split_namespaces_are_disjoint_and_seeds_never_collide(tmp_path):
    pilot = build_manifest(load_experiment_config(_multi_section(tmp_path, "pilot_like", split="pilot_eval",
                                                                 ood_prefix="pilot_ood", diagnostic="diagnostic_dev")))
    confirm = build_manifest(load_experiment_config(_multi_section(tmp_path, "confirm_like", split="confirm_test",
                                                                   ood_prefix="confirm_ood", diagnostic="diagnostic_confirm")))
    for m in (pilot, confirm):
        check_collisions(m)
        names = {s["name"] for s in m["sections"]}
        assert {"validation", "validation_long", "test", "ood/long_bursts", "diagnostic/orthogonal", "diagnostic/paired_prefix",
                "diagnostic/targeted", "diagnostic/idle_gap"} <= names
        seeds = _derived_seeds(m)
        assert len(seeds) == len(set(seeds)), "derived seeds collide inside one manifest"
        train = {ns["split"] for ns in m["train_namespaces"]}
        assert train.isdisjoint({s["split"] for s in m["sections"]})
    # Exploratory and confirmatory evaluation namespaces share no split, episode or seed
    # (validation and validation_long are shared namespaces by design).
    def held_out(m):
        secs = [s for s in m["sections"] if s["name"] not in ("validation", "validation_long")]
        ids = {i for s in secs for rec in s["episodes"]
               for i in ([rec["episode_id"]] if "episode_id" in rec else [st["episode_id"] for st in rec["streams"].values()])}
        return {s["split"] for s in secs}, ids, set(_derived_seeds({"sections": secs}))

    (ps, pi, pd), (cs, ci, cd) = held_out(pilot), held_out(confirm)
    assert ps.isdisjoint(cs) and pi.isdisjoint(ci) and pd.isdisjoint(cd)


def test_manifest_hash_is_stable_and_tampering_is_rejected(smoke_config, tmp_path):
    first, second = build_manifest(smoke_config), build_manifest(smoke_config)
    assert first["manifest_sha256"] == second["manifest_sha256"]
    path = tmp_path / "manifest.json"
    assert write_manifest(path, first)
    verify_manifest(load_manifest(path), smoke_config)

    data = json.loads(path.read_text())
    test = next(s for s in data["sections"] if s["name"] == "test")
    test["episodes"][0]["target_stream_hash"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(ManifestError, match="does not match content"):
        load_manifest(path)
    data["manifest_sha256"] = manifests._content_hash(data)  # a resealed forgery
    with pytest.raises(ManifestError):
        verify_manifest(data, smoke_config)
    fresh = tmp_path / "fresh.json"
    assert write_manifest(fresh, first) and not write_manifest(fresh, second)
    with pytest.raises(ManifestError, match="immutable"):
        write_manifest(fresh, data)


# ---------------------------------------------------------------------------
# Determinism of training and evaluation
# ---------------------------------------------------------------------------


def _jsonl_without_timing(path: Path) -> list[dict]:
    return [{k: v for k, v in r.items() if not any(t in k for t in ("wall", "utc", "time"))} for r in read_jsonl(path)]


def test_cpu_training_and_evaluation_are_deterministic(smoke_config, tmp_path):
    cid = learned_config_id("sediment", smoke_config.training)
    runs = [train_unit(smoke_config, "sediment", 11, tmp_path / name, device="cpu") for name in ("a", "b")]
    assert all(r.completed for r in runs)
    for ckpt in ("initial.pt", "best.pt", "final.pt"):
        a = torch.load(tmp_path / "a" / "checkpoints" / ckpt, weights_only=True)["model_state_dict"]
        b = torch.load(tmp_path / "b" / "checkpoints" / ckpt, weights_only=True)["model_state_dict"]
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    for name in ("train_metrics.jsonl", "validation_metrics.jsonl"):
        assert _jsonl_without_timing(tmp_path / "a" / name) == _jsonl_without_timing(tmp_path / "b" / name)

    env = smoke_config.main_environment
    eps = [generate_episode(env, 128, master_seed=smoke_config.master_seed, split="pilot_eval", episode_index=i) for i in range(3)]
    records = []
    for name in ("a", "b"):
        model = load_trained_model(tmp_path / name / "checkpoints" / "best.pt", method_id="sediment", config_id=cid,
                                   seed=11, config=smoke_config)
        ctx = EvalContext("determinism", tmp_path / f"eval_{name}", "pilot_eval", env.name)
        res = evaluate_natural_episodes(model, eps, ctx=ctx, method_id="sediment", config_id=cid, seed=11, horizons=(64, 128))
        records.append(res.episode_records + res.stratum_records + res.gate_records)
    assert records[0] and records[0] == records[1]


# ---------------------------------------------------------------------------
# Protocol: freeze and the selection gate
# ---------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args], cwd=repo, check=True,
                   capture_output=True)


def _set_primary(run_dir: Path, config_id: str, accuracy) -> None:
    """Force the primary-endpoint accuracy of one configuration (a float, or one value per
    seed) in a copied run: a mock pilot with known gate values."""
    path = run_dir / "eval_episode_metrics.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    changed = 0
    for i, line in enumerate(lines):
        r = json.loads(line)
        if (r["config_id"], r["stratum"], r["metric_name"], r["suite"]) != (config_id, "final_quarter_stable", "accuracy", "natural"):
            continue
        if r["denominator"] > 0:
            acc = accuracy[r["seed"]] if isinstance(accuracy, dict) else accuracy
            r["numerator"] = acc * r["denominator"]
            r["value"] = r["numerator"] / r["denominator"]
            lines[i] = json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
            changed += 1
    assert changed, config_id
    path.write_text("".join(lines))


def _pilot_dir(tmp_path: Path, smoke_run, *, report: bool = True, primary=None, name: str = "pilot") -> Path:
    """A protocol 1.1.0 pilot: a copy of the smoke run (split ``pilot_eval``) with its
    report. ``primary`` maps ``sediment_twopath``, ``sediment_twopath_nomix`` and
    ``principal`` (the long-selected principal) to forced primary accuracies."""
    pilot = tmp_path / name
    shutil.copytree(smoke_run[1], pilot, ignore=shutil.ignore_patterns("report", "models"))
    principal = read_json(pilot / "selection.json")["long"]["principal"]["config_id"]
    for key, acc in (primary or {}).items():
        _set_primary(pilot, principal if key == "principal" else key, acc)
    if report:
        build_report(pilot, pilot / "report")
    return pilot


def _repo(tmp_path: Path) -> Path:
    """A git checkout with research.md and the amendment (the files freeze hashes)."""
    repo = tmp_path / "repo"
    (repo / "amendments").mkdir(parents=True)
    shutil.copy(REPO_ROOT / "research.md", repo / "research.md")
    shutil.copy(REPO_ROOT / "amendments" / "1.1.0.md", repo / "amendments" / "1.1.0.md")
    _git(repo, "init", "-q")
    _git(repo, "add", "research.md", "amendments/1.1.0.md")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


GATE_PASS = {"sediment_twopath": 1.0, "principal": 0.5, "sediment_twopath_nomix": 0.0}
GATE_FAIL_H1 = {"sediment_twopath": 0.51, "principal": 0.5, "sediment_twopath_nomix": 0.0}  # +1 pp < 2 pp
GATE_FAIL_MIX = {"sediment_twopath": 1.0, "principal": 0.5, "sediment_twopath_nomix": 1.0}


def _confirm_config(tmp_path: Path):
    return _variant(tmp_path, "confirm_smoke", evaluation={"split": "confirm_test", "ood_split_prefix": "confirm_ood",
                                                           "diagnostic_split": "diagnostic_confirm"})


def test_freeze_refuses_dirty_tree_and_accepts_allow_dirty_or_clean(smoke_run, tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    config = load_experiment_config(_confirm_config(tmp_path))
    assert config.master_seed == FIXTURE_MASTER_SEED
    no_report = _pilot_dir(tmp_path, smoke_run, report=False, name="pilot_no_report")
    with pytest.raises(ProtocolError, match="no pilot report"):
        freeze_protocol(config, pilot_dir=no_report, out_path=tmp_path / "noreport" / "protocol.json", allow_dirty=True, repo_root=repo)
    assert not (tmp_path / "noreport").exists()
    pilot = _pilot_dir(tmp_path, smoke_run)

    (repo / "scratch.txt").write_text("uncommitted")
    with pytest.raises(ProtocolError, match="dirty"):
        freeze_protocol(config, pilot_dir=pilot, out_path=tmp_path / "dirty" / "protocol.json", repo_root=repo)
    assert not (tmp_path / "dirty" / "protocol.json").exists()

    loose = freeze_protocol(config, pilot_dir=pilot, out_path=tmp_path / "loose" / "protocol.json", allow_dirty=True, repo_root=repo)
    assert loose["git_dirty"] and loose["allow_dirty"]
    verify_sealed(read_json(tmp_path / "loose" / "protocol.json"), "protocol_sha256", "protocol")

    (repo / "scratch.txt").unlink()
    clean = freeze_protocol(config, pilot_dir=pilot, out_path=tmp_path / "clean" / "protocol.json", repo_root=repo)
    assert not clean["git_dirty"] and not clean["allow_dirty"]
    assert clean["research_md_sha256"] == hashlib.sha256((repo / "research.md").read_bytes()).hexdigest()
    assert clean["protocol_version"] == "1.1.0"
    assert clean["amendment"] == {"path": "amendments/1.1.0.md",
                                  "sha256": hashlib.sha256((repo / "amendments" / "1.1.0.md").read_bytes()).hexdigest()}
    pilot_report = read_json(pilot / "report" / "summary.json")
    assert clean["pilot_summary"]["hypotheses"] == {k: v["status"] for k, v in pilot_report["hypotheses"].items()}
    assert clean["development_gate"]["pilot_run_id"] == pilot_report["run_id"]
    assert clean["split_namespaces"]["validation_long"] == "validation_long"
    assert set(clean["selection_rule"]["selections"]) == {"original", "long"}
    assert clean["confirm_manifest_sha256"] == load_manifest(tmp_path / "clean" / "manifest.json")["manifest_sha256"]
    assert clean["confirm_manifest_sha256"] == loose["confirm_manifest_sha256"]

    assert protocol_problems(clean, config, repo_root=repo) == []
    with monkeypatch.context() as m:
        m.setattr(pipeline, "H1_THRESHOLD_PP", 0.5)
        assert protocol_problems(clean, config, repo_root=repo) == ["thresholds"]
    with monkeypatch.context() as m:
        m.setattr(pipeline, "N_BOOT", 10)
        assert protocol_problems(clean, config, repo_root=repo) == ["thresholds"]
    for name, value in (("H3_MIN_EFFECT_PP", 0.5), ("EQUIVALENCE_MARGIN_PP", 1.0), ("H4_FINAL_QUARTER_HORIZONS", (16384,))):
        with monkeypatch.context() as m:
            m.setattr(pipeline, name, value)
            assert protocol_problems(clean, config, repo_root=repo) == ["thresholds"], name
    with monkeypatch.context() as m:
        m.setattr(pipeline, "STATISTICS_SEED", 1)
        assert protocol_problems(clean, config, repo_root=repo) == ["statistics_seed"]
    (repo / "scratch.txt").write_text("edit after freeze")
    assert protocol_problems(clean, config, repo_root=repo) == ["git working tree is dirty"]
    with pytest.raises(ProtocolError, match="dirty"):
        pipeline.verify_protocol(clean, config, repo_root=repo)
    (repo / "scratch.txt").unlink()
    amendment = repo / "amendments" / "1.1.0.md"
    original_text = amendment.read_text()
    amendment.write_text(original_text + "\nChanged after the freeze.\n")
    assert protocol_problems(clean, config, repo_root=repo) == ["amendment_sha256", "git working tree is dirty"]
    assert protocol_problems(loose, config, repo_root=repo) == ["amendment_sha256"]  # allow_dirty does not excuse it
    amendment.write_text(original_text)
    assert protocol_problems(clean, config, repo_root=repo) == []

    with pytest.raises(ProtocolError, match="confirmatory"):
        freeze_protocol(load_experiment_config(CONFIG_DIR / "smoke.yaml"), pilot_dir=pilot,
                        out_path=tmp_path / "smoke" / "protocol.json", repo_root=repo)
    with pytest.raises(ProtocolError, match="no pilot run"):
        freeze_protocol(config, pilot_dir=tmp_path / "missing", out_path=tmp_path / "x" / "protocol.json", repo_root=repo)


@pytest.mark.parametrize(("primary", "designation"), [
    (GATE_PASS, "sediment_twopath"),
    (GATE_FAIL_H1, "original_arms"),
    (GATE_FAIL_MIX, "original_arms"),
])
def test_freeze_recomputes_the_development_gate_from_the_pilot_records(smoke_run, tmp_path, primary, designation):
    repo = _repo(tmp_path)
    config = load_experiment_config(_confirm_config(tmp_path))
    pilot = _pilot_dir(tmp_path, smoke_run, primary=primary)
    out = tmp_path / "confirm" / "protocol.json"
    protocol = freeze_protocol(config, pilot_dir=pilot, out_path=out, allow_dirty=True, repo_root=repo)
    verify_sealed(read_json(out), "protocol_sha256", "protocol")
    gate = read_json(out)["development_gate"]
    assert gate == protocol["development_gate"]
    assert gate["designation"] == designation and gate["passed"] is (designation == "sediment_twopath")
    meta, sel = read_json(pilot / "metadata.json"), read_json(pilot / "selection.json")
    assert gate["pilot_run_id"] == meta["run_id"] and gate["pilot_selection_sha256"] == sel["selection_sha256"]
    assert gate["pilot_manifest_sha256"] == load_manifest(pilot / "manifest.json")["manifest_sha256"]
    assert (gate["n_boot"], gate["statistics_seed"], gate["threshold_pp"]) == (5000, 20260101, 2.0)
    h1, mix = gate["h1"], gate["h3_mix"]
    assert h1["proposed"] == "sediment_twopath" and h1["comparator"] == sel["long"]["principal"]["config_id"]
    assert mix["comparator"] == "sediment_twopath_nomix"
    expected = {str(s): 100 * (primary["sediment_twopath"] - primary["principal"]) for s in config.training.seeds}
    assert h1["per_seed_pp"] == pytest.approx(expected)
    assert h1["estimate_pp"] == pytest.approx(100 * (primary["sediment_twopath"] - primary["principal"]))
    assert mix["estimate_pp"] == pytest.approx(100 * (primary["sediment_twopath"] - primary["sediment_twopath_nomix"]))
    assert gate["checks"] == development_gate_checks(h1["estimate_pp"], h1["per_seed_pp"], mix["ci_pp"][0], 2.0)
    # The pilot report summary decides nothing: freeze reads the raw records.
    assert read_json(pilot / "report" / "summary.json")["hypotheses"]["H1"]["status"] in DECISION_STATUSES


def test_development_gate_checks_need_every_seed_above_zero():
    seeds = {"11": 3.0, "23": 2.5}
    assert all(development_gate_checks(2.75, seeds, 0.1, 2.0).values())
    assert development_gate_checks(1.9, seeds, 0.1, 2.0)["h1_seed_mean_at_least_threshold"] is False
    one_seed_below = development_gate_checks(4.0, {"11": 8.5, "23": -0.5}, 0.1, 2.0)
    assert one_seed_below == {"h1_seed_mean_at_least_threshold": True, "h1_every_seed_above_zero": False,
                              "h3_mix_ci_above_zero": True}
    assert development_gate_checks(4.0, {"11": 4.0, "23": 0.0}, 0.1, 2.0)["h1_every_seed_above_zero"] is False
    assert development_gate_checks(4.0, seeds, 0.0, 2.0)["h3_mix_ci_above_zero"] is False


def test_freeze_refuses_a_1_0_0_pilot_an_incomplete_pilot_and_a_stale_pilot_report(smoke_run, tmp_path):
    repo = _repo(tmp_path)
    config = load_experiment_config(_confirm_config(tmp_path))

    def freeze(pilot, name):
        return freeze_protocol(config, pilot_dir=pilot, out_path=tmp_path / name / "protocol.json", allow_dirty=True, repo_root=repo)

    old = _pilot_dir(tmp_path, smoke_run, name="pilot_1_0_0")
    meta = read_json(old / "metadata.json")
    write_json_atomic(old / "metadata.json", dict(meta, protocol_version="1.0.0"))
    with pytest.raises(ProtocolError, match="needs a protocol 1.1.0 pilot"):
        freeze(old, "old")

    partial = _pilot_dir(tmp_path, smoke_run, name="pilot_partial")
    progress = partial / "eval_progress.jsonl"
    lost = "natural|pilot_eval|smoke|sediment_twopath_nomix|11"
    progress.write_text("".join(line for line in progress.read_text().splitlines(keepends=True) if json.loads(line)["unit"] != lost))
    with pytest.raises(ProtocolError, match="H3-mix .* (incomplete|not_executed)"):
        freeze(partial, "partial")

    stale = _pilot_dir(tmp_path, smoke_run, name="pilot_stale")
    summary = read_json(stale / "report" / "summary.json")
    write_json_atomic(stale / "report" / "summary.json", dict(summary, selection_sha256="0" * 64))
    with pytest.raises(ProtocolError, match="rerun report"):
        freeze(stale, "stale")
    for name in ("old", "partial", "stale"):
        assert not (tmp_path / name / "protocol.json").exists()


def test_decision_rules_follow_the_protocol_version():
    original = pipeline.hypothesis_thresholds("1.0.0")
    assert set(original) == {"H1", "H2", "H3", "H4", "n_boot"}  # the 1.0.0 rules stay as frozen in pilot protocols
    amended = pipeline.hypothesis_thresholds("1.1.0")
    assert set(amended) >= {"H1", "H1-orig", "H1-sed-long", "H1-rule", "H3-mix", "H3-orig", "equivalence"}
    assert amended["H1"]["proposed"] == "sediment_twopath" and amended["H4"]["conditional_on"] == "H1"
    assert "min_difference_pp" not in amended["H1-rule"] and amended["H1-rule"]["decision"].startswith("descriptive")
    assert all("practically_inconclusive" in amended[k] for k in ("H1", "H1-orig", "H1-sed-long"))
    assert "practically_inconclusive" not in original["H1"]
    assert DecisionRules.for_version("1.1.0").h1_practically_inconclusive and not DecisionRules().h1_practically_inconclusive
    with pytest.raises(ProtocolError, match="no decision rules"):
        pipeline.hypothesis_thresholds("9.9.9")

    assert DecisionRules.for_version("1.0.0") == DecisionRules()
    assert set(DecisionRules().thresholds()) == {"H1_min_difference_pp", "H2_temporary_retention_min_pp",
                                                 "H2_max_delay_increase_observations"}
    for version, thresholds in (("1.0.0", original), ("1.1.0", amended)):
        frozen = DecisionRules.from_protocol({"protocol_version": version, "thresholds": thresholds, "statistics_seed": 7})
        assert frozen.thresholds() == DecisionRules.for_version(version).thresholds()
        assert frozen.source == "protocol.json" and frozen.statistics_seed == 7

    edited = json.loads(json.dumps(amended))
    edited["H3"]["min_effect_pp"], edited["equivalence"]["margin_pp"] = 0.5, 3.0
    edited["H4"]["final_quarter_ci_horizons"] = [16384]
    rules = DecisionRules.from_protocol({"protocol_version": "1.1.0", "thresholds": edited, "statistics_seed": 7})
    assert (rules.h3_min_effect_pp, rules.equivalence_margin_pp, rules.h4_horizons) == (0.5, 3.0, (16384,))


def test_selection_gate_blocks_confirm_test(tmp_path):
    cfg_path = _confirm_config(tmp_path)
    run_dir = tmp_path / "run"
    assert main(["--log-level", "ERROR", "run", "--config", str(cfg_path), "--out", str(run_dir)]) == EXIT_REFUSED
    assert not any(run_dir.glob("*.jsonl")) and not (run_dir / "selection.json").exists()

    config = load_experiment_config(cfg_path)
    env = config.main_environment
    eps = [generate_episode(env, 64, master_seed=config.master_seed, split="confirm_test", episode_index=0)]
    from sediment.models import build_model_for_env

    model = build_model_for_env("dual_fixed", env, params={"c": 0.25})
    kw = dict(method_id="dual_fixed", config_id="dual_fixed__c=0.25", seed=None, horizons=(64,))
    gate_dir = tmp_path / "gate"
    with pytest.raises(SelectionGateError):
        evaluate_natural_episodes(model, eps, ctx=EvalContext("r", gate_dir, "confirm_test", env.name), **kw)
    write_json_atomic(gate_dir / "protocol.json", seal({"schema_version": "1.0.0"}, "protocol_sha256"))
    with pytest.raises(SelectionGateError):  # a protocol without a linked selection is not enough
        evaluate_natural_episodes(model, eps, ctx=EvalContext("r", gate_dir, "confirm_test", env.name), **kw)


# ---------------------------------------------------------------------------
# Budget cap
# ---------------------------------------------------------------------------


def test_budget_cap_refuses_run_and_override_is_recorded(tmp_path):
    cfg = str(_variant(tmp_path, "tiny_cap", budget={"gpu_hours_cap": 1e-9, "cpu_core_hours_cap": 1e-9}))
    run_dir = tmp_path / "run"
    assert main(["--log-level", "ERROR", "run", "--config", cfg, "--out", str(run_dir)]) == EXIT_REFUSED
    assert not (run_dir / "selection.json").exists() and not any(run_dir.glob("eval_*.jsonl"))
    assert read_json(run_dir / "resources.json")["profile"]["within_budget"] is False

    argv = ["--log-level", "ERROR", "run", "--config", cfg, "--out", str(run_dir), "--override-cap", "--skip-ood", "--skip-diagnostics"]
    assert main(argv) == EXIT_RUN_FAILURES  # skipped conditions: the registered plan is not complete
    last = read_json(run_dir / "metadata.json")["invocations"][-1]
    assert last["options"]["override_cap"] is True
    assert last["budget_check"]["override_cap"] is True and last["budget_check"]["within_budget"] is False
    assert last["complete"] is False and last["failures"] == 0 and last["units_skipped"] == []
    assert last["units_completed"] == last["units_total"] < last["units_registered"]
    assert last["units_registered_completed"] == last["units_completed"]
    cost = last["measured_cost"]
    assert cost == read_json(run_dir / "resources.json")["measured_cost"]
    assert cost["within_cap"] is False and cost["cap_hours"] == 1e-9 and cost["compared_hours"] > 0  # recorded, not aborted


def test_confirmatory_run_refuses_skipped_conditions(tmp_path):
    cfg = str(_confirm_config(tmp_path))
    for flag in ("--skip-ood", "--skip-diagnostics"):
        run_dir = tmp_path / f"run{flag}"
        argv = ["--log-level", "ERROR", "run", "--config", cfg, "--protocol", str(tmp_path / "protocol.json"), "--out",
                str(run_dir), flag]
        assert main(argv) == EXIT_REFUSED
        assert not (run_dir / "metadata.json").exists() and not (run_dir / "manifest.json").exists()


def test_measured_cost_counts_training_tuning_and_evaluation(smoke_config):
    resources = {  # a|11 resumed: its .done provenance sums both invocations
        "training": {"a|11": {"wall_s": 600.0, "torch_threads": 2, "device": "cpu", "provenance": {"wall_s": 3600.0}},
                     "b|11": {"reused": True, "wall_s": 1800.0, "torch_threads": 1, "device": "cpu"},
                     "c|11": {"reused": True, "wall_s": None, "torch_threads": None, "device": None}},
        "tuning": {"wall_s": 360.0, "torch_threads": 1, "device": "cpu"},
        "eval_units": {"u1": {"wall_s": 720.0, "torch_threads": 4, "device": "cpu"},
                       "u2": {"wall_s": 10.0, "device": "cpu"}},
    }
    cost = pipeline.measured_cost(smoke_config, resources, torch.device("cpu"))
    assert cost["cpu_core_hours"] == pytest.approx({"training": 2.5, "tuning": 0.1, "evaluation": 0.8, "total": 3.4})
    assert cost["unmeasured_records"] == {"training": 1, "tuning": 0, "evaluation": 1}
    assert cost["cap_kind"] == "cpu_core_hours" and cost["cap_hours"] == smoke_config.budget.cpu_core_hours_cap
    assert cost["compared_hours"] == pytest.approx(3.4) and cost["within_cap"] is (3.4 <= cost["cap_hours"])


# ---------------------------------------------------------------------------
# End-to-end smoke CLI
# ---------------------------------------------------------------------------

RUN_ARTIFACTS = (
    "config.resolved.yaml", "manifest.json", "metadata.json", "selection.json", "resources.json",
    "eval_episode_metrics.jsonl", "eval_stratum_metrics.jsonl", "gate_summary.jsonl",
)


def _tree_digest(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and "report" not in p.relative_to(root).parts}


@pytest.fixture(scope="module")
def smoke_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("smoke_e2e")
    cfg = str(CONFIG_DIR / "smoke.yaml")
    q = ["--log-level", "ERROR"]
    assert main([*q, "verify", "--config", cfg]) == EXIT_OK
    assert main([*q, "profile", "--config", cfg, "--out", str(root / "profile")]) == EXIT_OK
    assert main([*q, "manifest", "--config", cfg, "--split", "all", "--out", str(root / "manifests" / "smoke.json")]) == EXIT_OK
    assert main([*q, "manifest", "--config", cfg, "--split", "pilot_eval", "--out", str(root / "manifests" / "test.json")]) == EXIT_OK
    assert main([*q, "tune", "--config", cfg, "--out", str(root / "baselines")]) == EXIT_OK
    assert main([*q, "train", "--config", cfg, "--model", "sediment", "--seed", "11", "--out", str(root / "train")]) == EXIT_OK
    run_dir = root / "run"
    assert main([*q, "run", "--config", cfg, "--out", str(run_dir)]) == EXIT_OK
    assert main([*q, "report", "--input", str(run_dir), "--out", str(run_dir / "report")]) == EXIT_OK
    return root, run_dir


def test_smoke_cli_end_to_end_writes_every_artifact(smoke_run):
    root, run_dir = smoke_run
    assert (root / "profile" / "resources.json").stat().st_size > 0
    assert [s["name"] for s in load_manifest(root / "manifests" / "test.json")["sections"]] == ["test"]
    assert load_manifest(root / "manifests" / "smoke.json")["manifest_sha256"] == load_manifest(run_dir / "manifest.json")["manifest_sha256"]
    assert (root / "baselines" / "tuning.json").stat().st_size > 0
    assert (root / "train" / ".done").exists() and (root / "train" / "checkpoints" / "best.pt").exists()
    for name in RUN_ARTIFACTS:
        assert (run_dir / name).stat().st_size > 0, name
    for name in ("report/report.md", "report/summary.json", *(f"report/figures/{f}.png" for f in FIGURES)):
        assert (run_dir / name).stat().st_size > 0, name
    for f in FIGURES:
        assert (run_dir / "report" / "figures" / f"{f}.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    summary = read_json(run_dir / "report" / "summary.json")
    assert set(summary["hypotheses"]) == {
        "H1", "H1-orig", "H1-sed-long", "H1-rule/dual_twopath_rule", "H1-rule/table_refute", "H2", "H3", "H3-mix", "H3-orig",
        "H4", "equivalence",
    }
    for name, h in summary["hypotheses"].items():
        assert h["status"] in DECISION_STATUSES, name
        assert h["decision_rule_source"] == "code" and h["rule"], name
    assert summary["hypotheses"]["H4"]["status"] == "incomplete"  # the smoke horizons do not include 4,096 and 16,384
    assert set(summary["completeness"]) == set(summary["hypotheses"]) | {
        "sediment_original/H2", "sediment_original/H4", "sediment_long/H2", "sediment_long/H4"}
    assert all(c["missing_records"] == [] for c in summary["completeness"].values())
    assert set(summary["selection"]) == {"original", "long", "details"}
    assert set(summary["blocks"]) == {"twopath_long", "sediment_original", "sediment_long"}
    for b in summary["blocks"].values():
        assert all(b[k]["status"] in DECISION_STATUSES for k in ("H1", "H2", "H4"))
    assert summary["amendment"]["path"] == "amendments/1.1.0.md" and summary["amendment"]["statements"]
    assert any("seeds 37 and 41" in t and "Only seed 53 is new" in t for t in summary["amendment"]["statements"])
    assert summary["development_gate"] is None and summary["amendment"]["development_gate"] is None  # no protocol
    for name in ("H1-rule/dual_twopath_rule", "H1-rule/table_refute"):
        rule = summary["hypotheses"][name]
        assert rule["status"] == "descriptive" and "threshold_pp" not in rule and rule["rule"].startswith("descriptive"), name
    assert summary["hypotheses"]["H1"]["threshold_pp"] == 2.0
    assert summary["statistics"]["thresholds"]["H1_practically_inconclusive"] is True
    hind = summary["comparisons"]["h1"]["best_in_hindsight_rule"]
    assert hind["exploratory"] is True and hind["b"].startswith("dual_twopath_rule__h=") and hind["a"] == "sediment_twopath"
    assert summary["statistics"]["thresholds"]["H3_min_effect_pp"] == 1.0
    assert summary["coverage"]["units_completed"] == summary["coverage"]["units_planned"] > 0
    assert summary["integrity"]["manifest_hash_checks"] > 0 and summary["confirmatory"] is False
    report = (run_dir / "report" / "report.md").read_text()
    for heading in ("## Question and protocol", "## Hypotheses and verdicts", "## Methods and state budget",
                    "## Leak and sanity checks", "## Failure cases", "## Limitations", "## Figures", "## Completeness",
                    "## Selection", "## Amendment 1.1.0 statements", "### Two-path mix diagnostics",
                    "### H1 (primary): `sediment_twopath` against", "### H1-orig (secondary): `sediment` against"):
        assert heading in report
    assert "\u2014" not in report
    assert "Headline conclusion: read H1 and H1-rule together" in report
    assert "`practically_inconclusive`: the 95% CI is above 0" in report
    rule_section = report.split("H1-rule (secondary, descriptive)", 1)[1].split("\n\n", 2)[1]
    assert "dual_twopath_rule best in hindsight, exploratory" in rule_section

    resources = read_json(run_dir / "resources.json")
    config = load_experiment_config(CONFIG_DIR / "smoke.yaml")
    learned = pipeline.roster_for(config).learned
    assert set(resources["training"]) == {f"{m}|{s}" for m in learned for s in config.training.seeds}
    for rec in resources["training"].values():
        assert rec["wall_s"] > 0 and rec["torch_threads"] == torch.get_num_threads() and rec["provenance"]["wall_s"] > 0
    assert resources["tuning"]["wall_s"] > 0 and all("torch_threads" in u for u in resources["eval_units"].values())
    cost = resources["measured_cost"]
    assert cost["unmeasured_records"] == {"training": 0, "tuning": 0, "evaluation": 0}
    assert cost["cpu_core_hours"]["training"] > 0 and cost["cpu_core_hours"]["evaluation"] > 0
    assert cost["within_cap"] is True and cost["cap_kind"] == "cpu_core_hours"
    last = read_json(run_dir / "metadata.json")["invocations"][-1]
    assert last["complete"] is True and last["units_registered"] == last["units_registered_completed"] == last["units_total"]


def test_reused_training_units_record_their_cost(smoke_run, tmp_path):
    _, run_dir = smoke_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("report"))
    resources = read_json(copy / "resources.json")
    trained = resources.pop("training")
    write_json_atomic(copy / "resources.json", resources)  # as if the units were trained by `train` processes
    assert main(["--log-level", "ERROR", "run", "--config", str(CONFIG_DIR / "smoke.yaml"), "--out", str(copy)]) == EXIT_OK
    reused = read_json(copy / "resources.json")["training"]
    assert set(reused) == set(trained) and all(r["reused"] for r in reused.values())
    assert all(r["wall_s"] == trained[k]["provenance"]["wall_s"] for k, r in reused.items())


def test_platform_fingerprint_holds_the_thread_count_and_old_runs_still_report(smoke_run, smoke_config, tmp_path):
    fp = manifests.platform_fingerprint()
    assert fp["torch_threads"] == torch.get_num_threads()
    manifest = build_manifest(smoke_config, sections=["validation"])
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads + 1)
        with pytest.raises(ManifestError, match="torch_threads"):
            verify_manifest(manifest, smoke_config)
    finally:
        torch.set_num_threads(threads)
    verify_manifest(manifest, smoke_config)

    # A run written before the thread count was recorded still reports (no protocol: no
    # fingerprint comparison).
    _, run_dir = smoke_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("report", "models"))
    old = read_json(copy / "manifest.json")
    del old["platform"]["torch_threads"]
    old["manifest_sha256"] = manifests._content_hash(old)
    write_json_atomic(copy / "manifest.json", old)
    for name in ("metadata.json",):
        meta = read_json(copy / name)
        for inv in meta["invocations"]:
            inv["platform_fingerprint"].pop("torch_threads", None)
        write_json_atomic(copy / name, meta)
    assert build_report(copy, tmp_path / "report")["manifest_sha256"] == old["manifest_sha256"]


def test_smoke_records_are_compact_and_complete(smoke_run):
    _, run_dir = smoke_run
    for name in ("eval_episode_metrics.jsonl", "eval_stratum_metrics.jsonl", "gate_summary.jsonl"):
        with (run_dir / name).open() as fh:
            for i, line in enumerate(fh):
                assert '": ' not in line and '", "' not in line, "JSONL lines use compact separators"
                r = json.loads(line)
                assert all(k in r for k in REQUIRED_FIELDS)
                if r["metric_name"] == "adaptation_delay":
                    assert all(k in r for k in TARGETED_FIELDS)
                if i > 2000:
                    break


def test_run_resume_is_idempotent_and_report_is_pure(smoke_run, tmp_path):
    _, run_dir = smoke_run
    before = _tree_digest(run_dir)
    assert main(["--log-level", "ERROR", "run", "--config", str(CONFIG_DIR / "smoke.yaml"), "--out", str(run_dir)]) == EXIT_OK
    after = _tree_digest(run_dir)
    changed = {k for k in before if before[k] != after.get(k)}
    assert changed <= {"metadata.json", "resources.json"}, changed
    assert set(after) == set(before)

    summary = build_report(run_dir, tmp_path / "again")
    assert _tree_digest(run_dir) == after, "report must not modify its input"
    assert summary == read_json(run_dir / "report" / "summary.json")
    assert (tmp_path / "again" / "report.md").read_text() == (run_dir / "report" / "report.md").read_text()


@pytest.mark.parametrize("method", ["sediment_twopath", "sediment"])
def test_report_marks_h2_incomplete_when_a_retention_cell_is_missing(smoke_run, tmp_path, method):
    _, run_dir = smoke_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("report", "models"))
    path = copy / "eval_stratum_metrics.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    kept = [line for line in lines if not ((r := json.loads(line))["method_id"] == method and r["stratum"] == "targeted/D1/dc0")]
    assert len(kept) < len(lines)
    path.write_text("".join(kept))
    summary = build_report(copy, tmp_path / "report")
    h2 = summary["hypotheses"]["H2"] if method == "sediment_twopath" else summary["blocks"]["sediment_original"]["H2"]
    assert h2["status"] == "incomplete" and "targeted/D1/dc0" in h2["reason"]
    assert summary["completeness"]["H2" if method == "sediment_twopath" else "sediment_original/H2"]["status"] == "incomplete"


def _record_lines(run_dir: Path) -> list[str]:
    return sorted(line for name in ("eval_episode_metrics.jsonl", "eval_stratum_metrics.jsonl", "gate_summary.jsonl")
                  for line in (run_dir / name).read_text().splitlines())


def test_run_resume_after_partly_written_units_restores_identical_records(smoke_run, tmp_path):
    _, run_dir = smoke_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("report"))
    progress = copy / "eval_progress.jsonl"
    lines = progress.read_text().splitlines(keepends=True)
    dropped = {json.loads(line)["unit"] for line in lines[-3:]}
    progress.write_text("".join(lines[:-3]))  # the records of these units stay: a crash before the progress line
    assert main(["--log-level", "ERROR", "run", "--config", str(CONFIG_DIR / "smoke.yaml"), "--out", str(copy)]) == EXIT_OK
    assert {json.loads(line)["unit"] for line in progress.read_text().splitlines()} >= dropped
    assert _record_lines(copy) == _record_lines(run_dir)


def _rewrite_first(path: Path, match, edit) -> None:
    lines = path.read_text().splitlines(keepends=True)
    for i, line in enumerate(lines):
        r = json.loads(line)
        if match(r):
            edit(r)
            lines[i] = json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
            path.write_text("".join(lines))
            return
    raise AssertionError("no matching record")


@pytest.mark.parametrize("case", ["stream_hash", "value", "run_id"])
def test_report_rejects_tampered_records(smoke_run, tmp_path, case):
    _, run_dir = smoke_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("report", "models"))
    target = copy / "eval_episode_metrics.jsonl"
    is_dual_fixed = lambda r: r["method_id"] == "dual_fixed" and r["metric_name"] == "accuracy"  # noqa: E731
    if case == "stream_hash":
        _rewrite_first(target, is_dual_fixed, lambda r: r.__setitem__("stream_hash", "f" * 64))
        match = "stream hash"
    elif case == "value":
        _rewrite_first(target, is_dual_fixed, lambda r: r.__setitem__("numerator", r["numerator"] + 1.0))
        match = "numerator / denominator"
    else:
        _rewrite_first(target, is_dual_fixed, lambda r: r.__setitem__("run_id", "other_run"))
        match = "run id"
    with pytest.raises(ReportError, match=match):
        build_report(copy, tmp_path / "report")


def test_report_rejects_a_modified_selection(smoke_run, tmp_path):
    _, run_dir = smoke_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("report", "models"))
    sel = read_json(copy / "selection.json")
    sel["original"]["principal"]["config_id"] = "dual_fixed__c=1"
    write_json_atomic(copy / "selection.json", sel)
    with pytest.raises(ReportError, match="selection_sha256"):
        build_report(copy, tmp_path / "report")


@pytest.mark.parametrize(("method", "hypothesis"), [("sediment_twopath", "H1"), ("sediment", "H1-orig")])
def test_report_marks_h1_incomplete_when_a_seed_is_missing(smoke_run, tmp_path, method, hypothesis):
    _, run_dir = smoke_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("report"))
    progress = copy / "eval_progress.jsonl"
    lost = f"natural|pilot_eval|smoke|{method}|11"
    kept = [line for line in progress.read_text().splitlines(keepends=True) if json.loads(line)["unit"] != lost]
    progress.write_text("".join(kept))
    summary = build_report(copy, tmp_path / "report")
    assert summary["hypotheses"][hypothesis]["status"] == "incomplete"
    missing = summary["coverage"]["missing_units"]
    assert any(u["method_id"] == method and u["section"] == "test" and u["seed"] == 11 for u in missing)
    assert summary["integrity"]["incomplete_unit_records"] > 0
    assert "unit(s) of section test: not executed" in (tmp_path / "report" / "report.md").read_text()


def test_report_marks_h1_incomplete_when_an_episode_is_absent_for_every_seed(smoke_run, tmp_path):
    """Per-seed counts stay equal when one episode is absent for all seeds; the
    manifest-based completeness check must still find the absent records."""
    _, run_dir = smoke_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("report", "models"))
    lost = "pilot_eval/smoke/2"
    for name in ("eval_episode_metrics.jsonl", "eval_stratum_metrics.jsonl", "gate_summary.jsonl"):
        path = copy / name
        lines = path.read_text().splitlines(keepends=True)
        kept = [line for line in lines if not ((r := json.loads(line))["method_id"] == "sediment_twopath" and r["episode_id"] == lost)]
        if name == "eval_episode_metrics.jsonl":
            assert len(kept) < len(lines)
        path.write_text("".join(kept))
    summary = build_report(copy, tmp_path / "report")
    hyp = summary["hypotheses"]
    for name in ("H1", "H1-rule/dual_twopath_rule", "H1-rule/table_refute", "H3", "H3-mix", "equivalence"):
        assert hyp[name]["status"] == "incomplete", name
        assert hyp[name]["missing_seeds"] == [] and hyp[name]["missing_record_count"] > 0, name
    assert hyp["H1-orig"]["status"] != "incomplete"  # sediment keeps every record
    absent = summary["completeness"]["H1"]["missing_records"]
    assert absent and {(m["method_id"], tuple(m["episodes"])) for m in absent} == {("sediment_twopath", (lost,))}
    assert summary["completeness"]["H1-orig"]["missing_records"] == []
    report = (tmp_path / "report" / "report.md").read_text()
    completeness = report.split("## Completeness", 1)[1].split("\n## ", 1)[0]
    assert lost in completeness and "sediment_twopath" in completeness


# ---------------------------------------------------------------------------
# Confirmatory path: freeze -> run --protocol -> report
# ---------------------------------------------------------------------------


def test_confirm_freeze_run_report_uses_frozen_rules(smoke_run, tmp_path, monkeypatch):
    cfg = str(_confirm_config(tmp_path))
    pilot = _pilot_dir(tmp_path, smoke_run, primary=GATE_FAIL_H1)
    run_dir = tmp_path / "run"
    proto = run_dir / "protocol.json"
    q = ["--log-level", "ERROR"]
    freeze = [*q, "freeze", "--config", cfg, "--pilot", str(pilot), "--out", str(proto), "--allow-dirty"]
    assert main(freeze) == EXIT_OK
    pilot_report = read_json(pilot / "report" / "summary.json")
    write_json_atomic(pilot / "report" / "summary.json", dict(pilot_report, hypotheses={}))
    before = proto.read_bytes()
    assert main(freeze) == EXIT_REFUSED  # different content: protocol.json is immutable; a refusal, not a traceback
    assert proto.read_bytes() == before
    assert read_json(proto)["development_gate"]["designation"] == "original_arms"
    assert main([*q, "run", "--config", cfg, "--protocol", str(proto), "--out", str(run_dir), "--device", "cpu"]) == EXIT_OK

    # Trained units carry the provenance a confirmatory rerun checks before reuse.
    unit = run_dir / "models" / "sediment" / "sediment" / "seed_11"
    done = read_json(unit / ".done")
    git = pipeline.git_state()
    assert {k: done["provenance"][k] for k in ("git_commit", "git_dirty")} == {k: git[k] for k in ("git_commit", "git_dirty")}
    pipeline.check_reusable_training(unit, git)
    write_json_atomic(unit / ".done", {k: v for k, v in done.items() if k != "provenance"})
    with pytest.raises(ProtocolError, match="no provenance"):
        pipeline.check_reusable_training(unit, git)
    write_json_atomic(unit / ".done", dict(done, provenance=dict(done["provenance"], git_commit="0" * 40)))
    with pytest.raises(ProtocolError, match="another code state"):
        pipeline.check_reusable_training(unit, git)
    before_run = _tree_digest(run_dir)
    assert main([*q, "run", "--config", cfg, "--protocol", str(proto), "--out", str(run_dir), "--device", "cpu"]) == EXIT_REFUSED
    changed = {k for k, v in _tree_digest(run_dir).items() if before_run.get(k) != v}
    assert changed <= {"metadata.json", "resources.json"}, changed  # refused before any training or evaluation
    write_json_atomic(unit / ".done", done)

    summary = build_report(run_dir, tmp_path / "report")
    assert summary["development_gate"] == read_json(proto)["development_gate"]
    assert summary["amendment"]["development_gate"]["designation"] == "original_arms"
    report = (tmp_path / "report" / "report.md").read_text()
    h1_block = report.split("### H1 (primary)", 1)[1].split("\n### ", 1)[0]
    assert "`sediment_twopath` is not supported by the pilot" in h1_block
    assert "Development gate (amendment section 7; values recomputed by `freeze`" in report
    assert summary["protocol_problems"] == [] and summary["confirmatory"] is False  # --allow-dirty is never confirmatory
    assert summary["statistics"]["decision_rules_source"] == "protocol.json"
    strata = summary["comparisons"]["strata"]
    assert {r["name"] for r in strata["strata"]} >= {"ordinary_stable", "recent_permanent", "active_temporary"}
    assert {r["metric"] for r in strata["calibration"]} == {"accuracy", "nll", "brier", "ece", "tie_frequency"}
    assert strata["gates"] and strata["slow_state"] and strata["paired_prefix"] and strata["recovery_accuracy"]
    assert "## Conditional strata, calibration and state diagnostics" in (tmp_path / "report" / "report.md").read_text()

    frozen = summary["statistics"]["thresholds"]
    assert frozen["H3_min_effect_pp"] == 1.0 and frozen["equivalence_margin_pp"] == 2.0
    assert frozen["H4_final_quarter_ci_horizons"] == [4096, 16384] and frozen["H4_conditional_on_H1"] is True

    monkeypatch.setattr(pipeline, "H1_THRESHOLD_PP", 0.5)  # a code change after freeze
    monkeypatch.setattr(pipeline, "H3_MIN_EFFECT_PP", 0.25)
    changed = build_report(run_dir, tmp_path / "report_changed")
    assert changed["protocol_problems"] == ["thresholds"] and changed["confirmatory"] is False
    assert changed["hypotheses"]["H1"]["threshold_pp"] == 2.0  # the frozen rule decides
    assert changed["hypotheses"]["H3"]["min_effect_pp"] == 1.0
    assert changed["statistics"]["thresholds"] == frozen
    assert "does not match the current state (thresholds)" in (tmp_path / "report_changed" / "report.md").read_text()
