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
from sediment.cli import EXIT_OK, EXIT_REFUSED, main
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
from sediment.report import FIGURES, ReportError, build_report
from sediment.train import learned_config_id, load_trained_model

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"


def _variant(tmp_path: Path, name: str, *, environment: str = "smoke", evaluation=None, budget=None, training=None) -> Path:
    """A smoke-scale configuration file with overrides (environments.yaml copied beside it)."""
    data = yaml.safe_load((CONFIG_DIR / "smoke.yaml").read_text())
    data["name"] = name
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
        assert {"validation", "test", "ood/long_bursts", "diagnostic/orthogonal", "diagnostic/paired_prefix",
                "diagnostic/targeted", "diagnostic/idle_gap"} <= names
        seeds = _derived_seeds(m)
        assert len(seeds) == len(set(seeds)), "derived seeds collide inside one manifest"
        train = {ns["split"] for ns in m["train_namespaces"]}
        assert train.isdisjoint({s["split"] for s in m["sections"]})
    # Exploratory and confirmatory evaluation namespaces share no split, episode or seed
    # (validation is one shared namespace by design).
    def held_out(m):
        secs = [s for s in m["sections"] if s["name"] != "validation"]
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


def _confirm_config(tmp_path: Path):
    return _variant(tmp_path, "confirm_smoke", evaluation={"split": "confirm_test", "ood_split_prefix": "confirm_ood",
                                                           "diagnostic_split": "diagnostic_confirm"})


def test_freeze_refuses_dirty_tree_and_accepts_allow_dirty_or_clean(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    shutil.copy(REPO_ROOT / "research.md", repo / "research.md")
    _git(repo, "init", "-q")
    _git(repo, "add", "research.md")
    _git(repo, "commit", "-q", "-m", "init")
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    write_json_atomic(pilot / "metadata.json", {"run_id": "pilot_x", "config_name": "smoke", "config_hash": "0" * 64})
    config = load_experiment_config(_confirm_config(tmp_path))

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
    assert clean["confirm_manifest_sha256"] == load_manifest(tmp_path / "clean" / "manifest.json")["manifest_sha256"]
    assert clean["confirm_manifest_sha256"] == loose["confirm_manifest_sha256"]

    assert protocol_problems(clean, config, repo_root=repo) == []
    with monkeypatch.context() as m:
        m.setattr(pipeline, "H1_THRESHOLD_PP", 0.5)
        assert protocol_problems(clean, config, repo_root=repo) == ["thresholds"]
    with monkeypatch.context() as m:
        m.setattr(pipeline, "N_BOOT", 10)
        assert protocol_problems(clean, config, repo_root=repo) == ["thresholds"]
    with monkeypatch.context() as m:
        m.setattr(pipeline, "STATISTICS_SEED", 1)
        assert protocol_problems(clean, config, repo_root=repo) == ["statistics_seed"]
    (repo / "scratch.txt").write_text("edit after freeze")
    assert protocol_problems(clean, config, repo_root=repo) == ["git working tree is dirty"]
    with pytest.raises(ProtocolError, match="dirty"):
        pipeline.verify_protocol(clean, config, repo_root=repo)
    (repo / "scratch.txt").unlink()

    with pytest.raises(ProtocolError, match="confirmatory"):
        freeze_protocol(load_experiment_config(CONFIG_DIR / "smoke.yaml"), pilot_dir=pilot,
                        out_path=tmp_path / "smoke" / "protocol.json", repo_root=repo)
    with pytest.raises(ProtocolError, match="no pilot run"):
        freeze_protocol(config, pilot_dir=tmp_path / "missing", out_path=tmp_path / "x" / "protocol.json", repo_root=repo)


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
    assert main(argv) == EXIT_OK
    last = read_json(run_dir / "metadata.json")["invocations"][-1]
    assert last["options"]["override_cap"] is True
    assert last["budget_check"]["override_cap"] is True and last["budget_check"]["within_budget"] is False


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
    assert set(summary["hypotheses"]) == {"H1", "H2", "H3", "H4"}
    assert all(h["status"] in ("supported", "not_supported", "incomplete") for h in summary["hypotheses"].values())
    assert summary["coverage"]["units_completed"] == summary["coverage"]["units_planned"] > 0
    assert summary["integrity"]["manifest_hash_checks"] > 0 and summary["confirmatory"] is False
    report = (run_dir / "report" / "report.md").read_text()
    for heading in ("## Question and protocol", "## Hypotheses and verdicts", "## Methods and state budget",
                    "## Leak and sanity checks", "## Failure cases", "## Limitations", "## Figures"):
        assert heading in report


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


def test_report_marks_h2_incomplete_when_a_retention_cell_is_missing(smoke_run, tmp_path):
    _, run_dir = smoke_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("report", "models"))
    path = copy / "eval_stratum_metrics.jsonl"
    lines = path.read_text().splitlines(keepends=True)
    kept = [line for line in lines if not ((r := json.loads(line))["method_id"] == "sediment" and r["stratum"] == "targeted/D1/dc0")]
    assert len(kept) < len(lines)
    path.write_text("".join(kept))
    summary = build_report(copy, tmp_path / "report")
    h2 = summary["hypotheses"]["H2"]
    assert h2["status"] == "incomplete" and "targeted/D1/dc0" in h2["reason"]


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
    sel["principal"]["config_id"] = "dual_fixed__c=1"
    write_json_atomic(copy / "selection.json", sel)
    with pytest.raises(ReportError, match="selection_sha256"):
        build_report(copy, tmp_path / "report")


def test_report_marks_h1_incomplete_when_a_seed_is_missing(smoke_run, tmp_path):
    _, run_dir = smoke_run
    copy = tmp_path / "run"
    shutil.copytree(run_dir, copy, ignore=shutil.ignore_patterns("report"))
    progress = copy / "eval_progress.jsonl"
    lost = "natural|pilot_eval|smoke|sediment|11"
    kept = [line for line in progress.read_text().splitlines(keepends=True) if json.loads(line)["unit"] != lost]
    progress.write_text("".join(kept))
    summary = build_report(copy, tmp_path / "report")
    assert summary["hypotheses"]["H1"]["status"] == "incomplete"
    missing = summary["coverage"]["missing_units"]
    assert any(u["method_id"] == "sediment" and u["section"] == "test" and u["seed"] == 11 for u in missing)
    assert summary["integrity"]["incomplete_unit_records"] > 0
    assert "unit(s) of section test: not executed" in (tmp_path / "report" / "report.md").read_text()


# ---------------------------------------------------------------------------
# Confirmatory path: freeze -> run --protocol -> report
# ---------------------------------------------------------------------------


def test_confirm_freeze_run_report_uses_frozen_rules(tmp_path, monkeypatch):
    cfg = str(_confirm_config(tmp_path))
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    write_json_atomic(pilot / "metadata.json", {"run_id": "pilot_x", "config_name": "smoke", "config_hash": "0" * 64})
    run_dir = tmp_path / "run"
    proto = run_dir / "protocol.json"
    q = ["--log-level", "ERROR"]
    freeze = [*q, "freeze", "--config", cfg, "--pilot", str(pilot), "--out", str(proto), "--allow-dirty"]
    assert main(freeze) == EXIT_OK
    write_json_atomic(pilot / "metadata.json", {"run_id": "pilot_y", "config_name": "smoke", "config_hash": "0" * 64})
    before = proto.read_bytes()
    assert main(freeze) == EXIT_REFUSED  # different content: protocol.json is immutable; a refusal, not a traceback
    assert proto.read_bytes() == before
    assert main([*q, "run", "--config", cfg, "--protocol", str(proto), "--out", str(run_dir), "--device", "cpu"]) == EXIT_OK

    summary = build_report(run_dir, tmp_path / "report")
    assert summary["protocol_problems"] == [] and summary["confirmatory"] is False  # --allow-dirty is never confirmatory
    assert summary["statistics"]["decision_rules_source"] == "protocol.json"
    strata = summary["comparisons"]["strata"]
    assert {r["name"] for r in strata["strata"]} >= {"ordinary_stable", "recent_permanent", "active_temporary"}
    assert {r["metric"] for r in strata["calibration"]} == {"accuracy", "nll", "brier", "ece", "tie_frequency"}
    assert strata["gates"] and strata["slow_state"] and strata["paired_prefix"] and strata["recovery_accuracy"]
    assert "## Conditional strata, calibration and state diagnostics" in (tmp_path / "report" / "report.md").read_text()

    monkeypatch.setattr(pipeline, "H1_THRESHOLD_PP", 0.5)  # a code change after freeze
    changed = build_report(run_dir, tmp_path / "report_changed")
    assert changed["protocol_problems"] == ["thresholds"] and changed["confirmatory"] is False
    assert changed["hypotheses"]["H1"]["threshold_pp"] == 2.0  # the frozen rule decides
    assert "does not match the current state (thresholds)" in (tmp_path / "report_changed" / "report.md").read_text()
