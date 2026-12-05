"""Protocol 2.0.0 end to end on a tiny configuration with the fixture master seed:
freeze -> every run stage -> report through the CLI, then resume idempotence, the
numerical failure rule, and the report integrity checks on the produced run.

The rule pool is reduced to five configurations of three families for speed; every
stage, the frozen design and the report use the same reduced pool. One candidate of a
choice group (``generic_twobank`` at learning rate 1e-2) fails numerically by injection.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest
import torch
from conftest import write_tiny_protocol2_config

from sediment.cli import main
from sediment.evaluate import seal
from sediment.io import read_json
from sediment.models import GRIDS
from sediment.pipeline import REPO_ROOT
from sediment.protocol2 import design, stages
from sediment.protocol2.decision import CONTRAST_LABELS, H1_LABELS, INCOMPLETE
from sediment.protocol2.report import (
    DISCLOSURES,
    REPORT_FILE,
    Analysis,
    analyze_h1,
    build_protocol2_report,
    load_run,
)
from sediment.report import ReportError

pytestmark = pytest.mark.e2e

SMALL_POOL = {
    "dual_novelty": [{"g_hi": 0.15, "g_lo": 0.03}, {"g_hi": 1, "g_lo": 0.1}],
    "dual_fixed": [dict(p) for p in GRIDS["dual_fixed"][:2]],
    "dual_twopath_rule": [{"h": 9}],
}
FAILING_ARM = design.Arm("burnin_steps", "generic_twobank", (), 1e-2)
# Appended on every invocation by design; every other file is a result.
LOG_DIRS = ("cost", "invocations")


@pytest.fixture(scope="module")
def small_pool():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(design, "pool_grids", lambda: {f: [dict(p) for p in g] for f, g in SMALL_POOL.items()})
        design.pool_configs.cache_clear()
        original = stages.train_arm

        def train_arm(config, arm, seed, out_dir, **kw):
            if arm == FAILING_ARM:
                raise FloatingPointError("injected non-finite gradient norm at step 1")
            return original(config, arm, seed, out_dir, **kw)

        mp.setattr(stages, "train_arm", train_arm)
        threads = torch.get_num_threads()
        try:
            yield
        finally:
            torch.set_num_threads(threads)
    design.pool_configs.cache_clear()


def _result_hashes(run_dir: Path) -> dict[str, str]:
    return {str(p.relative_to(run_dir)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(run_dir.rglob("*"))
            if p.is_file() and p.relative_to(run_dir).parts[0] not in LOG_DIRS}


def _run_args(cfg: Path, run_dir: Path, stage: str) -> list[str]:
    return ["run", "--threads", "1", "--config", str(cfg), "--device", "cpu", "--protocol", str(run_dir / "protocol.json"),
            "--out", str(run_dir), "--stage", stage]


@pytest.fixture(scope="module")
def e2e(small_pool, tmp_path_factory):
    root = tmp_path_factory.mktemp("protocol2_e2e")
    cfg = write_tiny_protocol2_config(root / "configs")
    run_dir, report_dir = root / "run", root / "report"
    run_dir.mkdir()
    assert main(["freeze", "--threads", "1", "--config", str(cfg), "--out", str(run_dir / "protocol.json"), "--allow-dirty"]) == 0
    assert main(_run_args(cfg, run_dir, "all")) == 0
    assert main(["report", "--threads", "1", "--input", str(run_dir), "--out", str(report_dir)]) == 0
    return cfg, run_dir, report_dir


def test_end_to_end_report(e2e):
    _, _, report_dir = e2e
    summary = read_json(report_dir / "summary.json")
    assert summary["h1"]["status"] in H1_LABELS and summary["h1"]["status"] != INCOMPLETE
    assert summary["h1"]["label_a"] in CONTRAST_LABELS and summary["h1"]["label_b"] in CONTRAST_LABELS
    integ = summary["integrity"]
    assert integ["missing_units"] == [] and integ["protocol_problems"] == []
    assert integ["allow_dirty_at_freeze"] is True and integ["confirmatory"] is False
    assert summary["selection"]["configurations"] == 5
    for row in summary["per_load"]:
        assert row["delta"]["complete"] and row["delta"]["label"] in CONTRAST_LABELS
        assert set(row["headroom_validation"]) == {"oracle_pp", "R_star_pp", "estimate_pp", "ci_pp"}
    assert all(r["M_minus"]["complete"] and r["family"] in SMALL_POOL for r in summary["family_best_post_hoc"])
    assert len(summary["targeted"]["learned"]) == len(design.ROLES) and summary["targeted"]["missing"] == []
    text = (report_dir / REPORT_FILE).read_text()
    assert "Confirmatory: no." in text and "post hoc" in text and "K/d_k = 2 loss" in text
    assert f"selection_sha256: `{integ['selection_sha256']}`" in text
    assert all(d in text for d in DISCLOSURES)
    assert all((report_dir / "figures" / f).stat().st_size > 0 for f in summary["figures"])


def test_numerical_failure_leaves_the_choice_group(e2e):
    _, run_dir, report_dir = e2e
    selection = read_json(run_dir / "selection.json")
    name = FAILING_ARM.name(load_run(run_dir).config)
    choice = selection["learned_choices"]["generic_twobank"]
    assert choice["excluded_failed"] == [name] and name not in choice["scores"] and choice["chosen"] not in (None, name)
    assert selection["incomplete_roles"] == {}
    assert [(f["arm"], f["seed"]) for f in selection["training_failures"]] == [(name, 1), (name, 2)]
    for seed in (1, 2):
        rec = read_json(run_dir / "models" / "burnin_steps" / name.split("/", 1)[1] / f"seed_{seed}" / stages.FAILED_FILE)
        assert rec["failure_class"] == "numerical" and rec["retries"] == 0
    text = (report_dir / REPORT_FILE).read_text()
    assert "Training units failed numerically: 2." in text and name in text


def test_resume_is_idempotent(e2e, capsys):
    cfg, run_dir, _ = e2e
    before = _result_hashes(run_dir)
    costs = len(list((run_dir / "cost").rglob("*.json")))
    for stage in stages.STAGES:
        assert main(_run_args(cfg, run_dir, stage)) == 0
    assert _result_hashes(run_dir) == before
    assert len(list((run_dir / "cost").rglob("*.json"))) > costs
    out = capsys.readouterr().out
    assert f"selection_sha256 {read_json(run_dir / 'selection.json')['selection_sha256']}" in out


def test_h1_is_incomplete_when_m_failed(e2e):
    _, run_dir, _ = e2e
    run = load_run(run_dir)
    assert analyze_h1(Analysis(run))["status"] != INCOMPLETE
    run.selection = {**run.selection, "incomplete_roles": {"M": "failed numerically on seeds [1]"}}
    h1 = analyze_h1(Analysis(run))
    assert h1["status"] == INCOMPLETE and h1["a"]["complete"] is False


def _copy(run_dir: Path, tmp_path: Path) -> Path:
    out = tmp_path / "run"
    shutil.copytree(run_dir, out)
    return out


def _reseal(path: Path, edit) -> None:
    sel = read_json(path)
    sel.pop("selection_sha256")
    edit(sel)
    path.chmod(0o644)
    path.write_text(json.dumps(seal(sel, "selection_sha256")))


def test_report_refuses_a_tampered_selection(e2e, tmp_path):
    _, run_dir, _ = e2e
    config = load_run(run_dir).config
    env = config.h1_primary

    def other_rule(sel):
        current = sel["rules"]["environments"][env]["selected"]["config_id"]
        sel["rules"]["environments"][env]["selected"] = next(
            t for t in sel["rules"]["environments"][env]["top"] if t["config_id"] != current)

    def other_choice(sel):
        scores = sel["learned_choices"]["sediment_twopath_fixmix"]["scores"]
        sel["learned_choices"]["sediment_twopath_fixmix"]["chosen"] = next(
            n for n in scores if n != sel["learned_choices"]["sediment_twopath_fixmix"]["chosen"])

    for i, (edit, field) in enumerate(((other_rule, "rules"), (other_choice, "learned_choices"))):
        bad = _copy(run_dir, tmp_path / str(i))
        _reseal(bad / "selection.json", edit)
        with pytest.raises(ReportError, match=f"field '{field}' differs"):
            load_run(bad)
    bad = _copy(run_dir, tmp_path / "tune")
    tune = next(p for p in sorted((bad / "tune").rglob("chunk_*.jsonl")) if p.stat().st_size)
    tune.chmod(0o644)
    tune.write_text(tune.read_text().replace("\n", " \n", 1))  # same rows, other bytes
    with pytest.raises(ReportError, match="'tune_files' differs"):
        load_run(bad)
    bad = _copy(run_dir, tmp_path / "ckpt")
    best = next((bad / "models" / "burnin_steps").rglob("best.pt"))
    best.chmod(0o644)
    best.write_bytes(best.read_bytes() + b"\0")
    with pytest.raises(ReportError, match="changed after training"):
        load_run(bad)


def test_report_prints_override_cap_uses(e2e, tmp_path):
    _, run_dir, _ = e2e
    bad = _copy(run_dir, tmp_path)
    inv = read_json(next((bad / "invocations").glob("tune-*.json")))
    (bad / "invocations" / "tune-3-override.json").write_text(json.dumps({**inv, "index": 3, "override_cap": True}))
    build_protocol2_report(bad, tmp_path / "report")
    text = (tmp_path / "report" / REPORT_FILE).read_text()
    assert re.search(r"Runs with --override-cap: tune unit 3 at \S+ on ", text)


def test_disclosures_cover_the_amendment():
    """Every record hash and D3 number of amendment section 9 is printed by the report."""
    text = (REPO_ROOT / "amendments" / "2.0.0.md").read_text()
    section9 = text[text.index("## 9. Disclosures"):text.index("## 10.")]
    joined = " ".join(DISCLOSURES)
    for sha in re.findall(r"[0-9a-f]{64}", section9):
        assert sha in joined
    for number in re.findall(r"[+-]?\d+\.\d+", section9):
        assert number in joined, number
