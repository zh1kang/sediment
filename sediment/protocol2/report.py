"""Report of a protocol 2.0.0 run: ``report.md``, ``summary.json`` and figures.

The report never trains, tunes or evaluates. Before any statistic it checks:

* ``protocol.json`` and ``selection.json`` are sealed and linked; the selection and the
  test manifest are linked; both manifests match their content and the configuration;
* ``protocol_problems`` against the current state (any problem, a freeze from a dirty
  tree, or a freeze with ``--allow-dirty`` makes the run non-confirmatory; the problems
  are listed);
* every computed field of ``selection.json`` (tune file hashes, R*(L), family bests, the
  load-blind rule, the learned choices, the training failures and the checkpoint
  hashes) equals the value recomputed from the raw tune files and training units;
* every evaluation file belongs to the plan rebuilt from the configuration and the
  sealed selection, and every record has the run id, the test split, the protocol
  horizon, ``value == numerator / denominator``, and a stream hash equal to the test
  manifest hash of its (environment, key condition, episode).

A contrast is ``incomplete`` when any (seed, episode) record of its endpoint is
absent; missing units are listed and never score zero. A role that is incomplete under
the numerical failure rule has no evaluation units; every contrast with it is
``incomplete``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sediment import SCHEMA_VERSION
from sediment.data.manifests import ManifestError
from sediment.evaluate import SelectionGateError, load_verified_selection, verify_sealed
from sediment.io import read_json, read_jsonl, write_bytes_atomic, write_json_atomic
from sediment.protocol2.config import Protocol2Config, load_resolved_protocol2_config
from sediment.protocol2.decision import (
    INCOMPLETE,
    LABEL_TEXT,
    above_zero,
    below_zero,
    classify_contrast,
    h1_decision,
    replication_passes,
)
from sediment.protocol2.design import (
    CONTROL_ROLES,
    ENDPOINT,
    ENDPOINT_TEXT,
    HEADROOM_REFERENCE,
    MECHANISM_PAIRS,
    REFERENCES,
    ROLES,
    TEST_SPLIT,
    RuleConfig,
    trained_arms,
)
from sediment.protocol2.protocol import (
    PROTOCOL_FILE,
    VALIDATION_MANIFEST_FILE,
    protocol_problems,
)
from sediment.protocol2.stages import (
    CONFIG_RESOLVED_FILE,
    FAILED_FILE,
    STAGES,
    SUMMARY_FILE,
    TEST_MANIFEST_FILE,
    eval_path,
    learned_target,
    model_dir,
    rule_targets,
    targeted_path,
    verify_selection_inputs,
)
from sediment.protocol2.streams import (
    content_sha256,
    section_name,
    stream_hashes,
    verify_manifest_content,
)
from sediment.report import ReportError, _legend, _new_figure, _not_executed, _save
from sediment.statistics import EpisodeMatrix, paired_bootstrap

REPORT_FILE = "report.md"
REPORT_SUMMARY_FILE = "summary.json"
FIGURE_DIR = "figures"
FIGURES = ("fig1_load_sweep.png", "fig2_delta_per_load.png", "fig3_orthogonal_keys.png", "fig4_controls.png",
           "fig5_stability_plasticity.png")
RULE_ROLES = ("R*", "load_blind")
REFERENCE_IDS = tuple(rc.config_id for rc in REFERENCES)
STATE_FIELDS = ("allocated_bytes_per_stream", "logical_used_bytes_per_stream")
_VALUE_TOL = 1e-9


def pp(x: float | None) -> float | None:
    return None if x is None else 100.0 * x


def _clean(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, Mapping):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        return _clean(obj.item())
    return obj


# ---------------------------------------------------------------------------
# Loading and integrity
# ---------------------------------------------------------------------------


@dataclass
class RunData:
    run_dir: Path
    config: Protocol2Config
    protocol: dict[str, Any]
    selection: dict[str, Any]
    test_manifest: dict[str, Any]
    problems: list[str]
    run_id: str
    # (environment, keys, unit label) -> records of the evaluation file
    records: dict[tuple[str, str, str], list[dict[str, Any]]]
    # environment -> test episode ids (identical for both key conditions)
    episode_ids: dict[str, list[str]]
    missing_units: list[str]


def _check_record(r: Mapping[str, Any], *, where: str, run_id: str, env_name: str, keys: str, horizon: int,
                  hashes: Mapping[tuple[str, str, str], str]) -> None:
    if r.get("schema_version") != SCHEMA_VERSION or r.get("run_id") != run_id:
        raise ReportError(f"{where}: record of another run or schema ({r.get('run_id')!r}, {r.get('schema_version')!r})")
    if r.get("split") != TEST_SPLIT or r.get("environment") != env_name or r.get("keys") != keys or r.get("horizon") != horizon:
        raise ReportError(f"{where}: record does not belong to ({TEST_SPLIT}, {env_name}, {keys}, horizon {horizon})")
    expected = hashes.get((env_name, keys, r["episode_id"]))
    if expected is None or r.get("stream_hash") != expected:
        raise ReportError(f"{where}: {r['episode_id']} stream hash differs from the test manifest")
    num, den, value = r.get("numerator"), r.get("denominator"), r.get("value")
    if num is not None and den and (value is None or abs(value - num / den) > _VALUE_TOL):
        raise ReportError(f"{where}: value != numerator / denominator for {r['episode_id']}")


def expected_eval_files(config: Protocol2Config, selection: Mapping[str, Any]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Every planned evaluation file: ``(environment, keys, unit label) -> unit``."""
    out = {}
    for env_name in config.evaluation_environments:
        for keys in config.key_conditions(env_name):
            for t, _ in rule_targets(config, selection, env_name):
                out[(env_name, keys, t.label)] = {"label": t.label, "roles": t.roles, "seed": None}
            for role in ROLES:
                if role in selection["incomplete_roles"]:
                    continue
                for seed in config.training.seeds:
                    t, _ = learned_target(config, selection, role, seed)
                    out[(env_name, keys, t.label)] = {"label": t.label, "roles": t.roles, "seed": seed}
    return out


def load_run(input_dir: str | Path) -> RunData:
    run_dir = Path(input_dir)
    for name in (CONFIG_RESOLVED_FILE, PROTOCOL_FILE, VALIDATION_MANIFEST_FILE):
        if not (run_dir / name).exists():
            raise ReportError(f"{run_dir / name} is missing")
    config = load_resolved_protocol2_config(run_dir / CONFIG_RESOLVED_FILE)
    protocol = read_json(run_dir / PROTOCOL_FILE)
    verify_sealed(protocol, "protocol_sha256", "protocol.json")
    if protocol.get("config_sha256") != config.config_hash():
        raise ReportError("protocol.json was frozen for another configuration")
    validation = read_json(run_dir / VALIDATION_MANIFEST_FILE)
    try:
        verify_manifest_content(validation, config, "validation")
    except ManifestError as exc:
        raise ReportError(str(exc)) from exc
    if validation["manifest_sha256"] != protocol["validation_manifest_sha256"]:
        raise ReportError("validation_manifest.json does not match protocol.json")
    selection = load_verified_selection(run_dir)
    if selection.get("config_sha256") != config.config_hash():
        raise ReportError("selection.json was written for another configuration")
    try:
        verify_selection_inputs(config, run_dir, selection)
    except SelectionGateError as exc:
        raise ReportError(str(exc)) from exc
    if not (run_dir / TEST_MANIFEST_FILE).exists():
        raise ReportError(f"{run_dir / TEST_MANIFEST_FILE} is missing; the select stage is not complete")
    manifest = read_json(run_dir / TEST_MANIFEST_FILE)
    try:
        verify_manifest_content(manifest, config, "test")
    except ManifestError as exc:
        raise ReportError(str(exc)) from exc
    if manifest.get("selection_sha256") != selection["selection_sha256"] or manifest["manifest_sha256"] != content_sha256(manifest):
        raise ReportError("test_manifest.json is not linked to the sealed selection.json")
    run_id = f"{config.name}_{protocol['protocol_sha256'][:12]}"
    hashes = stream_hashes(manifest)
    expected = expected_eval_files(config, selection)
    planned = {eval_path(run_dir, e, k, lab) for (e, k, lab) in expected}
    for path in sorted((run_dir / "eval").rglob("*.jsonl")) if (run_dir / "eval").exists() else []:
        if path not in planned:
            raise ReportError(f"{path} is not a unit of the registered plan")
    records, missing = {}, []
    for (env_name, keys, label) in expected:
        path = eval_path(run_dir, env_name, keys, label)
        if not path.exists():
            missing.append(f"{env_name}/{keys}/{label}")
            continue
        rows = read_jsonl(path)
        for r in rows:
            _check_record(r, where=str(path), run_id=run_id, env_name=env_name, keys=keys, horizon=config.horizon, hashes=hashes)
        records[(env_name, keys, label)] = rows
    ids = {}
    for env_name in config.evaluation_environments:
        section = next(s for s in manifest["sections"] if s["name"] == section_name("test", env_name))
        ids[env_name] = sorted(r["episode_id"] for r in section["episodes"])
    return RunData(run_dir, config, protocol, selection, manifest, protocol_problems(protocol, config), run_id, records, ids,
                   missing)


# ---------------------------------------------------------------------------
# Matrices and contrasts
# ---------------------------------------------------------------------------


class Analysis:
    """Endpoint matrices of the evaluated controllers. A controller is a learned role
    (``M``, a control) or a rule: ``R*`` and ``load_blind`` (resolved per environment
    from the sealed selection), ``family_best:<family>``, or a reference config id."""

    def __init__(self, run: RunData) -> None:
        self.run = run
        self.config = run.config
        self.selection = run.selection

    def is_learned(self, ref: str) -> bool:
        return ref in ROLES

    def rule_config_id(self, ref: str, env_name: str) -> str:
        rules = self.selection["rules"]
        if ref == "R*":
            return rules["environments"][env_name]["selected"]["config_id"]
        if ref == "load_blind":
            return rules["load_blind"]["selected"]["config_id"]
        if ref.startswith("family_best:"):
            return rules["environments"][env_name]["family_best"][ref.split(":", 1)[1]]["config_id"]
        if ref in REFERENCE_IDS:
            return ref
        raise KeyError(ref)

    def is_incomplete_role(self, ref: str) -> bool:
        return ref in self.selection["incomplete_roles"]

    def unit_labels(self, ref: str, env_name: str) -> dict[int | None, str]:
        if self.is_learned(ref):
            if self.is_incomplete_role(ref):
                # No evaluation unit exists, so every matrix of the role is incomplete.
                return {s: f"failed__{ref}@{s}" for s in self.config.training.seeds}
            return {s: learned_target(self.config, self.selection, ref, s)[0].label for s in self.config.training.seeds}
        return {None: self.rule_config_id(ref, env_name)}

    def matrix(self, ref: str, env_name: str, keys: str = "random", stratum: str = ENDPOINT["stratum"],
               metric: str = ENDPOINT["metric_name"]) -> tuple[EpisodeMatrix, bool]:
        labels = self.unit_labels(ref, env_name)
        ids = self.run.episode_ids[env_name]
        rows, present = [], set()
        for seed, label in labels.items():
            for r in self.run.records.get((env_name, keys, label), []):
                if r["stratum"] == stratum and r["metric_name"] == metric:
                    if r["seed"] != seed:
                        raise ReportError(f"{env_name}/{keys}/{label}: record seed {r['seed']} differs from the unit seed {seed}")
                    rows.append(r)
                    present.add((seed, r["episode_id"]))
        complete = len(present) == len(labels) * len(ids)
        m = EpisodeMatrix.from_records(rows, episode_ids=ids, seeds=list(labels), label=ref, stratum=stratum, metric_name=metric)
        return m, complete

    def mean(self, ref: str, env_name: str, keys: str = "random") -> dict[str, Any]:
        m, complete = self.matrix(ref, env_name, keys)
        if not complete:
            return {"mean_pp": None, "ci_pp": [None, None], "complete": False}
        res = paired_bootstrap(m)
        return {"mean_pp": res.estimate_pp, "ci_pp": list(res.ci_pp), "complete": True}

    def contrast(self, a: str, b: str, env_name: str, keys: str = "random") -> dict[str, Any]:
        """``a - b`` in pp on the test streams of ``env_name``, two-way paired bootstrap.
        A deterministic ``a`` against a learned ``b`` is computed as ``-(b - a)``."""
        ma, ca = self.matrix(a, env_name, keys)
        mb, cb = self.matrix(b, env_name, keys)
        out = {"a": a, "b": b, "a_unit": self._unit_text(a, env_name), "b_unit": self._unit_text(b, env_name),
               "environment": env_name, "keys": keys}
        if not (ca and cb):
            return {**out, "estimate_pp": None, "ci_pp": [None, None], "complete": False, "label": INCOMPLETE}
        flip = ma.seeds == (None,) and mb.seeds != (None,)
        res = paired_bootstrap(mb, ma) if flip else paired_bootstrap(ma, mb)
        est, lo, hi = res.estimate_pp, *res.ci_pp
        if flip:
            est, lo, hi = -est, -hi, -lo
        return {**out, "estimate_pp": est, "ci_pp": [lo, hi], "complete": True, "pairing": res.pairing,
                "valid_episodes": res.valid_episodes, "label": classify_contrast(est, lo, hi)}

    def interaction(self, a: str, b: str, env_name: str) -> dict[str, Any]:
        """``(a - b)`` on orthogonal keys minus ``(a - b)`` on random keys (same events)."""
        def change(ref: str) -> tuple[EpisodeMatrix, bool]:
            (r, cr), (o, co) = self.matrix(ref, env_name, "random"), self.matrix(ref, env_name, "orthogonal")
            return EpisodeMatrix.from_values(o.value - r.value, valid=o.valid & r.valid, seeds=r.seeds, episode_ids=r.episode_ids,
                                             label=ref), cr and co
        (ma, ca), (mb, cb) = change(a), change(b)
        out = {"a": a, "b": b, "environment": env_name, "keys": "orthogonal minus random"}
        if not (ca and cb):
            return {**out, "estimate_pp": None, "ci_pp": [None, None], "complete": False, "label": INCOMPLETE}
        flip = ma.seeds == (None,) and mb.seeds != (None,)
        res = paired_bootstrap(mb, ma) if flip else paired_bootstrap(ma, mb)
        est, lo, hi = res.estimate_pp, *res.ci_pp
        if flip:
            est, lo, hi = -est, -hi, -lo
        return {**out, "estimate_pp": est, "ci_pp": [lo, hi], "complete": True, "label": classify_contrast(est, lo, hi)}

    def _unit_text(self, ref: str, env_name: str) -> str:
        if self.is_learned(ref):
            return next(iter(self.unit_labels(ref, env_name).values())).rsplit("@", 1)[0]
        return self.rule_config_id(ref, env_name)

    def state(self, ref: str, env_name: str) -> dict[str, int] | None:
        label = next(iter(self.unit_labels(ref, env_name).values()))
        rows = self.run.records.get((env_name, "random", label))
        return {k: rows[0][k] for k in STATE_FIELDS} if rows else None


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------


def tune_index(run: RunData) -> dict[tuple[str, str], dict[str, Any]]:
    out = {}
    for env_name in run.config.evaluation_environments:
        for path in sorted((run.run_dir / "tune" / env_name).glob("chunk_*.jsonl")):
            for r in read_jsonl(path):
                out[(env_name, r["config_id"])] = r
    return out


def headroom(tune: Mapping[tuple[str, str], Mapping[str, Any]], env_name: str, rstar: str) -> dict[str, Any]:
    """``oracle_prev_or_current - R*(L)`` on the rule-validation streams: a descriptive
    column that changes no decision and no label."""
    o, r = tune.get((env_name, RuleConfig.of(HEADROOM_REFERENCE).config_id)), tune.get((env_name, rstar))
    if o is None or r is None:
        return {"estimate_pp": None, "ci_pp": [None, None]}
    mats = [EpisodeMatrix.from_values(np.array([x["stable_accuracy_episodes"]], dtype=float), seeds=[None],
                                      episode_ids=x["episode_ids"], label=x["config_id"]) for x in (o, r)]
    res = paired_bootstrap(*mats)
    est = pp(o["stable_accuracy_macro"] - r["stable_accuracy_macro"])
    return {"oracle_pp": pp(o["stable_accuracy_macro"]), "R_star_pp": pp(r["stable_accuracy_macro"]), "estimate_pp": est,
            "ci_pp": list(res.ci_pp)}


def analyze_h1(an: Analysis) -> dict[str, Any]:
    c = an.config
    a = an.contrast("M", "R*", c.h1_primary)
    b = an.contrast("M", "R*", c.natural_environment)
    return {"a": a, "b": b, **h1_decision(a, b)}


def per_load(an: Analysis, tune: Mapping) -> list[dict[str, Any]]:
    rows = []
    for env_name in an.config.evaluation_environments:
        e = an.config.env(env_name)
        rstar = an.rule_config_id("R*", env_name)
        delta = an.contrast("M", "R*", env_name)
        rows.append({
            "environment": env_name, "K": e.K, "d_k": e.d_k, "keys_per_dim": an.config.keys_per_dim(env_name),
            "role": _env_role(an.config, env_name), "R_star": rstar,
            "means_pp": {ref: an.mean(ref, env_name)["mean_pp"] for ref in ("M", *RULE_ROLES, *REFERENCE_IDS)},
            "delta": delta, "vs_load_blind": an.contrast("M", "load_blind", env_name),
            "headroom_validation": headroom(tune, env_name, rstar),
        })
    return rows


def _env_role(config: Protocol2Config, env_name: str) -> str:
    if env_name == config.natural_environment:
        return "natural (H1 b)"
    if env_name == config.h1_primary:
        return "H1 a"
    if env_name == config.h1_replication:
        return "replication"
    if env_name in config.scope_limit_environments:
        return "scope limit"
    return "load sweep"


def secondaries(an: Analysis, loads: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    c = an.config
    by_env = {r["environment"]: r for r in loads}
    rep = by_env[c.h1_replication]["delta"]
    scope = [{**by_env[e]["delta"], "below_zero": below_zero(by_env[e]["delta"])} for e in c.scope_limit_environments]
    nat = by_env[c.natural_environment]["delta"]
    return {
        "replication": {**rep, "passes": replication_passes(rep)},
        "scope_limit": scope,
        "validation_headroom": {r["environment"]: r["headroom_validation"] for r in loads},
        "natural_superiority": {**nat, "above_zero": above_zero(nat)},
        "load_blind": [r["vs_load_blind"] for r in loads],
        "orthogonal_interaction": [an.interaction("M", "R*", e) for e in c.orthogonal_environments],
        "orthogonal_delta": [an.contrast("M", "R*", e, "orthogonal") for e in c.orthogonal_environments],
    }


def family_best_post_hoc(an: Analysis) -> list[dict[str, Any]]:
    """Post hoc, descriptive: per environment (random keys), the family best of L with the
    highest test mean, and M minus it. The comparator is chosen on test streams, so this
    table carries no label and enters no decision."""
    rows = []
    for env_name in an.config.evaluation_environments:
        families = sorted(an.selection["rules"]["environments"][env_name]["family_best"])
        means = {f: an.mean(f"family_best:{f}", env_name)["mean_pp"] for f in families}
        done = {f: m for f, m in means.items() if m is not None}
        best = min(done, key=lambda f: (-done[f], f)) if len(done) == len(families) else None
        rstar = an.selection["rules"]["environments"][env_name]["selected"]["method_id"]
        if best is None:
            rows.append({"environment": env_name, "family": None, "config_id": None, "test_mean_pp": None, "R_star_family": rstar,
                         "M_minus": {"estimate_pp": None, "ci_pp": [None, None], "complete": False}})
            continue
        c = an.contrast("M", f"family_best:{best}", env_name)
        rows.append({"environment": env_name, "family": best, "config_id": an.rule_config_id(f"family_best:{best}", env_name),
                     "test_mean_pp": done[best], "R_star_family": rstar,
                     "M_minus": {k: c[k] for k in ("estimate_pp", "ci_pp", "complete")}})
    return rows


def controls(an: Analysis) -> dict[str, Any]:
    c = an.config
    cells = [(c.natural_environment, "random"), (c.h1_primary, "random"), (c.h1_replication, "random")]
    if c.natural_environment in c.orthogonal_environments:
        cells.append((c.natural_environment, "orthogonal"))
    vs_m = {role: [an.contrast("M", role, e, k) for e, k in cells] for role in CONTROL_ROLES}
    pair_cells = [(c.natural_environment, "random"), (c.h1_primary, "random")]
    if c.natural_environment in c.orthogonal_environments:
        pair_cells.append((c.natural_environment, "orthogonal"))
    pairs = [an.contrast(a, b, e, k) for a, b in MECHANISM_PAIRS for e, k in pair_cells]
    means = {role: {e: an.mean(role, e)["mean_pp"] for e in c.evaluation_environments} for role in ROLES}
    return {"cells": [list(x) for x in cells], "M_minus_control": vs_m, "mechanism_pairs": pairs, "means_pp": means}


def targeted(an: Analysis) -> dict[str, Any]:
    """Seed means of the targeted-suite aggregates per learned role, and the rule units."""
    run, c = an.run, an.config

    def row(t: Mapping[str, Any]) -> dict[str, Any]:
        g = t["targeted"]
        return {"temporary_retention_pp": pp(g["h2_temporary_retention"]),
                "restricted_mean_delay": g["delay_pooled"]["restricted_mean_delay"],
                "censoring_pp": pp(g["delay_pooled"]["censoring_fraction"]), "D16_retention_pp": pp(g["out_of_range_D16"])}

    out: dict[str, Any] = {"learned": {}, "rules": {}, "missing": []}
    for role in ROLES:
        if an.is_incomplete_role(role):
            continue
        per_seed = {}
        for seed, label in an.unit_labels(role, c.natural_environment).items():
            path = targeted_path(run.run_dir, label)
            if path.exists():
                per_seed[str(seed)] = row(read_json(path))
            else:
                out["missing"].append(label)
        if len(per_seed) == len(c.training.seeds):
            keys = next(iter(per_seed.values())).keys()
            out["learned"][role] = {**{k: _mean([s[k] for s in per_seed.values()]) for k in keys}, "per_seed": per_seed}
    for t, _ in rule_targets(c, an.selection, c.natural_environment):
        path = targeted_path(run.run_dir, t.label)
        if path.exists():
            out["rules"][t.label] = {**row(read_json(path)), "roles": list(t.roles)}
        else:
            out["missing"].append(t.label)
    return out


def _mean(xs: Sequence[float | None]) -> float | None:
    return None if any(x is None for x in xs) or not xs else sum(xs) / len(xs)


def references(an: Analysis) -> list[dict[str, Any]]:
    c = an.config
    rows = []
    for ref in ("M", *RULE_ROLES, *REFERENCE_IDS):
        rows.append({"controller": ref, "state_natural": an.state(ref, c.natural_environment),
                     "means_pp": {e: an.mean(ref, e)["mean_pp"] for e in c.evaluation_environments}})
    return rows


def training(run: RunData) -> list[dict[str, Any]]:
    rows = []
    for arm in trained_arms():
        for seed in run.config.training.seeds:
            path = model_dir(run.run_dir, run.config, arm, seed) / SUMMARY_FILE
            failed = path.with_name(FAILED_FILE)
            if failed.exists():
                rows.append({"arm": arm.name(run.config), "seed": seed, "complete": False, "failed": read_json(failed)["error"]})
                continue
            if not path.exists():
                rows.append({"arm": arm.name(run.config), "seed": seed, "complete": False})
                continue
            s = read_json(path)
            rows.append({"arm": s["arm"], "seed": seed, "complete": True, "steps": s["steps"], "parameters": s["parameters"],
                         "best_step": s["best_step"], "best_val_long_accuracy_pp": pp(s["best_val_long_accuracy"]),
                         "best_at_last_check": s["best_at_last_check"]})
    return rows


def m_best_at_last_check(run: RunData, train_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    m = ROLES["M"][0].name(run.config)
    rows = [r for r in train_rows if r["arm"] == m and r["complete"]]
    return {"arm": m, "seeds": len(run.config.training.seeds), "complete": len(rows),
            "best_at_last_check": sum(1 for r in rows if r["best_at_last_check"])}


def override_cap_uses(run_dir: Path) -> list[dict[str, Any]]:
    """Every invocation that ran with ``--override-cap``."""
    out = []
    for path in sorted((run_dir / "invocations").glob("*.json")) if (run_dir / "invocations").exists() else []:
        r = read_json(path)
        if r.get("override_cap"):
            out.append({"file": path.name, "stage": r.get("stage"), "index": r.get("index"), "started_utc": r.get("started_utc"),
                        "host": r.get("host")})
    return out


def cost(run: RunData) -> dict[str, Any]:
    by_stage = {s: 0.0 for s in STAGES}
    not_ok = 0
    for path in sorted((run.run_dir / "cost").rglob("*.json")) if (run.run_dir / "cost").exists() else []:
        r = read_json(path)
        by_stage[r["stage"]] += r["wall_s"] * r["torch_threads"] / 3600
        not_ok += r.get("outcome", "ok") != "ok"
    budget = run.protocol["budget"]
    return {"measured_core_hours": by_stage, "measured_total": sum(by_stage.values()),
            "projected": budget["projected_cpu_core_hours"], "cap": budget["cpu_core_hours_cap"],
            "failed_or_interrupted_unit_invocations": not_ok, "override_cap_uses": override_cap_uses(run.run_dir)}


def is_confirmatory(protocol: Mapping[str, Any], problems: Sequence[str]) -> bool:
    """Confirmatory only with no protocol problem and a freeze from a clean tree without
    ``--allow-dirty``."""
    return not problems and not protocol["git_dirty"] and not protocol["allow_dirty"]


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

_SWEEP_REFS = ("M", "R*", "load_blind", "table_refute__h=9", "bayes_known_smoothed", HEADROOM_REFERENCE)


def _err(c: Mapping[str, Any]) -> tuple[float, float, float] | None:
    if not c.get("complete"):
        return None
    e, (lo, hi) = c["estimate_pp"], c["ci_pp"]
    return e, e - lo, hi - e


def fig_load_sweep(an: Analysis, loads: Sequence[Mapping[str, Any]]):
    dks = sorted({r["d_k"] for r in loads})
    fig, axes = _new_figure(len(dks))
    for ax, dk in zip(axes, dks):
        sub = sorted((r for r in loads if r["d_k"] == dk), key=lambda r: r["keys_per_dim"])
        for ref in _SWEEP_REFS:
            label = RuleConfig.of(ref).config_id if ref == HEADROOM_REFERENCE else ref
            pts = [(r["keys_per_dim"], r["means_pp"].get(label)) for r in sub]
            pts = [(x, y) for x, y in pts if y is not None]
            if pts:
                ax.plot(*zip(*pts), marker="o", lw=1.2, label=ref)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("K / d_k")
        ax.set_ylabel("final-quarter stable accuracy (%)")
        ax.set_title(f"d_k = {dk} (random keys)", fontsize=10)
        _legend(ax, loc="lower left")
    return fig


def fig_delta(an: Analysis, loads: Sequence[Mapping[str, Any]]):
    fig, axes = _new_figure(1, width=7.0)
    ax = axes[0]
    xs, labels = [], []
    for i, r in enumerate(loads):
        e = _err(r["delta"])
        labels.append(r["environment"])
        xs.append(i)
        if e is not None:
            ax.errorbar([i], [e[0]], yerr=[[e[1]], [e[2]]], fmt="o", color="#1f77b4", capsize=3)
    for y, style in ((0, "-"), (2, "--"), (-1, ":")):
        ax.axhline(y, color="#7f7f7f", lw=0.8, ls=style)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("M minus R*(L) (pp, 95% CI)")
    ax.set_title("Delta(L) on test streams, random keys", fontsize=10)
    return fig


def fig_orthogonal(an: Analysis, sec: Mapping[str, Any], loads: Sequence[Mapping[str, Any]]):
    fig, axes = _new_figure(1)
    ax = axes[0]
    envs = list(an.config.orthogonal_environments)
    if not envs:
        _not_executed(ax, "orthogonal keys", "no orthogonal environment")
        return fig
    by_env = {r["environment"]: r["delta"] for r in loads}
    orth = {c["environment"]: c for c in sec["orthogonal_delta"]}
    for j, (name, src, color) in enumerate((("random", by_env, "#1f77b4"), ("orthogonal", orth, "#d62728"))):
        for i, e in enumerate(envs):
            err = _err(src[e])
            if err is not None:
                ax.errorbar([i + (j - 0.5) * 0.2], [err[0]], yerr=[[err[1]], [err[2]]], fmt="o", color=color, capsize=3,
                            label=name if i == 0 else None)
    ax.axhline(0, color="#7f7f7f", lw=0.8)
    ax.set_xticks(range(len(envs)))
    ax.set_xticklabels(envs, fontsize=8)
    ax.set_ylabel("M minus R*(L) (pp, 95% CI)")
    ax.set_title("Key condition", fontsize=10)
    _legend(ax)
    return fig


def fig_controls(an: Analysis, ctl: Mapping[str, Any]):
    cells = [tuple(c) for c in ctl["cells"]]
    fig, axes = _new_figure(len(cells), width=4.2, height=4.5)
    for ax, (e, k) in zip(axes, cells):
        roles = list(ctl["M_minus_control"])
        for i, role in enumerate(roles):
            c = next(x for x in ctl["M_minus_control"][role] if x["environment"] == e and x["keys"] == k)
            err = _err(c)
            if err is not None:
                ax.errorbar([err[0]], [i], xerr=[[err[1]], [err[2]]], fmt="o", color="#1f77b4", capsize=3)
        ax.axvline(0, color="#7f7f7f", lw=0.8)
        ax.set_yticks(range(len(roles)))
        ax.set_yticklabels(roles, fontsize=7)
        ax.set_xlabel("M minus control (pp)")
        ax.set_title(f"{e} ({k} keys)", fontsize=10)
    return fig


def fig_frontier(an: Analysis, tg: Mapping[str, Any]):
    fig, axes = _new_figure(1)
    ax = axes[0]
    pts = [(r, v) for r, v in tg["learned"].items()] + [(lab, v) for lab, v in tg["rules"].items()]
    if not pts:
        _not_executed(ax, "targeted suite", "no unit complete")
        return fig
    for i, (name, v) in enumerate(pts):
        if v["restricted_mean_delay"] is None or v["temporary_retention_pp"] is None:
            continue
        ax.scatter([v["restricted_mean_delay"]], [v["temporary_retention_pp"]], s=18, marker="o" if name in ROLES else "s",
                   label=name)
    ax.set_xlabel("restricted mean adaptation delay (events, censored at 16)")
    ax.set_ylabel("temporary retention (%)")
    ax.set_title(f"Targeted suite, {an.config.natural_environment}", fontsize=10)
    _legend(ax, loc="best", ncol=2)
    return fig


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _f(x: float | None, nd: int = 2) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _ci(c: Mapping[str, Any]) -> str:
    if not c.get("complete"):
        return "incomplete"
    lo, hi = c["ci_pp"]
    return f"{c['estimate_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def _md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return out


DISCLOSURES = (
    ("Protocol 1.1.0 (amendment 2.0.0, section 2): H1 supported, sediment_twopath minus principal (long) dual_novelty "
     "+2.75 pp [2.15, 3.36]; H1-rule +1.75 pp against dual_twopath_rule and -7.19 pp against table_refute; H2 not supported "
     "(restricted mean delay +10.6 events, 57.3% censored); H3 not supported (+0.18 pp); H3-mix supported. Caveats: training "
     "seeds 11 and 23 and the validation episodes were shared with the pilot; validation NLL still fell at the last check for "
     "31 of 50 learned units; on development streams the D1 challenger hand rule scored 82.85% against 79.91% for "
     "sediment_twopath."),
    ("Development origin (9.1): the primary load (K/d_k = 1 at d_k = 64), the method M (sediment_denoised_notrace) and its "
     "recipe burnin_steps were chosen in development stages D1 to D3 on development streams (master seed 20261203, dev_ "
     "namespaces, pilot_eval, diagnostic_dev). Ledger artifacts/dev-2.0.0/variants.json "
     "(757bee2bd2b72b8feb490638fb4737ceeb8bdf958942bc6ab80a6f7f5d5e7e94); D3 plan artifacts/dev-2.0.0/d3/plan.json "
     "(ce6edcc6c9abaf4525df24a6f007f4735d4ea8efedc3ded1d06a638618dd106f); D3 rule selection d3/rule_selection.json "
     "(9086ccb56c5898a762d6ba39e3f8746682d2a85ecc5440d985f5b0c932cd0dc0); D3 results d3/results.json "
     "(9e8c2766838c39796846dd57fcce7a3d4fe14158220ac12fb4c9844299aa7d4d)."),
    ("D3 dry run (9.2; development streams, seeds 101 and 103, 32 episodes per environment): (a) dev_load_k64_d64 +2.46 pp "
     "[1.65, 3.25] against dual_novelty__g_hi=0.15__g_lo=0.03; (b) id +1.00 pp [0.40, 1.60] against "
     "dual_soft_challenger__b=0.03__c=1__h=9.5; replication dev_load_k128_d128 +2.56 pp [1.81, 3.33]; scope cells -14.06 "
     "and -14.11 pp; orthogonal-key interaction id -0.36 pp, dev_load_k64_d64 +6.74 pp, dev_load_k128_d128 +9.23 pp; "
     "sediment_denoised minus M -0.31 pp [-0.55, -0.07], so M has no trace; M's best step was the last check for both seeds "
     "(M may still improve after 2,048 updates); measured cost 41.4 CPU core-hours on Della genoa."),
    ("Shared validation streams in D3 (9.3): D3 chose checkpoints on the 1.1.0 validation_long streams, which the 1.1.0 "
     "confirmatory run also used; protocol 2.0.0 uses a new master seed, new training seeds and new v2_ namespaces."),
    ("Grid edges (9.4): D3 selected rules at an edge of their grid; a wider check past these edges on the D3 validation "
     "streams (1,092 scores, development Mac) did not raise R*(L): best extended configuration "
     "dual_challenger_rule__cold=0.55__h=8 at 82.63% against R*(id) 83.04%, and 68.53% and 68.08% against R*(L) 72.58% and "
     "72.43% at the two unit-load cells. Records artifacts/dev-2.0.0/d3_edge/validation.jsonl "
     "(47d69e16a7cf831dea306288fddc61554106fd0751679a2312c47d7fc83ac3a0) and artifacts/dev-2.0.0/d3_edge/d3_edge_check.py "
     "(31e87cf26a5edc32ddccb1ba33aefa037dbdf12b67490a35a8b51bf42752e52d). The 2.0.0 pool adds the edge values b in "
     "{0.2, 0.3, 0.5, 1} and cold in {0.55, 0.65, 0.75}."),
    ("Scope limit (9.5): table_refute and bayes_known_smoothed (references, never comparators) scored about 86.4% to 87.3% at "
     "every load in D3, above M at every load; the claim is about the registered pool of in-memory rules that read only the "
     "public view and the shared state."),
    ("Sensitivity of part (a) (6.3): the D3 estimate 2.46 pp was only 0.46 pp above the 2 pp threshold; with 8 seeds and 96 "
     "episodes the expected 95% CI half-width is about 0.23 to 0.46 pp, so part (a) can fail on new data when the true "
     "effect is near the D3 value."),
)


def render_markdown(s: Mapping[str, Any]) -> str:
    c = s["config"]
    h1 = s["h1"]
    lines = [f"# Protocol 2.0.0 report: {c['name']}", ""]
    integ = s["integrity"]
    lines += ["## Status", "",
              f"Run id: `{s['run_id']}`.",
              f"Confirmatory: {'yes' if integ['confirmatory'] else 'no'}.",
              f"Freeze: git dirty {integ['git_dirty_at_freeze']}, --allow-dirty {integ['allow_dirty_at_freeze']}.",
              f"Protocol problems: {', '.join(integ['protocol_problems']) or 'none'}.",
              f"selection_sha256: `{integ['selection_sha256']}`.",
              f"Missing evaluation units: {len(integ['missing_units'])}.",
              f"Training units failed numerically: {len(integ['training_failures'])}.",
              f"Incomplete roles: {', '.join(f'{r} ({why})' for r, why in integ['incomplete_roles'].items()) or 'none'}.",
              ("Runs with --override-cap: " + (", ".join(f"{u['stage']} unit {u['index']} at {u['started_utc']} on {u['host']}"
                                                         for u in s['cost']['override_cap_uses']) or "none") + "."),
              f"Endpoint: {ENDPOINT_TEXT}.",
              f"Rule configurations searched: {s['selection']['configurations']} per load environment.", ""]
    lines += ["## H1 (intersection-union)", "",
              f"Decision: **{h1['status']}**.", ""]
    rows = []
    for part, crit in (("a", "estimate >= 2 pp and CI lower > 0"), ("b", "CI lower > -1 pp")):
        x = h1[part]
        passes = h1[f"{part}_passes"]
        rows.append([part, x["environment"], f"`{x['b_unit']}`", _ci(x), crit, "n/a" if passes is None else ("pass" if passes else "fail"),
                     LABEL_TEXT[h1[f"label_{part}"]]])
    lines += _md_table(["part", "environment", "R*(L)", "M minus R*(L) (pp, 95% CI)", "criterion", "result", "label"], rows)
    lines += ["", "## Per-load table (random keys, test streams)", ""]
    rows = []
    for r in s["per_load"]:
        m = r["means_pp"]
        hv = r["headroom_validation"]
        rows.append([r["environment"], r["role"], r["K"], r["d_k"], f"{r['keys_per_dim']:g}", _f(m.get("M")), _f(m.get("R*")),
                     f"`{r['R_star']}`", _ci(r["delta"]), LABEL_TEXT[r["delta"]["label"]], _ci(r["vs_load_blind"]),
                     _f(hv.get("estimate_pp"))])
    lines += _md_table(["environment", "role", "K", "d_k", "K/d_k", "M (%)", "R* (%)", "R*(L)", "Delta (pp)", "label",
                        "M minus load-blind (pp)", "validation headroom (pp, descriptive)"], rows)
    sec = s["secondaries"]
    lines += ["", ("Validation headroom is oracle_prev_or_current minus R*(L) on the rule-validation streams; it is "
                   "descriptive and changes no decision or label."),
              ("Any headline statement of this result must also report the K/d_k = 2 loss: "
               + "; ".join(f"{x['environment']} {_ci(x)}" for x in sec["scope_limit"]) + ".")]
    lines += ["", "## M minus the best family best on test (post hoc)", "",
              ("Post hoc and descriptive: the comparator is the family best of L (chosen on validation within its family) with "
               "the highest mean on the test streams, so it is chosen on test data; no label, no decision."), ""]
    lines += _md_table(["environment", "best family on test", "config", "its test mean (%)", "R*(L) family",
                        "M minus it (pp, 95% CI)"],
                       [[x["environment"], x["family"] or "n/a", f"`{x['config_id']}`" if x["config_id"] else "n/a",
                         _f(x["test_mean_pp"]), x["R_star_family"], _ci(x["M_minus"])] for x in s["family_best_post_hoc"]])
    lines += ["", "## Secondary contrasts", "",
              (f"Replication ({sec['replication']['environment']}): {_ci(sec['replication'])}, "
               f"{'n/a' if sec['replication']['passes'] is None else ('passes' if sec['replication']['passes'] else 'fails')} "
               "the criteria of (a)."),
              f"Natural superiority: {_ci(sec['natural_superiority'])}, CI above zero: {sec['natural_superiority']['above_zero']}.",
              f"Load-blind rule: `{s['selection']['load_blind']}`.", ""]
    lines += _md_table(["scope-limit cell", "Delta (pp)", "prediction Delta < 0 holds"],
                       [[x["environment"], _ci(x), x["below_zero"]] for x in sec["scope_limit"]])
    lines += [""]
    lines += _md_table(["orthogonal cell", "Delta on orthogonal keys (pp)", "interaction: orthogonal minus random (pp)", "label"],
                       [[o["environment"], _ci(o), _ci(i), LABEL_TEXT[i["label"]]]
                        for o, i in zip(sec["orthogonal_delta"], sec["orthogonal_interaction"])])
    ctl = s["controls"]
    lines += ["", "## Controls (M minus control, pp)", ""]
    header = ["control"] + [f"{e} ({k})" for e, k in ctl["cells"]]
    lines += _md_table(header, [[role] + [_ci(x) for x in xs] for role, xs in ctl["M_minus_control"].items()])
    lines += ["", "Mechanism pairs (a minus b, pp):", ""]
    lines += _md_table(["a", "b", "environment", "keys", "estimate [95% CI]"],
                       [[x["a"], x["b"], x["environment"], x["keys"], _ci(x)] for x in ctl["mechanism_pairs"]])
    lines += ["", "Learned choices (validation, before test access):", ""]
    lines += _md_table(["role", "chosen", "excluded (failed numerically)", "rule"],
                       [[r, f"`{v['chosen']}`" if v["chosen"] else "none (every candidate failed)",
                         ", ".join(v["excluded_failed"]) or "none", v["rule"]] for r, v in s["learned_choices"].items()])
    tg = s["targeted"]
    lines += ["", f"## Targeted suite ({c['natural_environment']})", ""]
    trow = [[n, _f(v["temporary_retention_pp"]), _f(v["restricted_mean_delay"]), _f(v["censoring_pp"]), _f(v["D16_retention_pp"])]
            for n, v in [*tg["learned"].items(), *tg["rules"].items()]]
    lines += _md_table(["controller", "temporary retention (%)", "restricted mean delay", "censored (%)", "D16 retention (%)"], trow)
    lines += ["", "## References and state size", ""]
    envs = c["evaluation_environments"]
    lines += _md_table(["controller", "allocated bytes/stream", "logical bytes/stream", *envs],
                       [[r["controller"], *(("n/a", "n/a") if r["state_natural"] is None else
                                            (r["state_natural"]["allocated_bytes_per_stream"], r["state_natural"]["logical_used_bytes_per_stream"])),
                         *[_f(r["means_pp"][e]) for e in envs]] for r in s["references"]])
    lines += ["", "## Training", ""]
    mb = s["m_best_at_last_check"]
    lines += [(f"M ({mb['arm']}): best step at the last check for {mb['best_at_last_check']} of {mb['complete']} complete seeds "
               f"({mb['seeds']} registered)."), ""]
    lines += _md_table(["arm", "seed", "steps", "best step", "best at last check", "validation accuracy (%)"],
                       [[t["arm"], t["seed"], t.get("steps", "failed" if t.get("failed") else "missing"), t.get("best_step", "n/a"),
                         t.get("best_at_last_check", "n/a"), _f(t.get("best_val_long_accuracy_pp"))] for t in s["training"]])
    if integ["training_failures"]:
        lines += ["", "Numerical failures:", ""] + [f"- `{f['arm']}` seed {f['seed']}: {f['error']}" for f in integ["training_failures"]]
    co = s["cost"]
    lines += ["", "## Cost (CPU core-hours)", "",
              f"Measured: {co['measured_total']:.2f} of the cap {co['cap']:.2f} (projected {co['projected']['total']:.2f}).",
              f"Failed or interrupted unit invocations (counted): {co['failed_or_interrupted_unit_invocations']}.", ""]
    lines += _md_table(["stage", "measured"], [[k, f"{v:.3f}"] for k, v in co["measured_core_hours"].items()])
    lines += ["", "## Disclosures", ""] + [f"- {d}" for d in DISCLOSURES]
    if integ["missing_units"]:
        lines += ["", "## Units not executed", ""] + [f"- `{u}`" for u in integ["missing_units"]]
    lines += ["", "## Figures", ""] + [f"![{f}]({FIGURE_DIR}/{f})" for f in s["figures"]]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def build_protocol2_report(input_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    run = load_run(input_dir)
    an = Analysis(run)
    tune = tune_index(run)
    loads = per_load(an, tune)
    h1 = analyze_h1(an)
    sec = secondaries(an, loads)
    ctl = controls(an)
    tg = targeted(an)
    train_rows = training(run)
    rules = run.selection["rules"]
    summary = {
        "schema_version": SCHEMA_VERSION, "protocol_version": run.config.protocol_version, "run_id": run.run_id,
        "config": {"name": run.config.name, "natural_environment": run.config.natural_environment,
                   "evaluation_environments": list(run.config.evaluation_environments), "seeds": list(run.config.training.seeds)},
        "integrity": {"protocol_problems": run.problems, "git_dirty_at_freeze": run.protocol["git_dirty"],
                      "allow_dirty_at_freeze": run.protocol["allow_dirty"],
                      "confirmatory": is_confirmatory(run.protocol, run.problems), "missing_units": run.missing_units,
                      "selection_sha256": run.selection["selection_sha256"],
                      "training_failures": run.selection["training_failures"],
                      "incomplete_roles": run.selection["incomplete_roles"]},
        "selection": {"configurations": rules["configurations"], "pool_sha256": rules["pool_sha256"],
                      "R_star": {e: v["selected"]["config_id"] for e, v in rules["environments"].items()},
                      "load_blind": rules["load_blind"]["selected"]["config_id"]},
        "h1": h1, "hypotheses": {"H1": {"status": h1["status"]}}, "per_load": loads, "secondaries": sec, "controls": ctl,
        "family_best_post_hoc": family_best_post_hoc(an),
        "learned_choices": {r: {"chosen": v["chosen"], "excluded_failed": v["excluded_failed"], "rule": v["rule"]}
                            for r, v in run.selection["learned_choices"].items()},
        "targeted": tg, "references": references(an), "training": train_rows,
        "m_best_at_last_check": m_best_at_last_check(run, train_rows), "cost": cost(run),
        "disclosures": list(DISCLOSURES),
    }
    out = Path(out_dir)
    (out / FIGURE_DIR).mkdir(parents=True, exist_ok=True)
    builders = ((FIGURES[0], lambda: fig_load_sweep(an, loads)), (FIGURES[1], lambda: fig_delta(an, loads)),
                (FIGURES[2], lambda: fig_orthogonal(an, sec, loads)), (FIGURES[3], lambda: fig_controls(an, ctl)),
                (FIGURES[4], lambda: fig_frontier(an, tg)))
    for name, build in builders:
        _save(build(), out / FIGURE_DIR / name)
    summary["figures"] = list(FIGURES)
    summary = _clean(summary)
    write_json_atomic(out / REPORT_SUMMARY_FILE, summary)
    write_bytes_atomic(out / REPORT_FILE, render_markdown(summary).encode("utf-8"))
    return summary


def is_protocol2_run(input_dir: str | Path) -> bool:
    from sediment.protocol2.config import is_protocol2_file

    path = Path(input_dir) / CONFIG_RESOLVED_FILE
    return path.exists() and is_protocol2_file(path)


__all__ = ["DISCLOSURES", "FIGURES", "build_protocol2_report", "is_confirmatory", "is_protocol2_run", "load_run",
           "override_cap_uses"]
