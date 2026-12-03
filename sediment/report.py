"""Report: pure aggregation of one run directory into ``report.md``, ``summary.json``
and the eight required figures (research.md 9, 12; FINAL_PLAN.md 1.1, 7).

The report never trains, tunes, or evaluates a model. It reads the raw artifacts of
``run`` and checks them before any statistic is computed:

* ``config.resolved.yaml``, ``metadata.json`` and ``manifest.json`` agree on the
  configuration hash; the manifest hash matches its content;
* ``selection.json`` (and ``protocol.json``, ``baselines/tuning.json`` when present)
  are sealed and linked;
* every metric record has the required fields, the run's schema version and run id,
  and ``value == numerator / denominator`` where both are present;
* every per-episode record carries a stream hash that is identical for every method
  that saw the same (split, environment, episode, horizon), and equal to the manifest
  hash where the manifest stores one (natural streams must be in the manifest);
* every completed unit belongs to the evaluation plan rebuilt from the configuration
  and the sealed selection.

Records of incomplete units (no line in ``eval_progress.jsonl``) are not used.
Missing units are listed as not executed; they never score zero.
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sediment import SCHEMA_VERSION
from sediment.config import ExperimentConfig, load_resolved_config
from sediment.data.manifests import ManifestError, load_manifest
from sediment.evaluate import (
    EPISODE_METRICS_FILE,
    FAILURES_FILE,
    GATE_SUMMARY_FILE,
    PROTOCOL_FILE,
    SELECTION_FILE,
    STRATUM_METRICS_FILE,
    SelectionGateError,
    is_protected_split,
    verify_sealed,
)
from sediment.io import read_json, read_jsonl, write_bytes_atomic, write_json_atomic
from sediment.metrics import (
    CONDITIONAL_STRATA,
    GATE_CLASSES,
    H2_BURSTS,
    H2_DISTRACTOR_COUNTS,
    OUT_OF_RANGE_BURST,
    POOLED_EPISODE_ID,
    REQUIRED_FIELDS,
    RESIDUAL_QUANTILES,
    SLOW_STATE_CHECKPOINTS,
    neural_vs_bayes_ceiling_check,
)
from sediment.models import (
    EVAL_INTERVENTIONS,
    GRIDS,
    LEARNED_METHODS,
    MODEL_ROSTER,
    PRINCIPAL_BASELINE_FAMILIES,
)
from sediment.models import config_id as make_config_id
from sediment.pipeline import (
    CONFIG_RESOLVED_FILE,
    EVAL_PROGRESS_FILE,
    MANIFEST_FILE,
    MEAN_GATE_FILE,
    METADATA_FILE,
    RESOURCES_FILE,
    TUNING_DIR,
    TUNING_FILE,
    build_eval_plan,
    model_dir,
    protocol_problems,
    record_unit_key,
)
from sediment.rng import STATISTICS_SEED
from sediment.statistics import (
    H1_THRESHOLD_PP,
    H2_DELAY_MARGIN,
    H2_RETENTION_THRESHOLD_PP,
    N_BOOT,
    BootstrapResult,
    EpisodeMatrix,
    evaluate_h1,
    evaluate_h2,
    evaluate_h3,
    evaluate_h4,
    paired_bootstrap,
)
from sediment.train import DONE_SENTINEL, learned_config_id

logger = logging.getLogger(__name__)

REPORT_FILE = "report.md"
SUMMARY_FILE = "summary.json"
FIGURE_DIR = "figures"
FIGURES: tuple[str, ...] = (
    "fig1_horizon_curves",
    "fig2_primary_terminal_quarter",
    "fig3_stability_plasticity",
    "fig4_idle_gap_retention",
    "fig5_gate_mechanism_paired_prefix",
    "fig6_ablations_matched_write",
    "fig7_accuracy_vs_cost",
    "fig8_ood_and_stress",
)

# research.md 1 and 1.1, quoted exactly.
RESEARCH_QUESTION = (
    "The central question is whether a learned consolidation policy can distinguish transient changes from "
    "persistent changes and retain that ability over streams substantially longer than those used during training."
)
HYPOTHESES: dict[str, str] = {
    "H1": "At a matched recurrent state budget, a learned history-dependent consolidation policy improves "
          "persistent-value recall relative to fixed-rate, surprise-dependent, and evidence-threshold consolidation "
          "policies on held-out long streams.",
    "H2": "The improvement is not obtained solely by suppressing slow-memory writes. The learned policy also "
          "incorporates permanent changes with comparable or lower adaptation delay.",
    "H3": "The improvement depends on evidence accumulated across observations rather than only instantaneous "
          "prediction error. Removing or disrupting the evidence trace reduces the advantage.",
    "H4": "A gate trained on streams of at most 512 events retains a measurable advantage at 4,096 and 16,384 "
          "events, without positional features, extra inference-time optimization, or recurrent state resets.",
}
# research.md 12.
LIMITATIONS: tuple[str, ...] = (
    "Synthetic supervision and explicit current/stable query types.",
    "Fixed key/value representations.",
    "Known stationary training hazards.",
    "Approximate associative interference.",
    "Bounded evidence trace.",
    "Truncated BPTT.",
    "No empirical validation on natural-language foundation models or full-weight continual learning.",
)

# Every baseline of the H1 report (research.md 8.1, 9; FINAL_PLAN.md 1.1).
H1_BASELINES: tuple[str, ...] = (
    "dual_fixed", "dual_surprise", "dual_evidence", "dual_threshold", "dual_trainable_constant", "dual_instant",
    "delta_single", "gated_delta_single", "delta_wide", "table_threshold", "bayes_known_exact",
    "bayes_known_smoothed", "oracle", "chance",
)
H3_CONTROLS: tuple[str, ...] = (
    "dual_instant", "sediment_no_slow_features", "sediment_reset_trace", "sediment_shuffle_evidence",
    "sediment_mean_write_matched", "dual_trainable_constant",
)
HEADLINE: tuple[str, ...] = (
    "sediment", "principal", "dual_instant", "dual_trainable_constant", "gated_delta_single", "delta_single",
    "table_threshold", "bayes_known_smoothed", "bayes_known_exact", "oracle", "chance",
)
PROPORTION_METRICS = frozenset({"accuracy", "temporary_retention", "conditional_retention", "stable_accuracy",
                                "horizon_drop", "persistence", "gate_mean", "wrong_old_value_rate", "tie_frequency",
                                "gate_low_fraction", "gate_high_fraction", "acc_mix", "recovery_accuracy"})
PAIRED_PREFIX_PRE_RE = re.compile(r"^paired_prefix/m(?P<m>\d+)/pre_divergence$")
IDLE_RE = re.compile(r"^idle_gap_summary/(?P<mode>[^/]+)/W(?P<W>\d+)/override(?P<o>[01])/G(?P<G>\d+)$")
GATE_EV_RE = re.compile(r"^gate_evidence/(?P<cls>[^/]+)/r(?P<r>\d+)/agree(?P<a>[01])$")
CURVE_RE = re.compile(r"^paired_prefix_curve/m(?P<m>\d+)/(?P<branch>[^/]+)/probe(?P<j>\d+)$")
TARGET_CURVE_RE = re.compile(r"^targeted_curve/D(?P<D>\d+)/dc(?P<dc>\d+)/(?P<branch>[^/]+)/probe(?P<j>\d+)$")


class ReportError(RuntimeError):
    """The input is not a complete, consistent run directory (or was modified)."""


# ---------------------------------------------------------------------------
# Loading and integrity checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionRules:
    """Predeclared decision thresholds and bootstrap settings: the frozen values of
    ``protocol.json`` when the run has one, else the code constants."""

    h1_threshold_pp: float = H1_THRESHOLD_PP
    h2_retention_threshold_pp: float = H2_RETENTION_THRESHOLD_PP
    h2_delay_margin: float = H2_DELAY_MARGIN
    n_boot: int = N_BOOT
    statistics_seed: int = STATISTICS_SEED
    source: str = "code"

    @classmethod
    def from_protocol(cls, protocol: Mapping[str, Any]) -> DecisionRules:
        t = protocol["thresholds"]
        return cls(
            h1_threshold_pp=float(t["H1"]["min_difference_pp"]),
            h2_retention_threshold_pp=float(t["H2"]["temporary_retention_min_pp"]),
            h2_delay_margin=float(t["H2"]["max_delay_increase_observations"]),
            n_boot=int(t["n_boot"]),
            statistics_seed=int(protocol["statistics_seed"]),
            source="protocol.json",
        )


@dataclass
class RunArtifacts:
    run_dir: Path
    config: ExperimentConfig
    metadata: dict[str, Any]
    manifest: dict[str, Any]
    selection: dict[str, Any]
    protocol: dict[str, Any] | None
    tuning: dict[str, Any] | None
    resources: dict[str, Any]
    failures: list[dict[str, Any]]
    completed: set[str]
    protocol_problems: list[str]

    @property
    def rules(self) -> DecisionRules:
        return DecisionRules() if self.protocol is None else DecisionRules.from_protocol(self.protocol)

    @property
    def run_id(self) -> str:
        return self.metadata["run_id"]

    @property
    def confirmatory(self) -> bool:
        return (
            self.protocol is not None
            and self.config.evaluation.split == "confirm_test"
            and not self.protocol.get("allow_dirty")
            and not self.protocol.get("git_dirty")
            and not self.protocol_problems
        )


def _sealed(obj: Mapping[str, Any], field_name: str, what: str) -> None:
    try:
        verify_sealed(obj, field_name, what)
    except SelectionGateError as exc:
        raise ReportError(str(exc)) from exc


def load_run(input_dir: str | Path) -> RunArtifacts:
    run_dir = Path(input_dir)
    for name in (CONFIG_RESOLVED_FILE, METADATA_FILE, MANIFEST_FILE, SELECTION_FILE, EVAL_PROGRESS_FILE):
        if not (run_dir / name).is_file():
            raise ReportError(f"{run_dir / name} is missing; --input must be a run directory written by `run`")
    config = load_resolved_config(run_dir / CONFIG_RESOLVED_FILE)
    metadata = read_json(run_dir / METADATA_FILE)
    try:
        manifest = load_manifest(run_dir / MANIFEST_FILE)
    except ManifestError as exc:
        raise ReportError(str(exc)) from exc
    config_hash = config.config_hash()
    if metadata.get("config_hash") != config_hash or manifest.get("config_hash") != config_hash:
        raise ReportError("config.resolved.yaml, metadata.json and manifest.json disagree on the configuration hash")
    selection = read_json(run_dir / SELECTION_FILE)
    _sealed(selection, "selection_sha256", "selection.json")
    protocol = None
    problems: list[str] = []
    if (run_dir / PROTOCOL_FILE).exists():
        protocol = read_json(run_dir / PROTOCOL_FILE)
        _sealed(protocol, "protocol_sha256", "protocol.json")
        # A mismatch (changed code, tree, platform, or rules since freeze) keeps the
        # report usable but removes the confirmatory status; the report lists it.
        problems = protocol_problems(protocol, config)
        if selection.get("protocol_sha256") != protocol["protocol_sha256"]:
            raise ReportError("selection.json is not linked to protocol.json")
        if manifest["manifest_sha256"] != protocol.get("confirm_manifest_sha256"):
            raise ReportError("manifest.json does not match the frozen confirm_manifest_sha256")
    elif is_protected_split(config.evaluation.split):
        raise ReportError(f"split {config.evaluation.split!r} is protected but the run has no protocol.json")
    tuning = None
    tuning_path = run_dir / TUNING_DIR / TUNING_FILE
    if tuning_path.exists():
        tuning = read_json(tuning_path)
        _sealed(tuning, "tuning_sha256", "baselines/tuning.json")
    resources = read_json(run_dir / RESOURCES_FILE) if (run_dir / RESOURCES_FILE).exists() else {}
    failures = read_jsonl(run_dir / FAILURES_FILE) if (run_dir / FAILURES_FILE).exists() else []
    completed = {r["unit"] for r in read_jsonl(run_dir / EVAL_PROGRESS_FILE)}
    return RunArtifacts(run_dir, config, metadata, manifest, selection, protocol, tuning, resources, failures, completed, problems)


Cell = tuple[float | None, float, float | None]  # numerator, denominator, value
UnitKey = tuple[str, str, str, str, str]  # suite, split, environment, method_id, config_id


class RecordIndex:
    """Compact index: unit -> (stratum, metric) -> horizon -> {(seed, episode_id): cell}."""

    def __init__(self) -> None:
        self._data: dict[UnitKey, dict[tuple[str, str], dict[int, dict[tuple[Any, str], Cell]]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        self.leak_records: list[dict[str, Any]] = []
        self.counts = {"records": 0, "incomplete_unit_records": 0, "hash_checks": 0, "manifest_hash_checks": 0}

    def add(self, r: Mapping[str, Any], where: str) -> None:
        unit = (r["suite"], r["split"], r["environment"], r["method_id"], r["config_id"])
        by_h = self._data[unit][(r["stratum"], r["metric_name"])]
        cells = by_h.setdefault(int(r["horizon"]), {})
        key = (r["seed"], r["episode_id"])
        if key in cells:
            raise ReportError(f"{where}: duplicate record for {unit}, {r['stratum']}/{r['metric_name']}, {key}")
        cells[key] = (r["numerator"], float(r["denominator"]), r["value"])
        self.counts["records"] += 1
        if r["stratum"].startswith("leak_check/"):
            self.leak_records.append(dict(r))

    def units(self) -> Iterable[UnitKey]:
        return self._data.keys()

    def keys(self, unit: UnitKey) -> Iterable[tuple[str, str]]:
        return self._data.get(unit, {}).keys()

    def cells(self, unit: UnitKey, stratum: str, metric: str, horizon: int | None = None) -> dict[tuple[Any, str], Cell]:
        by_h = self._data.get(unit, {}).get((stratum, metric))
        if not by_h:
            return {}
        if horizon is not None:
            return by_h.get(horizon, {})
        out: dict[tuple[Any, str], Cell] = {}
        for cells in by_h.values():
            for k, v in cells.items():
                if k in out:
                    raise ReportError(f"{unit} {stratum}/{metric}: one episode at several horizons; a horizon is required")
                out[k] = v
        return out


def _manifest_hashes(manifest: Mapping[str, Any]) -> tuple[dict[tuple[str, str, str, int], str], set[tuple[str, str, str]]]:
    expected: dict[tuple[str, str, str, int], str] = {}
    natural: set[tuple[str, str, str]] = set()
    for sec in manifest["sections"]:
        split, env = sec["split"], sec["environment"]
        for rec in sec["episodes"]:
            if sec["kind"] == "natural":
                natural.add((split, env, rec["episode_id"]))
                expected[(split, env, rec["episode_id"], int(rec["length"]))] = rec["public_stream_hash"]
                for h, p in rec.get("prefixes", {}).items():
                    expected[(split, env, rec["episode_id"], int(h))] = p["public_stream_hash"]
            else:
                for s in rec.get("streams", {}).values():
                    expected[(split, env, s["episode_id"], int(s["length"]))] = s["public_stream_hash"]
    return expected, natural


def build_index(run: RunArtifacts) -> RecordIndex:
    """Stream the three metric files into a ``RecordIndex`` with every integrity check."""
    expected, natural = _manifest_hashes(run.manifest)
    seen: dict[tuple[str, str, str, int], tuple[str, str]] = {}
    idx = RecordIndex()
    required = tuple(REQUIRED_FIELDS) + ("suite",)
    for name in (EPISODE_METRICS_FILE, STRATUM_METRICS_FILE, GATE_SUMMARY_FILE):
        path = run.run_dir / name
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                where = f"{name}:{lineno}"
                try:
                    r = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ReportError(f"{where}: not valid JSON ({exc})") from exc
                missing = [f for f in required if f not in r]
                if missing:
                    raise ReportError(f"{where}: record lacks required fields {missing}")
                if r["schema_version"] != SCHEMA_VERSION or r["run_id"] != run.run_id:
                    raise ReportError(f"{where}: schema version or run id does not match metadata.json")
                n, d, v = r["numerator"], r["denominator"], r["value"]
                if n is not None and d > 0 and (v is None or abs(v - n / d) > 1e-9 * max(1.0, abs(v))):
                    raise ReportError(f"{where}: value does not equal numerator / denominator")
                if record_unit_key(r) not in run.completed:
                    idx.counts["incomplete_unit_records"] += 1
                    continue
                if r["episode_id"] != POOLED_EPISODE_ID:
                    _check_stream_hash(r, where, seen, expected, natural, idx)
                idx.add(r, where)
    return idx


def _check_stream_hash(r, where, seen, expected, natural, idx: RecordIndex) -> None:
    h = r["stream_hash"]
    if not isinstance(h, str):
        raise ReportError(f"{where}: per-episode record without a stream hash")
    key = (r["split"], r["environment"], r["episode_id"], int(r["horizon"]))
    first = seen.setdefault(key, (h, r["config_id"]))
    if first[0] != h:
        raise ReportError(
            f"{where}: stream hash for {key} differs between {first[1]!r} and {r['config_id']!r}; "
            "the methods did not see identical streams (or a record was modified)"
        )
    idx.counts["hash_checks"] += 1
    exp = expected.get(key)
    if exp is not None:
        if exp != h:
            raise ReportError(f"{where}: stream hash for {key} does not match manifest.json")
        idx.counts["manifest_hash_checks"] += 1
    elif r["suite"] == "natural" and (r["split"], r["environment"], r["episode_id"]) not in natural:
        raise ReportError(f"{where}: natural episode {r['episode_id']!r} is not in manifest.json")


# ---------------------------------------------------------------------------
# Methods, endpoints and comparisons
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MethodRef:
    method_id: str
    config_id: str
    seeds: tuple[int | None, ...]

    @property
    def label(self) -> str:
        return self.config_id

    @property
    def family(self) -> str:
        return MODEL_ROSTER[self.method_id].family


@dataclass(frozen=True)
class Endpoint:
    name: str
    suite: str
    split: str
    environment: str
    strata: tuple[str, ...]
    metric: str
    horizon: int | None
    episode_ids: tuple[str, ...] | None = None  # natural sections: manifest order

    @property
    def proportion(self) -> bool:
        return self.metric in PROPORTION_METRICS


def _matrix(cells: Mapping[tuple[Any, str], Cell], seeds: Sequence[Any], episode_ids: Sequence[str], label: str) -> tuple[EpisodeMatrix, bool]:
    """``(matrix, applicable)``; value-only records count with unit weight."""
    sp = {s: i for i, s in enumerate(seeds)}
    ep = {e: j for j, e in enumerate(episode_ids)}
    num = np.zeros((len(seeds), len(episode_ids)))
    den = np.zeros_like(num)
    applicable = False
    for (s, e), (n, d, v) in cells.items():
        if s not in sp or e not in ep or d <= 0:
            continue
        if n is not None:
            num[sp[s], ep[e]], den[sp[s], ep[e]] = float(n), d
        elif v is not None:
            num[sp[s], ep[e]], den[sp[s], ep[e]] = float(v), 1.0
        else:
            continue
        applicable = True
    return EpisodeMatrix(num, den, tuple(seeds), tuple(episode_ids), label=label), applicable


def _clean(obj: Any) -> Any:
    """JSON-safe copy: tuples to lists, numpy scalars to Python, non-finite floats to None."""
    if isinstance(obj, Mapping):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _brief(res: BootstrapResult) -> dict[str, Any]:
    out = res.to_dict()
    out.pop("extra", None)
    return _clean(out)


@dataclass
class Comparison:
    endpoint: Endpoint
    a: MethodRef
    b: MethodRef | None
    status: str  # ok | not_executed | not_applicable
    result: BootstrapResult | None = None
    note: str = ""
    exploratory: bool = False
    tag: str = ""  # role of B in this comparison, shown in tables

    def to_dict(self) -> dict[str, Any]:
        out = {
            "endpoint": self.endpoint.name, "a": self.a.label, "b": None if self.b is None else self.b.label,
            "status": self.status, "proportion": self.endpoint.proportion,
        }
        if self.note:
            out["note"] = self.note
        if self.exploratory:
            out["exploratory"] = True
        if self.tag:
            out["tag"] = self.tag
        if self.result is not None:
            out.update(_brief(self.result))
        return out


class Analysis:
    """Statistics over a checked ``RecordIndex``."""

    def __init__(self, run: RunArtifacts, idx: RecordIndex) -> None:
        self.run, self.idx = run, idx
        self.config = run.config
        self.ev = run.config.evaluation
        self.seeds = tuple(run.config.training.seeds)
        self.rules = run.rules
        self.refs = self._refs()
        self.natural_ids = self._natural_ids()
        self._single_cache: dict[tuple[MethodRef, Endpoint], Comparison] = {}

    # -- methods -------------------------------------------------------------
    def _ref_from_entry(self, entry: Mapping[str, Any]) -> MethodRef:
        m = entry["method_id"]
        learned = MODEL_ROSTER[m].learned or MODEL_ROSTER[m].eval_only
        return MethodRef(m, entry["config_id"], self.seeds if learned else (None,))

    def _refs(self) -> dict[str, MethodRef]:
        tr = self.config.training
        refs: dict[str, MethodRef] = {m: MethodRef(m, learned_config_id(m, tr), self.seeds) for m in LEARNED_METHODS}
        refs.update({m: MethodRef(m, make_config_id(m), self.seeds) for m in EVAL_INTERVENTIONS})
        for m in ("delta_single", "delta_wide", "bayes_known_exact", "bayes_known_smoothed", "oracle", "chance"):
            refs[m] = MethodRef(m, m, (None,))
        sel = self.run.selection
        refs["principal"] = self._ref_from_entry(sel["principal"])
        ranking = sel.get("principal_ranking", [])
        for fam in PRINCIPAL_BASELINE_FAMILIES:
            if fam in GRIDS:
                best = next((e for e in ranking if e["method_id"] == fam), None)
                if best is not None:
                    refs[fam] = self._ref_from_entry(best)
        if sel.get("table_threshold"):
            refs["table_threshold"] = self._ref_from_entry(sel["table_threshold"])
        return refs

    def _natural_ids(self) -> dict[tuple[str, str], tuple[str, ...]]:
        out = {}
        for sec in self.run.manifest["sections"]:
            if sec["kind"] == "natural":
                out[(sec["split"], sec["environment"])] = tuple(e["episode_id"] for e in sec["episodes"])
        return out

    def unit(self, ref: MethodRef, ep: Endpoint) -> UnitKey:
        return (ep.suite, ep.split, ep.environment, ref.method_id, ref.config_id)

    # -- endpoints -----------------------------------------------------------
    def natural_endpoint(self, name: str, split: str, env: str, stratum: str, metric: str, horizon: int) -> Endpoint:
        return Endpoint(name, "natural", split, env, (stratum,), metric, horizon, self.natural_ids.get((split, env), ()))

    @property
    def max_horizon(self) -> int:
        return max(self.ev.horizons)

    def primary(self, metric: str = "accuracy", horizon: int | None = None, stratum: str = "final_quarter_stable") -> Endpoint:
        h = self.max_horizon if horizon is None else horizon
        name = "primary" if (metric, h, stratum) == ("accuracy", self.max_horizon, "final_quarter_stable") else f"{stratum}/{metric}@{h}"
        return self.natural_endpoint(name, self.ev.split, self.config.environment, stratum, metric, h)

    def suite_endpoint(self, name: str, suite: str, strata: Sequence[str], metric: str) -> Endpoint:
        return Endpoint(name, suite, self.ev.diagnostic_split, self.ev.diagnostic_environment, tuple(strata), metric, None)

    # -- statistics ----------------------------------------------------------
    def gather(self, ref: MethodRef, ep: Endpoint) -> tuple[dict[tuple[Any, str], Cell], dict[str, str]]:
        cells: dict[tuple[Any, str], Cell] = {}
        labels: dict[str, str] = {}
        for s in ep.strata:
            for k, v in self.idx.cells(self.unit(ref, ep), s, ep.metric, ep.horizon).items():
                if k[1] == POOLED_EPISODE_ID:
                    continue
                cells[k] = v
                labels[k[1]] = s
        return cells, labels

    def compare(self, a: MethodRef, b: MethodRef | None, ep: Endpoint, *, stratified: bool = False) -> Comparison:
        if b is None and (a, ep) in self._single_cache:
            return self._single_cache[(a, ep)]
        ca, la = self.gather(a, ep)
        cb, lb = self.gather(b, ep) if b is not None else ({}, {})
        missing = [r.label for r, c in ((a, ca), (b, cb)) if r is not None and not c]
        absent: list[str] = []
        if stratified:  # the stratified rule needs every cell for both methods
            present = [set(la.values())] + ([set(lb.values())] if b is not None else [])
            absent = [st for st in ep.strata if any(st not in labs for labs in present)]
        if missing:
            out = Comparison(ep, a, b, "not_executed", note=f"no records for {', '.join(missing)}")
        elif absent:
            out = Comparison(ep, a, b, "not_executed", note=f"strata without records: {', '.join(absent)}")
        else:
            labels = {**lb, **la}
            ids = ep.episode_ids or tuple(sorted(labels, key=lambda e: (labels[e], e)))
            ma, ok_a = _matrix(ca, a.seeds, ids, a.label)
            mb, ok_b = _matrix(cb, b.seeds, ids, b.label) if b is not None else (None, True)
            if not (ok_a and ok_b):
                out = Comparison(ep, a, b, "not_applicable", note=f"{ep.metric} does not apply")
            else:
                strata = [labels.get(e, "") for e in ids] if stratified else None
                out = Comparison(ep, a, b, "ok", paired_bootstrap(ma, mb, n_boot=self.rules.n_boot,
                                                                   seed=self.rules.statistics_seed, episode_strata=strata))
        if b is None:
            self._single_cache[(a, ep)] = out
        return out

    def single(self, ref: MethodRef, ep: Endpoint) -> Comparison:
        return self.compare(ref, None, ep)

    def point(self, ref: MethodRef, ep: Endpoint) -> float | None:
        """Macro mean over valid (seed, episode) entries, without a bootstrap."""
        cells, labels = self.gather(ref, ep)
        if not cells:
            return None
        ids = ep.episode_ids or tuple(sorted(labels))
        m, ok = _matrix(cells, ref.seeds, ids, ref.label)
        return m.macro_mean() if ok else None

    def pooled(self, ref: MethodRef, suite: str, strata: Sequence[str], metric: str) -> dict[str, Any] | None:
        """Pooled (episode ``pooled``) records over strata and seeds: ratio of sums, or
        the mean of values for value-only records."""
        unit = (suite, self.ev.diagnostic_split, self.ev.diagnostic_environment, ref.method_id, ref.config_id)
        rows = []
        for s in strata:
            rows += [c for (seed, e), c in self.idx.cells(unit, s, metric).items() if e == POOLED_EPISODE_ID and seed in ref.seeds]
        rows = [c for c in rows if c[1] > 0]
        if not rows:
            return None
        if all(n is not None for n, _, _ in rows):
            num, den = sum(n for n, _, _ in rows), sum(d for _, d, _ in rows)
            return {"value": num / den, "numerator": num, "denominator": den}
        vals = [v for _, _, v in rows if v is not None]
        return {"value": float(np.mean(vals)) if vals else None, "denominator": sum(d for _, d, _ in rows)}


# ---------------------------------------------------------------------------
# Analyses
# ---------------------------------------------------------------------------


def _targeted_strata(bursts: Iterable[int], dcs: Iterable[int] = H2_DISTRACTOR_COUNTS) -> tuple[str, ...]:
    return tuple(f"targeted/D{D}/dc{dc}" for D in bursts for dc in dcs)


def analyze_h1(an: Analysis) -> dict[str, Any]:
    ep = an.primary()
    sed, principal = an.refs["sediment"], an.refs["principal"]
    main = an.compare(sed, principal, ep)
    main.tag = "validation-selected principal"
    if main.status == "ok":
        verdict = evaluate_h1(main.result, expected_seeds=an.seeds, threshold_pp=an.rules.h1_threshold_pp)
    else:
        verdict = {"hypothesis": "H1", "status": "incomplete", "reason": main.note, "threshold_pp": an.rules.h1_threshold_pp}
    baselines = []
    for m in H1_BASELINES:
        ref = an.refs.get(m)
        if ref is None:
            continue
        baselines.append(an.compare(sed, ref, ep))
    hindsight = _best_in_hindsight(an, ep)
    hind_cmp = None
    if hindsight is not None:
        hind_cmp = Comparison(**{**an.compare(sed, hindsight, ep).__dict__})
        hind_cmp.exploratory = True
        hind_cmp.tag = "best in hindsight, exploratory"
        hind_cmp.note = "best-in-hindsight principal configuration, chosen on the evaluation split"
    stronger = {}
    for m in ("table_threshold", "bayes_known_exact", "bayes_known_smoothed"):
        c = next((c for c in baselines if c.b is not None and c.b.method_id == m), None)
        if c is not None and c.status == "ok":
            stronger[m] = {"reference_stronger": c.result.estimate is not None and c.result.estimate < 0,
                           "ci_excludes_zero": c.result.ci_high is not None and (c.result.ci_high < 0 or c.result.ci_low > 0)}
    full_stream = an.compare(sed, principal, an.primary(stratum="all_stable"))
    simple = [c for c in baselines if c.status == "ok" and c.b.family != "reference" and c.result.mean_b is not None]
    best = max(simple, key=lambda c: (c.result.mean_b, c.b.label), default=None)
    competitor = None if best is None else {"config_id": best.b.label, "primary_accuracy": best.result.mean_b,
                                            "sediment_minus_competitor": best.result.estimate}
    return {
        "verdict": verdict, "primary": main, "baselines": baselines, "best_in_hindsight": hind_cmp,
        "symbolic_references": stronger, "full_stream": full_stream, "most_competitive_alternative": competitor,
    }


def _best_in_hindsight(an: Analysis, ep: Endpoint) -> MethodRef | None:
    best: tuple[float, str] | None = None
    best_ref = None
    for unit in an.idx.units():
        suite, split, env, m, cid = unit
        if (suite, split, env) != (ep.suite, ep.split, ep.environment) or m not in PRINCIPAL_BASELINE_FAMILIES:
            continue
        ref = MethodRef(m, cid, an.seeds if MODEL_ROSTER[m].learned else (None,))
        c = an.single(ref, ep)
        if c.status != "ok" or c.result.estimate is None:
            continue
        key = (c.result.estimate, cid)
        if best is None or key[0] > best[0] or (key[0] == best[0] and cid < best[1]):
            best, best_ref = key, ref
    return best_ref


def analyze_h2(an: Analysis) -> dict[str, Any]:
    sed, principal = an.refs["sediment"], an.refs["principal"]
    ret_ep = an.suite_endpoint("h2_temporary_retention", "targeted", _targeted_strata(H2_BURSTS), "temporary_retention")
    delay_ep = an.suite_endpoint("restricted_mean_delay", "targeted", _targeted_strata(H2_BURSTS + (OUT_OF_RANGE_BURST,)), "adaptation_delay")
    d16_ep = an.suite_endpoint("temporary_retention_D16", "targeted", _targeted_strata((OUT_OF_RANGE_BURST,)), "temporary_retention")
    ret = an.compare(sed, principal, ret_ep, stratified=True)
    delay = an.compare(sed, principal, delay_ep)
    if ret.status == "ok" and delay.status == "ok":
        verdict = evaluate_h2(ret.result, delay.result, expected_seeds=an.seeds,
                              retention_threshold_pp=an.rules.h2_retention_threshold_pp, delay_margin=an.rules.h2_delay_margin)
    else:
        verdict = {"hypothesis": "H2", "status": "incomplete", "reason": "; ".join(c.note for c in (ret, delay) if c.note)}
    others = []
    for m in ("dual_instant", "table_threshold", "bayes_known_smoothed"):
        if m in an.refs:
            others += [an.compare(sed, an.refs[m], ret_ep, stratified=True), an.compare(sed, an.refs[m], delay_ep)]
    d16 = [an.compare(sed, principal, d16_ep, stratified=True)]
    return {"verdict": verdict, "retention": ret, "delay": delay, "d16": d16, "others": others,
            "tradeoff": _tradeoff_points(an), "by_burst": _retention_by_burst(an), "adaptation_curves": _adaptation_curves(an)}


def _targeted_units(an: Analysis) -> list[MethodRef]:
    refs = []
    for suite, split, env, m, cid in an.idx.units():
        if suite == "targeted" and (split, env) == (an.ev.diagnostic_split, an.ev.diagnostic_environment):
            refs.append(MethodRef(m, cid, an.seeds if (MODEL_ROSTER[m].learned or MODEL_ROSTER[m].eval_only) else (None,)))
    return sorted(refs, key=lambda r: r.config_id)


def _tradeoff_points(an: Analysis) -> list[dict[str, Any]]:
    points = []
    for ref in _targeted_units(an):
        ret = an.pooled(ref, "targeted", ["targeted_summary"], "h2_temporary_retention")
        delay = an.pooled(ref, "targeted", ["targeted_summary/all"], "restricted_mean_delay")
        cens = an.pooled(ref, "targeted", ["targeted_summary/all"], "censoring_fraction")
        if ret is None or delay is None:
            continue
        points.append({"method_id": ref.method_id, "config_id": ref.config_id, "h2_temporary_retention": ret["value"],
                       "restricted_mean_delay": delay["value"], "censoring_fraction": None if cens is None else cens["value"]})
    return points


def _retention_by_burst(an: Analysis) -> dict[str, dict[str, float | None]]:
    out = {}
    for key in HEADLINE:
        ref = an.refs.get(key)
        if ref is None:
            continue
        row = {}
        for D in H2_BURSTS + (OUT_OF_RANGE_BURST,):
            ep = an.suite_endpoint(f"retention_D{D}", "targeted", _targeted_strata((D,)), "temporary_retention")
            c = an.single(ref, ep)
            row[str(D)] = c.result.estimate if c.status == "ok" else None
        if any(v is not None for v in row.values()):
            out[ref.label] = row
    return out


def _adaptation_curves(an: Analysis) -> dict[str, dict[str, list[float | None]]]:
    """Pooled stable accuracy per probe after divergence, both branches, all cells."""
    out = {}
    for key in ("sediment", "principal", "dual_instant", "table_threshold", "bayes_known_smoothed"):
        ref = an.refs.get(key)
        if ref is None:
            continue
        unit = ("targeted", an.ev.diagnostic_split, an.ev.diagnostic_environment, ref.method_id, ref.config_id)
        sums: dict[tuple[str, int], list[float]] = defaultdict(lambda: [0.0, 0.0])
        for stratum, metric in an.idx.keys(unit):
            m = TARGET_CURVE_RE.match(stratum)
            if not m or metric != "stable_accuracy":
                continue
            for (seed, _), (n, d, _) in an.idx.cells(unit, stratum, metric).items():
                if seed in ref.seeds and n is not None:
                    s = sums[(m["branch"], int(m["j"]))]
                    s[0] += n
                    s[1] += d
        if sums:
            curves = {}
            for branch in ("permanent", "temporary"):
                js = sorted(j for b, j in sums if b == branch)
                curves[branch] = [sums[(branch, j)][0] / sums[(branch, j)][1] if sums[(branch, j)][1] else None for j in js]
            out[ref.label] = curves
    return out


def analyze_h3(an: Analysis) -> dict[str, Any]:
    ep = an.primary()
    sed = an.refs["sediment"]
    controls = [an.compare(sed, an.refs[m], ep) for m in H3_CONTROLS if m in an.refs]
    main = controls[0]
    if main.status == "ok":
        verdict = evaluate_h3(main.result, expected_seeds=an.seeds)
    else:
        verdict = {"hypothesis": "H3", "status": "incomplete", "reason": main.note}
    return {"verdict": verdict, "controls": controls, "mean_gate": _mean_gate_gap(an), "gate_classes": _gate_classes(an)}


def _mean_gate_gap(an: Analysis) -> dict[str, Any]:
    """Validation mean gate (frozen, used by the write-matched control) vs the test mean
    gate of the same ``sediment`` checkpoint (all observations, maximum horizon)."""
    sed = an.refs["sediment"]
    unit = ("natural", an.ev.split, an.config.environment, sed.method_id, sed.config_id)
    cells = an.idx.cells(unit, "observe/all", "gate_mean", an.max_horizon)
    per_seed = {}
    for seed in an.seeds:
        path = model_dir(an.run.run_dir, sed.method_id, sed.config_id, seed) / MEAN_GATE_FILE
        val = read_json(path)["validation_mean_gate"] if path.exists() else None
        rows = [(n, d) for (s, _), (n, d, _) in cells.items() if s == seed and n is not None and d > 0]
        test = sum(n for n, _ in rows) / sum(d for _, d in rows) if rows else None
        per_seed[str(seed)] = {"validation_mean_gate": val, "test_mean_gate": test,
                               "gap": None if val is None or test is None else test - val}
    gaps = [v["gap"] for v in per_seed.values() if v["gap"] is not None]
    return {"per_seed": per_seed, "mean_gap": float(np.mean(gaps)) if gaps else None}


def _gate_classes(an: Analysis) -> dict[str, float | None]:
    sed = an.refs["sediment"]
    unit = ("natural", an.ev.split, an.config.environment, sed.method_id, sed.config_id)
    out = {}
    for cls in GATE_CLASSES:
        rows = [(n, d) for (s, _), (n, d, _) in an.idx.cells(unit, f"gate_class/{cls}", "gate_mean", an.max_horizon).items()
                if n is not None and d > 0]
        out[cls] = sum(n for n, _ in rows) / sum(d for _, d in rows) if rows else None
    return out


def analyze_h4(an: Analysis, h1: Mapping[str, Any]) -> dict[str, Any]:
    sed, principal = an.refs["sediment"], an.refs["principal"]
    final_q = h1["primary"]
    quarters = {f"Q{q}": an.compare(sed, principal, an.primary(stratum=f"Q{q}_stable")) for q in (1, 2, 3, 4)}
    drop_ep = an.primary(metric="horizon_drop", stratum="horizon_drop")
    drop = an.compare(sed, principal, drop_ep)
    drop_single = {k: an.single(an.refs[k], drop_ep) for k in ("sediment", "principal") if k in an.refs}
    horizons = {str(h): an.compare(sed, principal, an.primary(horizon=h)) for h in an.ev.horizons}
    idle = _idle_gap(an)
    later = {k: c.result for k, c in quarters.items() if k != "Q1" and c.status == "ok"}
    if final_q.status == "ok" and len(later) == 3:
        verdict = evaluate_h4(
            final_q.result, later, expected_seeds=an.seeds,
            horizon_drop={"sediment_minus_principal": drop.result} if drop.status == "ok" else None,
            idle_gap={"largest_gap": {k: v.to_dict() for k, v in idle["largest_gap"].items()}},
        )
    else:
        verdict = {"hypothesis": "H4", "status": "incomplete", "reason": "terminal or later stream windows not executed"}
    return {"verdict": verdict, "quarters": quarters, "horizon_drop": drop, "horizon_drop_single": drop_single,
            "horizons": horizons, "idle_gap": idle}


def _idle_gap(an: Analysis) -> dict[str, Any]:
    """Pooled idle-gap accuracy and conditional retention by key mode, override and
    gap (pooled over write counts), and a per-episode comparison at the largest gap."""
    table: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    layout: dict[str, set[tuple[str, int]]] = defaultdict(set)  # mode -> {(override, G)}
    write_counts: dict[str, set[int]] = defaultdict(set)
    for key in HEADLINE:
        ref = an.refs.get(key)
        if ref is None:
            continue
        unit = ("idle_gap", an.ev.diagnostic_split, an.ev.diagnostic_environment, ref.method_id, ref.config_id)
        groups: dict[tuple[str, str, int], list[str]] = defaultdict(list)
        for stratum, metric in an.idx.keys(unit):
            m = IDLE_RE.match(stratum)
            if m and metric == "accuracy":
                groups[(m["mode"], m["o"], int(m["G"]))].append(stratum)
                layout[m["mode"]].add((m["o"], int(m["G"])))
                write_counts[m["mode"]].add(int(m["W"]))
        if not groups:
            continue
        rows = table.setdefault(ref.label, {})
        for (mode, o, G), strata in sorted(groups.items()):
            cell = {}
            for metric in ("accuracy", "conditional_retention", "persistence", "nll"):
                p = an.pooled(ref, "idle_gap", strata, metric)
                cell[metric] = None if p is None else p["value"]
            rows.setdefault(mode, {}).setdefault(f"override{o}", {})[str(G)] = cell
    largest = {}
    sed, principal = an.refs["sediment"], an.refs["principal"]
    for mode, cells in sorted(layout.items()):
        g_max = max((G for o, G in cells if o == "0"), default=None)
        if g_max is None:
            continue
        strata = [f"idle_gap/{mode}/W{W}/override0/G{g_max}" for W in sorted(write_counts[mode])]
        ep = an.suite_endpoint(f"idle_gap/{mode}/G{g_max}", "idle_gap", strata, "accuracy")
        c = an.compare(sed, principal, ep)
        if c.status == "ok":
            largest[f"{mode}/G{g_max}"] = c.result
    return {"table": table, "largest_gap": largest,
            "largest_gap_comparisons": {k: _brief(v) for k, v in largest.items()}}


def analyze_strata(an: Analysis) -> dict[str, Any]:
    """Descriptive tables of research.md 8.2 to 8.4 for the headline methods.

    Natural rows use the ID test streams at the maximum horizon: conditional strata,
    calibration on the primary window, gate saturation and write mass, slow-state
    checkpoints. Each natural row has the episode macro mean of every method and the
    paired difference sediment minus the validation-selected principal baseline.
    Paired-prefix and recovery rows use the diagnostic suites (point estimates).
    """
    h = an.max_horizon
    split, env = an.ev.split, an.config.environment
    refs = {an.refs[k].label: an.refs[k] for k in HEADLINE if k in an.refs}
    sed, principal = an.refs["sediment"], an.refs["principal"]

    def rows(endpoints: Iterable[tuple[str, Endpoint]], *, paired: bool = True) -> list[dict[str, Any]]:
        out = []
        for name, ep in endpoints:
            means = {lab: an.point(ref, ep) for lab, ref in refs.items()}
            if all(v is None for v in means.values()):
                continue
            row: dict[str, Any] = {"name": name, "metric": ep.metric, "proportion": ep.proportion, "means": means}
            if paired:
                row["sediment_minus_principal"] = an.compare(sed, principal, ep)
            out.append(row)
        return out

    def natural(stratum: str, metric: str, horizon: int = h) -> Endpoint:
        return an.natural_endpoint(f"{stratum}/{metric}@{horizon}", split, env, stratum, metric, horizon)

    strata = rows(
        (stratum, natural(stratum, metric))
        for stratum, wrong_old in CONDITIONAL_STRATA
        for metric in ("accuracy", "nll", *(("wrong_old_value_rate",) if wrong_old else ()))
    )
    calibration = rows(("final_quarter_stable", an.primary(metric=m))
                       for m in ("accuracy", "nll", "brier", "ece", "tie_frequency"))
    gates = rows(("observe/all", natural("observe/all", m))
                 for m in ("gate_mean", "gate_low_fraction", "gate_high_fraction", "write_mass_per_1000_obs"))
    slow_state = rows(
        (f"slow_state/t{c}", natural(f"slow_state/t{c}", m, c))
        for c in SLOW_STATE_CHECKPOINTS if c <= h
        for m in ("frobenius_norm", *(f"read_residual_{q}" for q, _ in RESIDUAL_QUANTILES))
    )
    pp_unit = ("paired_prefix", an.ev.diagnostic_split, an.ev.diagnostic_environment, sed.method_id, sed.config_id)
    ms = sorted({int(mm["m"]) for st, _ in an.idx.keys(pp_unit) if (mm := PAIRED_PREFIX_PRE_RE.match(st))})
    paired_prefix = rows(
        [(f"paired_prefix/m{m}/pre_divergence", an.suite_endpoint(f"pp_pre_m{m}_{met}", "paired_prefix",
                                                                 [f"paired_prefix/m{m}/pre_divergence"], met))
         for m in ms for met in ("nll_mix", "acc_mix", "confidence", "entropy")]
        + [(f"paired_prefix/m{m}/post_divergence", an.suite_endpoint(f"pp_post_m{m}", "paired_prefix",
                                                                    [f"paired_prefix/m{m}/post_divergence"], "accuracy"))
           for m in ms],
        paired=False,
    )
    recovery = {}
    for lab, ref in refs.items():
        row = {}
        for D in H2_BURSTS + (OUT_OF_RANGE_BURST,):
            cells = [f"targeted_cell/D{D}/dc{dc}/temporary" for dc in H2_DISTRACTOR_COUNTS]
            pooled = an.pooled(ref, "targeted", cells, "recovery_accuracy")
            row[str(D)] = None if pooled is None else pooled["value"]
        if any(v is not None for v in row.values()):
            recovery[lab] = row
    return {"horizon": h, "methods": list(refs), "strata": strata, "calibration": calibration, "gates": gates,
            "slow_state": slow_state, "paired_prefix": paired_prefix, "recovery_accuracy": recovery}


def analyze_shifts(an: Analysis) -> dict[str, Any]:
    """OOD environments and the orthogonal-key diagnostic, each reported separately."""
    out = {}
    conditions = [(f"ood/{e}", f"{an.ev.ood_split_prefix}_{e}", e, an.ev.ood_horizons) for e in an.ev.ood_environments]
    if an.ev.orthogonal_environment is not None:
        conditions.append(("id_orthogonal", an.ev.diagnostic_split, an.ev.orthogonal_environment, an.ev.orthogonal_horizons))
    sed = an.refs["sediment"]
    for name, split, env, horizons in conditions:
        if not horizons:
            continue
        ep = an.natural_endpoint(name, split, env, "final_quarter_stable", "accuracy", max(horizons))
        means = {}
        for key in HEADLINE:
            ref = an.refs.get(key)
            if ref is not None:
                c = an.single(ref, ep)
                means[ref.label] = c
        comps = [an.compare(sed, an.refs[k], ep) for k in ("principal", "dual_instant", "table_threshold", "bayes_known_smoothed")
                 if k in an.refs]
        out[name] = {"environment": env, "split": split, "horizon": max(horizons), "means": means, "comparisons": comps}
    return out


def analyze_leaks(an: Analysis) -> dict[str, Any]:
    gaps = []
    for r in an.idx.leak_records:
        if r["metric_name"] == "temp_start_vs_permanent_gate_gap":
            gaps.append({k: r.get(k) for k in ("method_id", "config_id", "seed", "split", "environment", "value", "z", "se",
                                                "warning", "denominator")})
    ceiling = []
    bayes = an.refs["bayes_known_exact"]
    ep = an.primary()
    bayes_cells, _ = an.gather(bayes, ep)
    for unit in sorted(an.idx.units(), key=lambda u: (u[3], u[4])):
        suite, split, env, m, cid = unit
        if (suite, split, env) != ("natural", an.ev.split, an.config.environment):
            continue
        if MODEL_ROSTER[m].family not in ("dual_bank", "single_bank"):
            continue
        ref = MethodRef(m, cid, an.seeds if (MODEL_ROSTER[m].learned or MODEL_ROSTER[m].eval_only) else (None,))
        if not bayes_cells:
            ceiling.append({"method_id": m, "config_id": cid, "status": "not_executed", "note": "bayes_known_exact has no ID records"})
            continue
        cells, _ = an.gather(ref, ep)
        na, _ = _matrix(cells, ref.seeds, ep.episode_ids, ref.label)
        nb, _ = _matrix(bayes_cells, bayes.seeds, ep.episode_ids, bayes.label)
        check = neural_vs_bayes_ceiling_check(na, nb, suite="natural", environment=env, id_environment=an.config.environment)
        ceiling.append({"method_id": m, "config_id": cid, "status": "ok", **_clean(check)})
    return {
        "temp_start_vs_permanent_gate_gap": gaps,
        "neural_vs_bayes_ceiling_check": ceiling,
        "warnings": [f"gate gap {g['config_id']} seed {g['seed']}: z = {g['z']}" for g in gaps if g.get("warning")]
        + [f"{c['config_id']} exceeds bayes_known_exact beyond bootstrap noise" for c in ceiling if c.get("warning")],
    }


# ---------------------------------------------------------------------------
# Coverage: plan, missing units, failures, costs
# ---------------------------------------------------------------------------


def analyze_coverage(an: Analysis) -> dict[str, Any]:
    run = an.run
    selected = [run.selection["principal"]["config_id"]]
    if run.selection.get("table_threshold"):
        selected.append(run.selection["table_threshold"]["config_id"])
    plan = build_eval_plan(an.config, selected, include_ood=True, include_diagnostics=True)
    plan_keys = {u.key for u in plan}
    unknown = sorted(run.completed - plan_keys)
    if unknown:
        raise ReportError(f"eval_progress.jsonl lists units outside the evaluation plan: {unknown[:5]}")
    fail_index = {(f.get("method_id"), f.get("config_id"), f.get("seed")): f for f in run.failures}
    missing = []
    for u in plan:
        if u.key in run.completed:
            continue
        needs = "sediment" if MODEL_ROSTER[u.method_id].eval_only else u.method_id
        if (u.method_id, u.config_id, u.seed) in fail_index:
            reason = f"failed ({fail_index[(u.method_id, u.config_id, u.seed)].get('failure_class')})"
        elif MODEL_ROSTER[needs].learned and (needs, learned_config_id(needs, an.config.training), u.seed) in fail_index:
            reason = "training failed"
        else:
            reason = "not executed"
        missing.append({"suite": u.suite, "section": u.section, "method_id": u.method_id, "config_id": u.config_id,
                        "seed": u.seed, "reason": reason})
    seeds_missing = {}
    for m in LEARNED_METHODS:
        cid = learned_config_id(m, an.config.training)
        lack = [s for s in an.seeds if not (model_dir(run.run_dir, m, cid, s) / DONE_SENTINEL).exists()]
        if lack:
            seeds_missing[m] = lack
    by_class: dict[str, int] = defaultdict(int)
    for f in run.failures:
        by_class[f.get("failure_class", "unknown")] += 1
    options = [inv.get("options", {}) for inv in run.metadata.get("invocations", []) if inv.get("command") == "run"]
    return {
        "units_planned": len(plan), "units_completed": len(plan_keys & run.completed), "missing_units": missing,
        "missing_training_seeds": seeds_missing, "failures": run.failures, "failures_by_class": dict(by_class),
        "run_options": options[-1] if options else {},
        "override_cap_used": any(o.get("override_cap") for o in options),
    }


def analyze_costs(an: Analysis, primary_means: Mapping[str, Any]) -> list[dict[str, Any]]:
    methods = an.run.resources.get("methods", {})
    timing: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])
    batch: dict[tuple[str, str], int] = {}
    for t in an.run.resources.get("eval_units", {}).values():
        if t.get("suite") == "natural" and t.get("section") == "test":
            row = timing[(t["method_id"], t["config_id"])]
            row[0] += t.get("total_events", 0)
            row[1] += t.get("wall_s", 0.0)
            row[2] += t.get("query_events", 0)
            batch[(t["method_id"], t["config_id"])] = t.get("batch_episodes")
    rows = []
    seen = set()
    for key in ("sediment",) + tuple(k for k in an.refs if k != "sediment"):
        ref = an.refs[key]
        if ref.config_id in seen:
            continue
        seen.add(ref.config_id)
        spec = MODEL_ROSTER[ref.method_id]
        cost = methods.get(ref.method_id, {})
        ev, wall, q = timing.get((ref.method_id, ref.config_id), (0.0, 0.0, 0.0))
        rows.append({
            "method_id": ref.method_id, "config_id": ref.config_id, "role": _role(an, key, ref),
            "family": spec.family, "representation": _representation(spec.family), "learned": spec.learned,
            "eval_only": spec.eval_only, "state_matched": spec.state_matched,
            "trainable_parameters": cost.get("trainable_parameters"),
            "allocated_bytes_per_stream": cost.get("allocated_bytes_per_stream"),
            "logical_used_bytes_per_stream": cost.get("logical_used_bytes_per_stream"),
            "precision": cost.get("precision"),
            "eval_events_per_s": ev / wall if wall > 0 else None,
            "eval_query_events_per_s": q / wall if wall > 0 else None,
            "eval_batch_episodes": batch.get((ref.method_id, ref.config_id)),
            "primary_accuracy": primary_means.get(ref.label),
            "description": spec.description,
        })
    return rows


def _representation(family: str) -> str:
    return {"dual_bank": "associative", "single_bank": "associative", "symbolic": "symbolic"}.get(family, "reference")


def _role(an: Analysis, key: str, ref: MethodRef) -> str:
    if key == "principal" or ref.config_id == an.refs["principal"].config_id:
        return "validation-selected principal baseline"
    if key == "table_threshold":
        return "validation-selected exact key table"
    if key in GRIDS:
        return "family best on validation"
    if key == "sediment":
        return "proposed method"
    return {"dual_instant": "H3 control", "sediment_no_slow_features": "ablation", "sediment_reset_trace": "ablation",
            "sediment_shuffle_evidence": "evaluation-only intervention", "sediment_mean_write_matched": "write-matched control",
            "oracle": "ceiling (private targets)", "chance": "floor"}.get(key, "baseline")


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

_PALETTE = ("#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
            "#ff7f0e", "#393b79", "#637939")


def _colors(labels: Iterable[str]) -> dict[str, str]:
    return {lab: _PALETTE[i % len(_PALETTE)] for i, lab in enumerate(dict.fromkeys(labels))}


def _new_figure(ncols: int, nrows: int = 1, width: float = 5.0, height: float = 3.8):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(width * ncols, height * nrows), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(nrows, ncols, squeeze=False)
    return fig, [ax for row in axes for ax in row]


def _not_executed(ax, title: str, reason: str) -> None:
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, f"Not executed\n{reason}", ha="center", va="center", fontsize=10, transform=ax.transAxes)


def _legend(ax, **kw) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, fontsize=7, **kw)


def _save(fig, path: Path) -> None:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    write_bytes_atomic(path, buf.getvalue())


def _ci_err(c: Comparison, scale: float = 1.0) -> tuple[float, float, float] | None:
    r = c.result
    if c.status != "ok" or r.estimate is None or r.ci_low is None:
        return None
    return scale * r.estimate, scale * (r.estimate - r.ci_low), scale * (r.ci_high - r.estimate)


def fig1_horizon_curves(an: Analysis):
    fig, axes = _new_figure(2)
    keys = [k for k in ("sediment", "principal", "dual_instant", "delta_single", "table_threshold", "bayes_known_smoothed", "chance")
            if k in an.refs]
    colors = _colors(an.refs[k].label for k in keys)
    data: dict[str, dict[str, list]] = {}
    for ax, metric, ylabel in ((axes[0], "accuracy", "stable accuracy (final quarter)"), (axes[1], "nll", "stable NLL (final quarter)")):
        plotted = False
        for k in keys:
            ref = an.refs[k]
            xs, ys, lo, hi = [], [], [], []
            for h in an.ev.horizons:
                c = an.single(ref, an.primary(metric=metric, horizon=h))
                e = _ci_err(c)
                if e is None:
                    continue
                xs.append(h)
                ys.append(e[0])
                lo.append(e[1])
                hi.append(e[2])
            if xs:
                plotted = True
                ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", ms=4, capsize=3, label=ref.label, color=colors[ref.label])
                data.setdefault(metric, {})[ref.label] = [xs, ys]
        if plotted:
            ax.set_xscale("log", base=2)
            ax.set_xlabel("horizon (events)")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            _legend(ax)
        else:
            _not_executed(ax, ylabel, "no natural test-stream records")
    fig.suptitle("Stable queries vs horizon (95% two-way bootstrap CI over seeds x episodes)", fontsize=10)
    return fig, data


def fig2_primary(an: Analysis, rows: Sequence[Mapping[str, Any]]):
    entries = []
    for row in rows:
        ref = MethodRef(row["method_id"], row["config_id"], an.seeds if (row["learned"] or row["eval_only"]) else (None,))
        c = an.single(ref, an.primary())
        e = _ci_err(c, 100.0)
        if e is not None:
            entries.append((row, e))
    fig, axes = _new_figure(1, width=9.0, height=max(3.5, 0.32 * len(entries) + 1.5))
    ax = axes[0]
    if not entries:
        _not_executed(ax, "Primary endpoint", "no final-quarter stable records")
        return fig, {}
    entries.sort(key=lambda t: t[1][0])
    color = {"associative": "#1f77b4", "symbolic": "#ff7f0e", "reference": "#7f7f7f"}
    for i, (row, (m, lo, hi)) in enumerate(entries):
        ax.barh(i, m, xerr=[[lo], [hi]], color=color[row["representation"]], capsize=2,
                label=row["representation"] if row["representation"] not in [r["representation"] for r, _ in entries[:i]] else None)
        b = row.get("allocated_bytes_per_stream")
        ax.text(min(m + hi + 1.0, 101.0), i, f"{b:,} B" if b else "no state", va="center", fontsize=7)
    ax.set_yticks(range(len(entries)), [r["config_id"] for r, _ in entries], fontsize=7)
    ax.set_xlim(0, 115)
    ax.set_xlabel("final-quarter stable-query accuracy (%), episode macro, 95% CI")
    ax.set_title(f"Primary endpoint at horizon {an.max_horizon} (bytes = persistent state per stream)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    _legend(ax, loc="lower right")
    return fig, {r["config_id"]: m / 100.0 for r, (m, _, _) in entries}


def fig3_stability_plasticity(an: Analysis, h2: Mapping[str, Any]):
    fig, axes = _new_figure(3)
    pts = h2["tradeoff"]
    ax = axes[0]
    if pts:
        headline = {an.refs[k].config_id for k in HEADLINE if k in an.refs}
        for p in pts:
            if p["restricted_mean_delay"] is None or p["h2_temporary_retention"] is None:
                continue
            hl = p["config_id"] in headline
            ax.scatter(p["restricted_mean_delay"], 100 * p["h2_temporary_retention"], s=30 if hl else 12,
                       color="#d62728" if p["method_id"] == "sediment" else ("#1f77b4" if hl else "#bbbbbb"), zorder=3 if hl else 2)
            if hl:
                ax.annotate(p["config_id"], (p["restricted_mean_delay"], 100 * p["h2_temporary_retention"]), fontsize=6,
                            xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("restricted mean delay (observations; lower is better)")
        ax.set_ylabel("H2 temporary retention (%)")
        ax.set_title("Trade-off (grey: grid configurations)", fontsize=10)
        ax.grid(alpha=0.3)
    else:
        _not_executed(ax, "Trade-off", "no targeted-suite records")
    ax = axes[1]
    if h2["by_burst"]:
        colors = _colors(h2["by_burst"])
        for label, row in h2["by_burst"].items():
            xs = [int(D) for D, v in row.items() if v is not None]
            ys = [100 * v for v in row.values() if v is not None]
            ax.plot(xs, ys, marker="o", ms=4, label=label, color=colors[label])
        ax.set_xscale("log", base=2)
        ax.axvline(OUT_OF_RANGE_BURST, color="k", ls=":", lw=0.8)
        ax.set_xlabel("temporary burst length D (16 = out-of-range stress)")
        ax.set_ylabel("temporary retention (%)")
        ax.set_title("Temporary retention by burst length", fontsize=10)
        ax.grid(alpha=0.3)
        _legend(ax)
    else:
        _not_executed(ax, "Temporary retention", "no per-case targeted records")
    ax = axes[2]
    if h2["adaptation_curves"]:
        colors = _colors(h2["adaptation_curves"])
        for label, curves in h2["adaptation_curves"].items():
            for branch, ls in (("permanent", "-"), ("temporary", "--")):
                ys = curves.get(branch, [])
                if ys:
                    ax.plot(range(1, len(ys) + 1), [None if y is None else 100 * y for y in ys], ls=ls, color=colors[label],
                            label=f"{label} ({branch})")
        ax.set_xlabel("probe after divergence")
        ax.set_ylabel("stable accuracy (%)")
        ax.set_title("Permanent adaptation (solid) and temporary recovery (dashed)", fontsize=9)
        ax.grid(alpha=0.3)
        _legend(ax)
    else:
        _not_executed(ax, "Adaptation curves", "no targeted curve records")
    return fig, {"tradeoff": pts, "by_burst": h2["by_burst"]}


def fig4_idle_gap(an: Analysis, idle: Mapping[str, Any]):
    table = idle["table"]
    modes = sorted({mode for rows in table.values() for mode in rows})
    fig, axes = _new_figure(max(1, len(modes)))
    if not modes:
        _not_executed(axes[0], "Idle-gap retention", "no idle-gap records")
        return fig, {}
    colors = _colors(table)
    for ax, mode in zip(axes, modes):
        for label, rows in table.items():
            for o, ls in (("override0", "-"), ("override1", "--")):
                cells = rows.get(mode, {}).get(o, {})
                pts = sorted((int(G), c["accuracy"]) for G, c in cells.items() if c["accuracy"] is not None)
                if pts:
                    ax.plot([g for g, _ in pts], [100 * a for _, a in pts], ls=ls, marker="o", ms=3, color=colors[label],
                            label=label if o == "override0" else None)
        ax.set_xscale("symlog", linthresh=32)
        ax.set_xlabel("idle gap G (public observations; 0 = no-gap control)")
        ax.set_ylabel("persistent-value accuracy after gap (%)")
        ax.set_title(f"{mode} keys (dashed: temporary override before gap)", fontsize=9)
        ax.grid(alpha=0.3)
        _legend(ax)
    return fig, table


def fig5_gate_mechanism(an: Analysis, h3: Mapping[str, Any]):
    fig, axes = _new_figure(3)
    sed = an.refs["sediment"]
    unit = ("natural", an.ev.split, an.config.environment, sed.method_id, sed.config_id)
    by_agree: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for stratum, metric in an.idx.keys(unit):
        m = GATE_EV_RE.match(stratum)
        if m and metric == "gate_mean":
            for (_, _), (n, d, _) in an.idx.cells(unit, stratum, metric).items():
                if n is not None:
                    acc = by_agree["agree" if m["a"] == "1" else "disagree"][int(m["r"])]
                    acc[0] += n
                    acc[1] += d
    ax = axes[0]
    data: dict[str, Any] = {}
    if by_agree:
        for name, rows in sorted(by_agree.items()):
            rs = sorted(r for r in rows if rows[r][1] > 0)
            ax.plot(rs, [rows[r][0] / rows[r][1] for r in rs], marker="o", label=f"observed value {name}s with F")
            data[name] = {str(r): rows[r][0] / rows[r][1] for r in rs}
        ax.set_xlabel("consecutive evidence r_new")
        ax.set_ylabel("mean gate g (sediment)")
        ax.set_title("Gate vs evidence", fontsize=10)
        ax.grid(alpha=0.3)
        _legend(ax)
    else:
        _not_executed(ax, "Gate vs evidence", "no sediment gate diagnostics")
    ax = axes[1]
    classes = {k: v for k, v in h3["gate_classes"].items() if v is not None}
    if classes:
        ax.bar(range(len(classes)), list(classes.values()), color="#1f77b4")
        ax.set_xticks(range(len(classes)), list(classes), rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("mean gate g")
        ax.set_title("Gate by post-hoc transition class", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        data["classes"] = classes
    else:
        _not_executed(ax, "Gate by transition class", "no sediment gate diagnostics")
    ax = axes[2]
    curves = _paired_prefix_curves(an)
    if curves:
        colors = _colors(curves)
        m_div = None
        for label, (m, branches) in curves.items():
            m_div = m
            for branch, ls in (("permanent", "-"), ("temporary", "--")):
                pts = branches.get(branch, [])
                if pts:
                    ax.plot([j for j, _ in pts], [v for _, v in pts], ls=ls, marker=".", color=colors[label], label=f"{label} ({branch})")
        if m_div is not None:
            ax.axvline(m_div + 0.5, color="k", ls=":", lw=0.8)
        ax.set_xlabel("probe index (dotted line: divergence)")
        ax.set_ylabel("probability of the old value")
        ax.set_title("Paired prefixes: identical before divergence", fontsize=10)
        ax.grid(alpha=0.3)
        _legend(ax)
        data["paired_prefix"] = {k: {"m": m, **b} for k, (m, b) in curves.items()}
    else:
        _not_executed(ax, "Paired prefixes", "no paired-prefix records")
    return fig, data


def _paired_prefix_curves(an: Analysis) -> dict[str, tuple[int, dict[str, list[tuple[int, float]]]]]:
    out = {}
    for key in ("sediment", "principal", "dual_instant"):
        ref = an.refs.get(key)
        if ref is None:
            continue
        unit = ("paired_prefix", an.ev.diagnostic_split, an.ev.diagnostic_environment, ref.method_id, ref.config_id)
        found: dict[int, dict[str, dict[int, list[float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: [0.0, 0.0])))
        for stratum, metric in an.idx.keys(unit):
            mm = CURVE_RE.match(stratum)
            if mm and metric == "p_old":
                for (seed, _), (n, d, _) in an.idx.cells(unit, stratum, metric).items():
                    if seed in ref.seeds and n is not None:
                        acc = found[int(mm["m"])][mm["branch"]][int(mm["j"])]
                        acc[0] += n
                        acc[1] += d
        if found:
            m = max(found)
            out[ref.label] = (m, {b: sorted((j, v[0] / v[1]) for j, v in rows.items() if v[1] > 0) for b, rows in found[m].items()})
    return out


def fig6_ablations(an: Analysis, h3: Mapping[str, Any]):
    fig, axes = _new_figure(1, width=8.0)
    ax = axes[0]
    items = [(c.b.label, _ci_err(c, 100.0)) for c in h3["controls"]]
    items = [(lab, e) for lab, e in items if e is not None]
    if not items:
        _not_executed(ax, "Ablations", "no sediment or control records on the primary endpoint")
        return fig, {}
    for i, (lab, (m, lo, hi)) in enumerate(items):
        ax.barh(i, m, xerr=[[lo], [hi]], color="#2ca02c" if m - lo > 0 else "#7f7f7f", capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(items)), [lab for lab, _ in items], fontsize=8)
    ax.set_xlabel("sediment minus control, primary endpoint (pp), 95% CI")
    gap = h3["mean_gate"]["mean_gap"]
    gap_txt = "n/a" if gap is None else f"{gap:+.4f}"
    ax.set_title(f"Ablations and write-matched control (test minus validation mean gate: {gap_txt})", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    return fig, {lab: m / 100.0 for lab, (m, _, _) in items}


def fig7_cost(an: Analysis, rows: Sequence[Mapping[str, Any]]):
    fig, axes = _new_figure(2)
    marker = {"associative": "o", "symbolic": "s"}
    color = {"associative": "#1f77b4", "symbolic": "#ff7f0e"}
    pts = [r for r in rows if r["representation"] in marker and r["primary_accuracy"] is not None]
    headline = {an.refs[k].config_id for k in ("sediment", "principal", "table_threshold", "bayes_known_smoothed", "delta_single")
                if k in an.refs}
    data = []
    for ax, xkey, xlabel in ((axes[0], "allocated_bytes_per_stream", "persistent state bytes per stream"),
                             (axes[1], "eval_events_per_s", "measured evaluation throughput (events/s)")):
        good = [r for r in pts if r.get(xkey)]
        if not good:
            _not_executed(ax, xlabel, "no cost measurements")
            continue
        for rep in marker:
            sub = [r for r in good if r["representation"] == rep]
            if sub:
                ax.scatter([r[xkey] for r in sub], [100 * r["primary_accuracy"] for r in sub], marker=marker[rep],
                           color=color[rep], label=rep)
                for r in sub:
                    if r["config_id"] in headline:
                        ax.annotate(r["config_id"], (r[xkey], 100 * r["primary_accuracy"]), fontsize=6, xytext=(3, 2),
                                    textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("primary accuracy (%)")
        ax.grid(alpha=0.3)
        _legend(ax)
    batches = sorted({r["eval_batch_episodes"] for r in pts if r.get("eval_batch_episodes")})
    precisions = sorted({r["precision"] for r in pts if r.get("precision")})
    device = an.run.resources.get("hardware", {}).get("device", "unknown")
    fig.suptitle(f"Accuracy vs cost; labels on key methods (batch {batches} episodes, precision {precisions}, device {device})", fontsize=9)
    for r in pts:
        data.append({k: r[k] for k in ("config_id", "representation", "allocated_bytes_per_stream", "eval_events_per_s",
                                       "primary_accuracy")})
    return fig, data


def fig8_shifts(an: Analysis, shifts: Mapping[str, Any], h2: Mapping[str, Any]):
    panels = list(shifts.items())
    n_shift = max(1, len(panels))
    n = n_shift + 1
    fig, axes = _new_figure(min(n, 3), nrows=math.ceil(n / 3))
    data: dict[str, Any] = {}
    if not panels:
        _not_executed(axes[0], "OOD environments", "no OOD or orthogonal conditions in this configuration")
    for ax, (name, sh) in zip(axes, panels):
        items = [(lab, _ci_err(c, 100.0)) for lab, c in sh["means"].items()]
        items = [(lab, e) for lab, e in items if e is not None]
        title = f"{name} (env {sh['environment']}, horizon {sh['horizon']})"
        if not items:
            _not_executed(ax, title, "no records for this condition")
            continue
        for i, (lab, (m, lo, hi)) in enumerate(items):
            ax.bar(i, m, yerr=[[lo], [hi]], color="#d62728" if lab == an.refs["sediment"].label else "#1f77b4", capsize=2)
        ax.set_xticks(range(len(items)), [lab for lab, _ in items], rotation=50, ha="right", fontsize=6)
        ax.set_ylabel("final-quarter stable accuracy (%)")
        ax.set_ylim(0, 105)
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        data[name] = {lab: m / 100.0 for lab, (m, _, _) in items}
    ax = axes[n_shift]
    stress = {lab: row.get(str(OUT_OF_RANGE_BURST)) for lab, row in h2["by_burst"].items()}
    stress = {k: v for k, v in stress.items() if v is not None}
    if stress:
        ax.bar(range(len(stress)), [100 * v for v in stress.values()], color="#9467bd")
        ax.set_xticks(range(len(stress)), list(stress), rotation=50, ha="right", fontsize=6)
        ax.set_ylabel("temporary retention (%)")
        ax.set_ylim(0, 105)
        ax.set_title(f"Burst-length stress D = {OUT_OF_RANGE_BURST} (outside the training range)", fontsize=9)
        ax.grid(axis="y", alpha=0.3)
        data["D16_retention"] = stress
    else:
        _not_executed(ax, f"Burst-length stress D = {OUT_OF_RANGE_BURST}", "no targeted-suite records")
    for extra in axes[n:]:
        extra.set_axis_off()
    return fig, data


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _num(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{nd}f}"


def _pct(x: Any) -> str:
    return "n/a" if x is None else f"{100 * x:.2f}"


def _diff(c: Comparison) -> tuple[str, str]:
    if c.status != "ok" or c.result.estimate is None:
        return c.status.replace("_", " "), "n/a"
    r = c.result
    if c.endpoint.proportion:
        ci = "n/a" if r.ci_low is None else f"[{100 * r.ci_low:+.2f}, {100 * r.ci_high:+.2f}]"
        return f"{100 * r.estimate:+.2f} pp", ci
    ci = "n/a" if r.ci_low is None else f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
    return f"{r.estimate:+.3f}", ci


def _means(c: Comparison) -> tuple[str, str, str, str]:
    if c.status != "ok":
        return ("n/a",) * 4
    r = c.result
    f = _pct if c.endpoint.proportion else _num
    return f(r.mean_a), f(r.mean_b), f(r.micro_a), f(r.micro_b)


def _comparison_table(comps: Sequence[Comparison | None]) -> list[str]:
    lines = [
        "| A | B | endpoint | A - B | 95% CI | macro A | macro B | micro A | micro B | coverage | pairing | dropped draws |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in comps:
        if c is None:
            continue
        d, ci = _diff(c)
        ma, mb, ia, ib = _means(c)
        cov = f"{c.result.valid_episodes}/{c.result.total_episodes}" if c.status == "ok" else "n/a"
        pairing = c.result.pairing if c.status == "ok" else "n/a"
        dropped = str(c.result.dropped_draws) if c.status == "ok" else "n/a"
        b = "-" if c.b is None else c.b.label + (f" ({c.tag})" if c.tag else "")
        lines.append(f"| {c.a.label} | {b} | {c.endpoint.name} | {d} | {ci} | {ma} | {mb} | {ia} | {ib} | {cov} | {pairing} | {dropped} |")
    return lines


def _means_table(rows: Sequence[Mapping[str, Any]], methods: Sequence[str], *, paired: bool = True) -> list[str]:
    """One row per (row name, metric): every method's macro mean (proportions in %),
    then sediment minus the principal baseline with its 95% CI."""
    head = ["row", "metric", *methods] + (["sediment - principal", "95% CI"] if paired else [])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        f = _pct if r["proportion"] else _num
        cells = [r["name"], r["metric"], *(f(r["means"].get(m)) for m in methods)]
        if paired:
            cells += list(_diff(r["sediment_minus_principal"]))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _verdict_row(name: str, v: Mapping[str, Any]) -> str:
    est = v.get("estimate_pp")
    ci = v.get("ci_pp") or [None, None]
    if name == "H2" and "temporary_retention" in v:
        t, d = v["temporary_retention"], v["restricted_mean_delay"]
        detail = (f"retention {_num(t.get('estimate_pp'), 2)} pp [{_num(t['ci_pp'][0], 2)}, {_num(t['ci_pp'][1], 2)}]; "
                  f"delay {_num(d.get('estimate'), 3)} [{_num(d['ci'][0], 3)}, {_num(d['ci'][1], 3)}]")
    elif "final_quarter_max_horizon" in v:
        f = v["final_quarter_max_horizon"]
        detail = (f"final quarter {_num(f.get('estimate_pp'), 2)} pp [{_num(f['ci_pp'][0], 2)}, {_num(f['ci_pp'][1], 2)}]; "
                  "later windows " + ", ".join(f"{k} {_num(None if e is None else 100 * e, 2)} pp"
                                               for k, e in v["later_window_estimates"].items()))
    elif est is not None:
        detail = f"{est:+.2f} pp [{_num(ci[0], 2)}, {_num(ci[1], 2)}]"
    else:
        detail = v.get("reason", "n/a")
    missing = v.get("missing_seeds") or []
    return f"| {name} | {v['status']} | {detail} | {', '.join(map(str, missing)) or 'none'} |"


def render_markdown(an: Analysis, s: Mapping[str, Any], figs: Mapping[str, str]) -> str:
    run, cfg = an.run, an.config
    h1, h2, h3, h4 = s["_h1"], s["_h2"], s["_h3"], s["_h4"]
    cov, leaks, shifts = s["coverage"], s["leak_checks"], s["_shifts"]
    sel = run.selection["principal"]
    L: list[str] = []
    add = L.append
    add(f"# sediment report: {cfg.name}")
    add("")
    add("## Question and protocol")
    add("")
    add(f"> {RESEARCH_QUESTION}")
    add("")
    add(f"- Protocol version: `{cfg.protocol_version}`; schema version `{SCHEMA_VERSION}`.")
    add(f"- Run ID: `{run.run_id}`; configuration hash `{cfg.config_hash()}`.")
    add(f"- Manifest hash: `{run.manifest['manifest_sha256']}`; selection hash `{run.selection['selection_sha256']}`.")
    gits = {(i.get('git_commit'), i.get('git_dirty')) for i in run.metadata.get("invocations", [])}
    add(f"- Git state of the run invocations (commit, dirty): {sorted(gits, key=str)}.")
    if run.protocol is not None:
        add(f"- Frozen protocol: `{run.protocol['protocol_sha256']}`.")
        if run.protocol_problems:
            add(f"- The frozen protocol does not match the current state ({', '.join(run.protocol_problems)}); "
                "these results are not confirmatory.")
    rules = an.rules
    status = "confirmatory" if run.confirmatory else "exploratory (not a confirmatory test; research.md 9 and 11.1)"
    add(f"- Evaluation split: `{cfg.evaluation.split}`; status: {status}.")
    add(f"- Training seeds: {list(an.seeds)}; bootstrap: {rules.n_boot} draws, two-way over seeds and episodes, statistics seed "
        f"{rules.statistics_seed} (decision rules from {rules.source}).")
    add(f"- Validation-selected principal baseline: `{sel['config_id']}` (rule: {run.selection['rule']}).")
    add(f"- Evaluation units: {cov['units_completed']} of {cov['units_planned']} complete.")
    if cov["override_cap_used"]:
        add("- The run used `--override-cap`: the projected cost exceeded the budget cap.")
    add("")
    add("## Hypotheses and verdicts")
    add("")
    for k, text in HYPOTHESES.items():
        add(f"- {k}: {text}")
    add("")
    add("H1 is the single primary hypothesis test. H2 to H4 and the OOD conditions are secondary and exploratory.")
    add("")
    add("| hypothesis | status | estimate (sediment minus comparator) and 95% CI | missing seeds |")
    add("|---|---|---|---|")
    for name, v in (("H1", h1["verdict"]), ("H2", h2["verdict"]), ("H3", h3["verdict"]), ("H4", h4["verdict"])):
        add(_verdict_row(name, v))
    add("")
    add(f"Decision rules: H1 needs at least +{rules.h1_threshold_pp} pp over `{sel['config_id']}` and a 95% CI above 0. "
        f"H2 needs at least +{rules.h2_retention_threshold_pp} pp temporary retention (12-cell rule) and a restricted mean delay "
        f"at most {rules.h2_delay_margin} observation worse. H3 needs a CI above 0 against `dual_instant`. "
        "H4 needs a CI above 0 in the final quarter at the maximum horizon and a positive difference in Q2, Q3 and Q4.")
    add("An effect below the threshold is practically inconclusive. An interval that includes zero does not show equivalence.")
    if not run.confirmatory:
        add("These intervals are exploratory: few seeds give limited evidence about seed variability.")
    add("")
    add("## Methods and state budget")
    add("")
    add("| method | config | role | representation | trainable params | state bytes/stream | logical bytes | precision | "
        "primary accuracy (%) | eval events/s |")
    add("|---|---|---|---|---|---|---|---|---|---|")
    for r in s["methods"]:
        eps = "n/a" if r["eval_events_per_s"] is None else f"{r['eval_events_per_s']:,.0f}"
        add(f"| {r['method_id']} | {r['config_id']} | {r['role']} | {r['representation']} | {r['trainable_parameters']} | "
            f"{r['allocated_bytes_per_stream']} | {r['logical_used_bytes_per_stream']} | {r['precision']} | "
            f"{_pct(r['primary_accuracy'])} | {eps} |")
    add("")
    add("Throughput is the measured wall-clock rate of the main natural test units (batch and device in figure 7).")
    add("")
    add("## H1: primary endpoint and all baselines")
    add("")
    add(f"Endpoint: stable-query accuracy in the final quarter of each {an.max_horizon}-event ID stream, episode macro "
        "average, then the mean over seeds. Micro (query-weighted) accuracy is also shown.")
    add("")
    L += _comparison_table([h1["primary"], *h1["baselines"], h1["best_in_hindsight"], h1["full_stream"]])
    add("")
    for m, v in h1["symbolic_references"].items():
        add(f"- `{m}` is {'stronger' if v['reference_stronger'] else 'not stronger'} than sediment on the primary endpoint "
            f"({'CI excludes 0' if v['ci_excludes_zero'] else 'CI includes 0'}).")
    comp = h1["most_competitive_alternative"]
    if comp is not None:
        add(f"- Most competitive non-reference alternative: `{comp['config_id']}` with primary accuracy "
            f"{_pct(comp['primary_accuracy'])}% (sediment minus it: {_num(None if comp['sediment_minus_competitor'] is None else 100 * comp['sediment_minus_competitor'], 2)} pp).")
    if h1["primary"].status == "ok":
        add(f"- Per-seed sediment primary accuracy: {_clean(h1['primary'].result.per_seed_a)}.")
    add("")
    add("## H2: stability and plasticity (targeted suite)")
    add("")
    L += _comparison_table([h2["retention"], h2["delay"], *h2["d16"], *h2["others"]])
    add("")
    add("Temporary retention uses the 12-cell rule (D in {1, 2, 4, 8} by distractor count in {0, 8, 32}; unweighted "
        "mean of cell means; episodes resampled within cells). D = 16 is reported separately. The delay is the restricted "
        "mean over a 16-observation window (censored cases count as 16), pooled over all permanent branches.")
    add("")
    add("| config | H2 retention (%) | restricted mean delay | censoring fraction |")
    add("|---|---|---|---|")
    for p in h2["tradeoff"]:
        add(f"| {p['config_id']} | {_pct(p['h2_temporary_retention'])} | {_num(p['restricted_mean_delay'])} | "
            f"{_num(p['censoring_fraction'])} |")
    add("")
    add("## H3: evidence mechanism")
    add("")
    L += _comparison_table(h3["controls"])
    add("")
    mg = h3["mean_gate"]
    add(f"- Test minus validation mean gate of the frozen sediment checkpoint: {_num(mg['mean_gap'], 4)} "
        f"(per seed: {mg['per_seed']}).")
    add("- If only the shuffle intervention reduces accuracy, the mechanism evidence is insufficient (research.md 9).")
    add("")
    add("## H4: horizon extrapolation")
    add("")
    L += _comparison_table([*h4["quarters"].values(), h4["horizon_drop"], *h4["horizons"].values()])
    add("")
    for k, c in h4["horizon_drop_single"].items():
        d, ci = _diff(c)
        add(f"- horizon_drop of `{c.a.label}`: {d} {ci} (negative values mean degradation).")
    add("")
    add("Idle-gap diagnostic (pooled over write counts; persistent-value accuracy after the gap; G = 0 is the no-gap control):")
    add("")
    add("| method | key mode | override | gap | accuracy (%) | conditional retention (%) | persistence (%) |")
    add("|---|---|---|---|---|---|---|")
    for label, modes in h4["idle_gap"]["table"].items():
        for mode, overrides in modes.items():
            for o, gaps in overrides.items():
                for G, c in sorted(gaps.items(), key=lambda t: int(t[0])):
                    add(f"| {label} | {mode} | {o[-1]} | {G} | {_pct(c['accuracy'])} | {_pct(c['conditional_retention'])} | "
                        f"{_pct(c['persistence'])} |")
    add("")
    for k, v in h4["idle_gap"]["largest_gap_comparisons"].items():
        add(f"- Largest gap, {k}: sediment minus `{v['label_b']}` = {_num(v['estimate_pp'], 2)} pp "
            f"[{_num(v['ci_pp'][0], 2)}, {_num(v['ci_pp'][1], 2)}].")
    add("")
    st = s["_strata"]
    methods = st["methods"]
    add("## Conditional strata, calibration and state diagnostics")
    add("")
    add(f"ID test streams at horizon {st['horizon']}: episode macro means (proportions in %), and the paired difference "
        f"sediment minus `{sel['config_id']}`. Strata overlap by design (research.md 8.2). These rows are descriptive.")
    add("")
    add("### Conditional strata (research.md 8.2)")
    add("")
    L += _means_table(st["strata"], methods) if st["strata"] else ["Not executed: no conditional stratum records."]
    add("")
    add("### Calibration on the primary window (research.md 8.4)")
    add("")
    add("ECE uses 10 equal-width confidence bins per episode. Probability metrics are not applicable to methods without "
        "probabilistic outputs (n/a).")
    add("")
    L += _means_table(st["calibration"], methods) if st["calibration"] else ["Not executed."]
    add("")
    add("### Gate saturation and write mass (research.md 8.3)")
    add("")
    L += _means_table(st["gates"], methods) if st["gates"] else ["Not executed: no gate records."]
    add("")
    add("### Slow-state norm and read residuals (research.md 8.3)")
    add("")
    L += _means_table(st["slow_state"], methods) if st["slow_state"] else ["Not executed: no slow-state checkpoints."]
    add("")
    add("### Paired-prefix mixture metrics and recovery after reversion")
    add("")
    add("Pre-divergence rows score the shared prefix against the old/new value mixture; post-divergence accuracy pools "
        "both branches. Recovery accuracy is the stable accuracy after a temporary burst of length D, pooled over "
        "distractor counts.")
    add("")
    L += _means_table(st["paired_prefix"], methods, paired=False) if st["paired_prefix"] else ["Not executed: no paired-prefix records."]
    add("")
    if st["recovery_accuracy"]:
        bursts = list(next(iter(st["recovery_accuracy"].values())))
        add("Recovery accuracy after reversion, by burst length D:")
        add("")
        add("| method | " + " | ".join(f"D = {d} (%)" for d in bursts) + " |")
        add("|---|" + "---|" * len(bursts))
        for lab, row in st["recovery_accuracy"].items():
            add(f"| {lab} | " + " | ".join(_pct(row[d]) for d in bursts) + " |")
    else:
        add("Recovery accuracy: not executed.")
    add("")
    add("## OOD environments and orthogonal-key diagnostic")
    add("")
    if not shifts:
        add("Not executed: this configuration has no OOD environment and no orthogonal-key condition.")
        add("")
    for name, sh in shifts.items():
        add(f"### {name} (environment `{sh['environment']}`, split `{sh['split']}`, horizon {sh['horizon']})")
        add("")
        L += _comparison_table(sh["comparisons"])
        add("")
    add("## Leak and sanity checks")
    add("")
    add("| check | method | seed | value | detail | warning |")
    add("|---|---|---|---|---|---|")
    for g in leaks["temp_start_vs_permanent_gate_gap"]:
        add(f"| temp_start_vs_permanent_gate_gap | {g['config_id']} | {g['seed']} | {_num(g['value'], 4)} | z = {_num(g['z'], 2)} | "
            f"{g['warning']} |")
    for c in leaks["neural_vs_bayes_ceiling_check"]:
        if c["status"] != "ok":
            add(f"| neural_vs_bayes_ceiling_check | {c['config_id']} | all | n/a | {c['note']} | n/a |")
            continue
        add(f"| neural_vs_bayes_ceiling_check | {c['config_id']} | all | {_num(c['diff'], 4)} | CI "
            f"[{_num(c['ci'][0], 4)}, {_num(c['ci'][1], 4)}] | {c['warning']} |")
    add("")
    add("The gate-gap check uses ID test streams. The ceiling check uses ID natural streams only, at the maximum horizon.")
    add(f"Stream hashes: {s['integrity']['hash_checks']} per-episode records agree across methods; "
        f"{s['integrity']['manifest_hash_checks']} also match manifest.json.")
    add("")
    add("## Failure cases and unexecuted conditions")
    add("")
    for line in s["failure_cases"]:
        add(f"- {line}")
    if not s["failure_cases"]:
        add("- None found in the measured results.")
    add("")
    add("## Limitations")
    add("")
    for lim in LIMITATIONS:
        add(f"- {lim}")
    add("- Results come from one controlled synthetic environment family; they do not show general superiority over "
        "online memory algorithms (research.md 9).")
    add("")
    add("## Figures")
    add("")
    for name, rel in figs.items():
        add(f"- [{name}]({rel})")
    add("")
    return "\n".join(L)


def _failure_cases(an: Analysis, s: Mapping[str, Any]) -> list[str]:
    out = []
    cov = s["coverage"]
    for cls, n in sorted(cov["failures_by_class"].items()):
        out.append(f"{n} recorded {cls} failure(s) in failures.jsonl.")
    for m, seeds in cov["missing_training_seeds"].items():
        out.append(f"{m}: training incomplete for seeds {seeds}.")
    if cov["missing_units"]:
        groups: dict[tuple[str, str], int] = defaultdict(int)
        for u in cov["missing_units"]:
            groups[(u["section"], u["reason"])] += 1
        for (sec, reason), n in sorted(groups.items()):
            out.append(f"{n} unit(s) of section {sec}: {reason}.")
    comps = [*s["_h1"]["baselines"], *s["_h3"]["controls"]]
    for c in comps:
        if c.status != "ok" or c.result.estimate is None or c.b.family == "reference":
            continue
        if c.result.ci_high is not None and c.result.ci_high < 0:
            out.append(f"`{c.b.label}` beats sediment on the primary endpoint (CI below 0).")
        elif c.result.estimate < 0:
            out.append(f"`{c.b.label}` has a higher primary point estimate than sediment (CI includes 0).")
    for w in s["leak_checks"]["warnings"]:
        out.append(f"Leak-check warning: {w}.")
    sed_label = an.refs["sediment"].label
    for p in s["_h2"]["tradeoff"]:
        if p["config_id"] == sed_label and p["censoring_fraction"]:
            out.append(f"sediment adaptation delay is censored in {100 * p['censoring_fraction']:.1f}% of permanent cases.")
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _strip(obj: Any) -> Any:
    """Serialize analysis objects (comparisons) for summary.json."""
    if isinstance(obj, Comparison):
        return obj.to_dict()
    if isinstance(obj, BootstrapResult):
        return _brief(obj)
    if isinstance(obj, Mapping):
        return {str(k): _strip(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip(v) for v in obj]
    return obj


def build_report(input_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Aggregate one run directory; write ``report.md``, ``summary.json`` and figures."""
    run = load_run(input_dir)
    idx = build_index(run)
    an = Analysis(run, idx)
    coverage = analyze_coverage(an)
    h1 = analyze_h1(an)
    h2 = analyze_h2(an)
    h3 = analyze_h3(an)
    h4 = analyze_h4(an, h1)
    shifts = analyze_shifts(an)
    strata = analyze_strata(an)
    leaks = analyze_leaks(an)
    primary_means = {}
    for key, ref in an.refs.items():
        c = an.single(ref, an.primary())
        primary_means[ref.label] = c.result.estimate if c.status == "ok" else None
    methods = analyze_costs(an, primary_means)

    out = Path(out_dir)
    fig_dir = out / FIGURE_DIR
    fig_dir.mkdir(parents=True, exist_ok=True)
    figure_data: dict[str, Any] = {}
    builders = (
        (FIGURES[0], lambda: fig1_horizon_curves(an)),
        (FIGURES[1], lambda: fig2_primary(an, methods)),
        (FIGURES[2], lambda: fig3_stability_plasticity(an, h2)),
        (FIGURES[3], lambda: fig4_idle_gap(an, h4["idle_gap"])),
        (FIGURES[4], lambda: fig5_gate_mechanism(an, h3)),
        (FIGURES[5], lambda: fig6_ablations(an, h3)),
        (FIGURES[6], lambda: fig7_cost(an, methods)),
        (FIGURES[7], lambda: fig8_shifts(an, shifts, h2)),
    )
    figs: dict[str, str] = {}
    for name, build in builders:
        fig, data = build()
        _save(fig, fig_dir / f"{name}.png")
        figs[name] = f"{FIGURE_DIR}/{name}.png"
        figure_data[name] = data

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run.run_id,
        "config_name": an.config.name,
        "config_hash": an.config.config_hash(),
        "protocol_version": an.config.protocol_version,
        "manifest_sha256": run.manifest["manifest_sha256"],
        "selection_sha256": run.selection["selection_sha256"],
        "protocol_sha256": None if run.protocol is None else run.protocol["protocol_sha256"],
        "split": an.config.evaluation.split,
        "confirmatory": run.confirmatory,
        "protocol_problems": list(run.protocol_problems),
        "research_question": RESEARCH_QUESTION,
        "statistics": {"n_boot": an.rules.n_boot, "statistics_seed": an.rules.statistics_seed,
                       "decision_rules_source": an.rules.source, "expected_seeds": list(an.seeds),
                       "thresholds": {"H1_min_difference_pp": an.rules.h1_threshold_pp,
                                      "H2_temporary_retention_min_pp": an.rules.h2_retention_threshold_pp,
                                      "H2_max_delay_increase_observations": an.rules.h2_delay_margin}},
        "selection": {"principal": run.selection["principal"], "table_threshold": run.selection.get("table_threshold")},
        "hypotheses": {
            "H1": {"statement": HYPOTHESES["H1"], "scope": "primary", **h1["verdict"]},
            "H2": {"statement": HYPOTHESES["H2"], "scope": "secondary", **h2["verdict"]},
            "H3": {"statement": HYPOTHESES["H3"], "scope": "secondary", **h3["verdict"]},
            "H4": {"statement": HYPOTHESES["H4"], "scope": "secondary", **h4["verdict"]},
        },
        "comparisons": {
            "h1": {k: h1[k] for k in ("primary", "baselines", "best_in_hindsight", "full_stream", "symbolic_references",
                                    "most_competitive_alternative")},
            "h2": {k: h2[k] for k in ("retention", "delay", "d16", "others", "tradeoff", "by_burst", "adaptation_curves")},
            "h3": {k: h3[k] for k in ("controls", "mean_gate", "gate_classes")},
            "h4": {"quarters": h4["quarters"], "horizon_drop": h4["horizon_drop"],
                   "horizon_drop_single": h4["horizon_drop_single"], "horizons": h4["horizons"],
                   "idle_gap": {"table": h4["idle_gap"]["table"],
                                "largest_gap": h4["idle_gap"]["largest_gap_comparisons"]}},
            "strata": strata,
            "shifts": {name: {**{k: v for k, v in sh.items() if k != "means"},
                              "means": {lab: c for lab, c in sh["means"].items()}} for name, sh in shifts.items()},
        },
        "leak_checks": leaks,
        "methods": methods,
        "coverage": coverage,
        "integrity": dict(idx.counts),
        "figures": figs,
        "figure_data": figure_data,
    }
    ctx = {**summary, "_h1": h1, "_h2": h2, "_h3": h3, "_h4": h4, "_shifts": shifts, "_strata": strata}
    summary["failure_cases"] = ctx["failure_cases"] = _failure_cases(an, ctx)
    write_bytes_atomic(out / REPORT_FILE, render_markdown(an, ctx, figs).encode("utf-8"))
    write_json_atomic(out / SUMMARY_FILE, _clean(_strip(summary)))
    logger.info("report written to %s", out)
    return _clean(_strip(summary))


__all__ = ["FIGURES", "ReportError", "build_index", "build_report", "load_run"]
