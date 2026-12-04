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

from sediment import ORIGINAL_PROTOCOL_VERSION, SCHEMA_VERSION
from sediment.config import ExperimentConfig, load_resolved_config
from sediment.data.manifests import ManifestError, load_manifest
from sediment.data.schedules import idle_gap_episode_id
from sediment.evaluate import (
    EPISODE_METRICS_FILE,
    FAILURES_FILE,
    GATE_SUMMARY_FILE,
    PROTOCOL_FILE,
    SELECTION_FILE,
    STRATUM_METRICS_FILE,
    SelectionGateError,
    is_protected_split,
    selected_config_ids,
    selection_pool,
    verify_sealed,
)
from sediment.io import read_json, read_jsonl, write_bytes_atomic, write_json_atomic
from sediment.metrics import (
    CONDITIONAL_STRATA,
    CORE_QUERY_METRICS,
    GATE_CLASSES,
    H2_BURSTS,
    H2_DISTRACTOR_COUNTS,
    OUT_OF_RANGE_BURST,
    POOLED_EPISODE_ID,
    REQUIRED_FIELDS,
    RESIDUAL_QUANTILES,
    SLOW_STATE_CHECKPOINTS,
    neural_vs_bayes_ceiling_check,
    never_changed_share,
)
from sediment.models import (
    EVAL_INTERVENTIONS,
    GRIDS,
    LONG_REPORTED_FAMILIES,
    MODEL_ROSTER,
    PRINCIPAL_BASELINE_FAMILIES,
    TWO_PATH_METHODS,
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
    roster_for,
    unit_key,
    validation_sets,
)
from sediment.rng import STATISTICS_SEED
from sediment.statistics import (
    EQUIVALENCE_MARGIN_PP,
    H1_THRESHOLD_PP,
    H2_DELAY_MARGIN,
    H2_RETENTION_THRESHOLD_PP,
    H3_MIN_EFFECT_PP,
    H4_FINAL_QUARTER_HORIZONS,
    INCOMPLETE,
    N_BOOT,
    BootstrapResult,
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
from sediment.train import DONE_SENTINEL, VALIDATION_LONG_SPLIT, VALIDATION_METRICS, VALIDATION_SPLIT, learned_config_id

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
# Protocol 1.1.0 (amendments/1.1.0.md). ``Analysis.refs`` keys: ``principal`` is the
# ``original`` selection, ``principal_long`` the ``long`` selection, ``<family>`` the
# family best of ``original`` and ``<family>@long`` the family best of ``long``.
LONG_SUFFIX = "@long"
H1_BASELINES_AMENDED: tuple[str, ...] = (
    "principal", "principal_long",
    "dual_fixed", "dual_surprise", "dual_evidence", "dual_threshold", "dual_trainable_constant",
    "dual_fixed@long", "dual_surprise@long", "dual_evidence@long", "dual_threshold@long", "dual_novelty@long",
    "dual_twopath_rule@long", "table_refute@long", "table_threshold", "table_threshold@long",
    "sediment", "sediment_twopath", "dual_instant", "delta_single", "gated_delta_single", "delta_wide",
    "bayes_known_exact", "bayes_known_smoothed", "oracle", "chance",
)
TWO_PATH_CONTROLS: tuple[str, ...] = ("sediment_twopath_noevid", "sediment_twopath_nomix", "sediment_twopath_nofeat")
HEADLINE_AMENDED: tuple[str, ...] = (
    "sediment_twopath", "sediment", "principal_long", "principal", "dual_twopath_rule@long", "table_refute@long",
    "dual_instant", "dual_trainable_constant", "gated_delta_single", "delta_single", "table_threshold",
    "bayes_known_smoothed", "bayes_known_exact", "oracle", "chance",
)
SYMBOLIC_REFERENCES: tuple[str, ...] = (
    "table_threshold", "table_threshold@long", "table_refute@long", "bayes_known_exact", "bayes_known_smoothed",
)
# Amendment 1.1.0, section 5 (H2) and section 8.
BAYES_DELAY_NOTE = (
    "The causal Bayesian reference has a restricted mean delay of about 9 observations. "
    "Thus the delay rule of H2 can fail for an optimal causal policy."
)
AMENDMENT_STATEMENTS: tuple[str, ...] = (
    "Pilot seeds 11 and 23 are the first two confirmatory seeds. These seeds use the same training streams in the "
    "pilot and in the confirmatory run.",
    "Reviewer development runs also trained on the training namespaces of seeds 37 and 41. Only seed 53 is new to the "
    "confirmatory run.",
    "The pilot validation episodes are the first episodes of the confirmatory validation set. They use the same "
    "split namespace and the same master seed.",
    "The 1.0.0 pilot ran on commit `58ea904`. At that time, two non-code files had changes: `README.md` and "
    "`scripts/della_run.slurm`.",
    "Learned checkpoints are selected by minimum stable NLL on the {validation_length}-event validation streams. "
    "Deterministic baselines are selected by stable accuracy (then NLL, then config id).",
    "No larger key dimension was registered. The research.md 11.1 condition for a larger key dimension (all "
    "associative methods fail with nonorthogonal keys but work with orthogonal keys) is not met.",
    "An exact Bayesian filter for the noise-free ID environment fits in about 352 bytes per stream "
    "(amendments/1.1.0-variants.md, compact filter result). This limits any claim about memory efficiency.",
)
PROPORTION_METRICS = frozenset({"accuracy", "temporary_retention", "conditional_retention", "stable_accuracy",
                                "horizon_drop", "persistence", "gate_mean", "wrong_old_value_rate", "tie_frequency",
                                "gate_low_fraction", "gate_high_fraction", "acc_mix", "recovery_accuracy"})
PAIRED_PREFIX_PRE_RE = re.compile(r"^paired_prefix/m(?P<m>\d+)/pre_divergence$")
IDLE_RE = re.compile(r"^idle_gap_summary/(?P<mode>[^/]+)/W(?P<W>\d+)/override(?P<o>[01])/G(?P<G>\d+)$")
GATE_EV_RE = re.compile(r"^gate_evidence/(?P<cls>[^/]+)/r(?P<r>\d+)/agree(?P<a>[01])$")
CURVE_RE = re.compile(r"^paired_prefix_curve/m(?P<m>\d+)/(?P<branch>[^/]+)/probe(?P<j>\d+)$")
TARGETED_CELL_RE = re.compile(r"^targeted/D(?P<D>\d+)/dc(?P<dc>\d+)$")
IDLE_CELL_RE = re.compile(r"^idle_gap/(?P<mode>[^/]+)/W(?P<W>\d+)/override(?P<o>[01])/G(?P<G>\d+)$")
TARGET_CURVE_RE = re.compile(r"^targeted_curve/D(?P<D>\d+)/dc(?P<dc>\d+)/(?P<branch>[^/]+)/probe(?P<j>\d+)$")


class ReportError(RuntimeError):
    """The input is not a complete, consistent run directory (or was modified)."""


# ---------------------------------------------------------------------------
# Loading and integrity checks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DecisionRules:
    """Predeclared decision thresholds and bootstrap settings: the frozen values of
    ``protocol.json`` when the run has one, else the code constants of the run's
    protocol version. The 1.1.0 fields (``h3_min_effect_pp``, ``equivalence_margin_pp``,
    ``h4_horizons``, ``h4_conditional_on_h1``, ``h1_practically_inconclusive``) are
    unset under protocol 1.0.0."""

    h1_threshold_pp: float = H1_THRESHOLD_PP
    h2_retention_threshold_pp: float = H2_RETENTION_THRESHOLD_PP
    h2_delay_margin: float = H2_DELAY_MARGIN
    n_boot: int = N_BOOT
    statistics_seed: int = STATISTICS_SEED
    source: str = "code"
    protocol_version: str = ORIGINAL_PROTOCOL_VERSION
    h3_min_effect_pp: float | None = None
    equivalence_margin_pp: float | None = None
    h4_horizons: tuple[int, ...] | None = None
    h4_conditional_on_h1: bool = False
    h1_practically_inconclusive: bool = False

    @classmethod
    def for_version(cls, version: str) -> DecisionRules:
        """Code constants of one protocol version."""
        if version == ORIGINAL_PROTOCOL_VERSION:
            return cls()
        return cls(protocol_version=version, h3_min_effect_pp=H3_MIN_EFFECT_PP, equivalence_margin_pp=EQUIVALENCE_MARGIN_PP,
                   h4_horizons=H4_FINAL_QUARTER_HORIZONS, h4_conditional_on_h1=True, h1_practically_inconclusive=True)

    @classmethod
    def from_protocol(cls, protocol: Mapping[str, Any]) -> DecisionRules:
        t = protocol["thresholds"]
        version = protocol["protocol_version"]
        amended: dict[str, Any] = {}
        if version != ORIGINAL_PROTOCOL_VERSION:
            amended = {
                "h3_min_effect_pp": float(t["H3"]["min_effect_pp"]),
                "equivalence_margin_pp": float(t["equivalence"]["margin_pp"]),
                "h4_horizons": tuple(int(h) for h in t["H4"]["final_quarter_ci_horizons"]),
                "h4_conditional_on_h1": t["H4"]["conditional_on"] == "H1",
                "h1_practically_inconclusive": "practically_inconclusive" in t["H1"],
            }
        return cls(
            h1_threshold_pp=float(t["H1"]["min_difference_pp"]),
            h2_retention_threshold_pp=float(t["H2"]["temporary_retention_min_pp"]),
            h2_delay_margin=float(t["H2"]["max_delay_increase_observations"]),
            n_boot=int(t["n_boot"]),
            statistics_seed=int(protocol["statistics_seed"]),
            source="protocol.json",
            protocol_version=version,
            **amended,
        )

    def thresholds(self) -> dict[str, Any]:
        """The decision thresholds in force, for ``summary.json``."""
        out: dict[str, Any] = {"H1_min_difference_pp": self.h1_threshold_pp,
                               "H2_temporary_retention_min_pp": self.h2_retention_threshold_pp,
                               "H2_max_delay_increase_observations": self.h2_delay_margin}
        if self.protocol_version != ORIGINAL_PROTOCOL_VERSION:
            out.update({"H3_min_effect_pp": self.h3_min_effect_pp, "equivalence_margin_pp": self.equivalence_margin_pp,
                        "H4_final_quarter_ci_horizons": list(self.h4_horizons or ()),
                        "H4_conditional_on_H1": self.h4_conditional_on_h1,
                        "H1_practically_inconclusive": self.h1_practically_inconclusive})
        return out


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
        if self.protocol is None:
            return DecisionRules.for_version(self.config.protocol_version)
        return DecisionRules.from_protocol(self.protocol)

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
    # Expected records (from manifest.json) of A or B that are absent; a record with
    # zero queries in its stratum is present.
    missing: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        out = {
            "endpoint": self.endpoint.name, "a": self.a.label, "b": None if self.b is None else self.b.label,
            "status": self.status, "proportion": self.endpoint.proportion,
        }
        if self.note:
            out["note"] = self.note
        if self.missing:
            out["missing_records"] = list(self.missing)
        if self.exploratory:
            out["exploratory"] = True
        if self.tag:
            out["tag"] = self.tag
        if self.result is not None:
            out.update(_brief(self.result))
        return out


@dataclass(frozen=True)
class Block:
    """One (proposed method, principal reference) pair; H1, H2 and H4 run per block.

    Protocol 1.0.0 has one block (``sediment`` against the validation-selected
    principal). Protocol 1.1.0 has the primary block (``sediment_twopath`` against the
    ``long`` principal) and two secondary blocks (``sediment`` against the ``original``
    and the ``long`` principal; amendment 1.1.0, section 5)."""

    name: str
    hypothesis: str  # name of the block's H1 decision
    proposed: str  # Analysis.refs key
    principal: str  # Analysis.refs key
    scope: str  # primary | secondary
    principal_tag: str

    @property
    def paired_key(self) -> str:
        """Key of the paired difference in descriptive rows."""
        return f"{self.proposed}_minus_{self.principal}"


ORIGINAL_BLOCKS: tuple[Block, ...] = (
    Block("main", "H1", "sediment", "principal", "primary", "validation-selected principal"),
)
AMENDED_BLOCKS: tuple[Block, ...] = (
    Block("twopath_long", "H1", "sediment_twopath", "principal_long", "primary", "principal, long selection"),
    Block("sediment_original", "H1-orig", "sediment", "principal", "secondary", "principal, original selection"),
    Block("sediment_long", "H1-sed-long", "sediment", "principal_long", "secondary", "principal, long selection"),
)


class Analysis:
    """Statistics over a checked ``RecordIndex``."""

    def __init__(self, run: RunArtifacts, idx: RecordIndex) -> None:
        self.run, self.idx = run, idx
        self.config = run.config
        self.ev = run.config.evaluation
        self.seeds = tuple(run.config.training.seeds)
        self.rules = run.rules
        self.amended = run.config.protocol_version != ORIGINAL_PROTOCOL_VERSION
        self.blocks = AMENDED_BLOCKS if self.amended else ORIGINAL_BLOCKS
        self.headline = HEADLINE_AMENDED if self.amended else HEADLINE
        self.refs = self._refs()
        self.natural_ids = self._natural_ids()
        self.plan = build_eval_plan(self.config, selected_config_ids(run.selection), include_ood=True, include_diagnostics=True)
        self.plan_keys = {u.key for u in self.plan}
        self._plan_detail = {u.key: u.detail for u in self.plan}
        self._suite_sections = {(sec["kind"], sec["split"], sec["environment"]): sec for sec in run.manifest["sections"]
                                if sec["kind"] != "natural"}
        self._single_cache: dict[tuple[MethodRef, Endpoint], Comparison] = {}

    @property
    def primary_block(self) -> Block:
        return self.blocks[0]

    # -- methods -------------------------------------------------------------
    def _ref_from_entry(self, entry: Mapping[str, Any]) -> MethodRef:
        m = entry["method_id"]
        learned = MODEL_ROSTER[m].learned or MODEL_ROSTER[m].eval_only
        return MethodRef(m, entry["config_id"], self.seeds if learned else (None,))

    def _refs(self) -> dict[str, MethodRef]:
        tr = self.config.training
        refs: dict[str, MethodRef] = {m: MethodRef(m, learned_config_id(m, tr), self.seeds) for m in roster_for(self.config).learned}
        refs.update({m: MethodRef(m, make_config_id(m), self.seeds) for m in EVAL_INTERVENTIONS})
        for m in ("delta_single", "delta_wide", "bayes_known_exact", "bayes_known_smoothed", "oracle", "chance"):
            refs[m] = MethodRef(m, m, (None,))
        sel = selection_pool(self.run.selection, "original")
        refs["principal"] = self._ref_from_entry(sel["principal"])
        ranking = sel.get("principal_ranking", [])
        for fam in PRINCIPAL_BASELINE_FAMILIES:
            if fam in GRIDS:
                best = next((e for e in ranking if e["method_id"] == fam), None)
                if best is not None:
                    refs[fam] = self._ref_from_entry(best)
        if sel.get("table_threshold"):
            refs["table_threshold"] = self._ref_from_entry(sel["table_threshold"])
        if self.amended:
            long = selection_pool(self.run.selection, "long")
            refs["principal_long"] = self._ref_from_entry(long["principal"])
            roster = roster_for(self.config)
            for fam in roster.principal_families:
                best = next((e for e in long["principal_ranking"] if e["method_id"] == fam), None)
                if best is not None and fam in roster.grids:
                    refs[fam + LONG_SUFFIX] = self._ref_from_entry(best)
            for fam in LONG_REPORTED_FAMILIES:
                if long.get(fam):
                    refs[fam + LONG_SUFFIX] = self._ref_from_entry(long[fam])
        return refs

    def ref_tags(self) -> dict[str, str]:
        """Selection roles of each selected configuration (protocol 1.1.0), by config id."""
        tags: dict[str, list[str]] = defaultdict(list)
        for key, ref in self.refs.items():
            if key == "principal":
                tag = "principal, original"
            elif key == "principal_long":
                tag = "principal, long"
            elif key.endswith(LONG_SUFFIX):
                tag = f"{key[:-len(LONG_SUFFIX)]} best, long"
            elif key in GRIDS:
                tag = f"{key} best, original"
            else:
                continue
            tags[ref.config_id].append(tag)
        return {cid: "; ".join(t) for cid, t in tags.items()}

    def _natural_ids(self) -> dict[tuple[str, str], tuple[str, ...]]:
        out = {}
        for sec in self.run.manifest["sections"]:
            if sec["kind"] == "natural":
                out[(sec["split"], sec["environment"])] = tuple(e["episode_id"] for e in sec["episodes"])
        return out

    def unit(self, ref: MethodRef, ep: Endpoint) -> UnitKey:
        return (ep.suite, ep.split, ep.environment, ref.method_id, ref.config_id)

    # -- completeness ----------------------------------------------------------
    def expected_episodes(self, ep: Endpoint) -> dict[str, tuple[str, ...]]:
        """Episode ids that must have a record, per stratum, from ``manifest.json``.

        Natural endpoints use the section episodes. Targeted cells use the temporary
        branch for ``temporary_retention`` and the permanent branch for
        ``adaptation_delay``. Idle-gap cells use the multi-probe stream of every case of
        the cell."""
        if ep.suite == "natural":
            return {s: tuple(ep.episode_ids or ()) for s in ep.strata}
        sec = self._suite_sections.get((ep.suite, ep.split, ep.environment))
        if sec is None:
            raise ReportError(f"manifest.json has no {ep.suite} section for ({ep.split}, {ep.environment})")
        out: dict[str, tuple[str, ...]] = {}
        for stratum in ep.strata:
            if ep.suite == "targeted":
                m = TARGETED_CELL_RE.match(stratum)
                branch = {"temporary_retention": "temporary", "adaptation_delay": "permanent"}.get(ep.metric)
                if m is None or branch is None:
                    raise ReportError(f"no expected-record rule for targeted {stratum}/{ep.metric}")
                out[stratum] = tuple(c["streams"][branch]["episode_id"] for c in sec["episodes"]
                                     if (c["burst_length"], c["distractor_count"]) == (int(m["D"]), int(m["dc"])))
            elif ep.suite == "idle_gap":
                m = IDLE_CELL_RE.match(stratum)
                if m is None:
                    raise ReportError(f"no expected-record rule for idle-gap {stratum}")
                out[stratum] = tuple(
                    idle_gap_episode_id(ep.split, ep.environment, c["episode_index"], sorted(int(g[1:]) for g in c["streams"]))
                    for c in sec["episodes"]
                    if (c["key_mode"], c["write_count"], c["pre_gap_override"]) == (m["mode"], int(m["W"]), m["o"] == "1")
                )
            else:
                raise ReportError(f"no expected-record rule for suite {ep.suite!r}")
        return out

    def _writes(self, ref: MethodRef, ep: Endpoint, seed: int | None) -> bool:
        """Whether the planned unit of ``(ref, seed)`` writes per-episode records of
        ``ep``: detail units write every metric; other natural units write accuracy and
        NLL only; other suite units write pooled aggregates only."""
        detail = self._plan_detail.get(unit_key(ep.suite, ep.split, ep.environment, ref.config_id, seed))
        if detail is None:
            return False
        return detail or (ep.suite == "natural" and ep.metric in CORE_QUERY_METRICS)

    def missing_records(self, ref: MethodRef, ep: Endpoint) -> list[dict[str, Any]]:
        """Expected (seed, stratum, episode) records of ``ref`` that are absent. A record
        is expected for every manifest episode of the endpoint and every seed whose
        planned evaluation unit writes the endpoint (``_writes``)."""
        out = []
        unit = self.unit(ref, ep)
        seeds = [s for s in ref.seeds if self._writes(ref, ep, s)]
        for stratum, ids in self.expected_episodes(ep).items():
            present = self.idx.cells(unit, stratum, ep.metric, ep.horizon)
            for seed in seeds:
                for e in ids:
                    if (seed, e) not in present:
                        out.append({"method_id": ref.method_id, "config_id": ref.config_id, "seed": seed, "stratum": stratum,
                                    "metric": ep.metric, "horizon": ep.horizon, "episode_id": e})
        return out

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
        lost = tuple(m for r in (a, b) if r is not None for m in self.missing_records(r, ep))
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
        out.missing = lost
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


def _not_ok_verdict(hypothesis: str, comps: Sequence[Comparison], *, reason_text: str | None = None, **extra: Any) -> dict[str, Any]:
    """``incomplete`` decision when a comparison was not executed or not applicable."""
    reason = reason_text if reason_text is not None else "; ".join(c.note for c in comps if c.note)
    out: dict[str, Any] = {"hypothesis": hypothesis, "status": INCOMPLETE, "reason": reason, **extra}
    lost = [m for c in comps for m in c.missing]
    if lost:
        out["missing_records"] = lost
    return out


def _h1_verdict(an: Analysis, c: Comparison, hypothesis: str) -> dict[str, Any]:
    if c.status != "ok":
        return _not_ok_verdict(hypothesis, [c], threshold_pp=an.rules.h1_threshold_pp)
    return evaluate_h1(c.result, expected_seeds=an.seeds, missing_records=c.missing, threshold_pp=an.rules.h1_threshold_pp,
                       hypothesis=hypothesis, practically_inconclusive=an.rules.h1_practically_inconclusive)


def _rule_row(an: Analysis, c: Comparison) -> dict[str, Any]:
    """H1-rule (amendment 1.1.0, section 5): the difference and its 95% CI, no threshold."""
    hypothesis = f"H1-rule/{c.b.method_id}"
    if c.status != "ok":
        return _not_ok_verdict(hypothesis, [c]) | {"comparison": c}
    return describe_difference(c.result, expected_seeds=an.seeds, missing_records=c.missing, hypothesis=hypothesis) | {"comparison": c}


def _h1_baselines(an: Analysis, proposed: MethodRef) -> list[tuple[MethodRef, str]]:
    """``(reference, tag)`` of every H1 baseline, once per configuration."""
    if not an.amended:
        return [(an.refs[m], "") for m in H1_BASELINES if m in an.refs]
    tags = an.ref_tags()
    out, seen = [], {proposed.config_id}
    for key in H1_BASELINES_AMENDED:
        ref = an.refs.get(key)
        if ref is None or ref.config_id in seen:
            continue
        seen.add(ref.config_id)
        out.append((ref, tags.get(ref.config_id, "")))
    return out


def analyze_h1(an: Analysis, block: Block) -> dict[str, Any]:
    ep = an.primary()
    sed, principal = an.refs[block.proposed], an.refs[block.principal]
    main = an.compare(sed, principal, ep)
    main.tag = block.principal_tag
    verdict = _h1_verdict(an, main, block.hypothesis)
    baselines = []
    for ref, tag in _h1_baselines(an, sed):
        c = an.compare(sed, ref, ep)
        c.tag = tag
        baselines.append(c)
    hind_cmp = _hindsight_comparison(an, sed, ep, PRINCIPAL_BASELINE_FAMILIES, "best in hindsight, exploratory",
                                     "best-in-hindsight principal configuration, chosen on the evaluation split")
    stronger = {}
    for key in SYMBOLIC_REFERENCES:
        ref = an.refs.get(key)
        c = None if ref is None else next((c for c in baselines if c.b == ref), None)
        if c is not None and c.status == "ok":
            stronger[key] = {"reference_stronger": c.result.estimate is not None and c.result.estimate < 0,
                             "ci_excludes_zero": c.result.ci_high is not None and (c.result.ci_high < 0 or c.result.ci_low > 0)}
    full_stream = an.compare(sed, principal, an.primary(stratum="all_stable"))
    simple = [c for c in baselines if c.status == "ok" and c.b.family != "reference" and c.result.mean_b is not None]
    best = max(simple, key=lambda c: (c.result.mean_b, c.b.label), default=None)
    competitor = None if best is None else {"config_id": best.b.label, "primary_accuracy": best.result.mean_b,
                                            "sediment_minus_competitor": best.result.estimate}
    out = {
        "verdict": verdict, "primary": main, "baselines": baselines, "best_in_hindsight": hind_cmp,
        "symbolic_references": stronger, "full_stream": full_stream, "most_competitive_alternative": competitor,
    }
    if an.amended:
        if competitor is not None:
            competitor["proposed_minus_competitor"] = competitor.pop("sediment_minus_competitor")
        if block.scope == "primary":
            out["rule_rows"] = [_rule_row(an, an.compare(sed, an.refs[k], ep))
                                for k in ("dual_twopath_rule@long", "table_refute@long") if k in an.refs]
            out["best_in_hindsight_rule"] = _hindsight_comparison(
                an, sed, ep, ("dual_twopath_rule",), "dual_twopath_rule best in hindsight, exploratory",
                "best-in-hindsight dual_twopath_rule configuration, chosen on the evaluation split")
            out["equivalence"] = _equivalence_verdict(an, main)
    return out


def _equivalence_verdict(an: Analysis, c: Comparison) -> dict[str, Any]:
    margin = an.rules.equivalence_margin_pp
    if c.status != "ok":
        return _not_ok_verdict("equivalence", [c], margin_pp=margin)
    return evaluate_equivalence(c.result, expected_seeds=an.seeds, missing_records=c.missing, margin_pp=margin)


def _hindsight_comparison(an: Analysis, proposed: MethodRef, ep: Endpoint, families: Sequence[str], tag: str,
                          note: str) -> Comparison | None:
    """``proposed`` against the best configuration of ``families`` on the evaluation
    split itself (exploratory; never a decision)."""
    hindsight = _best_in_hindsight(an, ep, families)
    if hindsight is None:
        return None
    c = Comparison(**{**an.compare(proposed, hindsight, ep).__dict__})
    c.exploratory, c.tag, c.note = True, tag, note
    return c


def _best_in_hindsight(an: Analysis, ep: Endpoint, families: Sequence[str]) -> MethodRef | None:
    best: tuple[float, str] | None = None
    best_ref = None
    for unit in an.idx.units():
        suite, split, env, m, cid = unit
        if (suite, split, env) != (ep.suite, ep.split, ep.environment) or m not in families:
            continue
        ref = MethodRef(m, cid, an.seeds if MODEL_ROSTER[m].learned else (None,))
        c = an.single(ref, ep)
        if c.status != "ok" or c.result.estimate is None:
            continue
        key = (c.result.estimate, cid)
        if best is None or key[0] > best[0] or (key[0] == best[0] and cid < best[1]):
            best, best_ref = key, ref
    return best_ref


def analyze_h2(an: Analysis, block: Block) -> dict[str, Any]:
    sed, principal = an.refs[block.proposed], an.refs[block.principal]
    ret_ep = an.suite_endpoint("h2_temporary_retention", "targeted", _targeted_strata(H2_BURSTS), "temporary_retention")
    delay_ep = an.suite_endpoint("restricted_mean_delay", "targeted", _targeted_strata(H2_BURSTS + (OUT_OF_RANGE_BURST,)), "adaptation_delay")
    d16_ep = an.suite_endpoint("temporary_retention_D16", "targeted", _targeted_strata((OUT_OF_RANGE_BURST,)), "temporary_retention")
    ret = an.compare(sed, principal, ret_ep, stratified=True)
    delay = an.compare(sed, principal, delay_ep)
    if ret.status == "ok" and delay.status == "ok":
        verdict = evaluate_h2(ret.result, delay.result, expected_seeds=an.seeds, missing_records=ret.missing + delay.missing,
                              retention_threshold_pp=an.rules.h2_retention_threshold_pp, delay_margin=an.rules.h2_delay_margin)
    else:
        verdict = _not_ok_verdict("H2", [ret, delay])
    keys = ("dual_instant", "table_threshold", "bayes_known_smoothed")
    if an.amended:
        keys = ("dual_instant", "table_threshold", "dual_twopath_rule@long", "table_refute@long", "bayes_known_smoothed")
    others = []
    for m in keys:
        if m in an.refs and an.refs[m] not in (sed, principal):
            others += [an.compare(sed, an.refs[m], ret_ep, stratified=True), an.compare(sed, an.refs[m], delay_ep)]
    d16 = [an.compare(sed, principal, d16_ep, stratified=True)]
    tradeoff = _tradeoff_points(an)
    if an.amended:
        bayes = next((p for p in tradeoff if p["method_id"] == "bayes_known_smoothed"), None)
        verdict["note"] = BAYES_DELAY_NOTE
        verdict["bayes_known_smoothed_restricted_mean_delay"] = None if bayes is None else bayes["restricted_mean_delay"]
    return {"verdict": verdict, "retention": ret, "delay": delay, "d16": d16, "others": others,
            "tradeoff": tradeoff, "by_burst": _retention_by_burst(an), "adaptation_curves": _adaptation_curves(an)}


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
    for key in an.headline:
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
    keys = ("sediment", "principal", "dual_instant", "table_threshold", "bayes_known_smoothed")
    if an.amended:
        keys = ("sediment_twopath", "principal_long", *keys)
    for key in keys:
        ref = an.refs.get(key)
        if ref is None or ref.label in out:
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


def _h3_verdict(an: Analysis, c: Comparison, hypothesis: str) -> dict[str, Any]:
    if c.status != "ok":
        return _not_ok_verdict(hypothesis, [c])
    return evaluate_h3(c.result, expected_seeds=an.seeds, missing_records=c.missing, min_effect_pp=an.rules.h3_min_effect_pp,
                       hypothesis=hypothesis)


def analyze_h3(an: Analysis) -> dict[str, Any]:
    """Protocol 1.0.0: ``sediment - dual_instant``. Protocol 1.1.0: H3 is
    ``sediment_twopath - sediment_twopath_noevid``, H3-mix ``sediment_twopath -
    sediment_twopath_nomix``, and H3-orig the reported ``sediment - dual_instant`` row,
    each with the minimum-effect rule."""
    ep = an.primary()
    sed = an.refs["sediment"]
    controls = [an.compare(sed, an.refs[m], ep) for m in H3_CONTROLS if m in an.refs]
    out: dict[str, Any] = {"mean_gate": _mean_gate_gap(an), "gate_classes": _gate_classes(an, "sediment")}
    if not an.amended:
        return {"verdict": _h3_verdict(an, controls[0], "H3"), "controls": controls, **out}
    twopath = an.refs["sediment_twopath"]
    path_controls = [an.compare(twopath, an.refs[m], ep) for m in TWO_PATH_CONTROLS]
    by_control = {c.b.method_id: c for c in path_controls}
    return {
        "verdict": _h3_verdict(an, by_control["sediment_twopath_noevid"], "H3"),
        "verdict_mix": _h3_verdict(an, by_control["sediment_twopath_nomix"], "H3-mix"),
        "verdict_orig": _h3_verdict(an, controls[0], "H3-orig"),
        "controls": path_controls + controls,
        **out,
        "gate_classes_twopath": _gate_classes(an, "sediment_twopath"),
        "mix": _mix_diagnostics(an),
    }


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


def _gate_classes(an: Analysis, key: str) -> dict[str, float | None]:
    return _class_means(an, an.refs[key], "gate_mean")


def _class_means(an: Analysis, ref: MethodRef, metric: str) -> dict[str, float | None]:
    """Pooled ``metric`` (gate or source mix) per post-hoc transition class on the ID
    test streams at the maximum horizon."""
    unit = ("natural", an.ev.split, an.config.environment, ref.method_id, ref.config_id)
    out = {}
    for cls in GATE_CLASSES:
        rows = [(n, d) for (_, _), (n, d, _) in an.idx.cells(unit, f"gate_class/{cls}", metric, an.max_horizon).items()
                if n is not None and d > 0]
        out[cls] = sum(n for n, _ in rows) / sum(d for _, d in rows) if rows else None
    return out


def _mix_diagnostics(an: Analysis) -> dict[str, Any]:
    """Mean source mix ``a`` of each two-path method on the ID test streams at the
    maximum horizon: all observations (pooled and per seed) and per transition class."""
    out = {}
    for m in TWO_PATH_METHODS:
        ref = an.refs.get(m) or an.refs.get(m + LONG_SUFFIX)
        if ref is None:
            continue
        unit = ("natural", an.ev.split, an.config.environment, ref.method_id, ref.config_id)
        cells = an.idx.cells(unit, "observe/all", "mix_mean", an.max_horizon)
        if not cells:
            continue
        per_seed = {}
        for seed in ref.seeds:
            rows = [(n, d) for (s, _), (n, d, _) in cells.items() if s == seed and n is not None and d > 0]
            per_seed[str(seed)] = sum(n for n, _ in rows) / sum(d for _, d in rows) if rows else None
        rows = [(n, d) for (n, d, _) in cells.values() if n is not None and d > 0]
        out[ref.label] = {"mean_mix": sum(n for n, _ in rows) / sum(d for _, d in rows) if rows else None,
                          "per_seed": per_seed, "by_class": _class_means(an, ref, "mix_mean")}
    return out


def analyze_h4(an: Analysis, block: Block, h1: Mapping[str, Any]) -> dict[str, Any]:
    """Protocol 1.0.0: research.md 9. Protocol 1.1.0: a positive 95% CI in the final
    quarter at every ``rules.h4_horizons`` horizon (the largest is the maximum horizon),
    positive Q2..Q4 differences at the maximum horizon, and ``supported`` only if the
    block's H1 is supported."""
    sed, principal = an.refs[block.proposed], an.refs[block.principal]
    final_q = h1["primary"]
    quarters = {f"Q{q}": an.compare(sed, principal, an.primary(stratum=f"Q{q}_stable")) for q in (1, 2, 3, 4)}
    drop_ep = an.primary(metric="horizon_drop", stratum="horizon_drop")
    drop = an.compare(sed, principal, drop_ep)
    drop_single = {k: an.single(an.refs[k], drop_ep) for k in (block.proposed, block.principal) if k in an.refs}
    horizons = {str(h): an.compare(sed, principal, an.primary(horizon=h)) for h in an.ev.horizons}
    idle = _idle_gap(an, block)
    later = {k: c.result for k, c in quarters.items() if k != "Q1" and c.status == "ok"}
    descriptive = dict(
        horizon_drop={"sediment_minus_principal" if not an.amended else block.paired_key: drop.result} if drop.status == "ok" else None,
        idle_gap={"largest_gap": {k: v.to_dict() for k, v in idle["largest_gap"].items()}},
    )
    used = [final_q, *(c for k, c in quarters.items() if k != "Q1")]
    if not an.amended:
        if final_q.status == "ok" and len(later) == 3:
            verdict = evaluate_h4(final_q.result, later, expected_seeds=an.seeds,
                                  missing_records=[m for c in used for m in c.missing], **descriptive)
        else:
            verdict = _not_ok_verdict("H4", [], reason_text="terminal or later stream windows not executed")
    else:
        required = an.rules.h4_horizons or ()
        absent = [h for h in required if h not in an.ev.horizons]
        others = {str(h): horizons[str(h)] for h in required if h != an.max_horizon and h not in absent}
        h1_status = h1["verdict"]["status"] if an.rules.h4_conditional_on_h1 else None
        if absent or not required or max(required) != an.max_horizon:
            verdict = _not_ok_verdict("H4", [], reason_text=f"the configuration does not evaluate the H4 horizons {list(required)} "
                                                             f"(horizons {list(an.ev.horizons)})")
        elif final_q.status == "ok" and len(later) == 3 and all(c.status == "ok" for c in others.values()):
            verdict = evaluate_h4(
                final_q.result, later, expected_seeds=an.seeds,
                missing_records=[m for c in (*used, *others.values()) for m in c.missing],
                other_final_quarters={k: c.result for k, c in others.items()}, h1_status=h1_status, **descriptive,
            )
        else:
            verdict = _not_ok_verdict("H4", [*used, *others.values()])
    return {"verdict": verdict, "quarters": quarters, "horizon_drop": drop, "horizon_drop_single": drop_single,
            "horizons": horizons, "idle_gap": idle}


def _idle_gap(an: Analysis, block: Block) -> dict[str, Any]:
    """Pooled idle-gap accuracy and conditional retention by key mode, override and
    gap (pooled over write counts), and a per-episode comparison of the block's methods
    at the largest gap."""
    table: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    layout: dict[str, set[tuple[str, int]]] = defaultdict(set)  # mode -> {(override, G)}
    write_counts: dict[str, set[int]] = defaultdict(set)
    for key in an.headline:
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
    sed, principal = an.refs[block.proposed], an.refs[block.principal]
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


def analyze_strata(an: Analysis, block: Block) -> dict[str, Any]:
    """Descriptive tables of research.md 8.2 to 8.4 for the headline methods.

    Natural rows use the ID test streams at the maximum horizon: conditional strata,
    calibration on the primary window, gate saturation and write mass, slow-state
    checkpoints. Each natural row has the episode macro mean of every method and the
    paired difference of the block (proposed method minus its principal baseline).
    Paired-prefix and recovery rows use the diagnostic suites (point estimates).
    """
    h = an.max_horizon
    split, env = an.ev.split, an.config.environment
    refs = {an.refs[k].label: an.refs[k] for k in an.headline if k in an.refs}
    sed, principal = an.refs[block.proposed], an.refs[block.principal]
    paired_key = "sediment_minus_principal" if not an.amended else block.paired_key

    def rows(endpoints: Iterable[tuple[str, Endpoint]], *, paired: bool = True) -> list[dict[str, Any]]:
        out = []
        for name, ep in endpoints:
            means = {lab: an.point(ref, ep) for lab, ref in refs.items()}
            if all(v is None for v in means.values()):
                continue
            row: dict[str, Any] = {"name": name, "metric": ep.metric, "proportion": ep.proportion, "means": means}
            if paired:
                row[paired_key] = an.compare(sed, principal, ep)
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
    out = {"horizon": h, "methods": list(refs), "strata": strata, "calibration": calibration, "gates": gates,
           "slow_state": slow_state, "paired_prefix": paired_prefix, "recovery_accuracy": recovery}
    if an.amended:
        out["paired_key"] = paired_key
    return out


def analyze_shifts(an: Analysis) -> dict[str, Any]:
    """OOD environments and the orthogonal-key diagnostic, each reported separately."""
    out = {}
    conditions = [(f"ood/{e}", f"{an.ev.ood_split_prefix}_{e}", e, an.ev.ood_horizons) for e in an.ev.ood_environments]
    if an.ev.orthogonal_environment is not None:
        conditions.append(("id_orthogonal", an.ev.diagnostic_split, an.ev.orthogonal_environment, an.ev.orthogonal_horizons))
    block = an.primary_block
    sed = an.refs[block.proposed]
    keys: tuple[str, ...] = ("principal", "dual_instant", "table_threshold", "bayes_known_smoothed")
    if an.amended:
        keys = tuple(dict.fromkeys((block.principal, "principal", "sediment", "dual_instant", "dual_twopath_rule@long",
                                    "table_refute@long", "table_threshold", "bayes_known_smoothed")))
    for name, split, env, horizons in conditions:
        if not horizons:
            continue
        ep = an.natural_endpoint(name, split, env, "final_quarter_stable", "accuracy", max(horizons))
        means = {}
        for key in an.headline:
            ref = an.refs.get(key)
            if ref is not None:
                c = an.single(ref, ep)
                means[ref.label] = c
        comps = [an.compare(sed, an.refs[k], ep) for k in keys if k in an.refs and an.refs[k] != sed]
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
    plan, plan_keys = an.plan, an.plan_keys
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
    for m in roster_for(an.config).learned:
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
    first = tuple(b.proposed for b in an.blocks)
    for key in tuple(dict.fromkeys(first)) + tuple(k for k in an.refs if k not in first):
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
    if an.amended:
        return _role_amended(an, key, ref)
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


def _role_amended(an: Analysis, key: str, ref: MethodRef) -> str:
    """Every role of a configuration under protocol 1.1.0 (it can hold several)."""
    selected = an.ref_tags().get(ref.config_id)
    fixed = {"sediment_twopath": "proposed method (1.1.0)", "sediment": "original proposed method (1.0.0)",
             "dual_instant": "H3-orig control", "sediment_twopath_noevid": "H3 ablation",
             "sediment_twopath_nomix": "H3-mix ablation", "sediment_twopath_nofeat": "ablation",
             "sediment_no_slow_features": "ablation", "sediment_reset_trace": "ablation",
             "sediment_shuffle_evidence": "evaluation-only intervention", "sediment_mean_write_matched": "write-matched control",
             "oracle": "ceiling (private targets)", "chance": "floor"}
    roles = [r for r in (fixed.get(ref.method_id), None if selected is None else f"selected: {selected}") if r]
    return "; ".join(roles) or "baseline"


# ---------------------------------------------------------------------------
# Protocol 1.1.0: selection, training trend, completeness
# ---------------------------------------------------------------------------


def _validation_scores(an: Analysis) -> dict[tuple[str, str], dict[str, Any]]:
    """``(config_id, split) -> {accuracy, nll, source}`` from the sealed selection
    rankings (seed-averaged learned candidates included) and ``baselines/tuning.json``."""
    out: dict[tuple[str, str], dict[str, Any]] = {}
    for name in ("original", "long"):
        pool = selection_pool(an.run.selection, name)
        for key, entries in pool.items():
            if key.endswith("_ranking"):
                for e in entries:
                    out.setdefault((e["config_id"], pool["split"]), {"accuracy": e["stable_accuracy_macro"],
                                                                      "nll": e["stable_nll_macro"], "source": "selection.json"})
    for c in (an.run.tuning or {}).get("candidates", []):
        out.setdefault((c["config_id"], c["split"]), {"accuracy": c["stable_accuracy_macro"], "nll": c["stable_nll_macro"],
                                                      "source": "baselines/tuning.json"})
    return out


def _never_changed(an: Analysis) -> dict[str, Any]:
    """Share of stable queries on keys that never changed permanently, from the private
    labels of the regenerated validation streams (verified against manifest.json)."""
    try:
        sets = validation_sets(an.config, an.run.manifest)
    except ManifestError as exc:
        return {"source": None, "reason": f"the regenerated validation streams do not match manifest.json ({exc})"}
    out: dict[str, Any] = {"source": "private labels of the regenerated validation streams (public and target hashes match "
                                     "manifest.json)"}
    for split, episodes, window in sets:
        out[split] = {**never_changed_share(episodes, window), "episodes": len(episodes),
                      "window": "whole stream" if window is None else list(window)}
    return out


def analyze_selection(an: Analysis) -> dict[str, Any]:
    """Winners of the ``original`` and ``long`` selections with their 512-event
    validation, long-validation and primary scores (amendment 1.1.0, sections 4 and 8)."""
    scores = _validation_scores(an)
    ep = an.primary()
    winners = []
    for name in ("original", "long"):
        pool = selection_pool(an.run.selection, name)
        for role in ("principal", *LONG_REPORTED_FAMILIES):
            entry = pool.get(role)
            if not entry:
                continue
            ref = an._ref_from_entry(entry)
            c = an.single(ref, ep)
            winners.append({
                "selection": name, "role": role, "method_id": ref.method_id, "config_id": ref.config_id,
                "validation": scores.get((ref.config_id, VALIDATION_SPLIT)),
                "validation_long": scores.get((ref.config_id, VALIDATION_LONG_SPLIT)),
                "primary_accuracy": c.result.estimate if c.status == "ok" else None,
            })
    families = []
    for fam in roster_for(an.config).principal_families:
        orig, long = an.refs.get(fam), an.refs.get(fam + LONG_SUFFIX)
        if fam not in GRIDS:
            orig = long = an.refs.get(fam)
        families.append({"family": fam, "original": None if orig is None else orig.config_id,
                         "long": None if long is None else long.config_id})
    return {"winners": winners, "family_winners": families, "never_changed": _never_changed(an),
            "rules": {"original": an.run.selection["rule"], "table": an.run.selection.get("table_rule")}}


def analyze_training(an: Analysis) -> list[dict[str, Any]]:
    """Validation stable NLL at the last two checkpoint evaluations of every learned
    method and seed: does it still fall at the last checkpoint (amendment 1.1.0, 8)?"""
    rows = []
    for m in roster_for(an.config).learned:
        cid = learned_config_id(m, an.config.training)
        for seed in an.seeds:
            path = model_dir(an.run.run_dir, m, cid, seed) / VALIDATION_METRICS
            if not path.exists():
                rows.append({"method_id": m, "seed": seed, "status": "not_executed"})
                continue
            evals = sorted(read_jsonl(path), key=lambda r: r["step"])
            best = min(evals, key=lambda r: (r["stable_nll_macro"], r["step"]))
            last = evals[-1]
            prev = evals[-2] if len(evals) > 1 else None
            rows.append({
                "method_id": m, "seed": seed, "status": "ok", "evaluations": len(evals), "last_step": last["step"],
                "last_nll": last["stable_nll_macro"], "previous_nll": None if prev is None else prev["stable_nll_macro"],
                "best_step": best["step"], "best_nll": best["stable_nll_macro"],
                "still_falling": None if prev is None else last["stable_nll_macro"] < prev["stable_nll_macro"],
            })
    return rows


def completeness(hypotheses: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Absent expected records of every decision, grouped by (config, seed, stratum,
    metric, horizon) with the episode ids."""
    out = {}
    for name, v in hypotheses.items():
        groups: dict[tuple[Any, ...], list[str]] = defaultdict(list)
        for m in v.get("missing_records", []):
            groups[(m["method_id"], m["config_id"], m["seed"], m["stratum"], m["metric"], m["horizon"])].append(m["episode_id"])
        out[name] = {
            "status": v["status"],
            "missing_seeds": list(v.get("missing_seeds", [])),
            "missing_records": [{"method_id": k[0], "config_id": k[1], "seed": k[2], "stratum": k[3], "metric": k[4],
                                 "horizon": k[5], "episodes": sorted(set(eps))} for k, eps in groups.items()],
        }
    return out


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
    keys = ["sediment", "principal", "dual_instant", "delta_single", "table_threshold", "bayes_known_smoothed", "chance"]
    if an.amended:
        keys = ["sediment_twopath", "principal_long", *keys]
    keys = list(dict.fromkeys(an.refs[k].label for k in keys if k in an.refs))
    by_label = {ref.label: ref for ref in an.refs.values()}
    colors = _colors(keys)
    data: dict[str, dict[str, list]] = {}
    for ax, metric, ylabel in ((axes[0], "accuracy", "stable accuracy (final quarter)"), (axes[1], "nll", "stable NLL (final quarter)")):
        plotted = False
        for k in keys:
            ref = by_label[k]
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
        headline = {an.refs[k].config_id for k in an.headline if k in an.refs}
        proposed = {"sediment": "#d62728", "sediment_twopath": "#9467bd"}
        for p in pts:
            if p["restricted_mean_delay"] is None or p["h2_temporary_retention"] is None:
                continue
            hl = p["config_id"] in headline
            ax.scatter(p["restricted_mean_delay"], 100 * p["h2_temporary_retention"], s=30 if hl else 12,
                       color=proposed.get(p["method_id"], "#1f77b4" if hl else "#bbbbbb"), zorder=3 if hl else 2)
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


def _gate_by_evidence(an: Analysis, ref: MethodRef) -> dict[str, dict[int, list[float]]]:
    unit = ("natural", an.ev.split, an.config.environment, ref.method_id, ref.config_id)
    by_agree: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0]))
    for stratum, metric in an.idx.keys(unit):
        m = GATE_EV_RE.match(stratum)
        if m and metric == "gate_mean":
            for (_, _), (n, d, _) in an.idx.cells(unit, stratum, metric).items():
                if n is not None:
                    acc = by_agree["agree" if m["a"] == "1" else "disagree"][int(m["r"])]
                    acc[0] += n
                    acc[1] += d
    return by_agree


def fig5_gate_mechanism(an: Analysis, h3: Mapping[str, Any]):
    """Protocol 1.0.0 shows ``sediment``; 1.1.0 shows ``sediment`` and
    ``sediment_twopath`` (labels and the data keys carry the method)."""
    fig, axes = _new_figure(3)
    methods = [("sediment", h3["gate_classes"])]
    if an.amended:
        methods.append(("sediment_twopath", h3["gate_classes_twopath"]))
    ax = axes[0]
    data: dict[str, Any] = {}
    plotted = False
    for key, _ in methods:
        by_agree = _gate_by_evidence(an, an.refs[key])
        for name, rows in sorted(by_agree.items()):
            rs = sorted(r for r in rows if rows[r][1] > 0)
            label = f"observed value {name}s with F" if not an.amended else f"{key}: value {name}s with F"
            ax.plot(rs, [rows[r][0] / rows[r][1] for r in rs], marker="o", label=label)
            data[name if not an.amended else f"{key}/{name}"] = {str(r): rows[r][0] / rows[r][1] for r in rs}
            plotted = True
    if plotted:
        ax.set_xlabel("consecutive evidence r_new")
        ax.set_ylabel("mean gate g (sediment)" if not an.amended else "mean gate g")
        ax.set_title("Gate vs evidence", fontsize=10)
        ax.grid(alpha=0.3)
        _legend(ax)
    else:
        _not_executed(ax, "Gate vs evidence", "no sediment gate diagnostics")
    ax = axes[1]
    present = [(key, {k: v for k, v in cls.items() if v is not None}) for key, cls in methods]
    present = [(key, cls) for key, cls in present if cls]
    if present:
        width = 0.8 / len(present)
        names = list(dict.fromkeys(k for _, cls in present for k in cls))
        for i, (key, cls) in enumerate(present):
            xs = [j + (i - (len(present) - 1) / 2) * width for j, k in enumerate(names) if k in cls]
            ax.bar(xs if an.amended else range(len(cls)), [cls[k] for k in names if k in cls], width=width if an.amended else 0.8,
                   color=_PALETTE[i], label=key if an.amended else None)
            data["classes" if not an.amended else f"classes/{key}"] = cls
        ax.set_xticks(range(len(names)), names, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel("mean gate g")
        ax.set_title("Gate by post-hoc transition class", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        _legend(ax)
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
    keys = ("sediment", "principal", "dual_instant")
    if an.amended:
        keys = ("sediment_twopath", "principal_long", *keys)
    for key in keys:
        ref = an.refs.get(key)
        if ref is None or ref.label in out:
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
    items = [(c.b.label if not an.amended else f"{c.a.label} - {c.b.label}", _ci_err(c, 100.0)) for c in h3["controls"]]
    items = [(lab, e) for lab, e in items if e is not None]
    if not items:
        _not_executed(ax, "Ablations", "no sediment or control records on the primary endpoint")
        return fig, {}
    for i, (lab, (m, lo, hi)) in enumerate(items):
        ax.barh(i, m, xerr=[[lo], [hi]], color="#2ca02c" if m - lo > 0 else "#7f7f7f", capsize=3)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(items)), [lab for lab, _ in items], fontsize=8)
    ax.set_xlabel("sediment minus control, primary endpoint (pp), 95% CI" if not an.amended
                  else "method minus control, primary endpoint (pp), 95% CI")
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
    keys = ("sediment", "principal", "table_threshold", "bayes_known_smoothed", "delta_single")
    if an.amended:
        keys = (*keys, "sediment_twopath", "principal_long", "table_refute@long", "dual_twopath_rule@long")
    headline = {an.refs[k].config_id for k in keys if k in an.refs}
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
        proposed = {an.refs["sediment"].label: "#d62728"}
        if an.amended:
            proposed[an.refs["sediment_twopath"].label] = "#9467bd"
        for i, (lab, (m, lo, hi)) in enumerate(items):
            ax.bar(i, m, yerr=[[lo], [hi]], color=proposed.get(lab, "#1f77b4"), capsize=2)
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


def _means_table(rows: Sequence[Mapping[str, Any]], methods: Sequence[str], *, paired: bool = True,
                 paired_key: str = "sediment_minus_principal", paired_label: str = "sediment - principal") -> list[str]:
    """One row per (row name, metric): every method's macro mean (proportions in %),
    then the paired difference (``paired_key``) with its 95% CI."""
    head = ["row", "metric", *methods] + ([paired_label, "95% CI"] if paired else [])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        f = _pct if r["proportion"] else _num
        cells = [r["name"], r["metric"], *(f(r["means"].get(m)) for m in methods)]
        if paired:
            cells += list(_diff(r[paired_key]))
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


def _pp_ci(v: Mapping[str, Any]) -> str:
    est, ci = v.get("estimate_pp"), v.get("ci_pp") or [None, None]
    return "n/a" if est is None else f"{est:+.2f} pp [{_num(ci[0], 2)}, {_num(ci[1], 2)}]"


def _verdict_row_amended(name: str, scope: str, comparison: str, v: Mapping[str, Any], rule: str) -> str:
    if "temporary_retention" in v:
        t, d = v["temporary_retention"], v["restricted_mean_delay"]
        detail = f"retention {_pp_ci(t)}; delay {_num(d.get('estimate'), 3)} [{_num(d['ci'][0], 3)}, {_num(d['ci'][1], 3)}]"
    elif "final_quarter_max_horizon" in v:
        parts = [f"final quarter {k}: {_pp_ci(f)}" for k, f in v.get("other_final_quarters", {}).items()]
        parts.append(f"final quarter max: {_pp_ci(v['final_quarter_max_horizon'])}")
        parts.append("later windows " + ", ".join(f"{k} {_num(None if e is None else 100 * e, 2)} pp"
                                                   for k, e in v["later_window_estimates"].items()))
        detail = "; ".join(parts)
    elif v.get("estimate_pp") is not None:
        detail = _pp_ci(v)
    else:
        detail = v.get("reason") or "n/a"
    records, seeds = v.get("missing_record_count", 0), v.get("missing_seeds") or []
    absent = ", ".join(([f"{records} record(s)"] if records else []) + ([f"seeds {', '.join(map(str, seeds))}"] if seeds else []))
    return f"| {name} | {scope} | {comparison} | {v['status']} | {detail} | {rule} | {absent or 'none'} |"


def _render_verdicts_amended(hypotheses: Mapping[str, Mapping[str, Any]]) -> list[str]:
    L = ["| hypothesis | scope | comparison (A - B) | status | estimate and 95% CI | rule | absent |",
         "|---|---|---|---|---|---|---|"]
    for name, h in hypotheses.items():
        L.append(_verdict_row_amended(name, h["scope"], h["comparison"], h, h["rule"]))
    return L


def _missing_lines(comp: Mapping[str, Any], limit: int = 8) -> list[str]:
    lines = []
    for name, v in comp.items():
        for g in v["missing_records"]:
            eps = g["episodes"]
            shown = ", ".join(f"`{e}`" for e in eps[:limit]) + (f" and {len(eps) - limit} more" if len(eps) > limit else "")
            horizon = "" if g["horizon"] is None else f" at horizon {g['horizon']}"
            lines.append(f"- {name}: `{g['config_id']}` seed {g['seed']}, `{g['stratum']}`/{g['metric']}{horizon}: "
                         f"{len(eps)} episode(s) absent ({shown}).")
    return lines


def _render_selection(an: Analysis, sel: Mapping[str, Any]) -> list[str]:
    short, long = an.ev.validation_length, an.ev.validation_long_length
    L = ["## Selection", ""]
    L.append(f"Two sealed selections (amendment 1.1.0, section 4). `original` ranks the 1.0.0 principal families and grids on "
             f"the {short}-event `validation` streams (whole stream). `long` ranks every principal family on the final quarter "
             f"of the {long}-event `validation_long` streams. Both use the rule: maximum stable accuracy, then minimum stable "
             "NLL, then config id. Tables rank by accuracy, then config id.")
    L.append("")
    L.append(f"| selection | role | config | validation ({short} events) accuracy (%) | validation NLL | "
             f"validation_long ({long} events, final quarter) accuracy (%) | validation_long NLL | primary accuracy (%) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for w in sel["winners"]:
        v, lv = w["validation"] or {}, w["validation_long"] or {}
        L.append(f"| {w['selection']} | {w['role']} | {w['config_id']} | {_pct(v.get('accuracy'))} | {_num(v.get('nll'))} | "
                 f"{_pct(lv.get('accuracy'))} | {_num(lv.get('nll'))} | {_pct(w['primary_accuracy'])} |")
    L.append("")
    L.append("Validation scores come from the rankings in `selection.json` (learned candidates: mean over seeds) and from "
             "`baselines/tuning.json` (deterministic grids). The primary score is the macro mean on the evaluation split "
             "(exploratory, not used for selection). n/a: no score for that split.")
    L.append("")
    L.append("| principal family | best on `validation` (original) | best on `validation_long` (long) |")
    L.append("|---|---|---|")
    for f in sel["family_winners"]:
        L.append(f"| {f['family']} | {f['original'] or 'not in the pool'} | {f['long'] or 'not in the pool'} |")
    L.append("")
    nc = sel["never_changed"]
    if nc["source"] is None:
        L.append(f"Share of stable queries on keys that never changed permanently: not available ({nc['reason']}).")
    else:
        for split, label in ((VALIDATION_SPLIT, f"{short}-event `validation` streams, whole stream"),
                             (VALIDATION_LONG_SPLIT, f"{long}-event `validation_long` streams, final quarter")):
            v = nc[split]
            L.append(f"- {label}: {v['numerator']} of {v['denominator']} stable queries ({_pct(v['value'])}%) are on a key "
                     "with no permanent change before the query.")
        L.append(f"- Source: {nc['source']}.")
    L.append("")
    return L


def _render_amendment(an: Analysis, s: Mapping[str, Any]) -> list[str]:
    am = s["amendment"]
    L = ["## Amendment 1.1.0 statements", ""]
    frozen = am["frozen_sha256"]
    L.append(f"Sources: `{am['path']}` (the registered amendment; "
             + (f"SHA-256 `{frozen}` frozen in protocol.json" if frozen else "no frozen protocol in this run")
             + f") and `{am['variants_path']}` (every development variant and both reviewer ledgers).")
    L.append("")
    ev = an.ev
    for line in am["statements"]:
        L.append(f"- {line}")
    gate = am.get("development_gate")
    if gate is not None:
        h1, mix = gate["h1"], gate["h3_mix"]
        seeds = "; ".join(f"seed {k} {_num(v, 2)} pp" for k, v in h1["per_seed_pp"].items())
        L.append(f"- Development gate (amendment section 7; values recomputed by `freeze` from the records of pilot "
                 f"`{gate['pilot_run_id']}` and frozen in protocol.json): `{h1['proposed']}` minus `{h1['comparator']}` "
                 f"{_signed_pp(h1)} ({seeds}); `{mix['proposed']}` minus `{mix['comparator']}` {_signed_pp(mix)}. "
                 f"Result: the gate {'passes' if gate['passed'] else 'does not pass'}; designation `{gate['designation']}`.")
    nc = s["selection"]["details"]["never_changed"]
    if nc["source"] is not None:
        v = nc[VALIDATION_SPLIT]
        L.append(f"- On the {ev.validation_length}-event validation streams, {_pct(v['value'])}% of stable queries are on keys "
                 f"that never changed permanently. The Selection section shows each {ev.validation_length}-event selection "
                 f"result next to its {ev.validation_long_length}-event result.")
    orth = am["orthogonal"]
    if orth is None:
        L.append("- Orthogonal-key result: not executed in this configuration. `amendments/1.1.0-variants.md` lists the "
                 "development result.")
    else:
        L.append(f"- Orthogonal-key result (`{orth['environment']}`, horizon {orth['horizon']}, final-quarter stable accuracy):")
        for lab, val in orth["means"].items():
            L.append(f"  - `{lab}`: {_pct(val)}%")
    L.append("")
    L.append("Validation stable NLL of the learned methods at the last two checkpoint evaluations:")
    L.append("")
    L.append("| method | seed | evaluations | last step | last NLL | previous NLL | best step | still falls at the last checkpoint |")
    L.append("|---|---|---|---|---|---|---|---|")
    for t in am["training_nll"]:
        if t["status"] != "ok":
            L.append(f"| {t['method_id']} | {t['seed']} | not executed | n/a | n/a | n/a | n/a | n/a |")
            continue
        falls = {True: "yes", False: "no", None: "n/a (one evaluation)"}[t["still_falling"]]
        L.append(f"| {t['method_id']} | {t['seed']} | {t['evaluations']} | {t['last_step']} | {_num(t['last_nll'], 4)} | "
                 f"{_num(t['previous_nll'], 4)} | {t['best_step']} | {falls} |")
    known = [t for t in am["training_nll"] if t.get("still_falling") is not None]
    L.append("")
    L.append(f"Validation NLL still falls at the last checkpoint for {sum(t['still_falling'] for t in known)} of {len(known)} "
             "learned (method, seed) units with at least two evaluations.")
    L.append("")
    return L


def _signed_pp(v: Mapping[str, Any]) -> str:
    ci = v["ci_pp"]
    return f"{v['estimate_pp']:+.2f} pp, 95% CI [{_num(ci[0], 2)}, {_num(ci[1], 2)}]"


def _designation_text(gate: Mapping[str, Any]) -> str:
    """The proposed method designated by the frozen development gate (amendment 1.1.0, 7)."""
    if gate["designation"] == "sediment_twopath":
        return (f"Development gate (amendment section 7): passed on pilot `{gate['pilot_run_id']}`. `sediment_twopath` is the "
                "proposed method of this run.")
    return (f"Development gate (amendment section 7): not passed on pilot `{gate['pilot_run_id']}`. `sediment_twopath` is not "
            "supported by the pilot. H1-orig, H1-sed-long and the original arms answer the research question; a robust null "
            "result is a valid answer (research.md 11.1).")


def _headline_text(hypotheses: Mapping[str, Mapping[str, Any]]) -> str:
    """Amendment 1.1.0, section 5: the headline conclusion reads H1 and H1-rule together."""
    out = ("Headline conclusion: read H1 and H1-rule together (amendment section 5). An H1 result does not show that "
           "learning is better than the hand-designed two-path rule unless the H1-rule interval also excludes zero.")
    rule = hypotheses.get("H1-rule/dual_twopath_rule")
    h1 = hypotheses.get("H1")
    if rule is None or h1 is None:
        return out
    lo, hi = rule.get("ci_pp") or [None, None]
    if rule["status"] != "descriptive" or lo is None:
        where = f"is {rule['status'].replace('_', ' ')}"
    elif lo > 0:
        where = "is above zero"
    elif hi < 0:
        where = "is below zero"
    else:
        where = "includes zero"
    return out + f" In this run, H1 is `{h1['status']}` and the H1-rule interval against `dual_twopath_rule` {where}."


def _render_mix(mix: Mapping[str, Any]) -> list[str]:
    L = ["### Two-path mix diagnostics", ""]
    if not mix:
        return L + ["Not executed: no source-mix records.", ""]
    L.append("Mean source mix `a` on the ID test streams at the maximum horizon (`a = 0`: write the observed value; `a = 1`: "
             "write the previous fast read). Classes use private transition labels after inference.")
    L.append("")
    classes = list(GATE_CLASSES)
    L.append("| method | all observations | per seed | " + " | ".join(classes) + " |")
    L.append("|---|---|---|" + "---|" * len(classes))
    for lab, m in mix.items():
        seeds = "deterministic" if list(m["per_seed"]) == ["None"] else ", ".join(f"{k}: {_num(v, 4)}" for k, v in m["per_seed"].items())
        L.append(f"| {lab} | {_num(m['mean_mix'], 4)} | {seeds} | " + " | ".join(_num(m["by_class"][c], 4) for c in classes) + " |")
    L.append("")
    return L


def render_markdown(an: Analysis, s: Mapping[str, Any], figs: Mapping[str, str]) -> str:
    run, cfg = an.run, an.config
    blocks = s["_blocks"]
    primary = blocks[an.primary_block.name]
    h1, h2, h4 = primary["h1"], primary["h2"], primary["h4"]
    h3 = s["_h3"]
    cov, leaks, shifts = s["coverage"], s["leak_checks"], s["_shifts"]
    sel = selection_pool(run.selection, "original")["principal"]
    prop = an.refs[an.primary_block.proposed].label
    principal = an.refs[an.primary_block.principal].label
    L: list[str] = []
    add = L.append
    add(f"# sediment report: {cfg.name}")
    add("")
    add("## Question and protocol")
    add("")
    add(f"> {RESEARCH_QUESTION}")
    add("")
    add(f"- Protocol version: `{cfg.protocol_version}`; schema version `{SCHEMA_VERSION}`.")
    if an.amended:
        add(f"- Protocol amendment: `{cfg.amendment}`; development variants: `{s['amendment']['variants_path']}`.")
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
    if not an.amended:
        add(f"- Validation-selected principal baseline: `{sel['config_id']}` (rule: {run.selection['rule']}).")
    else:
        add(f"- Proposed method: `{prop}`. Principal baselines: `{principal}` (long selection, the H1 comparator) and "
            f"`{sel['config_id']}` (original selection). Rule: {run.selection['rule']}.")
    gate = s.get("development_gate")
    if gate is not None:
        add(f"- {_designation_text(gate)}")
    add(f"- Evaluation units: {cov['units_completed']} of {cov['units_planned']} complete.")
    if cov["override_cap_used"]:
        add("- The run used `--override-cap`: the projected cost exceeded the budget cap.")
    add("")
    add("## Hypotheses and verdicts")
    add("")
    for k, text in HYPOTHESES.items():
        add(f"- {k}: {text}")
    add("")
    if not an.amended:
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
    else:
        add(f"Protocol {cfg.protocol_version} (amendment section 5): H1 compares `{prop}` with the long-selected principal "
            f"`{principal}`. H1 is the single primary hypothesis test. All other rows are secondary and exploratory.")
        add("")
        L += _render_verdicts_amended(s["hypotheses"])
        add("")
        add("A hypothesis is incomplete if an expected record of its endpoint is absent (section Completeness). "
            "H4 can be supported only if H1 is supported; otherwise its status is `not_evaluated_h1_not_supported` and its "
            "numbers are still reported.")
        add("")
        add(f"Status legend: `supported`: the rule holds. `not_supported`: the rule does not hold. `practically_inconclusive`: the "
            f"95% CI is above 0, but the estimate is less than the minimum effect (H1 rows: {rules.h1_threshold_pp} pp; H3 rows: "
            f"{rules.h3_min_effect_pp} pp). `descriptive`: a difference with its 95% CI and no decision threshold (H1-rule rows). "
            "`incomplete`: an expected record is absent. `not_evaluated_h1_not_supported`: H4 is not evaluated because H1 is not "
            "supported. `practically_equivalent` and `not_shown_equivalent`: result of the equivalence margin rule.")
        add("")
        add(_headline_text(s["hypotheses"]))
        add("")
    add("An effect below the threshold is practically inconclusive. An interval that includes zero does not show equivalence.")
    if not run.confirmatory:
        add("These intervals are exploratory: few seeds give limited evidence about seed variability.")
    add("")
    missing_lines = _missing_lines(s["completeness"])
    if an.amended or missing_lines:
        add("## Completeness")
        add("")
        add("Every decision needs every expected (method, config, seed, episode) record of its endpoint. The expected episodes "
            "come from manifest.json. A record with zero queries in its stratum is present.")
        add("")
        L += missing_lines or ["- All expected records are present."]
        add("")
    if an.amended:
        L += _render_selection(an, s["selection"]["details"])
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
    for block in an.blocks:
        b = blocks[block.name]["h1"]
        if an.amended:
            add(f"### {block.hypothesis} ({block.scope}): `{an.refs[block.proposed].label}` against `{an.refs[block.principal].label}` "
                f"({block.principal_tag})")
            add("")
            if block.scope == "primary" and gate is not None and gate["designation"] != "sediment_twopath":
                add(f"{_designation_text(gate)}")
                add("")
        L += _render_h1_block(an, b, an.refs[block.proposed].label)
        if "rule_rows" in b:
            add("")
            add("H1-rule (secondary, descriptive): the proposed method against the long-selected structure-aware rules. These "
                "rows give the difference and its 95% CI; no decision threshold applies. The last row compares with the "
                "best-in-hindsight `dual_twopath_rule` configuration on the evaluation split (exploratory).")
            add("")
            L += _comparison_table([*(r["comparison"] for r in b["rule_rows"]), b["best_in_hindsight_rule"]])
        if "equivalence" in b:
            eq = b["equivalence"]
            add("")
            add(f"- Equivalence with `{an.refs[block.principal].label}`: {eq['status']} (95% CI {_pp_ci(eq)}; margin "
                f"+/-{eq['margin_pp']} pp).")
        add("")
    add("## H2: stability and plasticity (targeted suite)")
    add("")
    for block in an.blocks:
        b = blocks[block.name]["h2"]
        if an.amended:
            add(f"### {block.scope.capitalize()}: `{an.refs[block.proposed].label}` against `{an.refs[block.principal].label}`")
            add("")
        L += _comparison_table([b["retention"], b["delay"], *b["d16"], *b["others"]])
        add("")
        if an.amended:
            add(f"- Status: {b['verdict']['status']}.")
            add("")
    add("Temporary retention uses the 12-cell rule (D in {1, 2, 4, 8} by distractor count in {0, 8, 32}; unweighted "
        "mean of cell means; episodes resampled within cells). D = 16 is reported separately. The delay is the restricted "
        "mean over a 16-observation window (censored cases count as 16), pooled over all permanent branches.")
    if an.amended:
        bayes = h2["verdict"].get("bayes_known_smoothed_restricted_mean_delay")
        add(f"{BAYES_DELAY_NOTE} Measured restricted mean delay of `bayes_known_smoothed` in this run: {_num(bayes)}.")
    add("")
    add("| config | H2 retention (%) | restricted mean delay | censoring fraction |")
    add("|---|---|---|---|")
    for p in h2["tradeoff"]:
        add(f"| {p['config_id']} | {_pct(p['h2_temporary_retention'])} | {_num(p['restricted_mean_delay'])} | "
            f"{_num(p['censoring_fraction'])} |")
    add("")
    add("## H3: evidence mechanism")
    add("")
    if an.amended:
        add(f"H3: `{prop}` minus `sediment_twopath_noevid`. H3-mix: `{prop}` minus `sediment_twopath_nomix`. H3-orig: `sediment` "
            f"minus `dual_instant`. Each needs a 95% CI above 0 and an estimate of at least {rules.h3_min_effect_pp} pp; a positive "
            "CI with a smaller estimate is practically inconclusive.")
        add("")
        for key in ("verdict", "verdict_mix", "verdict_orig"):
            v = h3[key]
            add(f"- {v['hypothesis']}: {v['status']} ({_pp_ci(v) if v.get('estimate_pp') is not None else v.get('reason', 'n/a')}).")
        add("")
    L += _comparison_table(h3["controls"])
    add("")
    mg = h3["mean_gate"]
    add(f"- Test minus validation mean gate of the frozen sediment checkpoint: {_num(mg['mean_gap'], 4)} "
        f"(per seed: {mg['per_seed']}).")
    add("- If only the shuffle intervention reduces accuracy, the mechanism evidence is insufficient (research.md 9).")
    add("")
    if an.amended:
        L += _render_mix(h3["mix"])
    add("## H4: horizon extrapolation")
    add("")
    for block in an.blocks:
        b = blocks[block.name]["h4"]
        if an.amended:
            add(f"### {block.scope.capitalize()}: `{an.refs[block.proposed].label}` against `{an.refs[block.principal].label}`")
            add("")
            add(f"- Status: {b['verdict']['status']}" + (f" ({b['verdict']['reason']})" if b["verdict"].get("reason") else "") + ".")
            add("")
        L += _comparison_table([*b["quarters"].values(), b["horizon_drop"], *b["horizons"].values()])
        add("")
        for k, c in b["horizon_drop_single"].items():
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
    for block in an.blocks:
        for k, v in blocks[block.name]["h4"]["idle_gap"]["largest_gap_comparisons"].items():
            add(f"- Largest gap, {k}: {an.refs[block.proposed].label} minus `{v['label_b']}` = {_num(v['estimate_pp'], 2)} pp "
                f"[{_num(v['ci_pp'][0], 2)}, {_num(v['ci_pp'][1], 2)}].")
    add("")
    st = s["_strata"]
    methods = st["methods"]
    paired = {"paired_key": st.get("paired_key", "sediment_minus_principal"),
              "paired_label": "sediment - principal" if not an.amended else f"{prop} - {principal}"}
    add("## Conditional strata, calibration and state diagnostics")
    add("")
    add(f"ID test streams at horizon {st['horizon']}: episode macro means (proportions in %), and the paired difference "
        f"{prop} minus `{principal}`. Strata overlap by design (research.md 8.2). These rows are descriptive.")
    add("")
    add("### Conditional strata (research.md 8.2)")
    add("")
    L += _means_table(st["strata"], methods, **paired) if st["strata"] else ["Not executed: no conditional stratum records."]
    add("")
    add("### Calibration on the primary window (research.md 8.4)")
    add("")
    add("ECE uses 10 equal-width confidence bins per episode. Probability metrics are not applicable to methods without "
        "probabilistic outputs (n/a).")
    add("")
    L += _means_table(st["calibration"], methods, **paired) if st["calibration"] else ["Not executed."]
    add("")
    add("### Gate saturation and write mass (research.md 8.3)")
    add("")
    L += _means_table(st["gates"], methods, **paired) if st["gates"] else ["Not executed: no gate records."]
    add("")
    add("### Slow-state norm and read residuals (research.md 8.3)")
    add("")
    L += _means_table(st["slow_state"], methods, **paired) if st["slow_state"] else ["Not executed: no slow-state checkpoints."]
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
    if an.amended:
        L += _render_amendment(an, s)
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


def _render_h1_block(an: Analysis, h1: Mapping[str, Any], prop: str) -> list[str]:
    L = _comparison_table([h1["primary"], *h1["baselines"], h1["best_in_hindsight"], h1["full_stream"]])
    L.append("")
    for m, v in h1["symbolic_references"].items():
        L.append(f"- `{m}` is {'stronger' if v['reference_stronger'] else 'not stronger'} than {prop} on the primary endpoint "
                 f"({'CI excludes 0' if v['ci_excludes_zero'] else 'CI includes 0'}).")
    comp = h1["most_competitive_alternative"]
    if comp is not None:
        diff = comp["sediment_minus_competitor"] if "sediment_minus_competitor" in comp else comp["proposed_minus_competitor"]
        L.append(f"- Most competitive non-reference alternative: `{comp['config_id']}` with primary accuracy "
                 f"{_pct(comp['primary_accuracy'])}% ({prop} minus it: {_num(None if diff is None else 100 * diff, 2)} pp).")
    if h1["primary"].status == "ok":
        L.append(f"- Per-seed {prop} primary accuracy: {_clean(h1['primary'].result.per_seed_a)}.")
    return L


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
            out.append(f"`{c.b.label}` beats {c.a.label} on the primary endpoint (CI below 0).")
        elif c.result.estimate < 0:
            out.append(f"`{c.b.label}` has a higher primary point estimate than {c.a.label} (CI includes 0).")
    for w in s["leak_checks"]["warnings"]:
        out.append(f"Leak-check warning: {w}.")
    labels = dict.fromkeys(an.refs[b.proposed].label for b in an.blocks)
    for label in labels:
        for p in s["_h2"]["tradeoff"]:
            if p["config_id"] == label and p["censoring_fraction"]:
                out.append(f"{label} adaptation delay is censored in {100 * p['censoring_fraction']:.1f}% of permanent cases.")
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
    if isinstance(obj, Block):
        return {"name": obj.name, "hypothesis": obj.hypothesis, "proposed": obj.proposed, "principal": obj.principal,
                "scope": obj.scope}
    if isinstance(obj, Mapping):
        return {str(k): _strip(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_strip(v) for v in obj]
    return obj


def _without_records(v: Mapping[str, Any]) -> dict[str, Any]:
    """A decision for summary.json: the absent records are listed once, grouped, under
    ``completeness``; the decision keeps their count."""
    out = {k: val for k, val in v.items() if k != "missing_records"}
    if v.get("missing_records"):
        out["missing_record_count"] = len(v["missing_records"])
    return out


def _amended_hypotheses(an: Analysis, blocks: Mapping[str, Mapping[str, Any]], h3: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """Every decision of protocol 1.1.0 (amendment section 5) with its statement, scope,
    comparison, rule and decision-rule source. Values keep ``missing_records``."""
    r = an.rules
    h1_rule = (f"A - B >= {r.h1_threshold_pp} pp and the 95% CI above 0; a CI above 0 with a smaller estimate is practically "
               "inconclusive")
    h3_rule = f"95% CI above 0 and estimate >= {r.h3_min_effect_pp} pp; a smaller positive estimate is practically inconclusive"
    rows: dict[str, dict[str, Any]] = {}

    def add(name: str, statement: str, scope: str, comparison: str, rule: str, verdict: Mapping[str, Any]) -> None:
        decision = {k: v for k, v in verdict.items() if k != "comparison"}
        rows[name] = {"statement": statement, "scope": scope, **decision, "comparison": comparison, "rule": rule,
                      "decision_rule_source": r.source}

    def pair(a: str, b: str) -> str:
        return f"{an.refs[a].label} - {an.refs[b].label}"

    for block in an.blocks:
        add(block.hypothesis, HYPOTHESES["H1"], block.scope, pair(block.proposed, block.principal), h1_rule,
            blocks[block.name]["h1"]["verdict"])
    pb = an.primary_block
    for row in blocks[pb.name]["h1"]["rule_rows"]:
        c = row["comparison"]
        add(row["hypothesis"], f"{c.a.label} compared with the structure-aware hand rule `{c.b.label}` (descriptive).",
            "secondary", f"{c.a.label} - {c.b.label}", "descriptive: estimate and 95% CI, no decision threshold", row)
    add("H2", HYPOTHESES["H2"], "secondary", pair(pb.proposed, pb.principal),
        f"temporary retention >= {r.h2_retention_threshold_pp} pp and restricted mean delay at most +{r.h2_delay_margin} "
        "observation", blocks[pb.name]["h2"]["verdict"])
    add("H3", HYPOTHESES["H3"], "secondary", pair("sediment_twopath", "sediment_twopath_noevid"), h3_rule, h3["verdict"])
    add("H3-mix", "The deferred-write path (source mix a) of sediment_twopath improves the primary endpoint.", "secondary",
        pair("sediment_twopath", "sediment_twopath_nomix"), h3_rule, h3["verdict_mix"])
    add("H3-orig", HYPOTHESES["H3"], "secondary", pair("sediment", "dual_instant"), h3_rule, h3["verdict_orig"])
    add("H4", HYPOTHESES["H4"], "secondary", pair(pb.proposed, pb.principal),
        f"95% CI above 0 in the final quarter at {list(r.h4_horizons or ())} events and Q2, Q3, Q4 differences above 0 at the "
        "maximum horizon; supported only if H1 is supported", blocks[pb.name]["h4"]["verdict"])
    add("equivalence", "The proposed method and the long-selected principal baseline are practically equivalent on the "
        "primary endpoint.", "secondary", pair(pb.proposed, pb.principal),
        f"95% CI of the difference inside [-{r.equivalence_margin_pp}, +{r.equivalence_margin_pp}] pp",
        blocks[pb.name]["h1"]["equivalence"])
    return rows


def build_report(input_dir: str | Path, out_dir: str | Path) -> dict[str, Any]:
    """Aggregate one run directory; write ``report.md``, ``summary.json`` and figures."""
    run = load_run(input_dir)
    idx = build_index(run)
    an = Analysis(run, idx)
    coverage = analyze_coverage(an)
    blocks: dict[str, dict[str, Any]] = {}
    for block in an.blocks:
        b1 = analyze_h1(an, block)
        blocks[block.name] = {"block": block, "h1": b1, "h2": analyze_h2(an, block), "h4": analyze_h4(an, block, b1)}
    pb = blocks[an.primary_block.name]
    h1, h2, h4 = pb["h1"], pb["h2"], pb["h4"]
    h3 = analyze_h3(an)
    shifts = analyze_shifts(an)
    strata = analyze_strata(an, an.primary_block)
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

    if an.amended:
        decisions = _amended_hypotheses(an, blocks, h3)
        for block in an.blocks[1:]:
            for key in ("h2", "h4"):
                decisions[f"{block.name}/{key.upper()}"] = blocks[block.name][key]["verdict"]
        hypotheses = {k: _without_records(v) for k, v in decisions.items() if "/" not in k or k.startswith("H1-rule/")}
    else:
        decisions = {"H1": h1["verdict"], "H2": h2["verdict"], "H3": h3["verdict"], "H4": h4["verdict"]}
        hypotheses = {
            "H1": {"statement": HYPOTHESES["H1"], "scope": "primary", **_without_records(h1["verdict"])},
            "H2": {"statement": HYPOTHESES["H2"], "scope": "secondary", **_without_records(h2["verdict"])},
            "H3": {"statement": HYPOTHESES["H3"], "scope": "secondary", **_without_records(h3["verdict"])},
            "H4": {"statement": HYPOTHESES["H4"], "scope": "secondary", **_without_records(h4["verdict"])},
        }
    h1_keys = ("primary", "baselines", "best_in_hindsight", "full_stream", "symbolic_references", "most_competitive_alternative")
    h3_keys = ("controls", "mean_gate", "gate_classes")

    def h4_comparisons(b: Mapping[str, Any]) -> dict[str, Any]:
        return {"quarters": b["quarters"], "horizon_drop": b["horizon_drop"], "horizon_drop_single": b["horizon_drop_single"],
                "horizons": b["horizons"], "idle_gap": {"table": b["idle_gap"]["table"],
                                                        "largest_gap": b["idle_gap"]["largest_gap_comparisons"]}}

    h2_keys = ("retention", "delay", "d16", "others", "tradeoff", "by_burst", "adaptation_curves")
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
                       "thresholds": an.rules.thresholds()},
        "selection": {k: selection_pool(run.selection, "original").get(k) for k in ("principal", "table_threshold")},
        "hypotheses": hypotheses,
        "comparisons": {
            "h1": {k: h1[k] for k in h1_keys + (("rule_rows", "best_in_hindsight_rule", "equivalence") if an.amended else ())},
            "h2": {k: h2[k] for k in h2_keys},
            "h3": {k: h3[k] for k in h3_keys + (("gate_classes_twopath", "mix") if an.amended else ())},
            "h4": h4_comparisons(h4),
            "strata": strata,
            "shifts": {name: {**{k: v for k, v in sh.items() if k != "means"},
                              "means": {lab: c for lab, c in sh["means"].items()}} for name, sh in shifts.items()},
        },
        "leak_checks": leaks,
        "methods": methods,
        "coverage": coverage,
        "completeness": completeness(decisions),
        "integrity": dict(idx.counts),
        "figures": figs,
        "figure_data": figure_data,
    }
    if an.amended:
        summary["comparisons"]["h1"]["rule_rows"] = [_without_records(r) | {"comparison": r["comparison"]} for r in h1["rule_rows"]]
        summary["comparisons"]["h1"]["equivalence"] = _without_records(h1["equivalence"])
        summary["selection"] = {
            "original": {k: selection_pool(run.selection, "original").get(k) for k in ("principal", "table_threshold")},
            "long": {k: selection_pool(run.selection, "long").get(k) for k in ("principal", *LONG_REPORTED_FAMILIES)},
            "details": analyze_selection(an),
        }
        summary["blocks"] = {
            name: {"block": b["block"], "proposed": an.refs[b["block"].proposed].label,
                   "principal": an.refs[b["block"].principal].label,
                   "H1": _without_records(b["h1"]["verdict"]), "H2": _without_records(b["h2"]["verdict"]),
                   "H4": _without_records(b["h4"]["verdict"]),
                   **({} if b["block"].scope == "primary" else {"comparisons": {
                       "h1": {k: b["h1"][k] for k in h1_keys}, "h2": {k: b["h2"][k] for k in h2_keys[:4]},
                       "h4": h4_comparisons(b["h4"])}})}
            for name, b in blocks.items()
        }
        orth = shifts.get("id_orthogonal")
        gate = None if run.protocol is None else run.protocol.get("development_gate")
        summary["development_gate"] = gate
        summary["amendment"] = {
            "path": an.config.amendment,
            "variants_path": an.config.amendment.removesuffix(".md") + "-variants.md",
            "frozen_sha256": None if run.protocol is None else run.protocol["amendment"]["sha256"],
            "statements": [t.format(validation_length=an.ev.validation_length) for t in AMENDMENT_STATEMENTS],
            "development_gate": gate,
            "training_nll": analyze_training(an),
            "orthogonal": None if orth is None else {
                "environment": orth["environment"], "horizon": orth["horizon"],
                "means": {lab: c.result.estimate if c.status == "ok" else None for lab, c in orth["means"].items()}},
        }
    ctx = {**summary, "_h1": h1, "_h2": h2, "_h3": h3, "_h4": h4, "_shifts": shifts, "_strata": strata, "_blocks": blocks}
    summary["failure_cases"] = ctx["failure_cases"] = _failure_cases(an, ctx)
    write_bytes_atomic(out / REPORT_FILE, render_markdown(an, ctx, figs).encode("utf-8"))
    write_json_atomic(out / SUMMARY_FILE, _clean(_strip(summary)))
    logger.info("report written to %s", out)
    return _clean(_strip(summary))


# Amendment 1.1.0, section 7: designations of the development gate.
GATE_PASS_DESIGNATION = "sediment_twopath"
GATE_FAIL_DESIGNATION = "original_arms"


def _gate_matrices(an: Analysis, a: MethodRef, b: MethodRef, ep: Endpoint) -> tuple[EpisodeMatrix, EpisodeMatrix]:
    """The per-(seed, episode) matrices behind ``an.compare(a, b, ep)`` (natural endpoint)."""
    ma, _ = _matrix(an.gather(a, ep)[0], a.seeds, ep.episode_ids, a.label)
    mb, _ = _matrix(an.gather(b, ep)[0], b.seeds, ep.episode_ids, b.label)
    return ma, mb


def _gate_comparison(an: Analysis, a: MethodRef, b: MethodRef, ep: Endpoint, name: str) -> Comparison:
    c = an.compare(a, b, ep)
    if c.status != "ok":
        raise ReportError(f"development gate: {name} ({a.label} - {b.label}) is {c.status} ({c.note})")
    check = describe_difference(c.result, expected_seeds=an.seeds, missing_records=c.missing, hypothesis=name)
    if check["status"] == INCOMPLETE:
        raise ReportError(f"development gate: {name} ({a.label} - {b.label}) is incomplete (missing seeds "
                          f"{check['missing_seeds']}, {len(c.missing)} expected record(s) absent)")
    return c


def development_gate_checks(h1_estimate_pp: float, h1_per_seed_pp: Mapping[str, float], h3_mix_ci_low_pp: float,
                            threshold_pp: float) -> dict[str, bool]:
    """The three conditions of the development gate (amendment 1.1.0, section 7)."""
    return {
        "h1_seed_mean_at_least_threshold": h1_estimate_pp >= threshold_pp,
        "h1_every_seed_above_zero": bool(h1_per_seed_pp) and all(v > 0 for v in h1_per_seed_pp.values()),
        "h3_mix_ci_above_zero": h3_mix_ci_low_pp > 0,
    }


def development_gate(pilot_dir: str | Path) -> dict[str, Any]:
    """Recompute the development gate of amendment 1.1.0, section 7, from the raw
    records of a protocol 1.1.0 pilot run (the report's integrity checks, endpoints and
    bootstrap settings).

    The gate passes if, on the pilot primary endpoint, ``sediment_twopath`` minus the
    long-selected principal is at least ``H1_THRESHOLD_PP`` in the seed mean and above 0
    for every seed, and ``sediment_twopath`` minus ``sediment_twopath_nomix`` has a 95%
    CI above 0. Raises ``ReportError`` if the run fails an integrity check, is not a
    protocol 1.1.0 run, or a gate comparison is incomplete."""
    run = load_run(pilot_dir)
    if run.config.protocol_version == ORIGINAL_PROTOCOL_VERSION:
        raise ReportError(f"{pilot_dir}: the development gate needs a protocol 1.1.0 pilot, not {ORIGINAL_PROTOCOL_VERSION}")
    an = Analysis(run, build_index(run))
    ep = an.primary()
    twopath, principal, nomix = an.refs["sediment_twopath"], an.refs["principal_long"], an.refs["sediment_twopath_nomix"]
    h1 = _gate_comparison(an, twopath, principal, ep, "H1")
    mix = _gate_comparison(an, twopath, nomix, ep, "H3-mix")
    per_seed = per_seed_differences(*_gate_matrices(an, twopath, principal, ep))
    if any(v is None for v in per_seed.values()):
        raise ReportError(f"development gate: a seed has no valid episode ({per_seed})")
    per_seed_pp = {k: 100.0 * v for k, v in per_seed.items()}
    threshold = an.rules.h1_threshold_pp
    checks = development_gate_checks(h1.result.estimate_pp, per_seed_pp, mix.result.ci_pp[0], threshold)
    passed = all(checks.values())

    def summary(c: Comparison) -> dict[str, Any]:
        return {"proposed": c.a.label, "comparator": c.b.label, "estimate_pp": c.result.estimate_pp,
                "ci_pp": list(c.result.ci_pp)}

    return _clean({
        "rule": (f"sediment_twopath minus principal (long) >= {threshold} pp in the seed mean and above 0 for every seed; "
                 "sediment_twopath minus sediment_twopath_nomix with a 95% CI above 0 (amendment 1.1.0, section 7)"),
        "pilot_run_id": run.run_id,
        "pilot_protocol_version": run.config.protocol_version,
        "pilot_config_hash": run.config.config_hash(),
        "pilot_manifest_sha256": run.manifest["manifest_sha256"],
        "pilot_selection_sha256": run.selection["selection_sha256"],
        "endpoint": f"final-quarter stable accuracy at horizon {an.max_horizon} on {an.ev.split!r}",
        "seeds": list(an.seeds),
        "n_boot": an.rules.n_boot,
        "statistics_seed": an.rules.statistics_seed,
        "threshold_pp": threshold,
        "h1": {**summary(h1), "per_seed_pp": per_seed_pp},
        "h3_mix": summary(mix),
        "checks": checks,
        "passed": passed,
        "designation": GATE_PASS_DESIGNATION if passed else GATE_FAIL_DESIGNATION,
    })


__all__ = ["FIGURES", "ReportError", "build_index", "build_report", "development_gate", "development_gate_checks", "load_run"]
