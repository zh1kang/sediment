"""Evaluation engine: natural streams, diagnostic suites, interventions, selection.

Natural streams are evaluated in a single pass at the maximum horizon. Shorter
horizons are exact prefix windows of the same pass (M16); ``standalone=True`` runs
each horizon separately from zero state for equivalence tests. Every model pass runs
in eval mode under ``torch.no_grad()`` and asserts an unchanged parameter checksum.
Symbolic comparators run on CPU after asserting the shared ``2K`` warm-up.

Access control (B5): evaluation of any model on ``confirm_test``, ``confirm_ood_*``
or ``diagnostic_confirm`` requires a sealed ``selection.json`` that matches a sealed
``protocol.json`` in the run directory; otherwise ``SelectionGateError`` is raised.

Interventions (``sediment_shuffle_evidence``, ``sediment_mean_write_matched``) are
always built with ``make_intervention`` from a loaded ``sediment`` checkpoint. The
shuffled-evidence intervention is evaluated on natural streams only, with every
episode of the horizon in one batch in ascending ``episode_id`` order (``B >= 2``).

Outputs: ``eval_episode_metrics.jsonl`` (window metrics per episode),
``eval_stratum_metrics.jsonl`` (conditional strata, suites, slow-state diagnostics),
``gate_summary.jsonl`` (gate statistics and leak checks), ``failures.jsonl``.
"""

from __future__ import annotations

import datetime as _dt
import traceback
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sediment import SCHEMA_VERSION
from sediment.config import EnvironmentConfig, canonical_json, sha256_hex
from sediment.data.events import (
    CollatedEpisodes,
    EpisodeData,
    EventKind,
    TransitionKind,
    collate_episodes,
)
from sediment.data.generator import public_stream_hash
from sediment.data.schedules import (
    IDLE_GAP_LENGTHS,
    IdleGapSpec,
    PairedPrefixCase,
    TargetedCase,
    idle_gap_episode,
    idle_gap_specs,
)
from sediment.io import (
    append_jsonl_atomic,
    read_json,
    write_json_atomic,
    write_json_immutable,
)
from sediment.metrics import (
    DELAY_CONFIRM_PROBES,
    DELAY_WINDOW,
    H2_BURSTS,
    H2_DISTRACTOR_COUNTS,
    OUT_OF_RANGE_BURST,
    POOLED_EPISODE_ID,
    QUERY_CURRENT,
    QUERY_METRICS,
    QUERY_STABLE,
    SLOW_STATE_CHECKPOINTS,
    EpisodeQueries,
    GateEvidenceAccumulator,
    QueryScores,
    RecordContext,
    adaptation_delay,
    aggregate_temporary_retention,
    exact_sum,
    gate_classes,
    gate_episode_records,
    horizon_drop_record,
    idle_gap_summary,
    latent_stable_at,
    mix_episode_records,
    mixture_metrics,
    natural_episode_records,
    previous_stable_values,
    restricted_mean_delay,
    score_logits,
    slow_state_records,
    temp_start_vs_permanent_gate_gap,
    temporary_retention,
)
from sediment.models import (
    GRIDS,
    LONG_REPORTED_FAMILIES,
    MODEL_ROSTER,
    ORIGINAL_GRIDS,
    ORIGINAL_PRINCIPAL_FAMILIES,
    PRINCIPAL_BASELINE_FAMILIES,
    config_id as make_config_id,
    make_intervention,
    select_view,
)
from sediment.models.baselines import ChanceReference, OracleBaseline
from sediment.models.bayes import CausalBayesianFilter
from sediment.models.memory import DualBankMemory, OnlineMemory
from sediment.rng import STATISTICS_SEED
from sediment.train import (
    VALIDATION_LONG_SPLIT,
    VALIDATION_SPLIT,
    assert_warmup,
    evaluate_validation,
    parameter_checksum,
)

PROTOCOL_FILE = "protocol.json"
SELECTION_FILE = "selection.json"
EPISODE_METRICS_FILE = "eval_episode_metrics.jsonl"
STRATUM_METRICS_FILE = "eval_stratum_metrics.jsonl"
GATE_SUMMARY_FILE = "gate_summary.jsonl"
FAILURES_FILE = "failures.jsonl"
FAILURE_CLASSES = ("implementation", "numerical", "resource", "scientific")

PROTECTED_SPLITS = frozenset({"confirm_test", "diagnostic_confirm"})
# ``v2_confirm_``: the test and targeted-suite namespaces of protocol 2.0.0.
PROTECTED_PREFIXES = ("confirm_ood_", "v2_confirm_")
SHUFFLE_METHOD = "sediment_shuffle_evidence"
MEAN_WRITE_METHOD = "sediment_mean_write_matched"
SELECTION_RULE = (
    "maximum validation stable-query episode-macro accuracy; tie-break minimum validation "
    "stable-query episode-macro NLL; then lexicographic config_id"
)
TABLE_SELECTION_RULE = "maximum validation stable-query episode-macro accuracy, then lexicographic config_id"
# The two sealed selections of amendment 1.1.0, section 4.
SELECTION_POOLS: dict[str, dict[str, Any]] = {
    "original": {
        "split": VALIDATION_SPLIT,
        "window": "whole stream",
        "principal_families": ORIGINAL_PRINCIPAL_FAMILIES,
        "grids": ORIGINAL_GRIDS,
        "reported_families": ("table_threshold",),
    },
    "long": {
        "split": VALIDATION_LONG_SPLIT,
        "window": "final quarter [3L/4, L)",
        "principal_families": PRINCIPAL_BASELINE_FAMILIES,
        "grids": GRIDS,
        "reported_families": LONG_REPORTED_FAMILIES,
    },
}
DEFAULT_MAX_CHUNK = 1024


__all__ = [
    "EvalContext",
    "EvalResult",
    "IdleGapEpisode",
    "SedimentInterventions",
    "SelectionGateError",
    "append_jsonl_atomic",
    "build_idle_gap_episodes",
    "build_sediment_interventions",
    "check_split_access",
    "compute_validation_mean_gate",
    "evaluate_idle_gap_suite",
    "evaluate_natural_episodes",
    "evaluate_paired_prefix_suite",
    "evaluate_targeted_suite",
    "load_verified_selection",
    "missing_selection_candidates",
    "rank_candidates",
    "record_failure",
    "run_online",
    "seal",
    "select_baselines_from_validation",
    "selected_config_ids",
    "selection_pool",
    "validation_candidate",
    "write_eval_result",
    "write_json_atomic",
]


class SelectionGateError(PermissionError):
    """Protected split accessed without a verified ``selection.json``."""


# ---------------------------------------------------------------------------
# Sealed JSON, protocol/selection gate, failures
# ---------------------------------------------------------------------------


def content_sha256(obj: Mapping[str, Any], hash_field: str) -> str:
    return sha256_hex(canonical_json({k: v for k, v in obj.items() if k != hash_field}))


def seal(obj: Mapping[str, Any], hash_field: str) -> dict[str, Any]:
    out = {k: v for k, v in obj.items() if k != hash_field}
    out[hash_field] = content_sha256(out, hash_field)
    return out


def verify_sealed(obj: Mapping[str, Any], hash_field: str, what: str) -> None:
    if obj.get(hash_field) != content_sha256(obj, hash_field):
        raise SelectionGateError(f"{what}: {hash_field} does not match its content")


def is_protected_split(split: str) -> bool:
    return split in PROTECTED_SPLITS or any(split.startswith(p) for p in PROTECTED_PREFIXES)


def load_verified_selection(run_dir: str | Path) -> dict[str, Any]:
    """Load ``selection.json`` and verify it against ``protocol.json`` (both sealed)."""
    run_dir = Path(run_dir)
    protocol_path, selection_path = run_dir / PROTOCOL_FILE, run_dir / SELECTION_FILE
    if not protocol_path.exists() or not selection_path.exists():
        raise SelectionGateError(f"{run_dir}: protected split access needs {PROTOCOL_FILE} and {SELECTION_FILE}")
    protocol = read_json(protocol_path)
    selection = read_json(selection_path)
    verify_sealed(protocol, "protocol_sha256", str(protocol_path))
    verify_sealed(selection, "selection_sha256", str(selection_path))
    if selection.get("protocol_sha256") != protocol["protocol_sha256"]:
        raise SelectionGateError(f"{selection_path}: not produced under {protocol_path}")
    return selection


def check_split_access(split: str, run_dir: str | Path) -> None:
    if is_protected_split(split):
        load_verified_selection(run_dir)


def record_failure(
    run_dir: str | Path,
    *,
    run_id: str,
    failure_class: str,
    method_id: str | None,
    config_id: str | None,
    seed: int | None,
    stage: str,
    exc: BaseException,
) -> dict[str, Any]:
    """Append one structured failure to ``failures.jsonl``. A failed run is never a
    zero-scoring run; it is recorded here and excluded from aggregation."""
    if failure_class not in FAILURE_CLASSES:
        raise ValueError(f"failure_class must be one of {FAILURE_CLASSES}")
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "failure_class": failure_class,
        "method_id": method_id,
        "config_id": config_id,
        "seed": seed,
        "stage": stage,
        "exception_type": type(exc).__name__,
        "message": str(exc),
        "traceback_tail": "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-5:]),
    }
    append_jsonl_atomic(Path(run_dir) / FAILURES_FILE, [record])
    return record


# ---------------------------------------------------------------------------
# Context and online runner
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EvalContext:
    run_id: str
    run_dir: Path
    split: str
    environment: str
    device: torch.device = torch.device("cpu")

    def records(self, method_id: str, config_id: str, seed: int | None) -> RecordContext:
        return RecordContext(self.run_id, method_id, config_id, seed, self.split, self.environment)


EvalModel = OnlineMemory | OracleBaseline | ChanceReference


@dataclass
class OnlineOutput:
    """Query-row logits per stream (event order, float64) and optional diagnostics."""

    query_logits: list[np.ndarray] | None  # None for the analytical chance reference
    gate: np.ndarray | None = None  # [B, T]
    mix: np.ndarray | None = None  # [B, T] (two-path memories)
    r_new: np.ndarray | None = None
    m_f: np.ndarray | None = None
    observe: np.ndarray | None = None
    zero_support: np.ndarray | None = None  # [B, T] (Bayesian filters)
    banks: dict[int, np.ndarray] = field(default_factory=dict)  # checkpoint -> [B, V, d]
    parameter_checksum: str | None = None


def _check_model(model: EvalModel, method_id: str) -> None:
    if method_id not in MODEL_ROSTER:
        raise KeyError(method_id)
    if method_id == "chance":
        if not isinstance(model, ChanceReference):
            raise TypeError("chance must be a ChanceReference")
    elif getattr(model, "method_id", None) != method_id:
        raise ValueError(f"model is {getattr(model, 'method_id', None)!r}, expected {method_id!r}")


def run_device(method_id: str, device: torch.device | str) -> torch.device:
    """Symbolic comparators always run on CPU."""
    return torch.device("cpu") if MODEL_ROSTER[method_id].family == "symbolic" else torch.device(device)


def _query_rows(kind: np.ndarray) -> list[np.ndarray]:
    return [np.flatnonzero((row == QUERY_CURRENT) | (row == QUERY_STABLE)) for row in kind]


def run_online(
    model: EvalModel,
    collated: CollatedEpisodes,
    *,
    method_id: str,
    device: torch.device | str = "cpu",
    boundaries: Iterable[int] = (),
    checkpoints: Iterable[int] = (),
    collect_gates: bool = False,
    max_chunk: int = DEFAULT_MAX_CHUNK,
) -> OnlineOutput:
    """One frozen pass from zero state, chunked at ``boundaries``, ``checkpoints`` and
    every ``max_chunk`` events with the recurrent state carried across chunks."""
    _check_model(model, method_id)
    B, T = collated.batch_size, collated.length
    if method_id == "chance":
        return OnlineOutput(query_logits=None)
    if method_id == "oracle":
        logits = model.predict(collated.kind, collated.private.target).to(torch.float64).numpy()
        return OnlineOutput(query_logits=[logits[b, rows] for b, rows in enumerate(_query_rows(collated.kind.numpy()))])

    dev = run_device(method_id, device)
    if MODEL_ROSTER[method_id].family == "symbolic":
        assert_warmup(collated, model.K)
    checkpoints = sorted({int(c) for c in checkpoints if 0 < c <= T})
    bounds = sorted({0, T, *(b for b in boundaries if 0 < b < T), *checkpoints, *range(max_chunk, T, max_chunk)})
    gates = isinstance(model, DualBankMemory) and collect_gates
    support = isinstance(model, CausalBayesianFilter)
    diagnostics = "full" if gates or support else "none"
    before = parameter_checksum(model)
    model.eval()
    model.to(dev)
    out = OnlineOutput(query_logits=[[] for _ in range(B)])
    gate_parts: dict[str, list[np.ndarray]] = defaultdict(list)
    with torch.no_grad():
        state = model.initial_state(B, dev)
        for a, b in zip(bounds[:-1], bounds[1:]):
            window = collated.window(a, b)
            view = select_view(window, method_id).to(dev)
            logits, state, diag = model(view, state, diagnostics=diagnostics)
            logits_np = logits.to(torch.float64).cpu().numpy()
            for s, rows in enumerate(_query_rows(window.kind.numpy())):
                out.query_logits[s].append(logits_np[s, rows])
            if gates:
                gate_parts["gate"].append(diag["gate"].to(torch.float64).cpu().numpy())
                if "mix" in diag:
                    gate_parts["mix"].append(diag["mix"].to(torch.float64).cpu().numpy())
                gate_parts["r_new"].append(diag["r_new"].to(torch.float64).cpu().numpy())
                gate_parts["m_f"].append(diag["z"][..., 0].to(torch.float64).cpu().numpy())
            if diagnostics == "full":
                gate_parts["observe"].append(diag["observe"].cpu().numpy())
            if support:
                gate_parts["zero_support"].append(diag["zero_support"].cpu().numpy())
            if b in checkpoints:
                bank = state.S if state.S is not None else state.M
                if bank is not None:
                    out.banks[b] = bank.to(torch.float64).cpu().numpy()
    after = parameter_checksum(model)
    if before != after:
        raise AssertionError(f"{method_id}: parameters changed during evaluation")
    out.parameter_checksum = after
    V = model.num_values
    out.query_logits = [np.concatenate(parts, axis=0) if parts else np.zeros((0, V)) for parts in out.query_logits]
    if gates:
        out.gate, out.r_new, out.m_f = (np.concatenate(gate_parts[k], axis=1) for k in ("gate", "r_new", "m_f"))
        if gate_parts["mix"]:
            out.mix = np.concatenate(gate_parts["mix"], axis=1)
    if diagnostics == "full":
        out.observe = np.concatenate(gate_parts["observe"], axis=1)
    if support:
        out.zero_support = np.concatenate(gate_parts["zero_support"], axis=1)
    return out


# ---------------------------------------------------------------------------
# Natural streams
# ---------------------------------------------------------------------------


@dataclass
class EvalResult:
    episode_records: list[dict[str, Any]] = field(default_factory=list)
    stratum_records: list[dict[str, Any]] = field(default_factory=list)
    gate_records: list[dict[str, Any]] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)

    def extend(self, other: "EvalResult") -> None:
        self.episode_records += other.episode_records
        self.stratum_records += other.stratum_records
        self.gate_records += other.gate_records
        self.summary.update(other.summary)


def write_eval_result(run_dir: str | Path, result: EvalResult) -> None:
    run_dir = Path(run_dir)
    append_jsonl_atomic(run_dir / EPISODE_METRICS_FILE, result.episode_records)
    append_jsonl_atomic(run_dir / STRATUM_METRICS_FILE, result.stratum_records)
    append_jsonl_atomic(run_dir / GATE_SUMMARY_FILE, result.gate_records)


def _probabilistic(method_id: str) -> bool:
    return MODEL_ROSTER[method_id].probabilistic


def _num_values(model: EvalModel) -> int:
    return model.V if isinstance(model, ChanceReference) else model.num_values


def _key_table(model: EvalModel, collated: CollatedEpisodes) -> torch.Tensor:
    return collated.codebook_wide_scaled if getattr(model, "wide", False) else collated.codebook


def _natural_pass(
    model: EvalModel,
    episodes: Sequence[EpisodeData],
    *,
    ctx: EvalContext,
    rctx: RecordContext,
    method_id: str,
    horizons: Sequence[int],
    quarter_horizon: int | None,
    with_horizon_drop: bool,
    gate_diagnostics: bool,
    max_chunk: int,
    detail_horizons: Sequence[int] | None,
    window_metrics: Sequence[str],
    strata_metrics: Sequence[str],
) -> EvalResult:
    T = episodes[0].length
    if any(ep.length != T for ep in episodes) or max(horizons) != T:
        raise ValueError("natural pass needs episodes of exactly the maximum horizon")
    collated = collate_episodes(episodes)
    K = episodes[0].num_keys
    bank_model = isinstance(model, OnlineMemory) and MODEL_ROSTER[method_id].family in ("dual_bank", "single_bank")
    detail = tuple(horizons) if detail_horizons is None else tuple(h for h in horizons if h in detail_horizons)
    checkpoints = [c for c in SLOW_STATE_CHECKPOINTS if 2 * K <= c <= T] if bank_model and detail else []
    out = run_online(
        model, collated, method_id=method_id, device=ctx.device, boundaries=horizons, checkpoints=checkpoints,
        collect_gates=gate_diagnostics and bool(detail), max_chunk=max_chunk,
    )
    V = _num_values(model)
    result = EvalResult()
    hash_points = sorted(set(horizons) | set(checkpoints))
    gate_ev = GateEvidenceAccumulator(model.R) if out.gate is not None else None
    g_ts: list[np.ndarray] = []
    g_perm: list[np.ndarray] = []
    for b, ep in enumerate(episodes):
        hashes = {h: public_stream_hash(ep.prefix(h)) for h in hash_points}
        q = EpisodeQueries.build(
            ep, hashes[T], logits=None if out.query_logits is None else out.query_logits[b],
            probabilistic=_probabilistic(method_id), num_values=V, previous_stable=previous_stable_values(ep),
        )
        ep_recs, st_recs = natural_episode_records(
            rctx, q, horizons=horizons, quarter_horizon=quarter_horizon, stream_hashes=hashes, strata_horizons=detail,
            window_metrics=window_metrics, strata_metrics=strata_metrics,
        )
        result.episode_records += ep_recs
        result.stratum_records += st_recs
        if with_horizon_drop and len(horizons) > 1:
            result.episode_records.append(
                horizon_drop_record(rctx, q, long_horizon=max(horizons), short_horizon=min(horizons), stream_hash=hashes[T])
            )
        for c in checkpoints:
            if c in out.banks:
                result.stratum_records += slow_state_records(
                    rctx, episode_id=ep.episode_id, stream_hash=hashes[c], checkpoint=c, bank=out.banks[c][b],
                    codebook=_key_table(model, collated)[b].numpy(), stable=latent_stable_at(ep, c),
                    bank_name="S" if isinstance(model, DualBankMemory) else "M",
                )
        if out.gate is not None:
            transition = ep.private_array("transition")
            classes = gate_classes(transition, ep.private_array("perm_change_obs_age"))
            observe = out.observe[b]
            result.gate_records += gate_episode_records(
                rctx, episode_id=ep.episode_id, stream_hashes=hashes, gate=out.gate[b], observe=observe,
                classes=classes, horizons=detail,
            )
            if out.mix is not None:
                result.gate_records += mix_episode_records(
                    rctx, episode_id=ep.episode_id, stream_hashes=hashes, mix=out.mix[b], observe=observe,
                    classes=classes, horizons=detail,
                )
            gate_ev.add(out.gate[b][observe], out.r_new[b][observe], out.m_f[b][observe], classes[observe])
            g_ts.append(out.gate[b][observe & (transition == int(TransitionKind.TEMP_START))])
            g_perm.append(out.gate[b][observe & (transition == int(TransitionKind.PERMANENT))])
        if out.zero_support is not None:
            for h in horizons:
                result.gate_records.append(
                    rctx.record(
                        episode_id=ep.episode_id, horizon=h, window_start=0, window_end=h, stratum="observe/all",
                        metric_name="zero_support_count", numerator=float(out.zero_support[b, :h].sum()),
                        denominator=int(out.observe[b, :h].sum()), stream_hash=hashes[h],
                    )
                )
    if out.gate is not None:
        result.gate_records += gate_ev.records(rctx, horizon=T)
        gap = temp_start_vs_permanent_gate_gap(np.concatenate(g_ts), np.concatenate(g_perm))
        result.gate_records.append(
            rctx.record(
                episode_id=POOLED_EPISODE_ID, horizon=T, window_start=0, window_end=T,
                stratum="leak_check/temp_start_vs_permanent", metric_name="temp_start_vs_permanent_gate_gap",
                numerator=None, denominator=gap["n_temp_start"] + gap["n_permanent"], value=gap["diff"], stream_hash=None,
                z=gap["z"], se=gap["se"], warning=gap["warning"],
            )
        )
        result.summary["temp_start_vs_permanent_gate_gap"] = gap
    if method_id == SHUFFLE_METHOD:
        coverage = model.shuffle.coverage()
        result.summary["shuffle_coverage"] = coverage
        for name in ("active_obs_fraction", "rows_moved_fraction", "rows_value_changed_fraction"):
            count = {"active_obs_fraction": "active_obs_count", "rows_moved_fraction": "rows_moved_count",
                     "rows_value_changed_fraction": "rows_value_changed_count"}[name]
            result.gate_records.append(
                rctx.record(
                    episode_id=POOLED_EPISODE_ID, horizon=T, window_start=0, window_end=T, stratum="shuffle_evidence",
                    metric_name=f"shuffle_{name}", numerator=float(coverage[count]), denominator=int(coverage["observe_count"]),
                    stream_hash=None,
                )
            )
    result.summary["parameter_checksum"] = out.parameter_checksum
    return result


def evaluate_natural_episodes(
    model: EvalModel,
    episodes: Sequence[EpisodeData],
    *,
    ctx: EvalContext,
    method_id: str,
    config_id: str,
    seed: int | None,
    horizons: Sequence[int],
    standalone: bool = False,
    gate_diagnostics: bool = True,
    max_chunk: int = DEFAULT_MAX_CHUNK,
    detail_horizons: Sequence[int] | None = None,
    window_metrics: Sequence[str] = QUERY_METRICS,
    strata_metrics: Sequence[str] = QUERY_METRICS,
) -> EvalResult:
    """Evaluate natural streams (ID, ``id_orthogonal``, OOD stress environments).

    Single-pass mode runs once at ``max(horizons)`` and scores every shorter horizon
    as an exact prefix window. ``standalone=True`` evaluates each horizon from zero
    state on the truncated streams (equivalence tests).

    Window records (cumulative, final quarter, stream quarters, ``horizon_drop``) are
    always written. Conditional strata, gate summaries, and slow-state checkpoints are
    written for ``detail_horizons`` only (default: every horizon; ``()`` gives a
    window-only evaluation, as used for non-selected tuning-grid configurations).
    ``window_metrics`` and ``strata_metrics`` select the query metrics per record set.
    """
    check_split_access(ctx.split, ctx.run_dir)
    _check_model(model, method_id)
    horizons = tuple(sorted(set(int(h) for h in horizons)))
    if not episodes or not horizons:
        raise ValueError("need episodes and horizons")
    episodes = sorted(episodes, key=lambda ep: ep.episode_id)
    if len({ep.episode_id for ep in episodes}) != len(episodes):
        raise ValueError("duplicate episode ids")
    if any(ep.split != ctx.split or ep.env_name != ctx.environment for ep in episodes):
        raise ValueError(f"episodes must belong to split {ctx.split!r} and environment {ctx.environment!r}")
    H = horizons[-1]
    if any(ep.length < H for ep in episodes):
        raise ValueError(f"every episode must have at least {H} events")
    if method_id == SHUFFLE_METHOD:
        if len(episodes) < 2:
            raise ValueError("sediment_shuffle_evidence needs all episodes of the horizon in one batch (B >= 2)")
        model.shuffle.reset_counters()
    full = [ep if ep.length == H else ep.prefix(H) for ep in episodes]
    rctx = ctx.records(method_id, config_id, seed)
    common = dict(
        ctx=ctx, rctx=rctx, method_id=method_id, gate_diagnostics=gate_diagnostics, max_chunk=max_chunk,
        detail_horizons=detail_horizons, window_metrics=window_metrics, strata_metrics=strata_metrics,
    )
    if not standalone:
        return _natural_pass(model, full, horizons=horizons, quarter_horizon=H, with_horizon_drop=True, **common)
    result = EvalResult()
    for h in horizons:
        if method_id == SHUFFLE_METHOD:
            model.shuffle.reset_counters()
        part = _natural_pass(
            model, [ep.prefix(h) for ep in full], horizons=(h,), quarter_horizon=H if h == H else None,
            with_horizon_drop=False, **common,
        )
        # Keep only records of this horizon (slow-state checkpoints below it belong to
        # the shorter standalone runs).
        for name in ("episode_records", "stratum_records", "gate_records"):
            setattr(part, name, [r for r in getattr(part, name) if r["horizon"] == h])
        result.extend(part)
    return result


# ---------------------------------------------------------------------------
# Validation-time helpers: mean gate, interventions, baseline selection
# ---------------------------------------------------------------------------


def compute_validation_mean_gate(model: DualBankMemory, val_episodes: Sequence[EpisodeData], device: torch.device | str = "cpu") -> float:
    """Mean gate over ALL validation ``OBSERVE`` rows (warm-up included) under the
    given (``best.pt``) weights; the constant for ``sediment_mean_write_matched``."""
    if not isinstance(model, DualBankMemory) or model.method_id != "sediment":
        raise ValueError("the validation mean gate is computed for a trained sediment model")
    collated = collate_episodes(list(val_episodes))
    before = parameter_checksum(model)
    model.eval()
    model.to(device)
    with torch.no_grad():
        _, _, diag = model(select_view(collated, "sediment").to(device), diagnostics="summary")
    if parameter_checksum(model) != before:
        raise AssertionError("parameters changed while computing the validation mean gate")
    total = float(diag["gate_sum"].sum())
    count = int(diag["observe_count"].sum())
    if count == 0:
        raise ValueError("validation episodes contain no observations")
    return total / count


@dataclass(frozen=True)
class SedimentInterventions:
    shuffle_evidence: DualBankMemory
    mean_write_matched: DualBankMemory
    validation_mean_gate: float


def build_sediment_interventions(
    trained: DualBankMemory, *, seed: int, val_episodes: Sequence[EpisodeData], device: torch.device | str = "cpu"
) -> SedimentInterventions:
    """Both eval-only interventions from a loaded ``sediment`` checkpoint."""
    mean_g = compute_validation_mean_gate(trained, val_episodes, device)
    shuffle = make_intervention(SHUFFLE_METHOD, trained, seed=seed).to(device).eval()
    mean_write = make_intervention(MEAN_WRITE_METHOD, trained, mean_g=mean_g).to(device).eval()
    return SedimentInterventions(shuffle, mean_write, mean_g)


def validation_candidate(
    model: OnlineMemory,
    collated: CollatedEpisodes,
    *,
    method_id: str,
    config_id: str,
    seed: int | None,
    device: torch.device | str = "cpu",
    split: str = VALIDATION_SPLIT,
    window: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Validation scores of one baseline configuration (or one learned seed) on
    ``split``; ``window`` restricts scoring to queries in ``[start, end)``. Privileged
    diagnostics are never validation candidates."""
    _refuse_privileged([method_id])
    scores = evaluate_validation(model, collated, device, window=window)
    return {
        "method_id": method_id,
        "config_id": config_id,
        "seed": seed,
        "split": split,
        "window": scores["window"],
        "stable_accuracy_macro": scores["stable_accuracy_macro"],
        "stable_nll_macro": scores["stable_nll_macro"],
    }


def _refuse_privileged(method_ids: Iterable[str]) -> None:
    refused = sorted({m for m in method_ids if MODEL_ROSTER[m].privileged})
    if refused:
        raise SelectionGateError(f"privileged diagnostics cannot be selection candidates or comparators: {refused}")


def _aggregate_candidates(candidates: Iterable[Mapping[str, Any]], expected_seeds: Sequence[int] | None) -> list[dict[str, Any]]:
    candidates = list(candidates)
    _refuse_privileged(c["method_id"] for c in candidates)
    grouped: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for c in candidates:
        grouped[(c["method_id"], c["config_id"])].append(c)
    out = []
    for (method_id, cid), rows in sorted(grouped.items()):
        seeds = [r["seed"] for r in rows]
        if len(set(seeds)) != len(seeds):
            raise ValueError(f"duplicate seeds for {cid}")
        learned = MODEL_ROSTER[method_id].learned
        if learned and expected_seeds is not None and sorted(seeds) != sorted(expected_seeds):
            raise ValueError(f"{cid}: seed-averaged selection needs seeds {sorted(expected_seeds)}, got {sorted(seeds)}")
        if not learned and seeds != [None]:
            raise ValueError(f"{cid}: deterministic baselines have one unseeded score")
        if any(r["stable_accuracy_macro"] is None for r in rows):
            raise ValueError(f"{cid}: no stable query in the scored window")
        accs = [r["stable_accuracy_macro"] for r in rows]
        nlls = [r["stable_nll_macro"] for r in rows]
        out.append(
            {
                "method_id": method_id,
                "config_id": cid,
                "seeds": sorted(s for s in seeds if s is not None) if learned else None,
                "stable_accuracy_macro": float(np.mean(accs)),
                "stable_nll_macro": None if any(n is None for n in nlls) else float(np.mean(nlls)),
            }
        )
    return out


def _in_pool(candidate: Mapping[str, Any], families: Sequence[str], grids: Mapping[str, Sequence[Mapping[str, Any]]]) -> bool:
    method_id = candidate["method_id"]
    if method_id not in families:
        return False
    if MODEL_ROSTER[method_id].learned:
        return True
    return candidate["config_id"] in {make_config_id(method_id, p) for p in grids[method_id]}


def rank_candidates(rows: Iterable[Mapping[str, Any]], *, probabilistic: bool) -> list[Mapping[str, Any]]:
    """Maximum stable accuracy, then minimum stable NLL, then ``config_id``. Candidates
    without probabilities (``probabilistic=False``: the exact tables) rank by accuracy,
    then ``config_id``."""
    rows = list(rows)
    _refuse_privileged(c["method_id"] for c in rows if "method_id" in c)
    if probabilistic:
        if any(c["stable_nll_macro"] is None for c in rows):
            raise ValueError("candidates ranked by NLL need a validation NLL")
        return sorted(rows, key=lambda c: (-c["stable_accuracy_macro"], c["stable_nll_macro"], c["config_id"]))
    return sorted(rows, key=lambda c: (-c["stable_accuracy_macro"], c["config_id"]))


def _select_pool(name: str, candidates: Sequence[Mapping[str, Any]], expected_seeds: Sequence[int] | None) -> dict[str, Any]:
    spec = SELECTION_POOLS[name]
    rows = [c for c in candidates if c.get("split") == spec["split"]]
    principal_rows = [c for c in rows if _in_pool(c, spec["principal_families"], spec["grids"])]
    principal = rank_candidates(_aggregate_candidates(principal_rows, expected_seeds), probabilistic=True)
    if not principal:
        raise ValueError(f"selection {name!r}: no principal baseline candidates on {spec['split']!r}")
    pool: dict[str, Any] = {
        "split": spec["split"],
        "window": spec["window"],
        "principal_families": list(spec["principal_families"]),
        "principal": principal[0],
        "principal_ranking": principal,
    }
    for family in spec["reported_families"]:
        family_rows = [c for c in rows if _in_pool(c, (family,), spec["grids"])]
        ranked = rank_candidates(_aggregate_candidates(family_rows, None), probabilistic=MODEL_ROSTER[family].probabilistic)
        pool[family] = ranked[0] if ranked else None
        pool[f"{family}_ranking"] = ranked
    return pool


def missing_selection_candidates(candidates: Iterable[Mapping[str, Any]], expected_seeds: Sequence[int]) -> list[str]:
    """Registered validation candidates absent from ``candidates``: every grid
    configuration of every family of both selections, and every expected seed of each
    learned principal family, each on both validation splits (``split|config_id|seed``)."""
    present = {(c.get("split"), c["config_id"] if not MODEL_ROSTER[c["method_id"]].learned else c["method_id"], c["seed"])
               for c in candidates}
    families = dict.fromkeys(f for spec in SELECTION_POOLS.values() for f in (*spec["principal_families"], *spec["reported_families"]))
    missing = []
    for split in dict.fromkeys(spec["split"] for spec in SELECTION_POOLS.values()):
        for family in families:
            if MODEL_ROSTER[family].learned:
                required = [(family, seed) for seed in expected_seeds]
            else:
                required = [(cid, None) for cid in dict.fromkeys(make_config_id(family, p) for spec in SELECTION_POOLS.values()
                                                                for p in spec["grids"].get(family, ()))]
            missing += [f"{split}|{key}|{seed}" for key, seed in required if (split, key, seed) not in present]
    return missing


def select_baselines_from_validation(
    candidates: Iterable[Mapping[str, Any]],
    *,
    out_path: str | Path,
    expected_seeds: Sequence[int],
    protocol: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Frozen selection rules (research.md 8.1, FINAL_PLAN B5, amendment 1.1.0 section 4).

    Every candidate carries the ``split`` it was scored on. Two selections are made:

    * ``original``: ``validation`` scores (whole stream), the 1.0.0 principal families
      (``dual_fixed``, ``dual_surprise``, ``dual_evidence``, ``dual_threshold``,
      ``dual_trainable_constant``) and the 1.0.0 grids only, plus ``table_threshold``;
    * ``long``: ``validation_long`` scores (final quarter), every principal family
      (``dual_novelty`` and the extended ``dual_fixed`` grid included), plus
      ``table_threshold``, ``table_refute`` and ``dual_twopath_rule`` per family.

    Principal pools and ``dual_twopath_rule`` rank by maximum stable macro accuracy,
    then minimum stable NLL, then the lexicographically smallest ``config_id``; tables
    rank by accuracy, then ``config_id``. Learned candidates are seed-averaged
    ``best.pt`` scores. Writes an immutable sealed ``selection.json``; an existing file
    must be identical.

    Refuses to seal (``SelectionGateError``) unless every registered candidate is
    present (``missing_selection_candidates``): a selection over a partial grid or over
    some seeds only is not the frozen rule."""
    rows = list(candidates)
    _refuse_privileged(c["method_id"] for c in rows)
    unknown = sorted({str(c.get("split")) for c in rows} - {spec["split"] for spec in SELECTION_POOLS.values()})
    if unknown:
        raise ValueError(f"candidates scored on unknown split(s) {unknown}")
    missing = missing_selection_candidates(rows, expected_seeds)
    if missing:
        shown = ", ".join(missing[:10]) + (f" and {len(missing) - 10} more" if len(missing) > 10 else "")
        raise SelectionGateError(f"refusing to seal selection.json: {len(missing)} registered validation candidate(s) "
                                 f"absent ({shown})")
    pools = {name: _select_pool(name, rows, expected_seeds) for name in SELECTION_POOLS}
    if protocol is not None:
        verify_sealed(protocol, "protocol_sha256", "protocol")
    selection = seal(
        {
            "schema_version": SCHEMA_VERSION,
            "rule": SELECTION_RULE,
            "table_rule": TABLE_SELECTION_RULE,
            "statistics_seed": STATISTICS_SEED,
            **pools,
            "protocol_sha256": None if protocol is None else protocol["protocol_sha256"],
        },
        "selection_sha256",
    )
    write_json_immutable(out_path, selection)
    return selection


def selection_pool(selection: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    """One selection (``original`` or ``long``). A ``selection.json`` written under
    protocol 1.0.0 holds a single selection at the top level, which is ``original``."""
    if name not in SELECTION_POOLS:
        raise KeyError(f"unknown selection {name!r}; expected one of {sorted(SELECTION_POOLS)}")
    if "original" in selection:
        return selection[name]
    if name == "original" and "principal" in selection:
        return selection
    raise KeyError(f"selection.json has no {name!r} selection")


def selected_config_ids(selection: Mapping[str, Any]) -> list[str]:
    """Config ids chosen by any selection in ``selection.json`` (sorted, unique); these
    receive the full evaluation plan."""
    names = list(SELECTION_POOLS) if "original" in selection else ["original"]
    out = set()
    for pool in (selection_pool(selection, name) for name in names):
        for key in ("principal", *LONG_REPORTED_FAMILIES):
            entry = pool.get(key)
            if entry:
                out.add(entry["config_id"])
    return sorted(out)


# ---------------------------------------------------------------------------
# Diagnostic suites
# ---------------------------------------------------------------------------


def _reject_for_suites(method_id: str) -> None:
    if method_id == SHUFFLE_METHOD:
        raise ValueError("sediment_shuffle_evidence is evaluated on natural streams only")
    if method_id == "chance":
        raise ValueError("chance is an analytical reference; report 1/V for diagnostic suites")


def _check_suite_streams(ctx: EvalContext, episodes: Iterable[EpisodeData], suite: str) -> None:
    """Every stream of a diagnostic suite must belong to ``ctx.split`` and
    ``ctx.environment``; checked before any inference."""
    for ep in episodes:
        if ep.split != ctx.split or ep.env_name != ctx.environment:
            raise ValueError(
                f"{suite}: {ep.episode_id} is ({ep.split!r}, {ep.env_name!r}), "
                f"the context is ({ctx.split!r}, {ctx.environment!r})"
            )


def _probe_scores(out: OnlineOutput, b: int, probes: Sequence[int], episode: EpisodeData, expected_target: int, method_id: str) -> tuple[np.ndarray, QueryScores]:
    """Logits and scores at the probe queries (every suite query is a probe). The
    private targets at the probes must all equal ``expected_target``."""
    q_idx = np.flatnonzero((episode.kind == QUERY_CURRENT) | (episode.kind == QUERY_STABLE))
    if not np.array_equal(q_idx, np.asarray(probes)):
        raise AssertionError(f"{episode.episode_id}: suite queries do not match the probe schedule")
    target = episode.private_array("target")[q_idx]
    if not np.all(target == expected_target):
        raise AssertionError(f"{episode.episode_id}: probe targets differ from the designed stable value")
    logits = out.query_logits[b]
    return logits, score_logits(logits, target, probabilistic=_probabilistic(method_id))


def _batched(items: Sequence[Any], key, batch_size: int) -> Iterable[list[Any]]:
    groups: dict[Any, list[Any]] = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    for k in sorted(groups):
        rows = groups[k]
        for i in range(0, len(rows), batch_size):
            yield rows[i : i + batch_size]


def _run_branches(model: EvalModel, cases: Sequence[Any], *, method_id: str, device, max_chunk: int, joint: bool = False) -> dict[str, OnlineOutput]:
    """Both branches of each case. ``joint`` runs them as one batch (half the sequential
    steps) and returns query logits only; the paired-prefix suite keeps separate,
    identically shaped batches because it asserts bit-identical pre-divergence logits."""
    if joint:
        n = len(cases)
        out = run_online(model, collate_episodes([c.permanent for c in cases] + [c.temporary for c in cases]),
                         method_id=method_id, device=device, max_chunk=max_chunk)
        return {"permanent": OnlineOutput(query_logits=out.query_logits[:n]),
                "temporary": OnlineOutput(query_logits=out.query_logits[n:])}
    return {
        branch: run_online(
            model, collate_episodes([getattr(c, branch) for c in cases]), method_id=method_id, device=device, max_chunk=max_chunk
        )
        for branch in ("permanent", "temporary")
    }


def evaluate_paired_prefix_suite(
    model: EvalModel,
    cases: Sequence[PairedPrefixCase],
    *,
    ctx: EvalContext,
    method_id: str,
    config_id: str,
    seed: int | None,
    batch_size: int = 128,
    max_chunk: int = DEFAULT_MAX_CHUNK,
) -> EvalResult:
    """Pre-divergence branch-mixture metrics at probes ``1..m`` (per case) and pooled
    per-probe trajectories for both branches (Figure 5). Asserts bit-identical
    pre-divergence logits across branches."""
    check_split_access(ctx.split, ctx.run_dir)
    _check_model(model, method_id)
    _reject_for_suites(method_id)
    _check_suite_streams(ctx, (ep for c in cases for ep in (c.permanent, c.temporary)), "paired_prefix")
    rctx = ctx.records(method_id, config_id, seed)
    result = EvalResult()
    pooled: dict[tuple[int, int, str, str], list[float]] = defaultdict(lambda: [0.0, 0])
    for batch in _batched(cases, key=lambda c: c.m, batch_size=batch_size):
        outs = _run_branches(model, batch, method_id=method_id, device=ctx.device, max_chunk=max_chunk)
        for b, case in enumerate(batch):
            m, probes = case.m, case.probe_event_indices
            n = len(probes)
            per_branch = {}
            for branch, target in (("permanent", case.v_new), ("temporary", case.v_old)):
                ep = getattr(case, branch)
                logits, scores = _probe_scores(outs[branch], b, probes, ep, target, method_id)
                per_branch[branch] = (ep, logits, scores)
            if not np.array_equal(per_branch["permanent"][1][:m], per_branch["temporary"][1][:m]):
                raise AssertionError(f"{case.episode_index}: branch predictions differ before divergence")
            ep, _, scores = per_branch["permanent"]
            pre = scores.subset(np.arange(n) < m)
            mix = mixture_metrics(pre, np.full(m, case.v_old), np.full(m, case.v_new))
            common = dict(
                episode_id=case.episode_index, horizon=ep.length, window_start=0, window_end=case.divergence_event_index,
                stratum=f"paired_prefix/m{m}/pre_divergence", stream_hash=public_stream_hash(ep.prefix(case.divergence_event_index)),
                m=m,
            )
            for name in ("nll_mix", "acc_mix", "confidence", "entropy"):
                vals = mix[name]
                result.stratum_records.append(
                    rctx.record(metric_name=name, numerator=None if vals is None else exact_sum(vals), denominator=m, **common)
                )
            for branch, (bep, _, bscores) in per_branch.items():
                p_old = bscores.prob_of(np.full(n, case.v_old))
                p_new = bscores.prob_of(np.full(n, case.v_new))
                post = np.arange(n) >= m
                result.stratum_records.append(
                    rctx.record(
                        episode_id=bep.episode_id, horizon=bep.length, window_start=0, window_end=bep.length,
                        stratum=f"paired_prefix/m{m}/post_divergence", metric_name="accuracy",
                        numerator=exact_sum(bscores.correct[post]), denominator=int(post.sum()),
                        stream_hash=public_stream_hash(bep), m=m, branch=branch,
                    )
                )
                for j in range(n):
                    for name, vals in (("accuracy", bscores.correct), ("p_old", p_old), ("p_new", p_new)):
                        if vals is not None:
                            cell = pooled[(m, j + 1, branch, name)]
                            cell[0] += float(vals[j])
                            cell[1] += 1
    for (m, j, branch, name), (num, den) in sorted(pooled.items()):
        result.stratum_records.append(
            rctx.record(
                episode_id=POOLED_EPISODE_ID, horizon=0, window_start=0, window_end=0,
                stratum=f"paired_prefix_curve/m{m}/{branch}/probe{j}", metric_name=name,
                numerator=num, denominator=int(den), stream_hash=None, m=m, probe=j, pre_divergence=j <= m,
            )
        )
    return result


def _targeted_fields(*, censored: bool, probe_count: int, burst_length: int, distractor_count: int, branch: str) -> dict[str, Any]:
    return dict(censored=bool(censored), probe_count=int(probe_count), burst_length=int(burst_length), distractor_count=int(distractor_count), branch=branch)


def evaluate_targeted_suite(
    model: EvalModel,
    cases: Sequence[TargetedCase],
    *,
    ctx: EvalContext,
    method_id: str,
    config_id: str,
    seed: int | None,
    batch_size: int = 128,
    max_chunk: int = DEFAULT_MAX_CHUNK,
    per_case: bool = True,
) -> EvalResult:
    """Temporary retention (probes ``1..D``) and permanent adaptation delay
    (right-censored at 16) per case; pooled per-cell recovery accuracy, stable NLL
    and per-probe curves; and the H2 aggregates (A7 12-cell retention; restricted
    mean delay and censoring fraction pooled and per distractor count).

    ``per_case=False`` writes only the pooled H2 aggregates (used for tuning-grid
    configurations that trace the trade-off curve)."""
    check_split_access(ctx.split, ctx.run_dir)
    _check_model(model, method_id)
    _reject_for_suites(method_id)
    _check_suite_streams(ctx, (ep for c in cases for ep in (c.permanent, c.temporary)), "targeted")
    rctx = ctx.records(method_id, config_id, seed)
    result = EvalResult()
    retention: dict[tuple[int, int], list[float]] = defaultdict(list)
    delays: dict[int, list[tuple[float, bool]]] = defaultdict(list)
    curves: dict[tuple[int, int, str, int], list[float]] = defaultdict(lambda: [0.0, 0])
    pooled_cell: dict[tuple[int, int, str, str], list[float]] = defaultdict(lambda: [0.0, 0])
    for batch in _batched(cases, key=lambda c: c.distractor_count, batch_size=batch_size):
        outs = _run_branches(model, batch, method_id=method_id, device=ctx.device, max_chunk=max_chunk, joint=True)
        for b, case in enumerate(batch):
            D, dc, probes = case.burst_length, case.distractor_count, case.probe_event_indices
            n = len(probes)
            perm_ep, temp_ep = case.permanent, case.temporary
            _, perm = _probe_scores(outs["permanent"], b, probes, perm_ep, case.v_new, method_id)
            _, temp = _probe_scores(outs["temporary"], b, probes, temp_ep, case.v_old, method_id)
            delay, censored = adaptation_delay(perm.correct == 1.0)
            # Probes inspected to decide the delay (confirmation run included).
            probes_used = (DELAY_WINDOW if censored else int(delay)) + DELAY_CONFIRM_PROBES - 1
            ret = temporary_retention(temp.correct == 1.0, D)
            retention[(D, dc)].append(ret)
            delays[dc].append((delay, censored))
            rec = pooled_cell[(D, dc, "temporary", "recovery_accuracy")]
            rec[0] += exact_sum(temp.correct[D:])
            rec[1] += n - D
            for branch, scores in (("permanent", perm), ("temporary", temp)):
                if scores.nll is not None:
                    cell_nll = pooled_cell[(D, dc, branch, "stable_nll")]
                    cell_nll[0] += exact_sum(scores.nll)
                    cell_nll[1] += n
                for j in range(n):
                    c = curves[(D, dc, branch, j + 1)]
                    c[0] += float(scores.correct[j])
                    c[1] += 1
            if not per_case:
                continue
            cell = f"targeted/D{D}/dc{dc}"
            result.stratum_records += [
                rctx.record(
                    episode_id=perm_ep.episode_id, horizon=perm_ep.length, window_start=0, window_end=perm_ep.length,
                    stratum=cell, metric_name="adaptation_delay", numerator=delay, denominator=1,
                    stream_hash=public_stream_hash(perm_ep),
                    **_targeted_fields(censored=censored, probe_count=probes_used, burst_length=D, distractor_count=dc, branch="permanent"),
                ),
                rctx.record(
                    episode_id=temp_ep.episode_id, horizon=temp_ep.length, window_start=0, window_end=temp_ep.length,
                    stratum=cell, metric_name="temporary_retention", numerator=exact_sum(temp.correct[:D]), denominator=D,
                    stream_hash=public_stream_hash(temp_ep),
                    **_targeted_fields(censored=False, probe_count=D, burst_length=D, distractor_count=dc, branch="temporary"),
                ),
            ]
    pooled_common = dict(episode_id=POOLED_EPISODE_ID, horizon=0, window_start=0, window_end=0, stream_hash=None)
    if per_case:
        for (D, dc, branch, j), (num, den) in sorted(curves.items()):
            result.stratum_records.append(
                rctx.record(stratum=f"targeted_curve/D{D}/dc{dc}/{branch}/probe{j}", metric_name="stable_accuracy",
                            numerator=num, denominator=int(den), probe=j, **pooled_common)
            )
        for (D, dc, branch, metric), (num, den) in sorted(pooled_cell.items()):
            result.stratum_records.append(
                rctx.record(stratum=f"targeted_cell/D{D}/dc{dc}/{branch}", metric_name=metric, numerator=num, denominator=int(den),
                            **pooled_common)
            )
    summary = aggregate_temporary_retention(retention)
    all_delays = [d for rows in delays.values() for d in rows]
    pooled_delay = restricted_mean_delay([d for d, _ in all_delays], [c for _, c in all_delays])
    per_dc = {dc: restricted_mean_delay([d for d, _ in rows], [c for _, c in rows]) for dc, rows in sorted(delays.items())}
    summary.update({"delay_pooled": pooled_delay, "delay_by_distractor_count": {str(k): v for k, v in per_dc.items()}})
    result.summary["targeted"] = summary
    n_h2 = sum(len(retention.get((D, dc), ())) for D in H2_BURSTS for dc in H2_DISTRACTOR_COUNTS)
    result.stratum_records.append(
        rctx.record(stratum="targeted_summary", metric_name="h2_temporary_retention", numerator=None, denominator=n_h2,
                    value=summary["h2_temporary_retention"], **pooled_common)
    )
    d16 = [v for (D, _), rows in retention.items() if D == OUT_OF_RANGE_BURST for v in rows]
    result.stratum_records.append(
        rctx.record(stratum="targeted_summary/D16", metric_name="temporary_retention", numerator=exact_sum(d16),
                    denominator=len(d16), **pooled_common)
    )
    for label, stats in (("all", pooled_delay), *((f"dc{k}", v) for k, v in per_dc.items())):
        n = stats["n_cases"]
        result.stratum_records += [
            rctx.record(stratum=f"targeted_summary/{label}", metric_name="restricted_mean_delay",
                        numerator=None if stats["restricted_mean_delay"] is None else stats["restricted_mean_delay"] * n,
                        denominator=n, **pooled_common),
            rctx.record(stratum=f"targeted_summary/{label}", metric_name="censoring_fraction",
                        numerator=float(stats["n_censored"]), denominator=n, **pooled_common),
        ]
    return result


@dataclass(frozen=True, eq=False)
class IdleGapEpisode:
    """A verified multi-probe idle-gap episode (one query at every gap length)."""

    spec: IdleGapSpec
    episode: EpisodeData
    gaps: tuple[int, ...]

    @property
    def v0(self) -> int:
        return int(self.episode.metadata["v0"])


def _observation_subsequence(ep: EpisodeData) -> tuple[np.ndarray, np.ndarray]:
    obs = ep.kind == int(EventKind.OBSERVE)
    return ep.key_id[obs], ep.value[obs]


def build_idle_gap_episodes(
    env: EnvironmentConfig,
    *,
    master_seed: int,
    split: str,
    num_cases: int,
    gaps: Sequence[int] = IDLE_GAP_LENGTHS,
    manifest_section: Mapping[str, Any] | None = None,
) -> list[IdleGapEpisode]:
    """Multi-probe idle-gap episodes. Each is verified against the standalone
    ``G = max(gaps)`` episode: identical codebooks and identical observation
    subsequence; with ``manifest_section`` the standalone public hash must also
    match the manifest record."""
    gaps = tuple(sorted(set(int(g) for g in gaps)))
    G_max = gaps[-1]
    manifest_hashes: dict[str, str] = {}
    if manifest_section is not None:
        for rec in manifest_section["episodes"]:
            manifest_hashes[rec["episode_index"]] = rec["streams"][f"G{G_max}"]["public_stream_hash"]
    out = []
    for spec in idle_gap_specs(num_cases):
        multi = idle_gap_episode(env, spec, master_seed=master_seed, split=split, probe_gaps=gaps)
        single = idle_gap_episode(env, spec, master_seed=master_seed, split=split, probe_gaps=(G_max,))
        same_codebook = np.array_equal(multi.codebook, single.codebook) and np.array_equal(multi.codebook_wide, single.codebook_wide)
        mk, mv = _observation_subsequence(multi)
        sk, sv = _observation_subsequence(single)
        if not (same_codebook and np.array_equal(mk, sk) and np.array_equal(mv, sv)):
            raise AssertionError(f"{spec.episode_index}: multi-probe observations differ from the standalone G={G_max} episode")
        if manifest_section is not None and manifest_hashes.get(spec.episode_index) != public_stream_hash(single):
            raise AssertionError(f"{spec.episode_index}: standalone G={G_max} episode does not match the manifest")
        out.append(IdleGapEpisode(spec, multi, gaps))
    return out


def evaluate_idle_gap_suite(
    model: EvalModel,
    episodes: Sequence[IdleGapEpisode],
    *,
    ctx: EvalContext,
    method_id: str,
    config_id: str,
    seed: int | None,
    batch_size: int = 64,
    max_chunk: int = DEFAULT_MAX_CHUNK,
) -> EvalResult:
    """Accuracy and NLL at every gap per ``(key_mode, write_count, pre_gap_override)``
    cell, plus conditional retention given a correct ``G = 0`` prediction (with
    coverage) and prediction persistence ``[pred_G == pred_0]``."""
    check_split_access(ctx.split, ctx.run_dir)
    _check_model(model, method_id)
    _reject_for_suites(method_id)
    _check_suite_streams(ctx, (e.episode for e in episodes), "idle_gap")
    rctx = ctx.records(method_id, config_id, seed)
    result = EvalResult()
    cells: dict[tuple[str, int, bool], dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    for batch in _batched(episodes, key=lambda e: e.episode.length, batch_size=batch_size):
        out = run_online(model, collate_episodes([e.episode for e in batch]), method_id=method_id, device=ctx.device, max_chunk=max_chunk)
        for b, item in enumerate(batch):
            ep, gaps, s = item.episode, item.gaps, item.spec
            probes = ep.metadata["probe_event_indices"]
            _, scores = _probe_scores(out, b, probes, ep, item.v0, method_id)
            cell = (s.key_mode, s.write_count, s.pre_gap_override)
            cells[cell]["correct"].append(scores.correct)
            cells[cell]["pred"].append(scores.pred)
            if scores.nll is not None:
                cells[cell]["nll"].append(scores.nll)
            stratum = f"idle_gap/{s.key_mode}/W{s.write_count}/override{int(s.pre_gap_override)}"
            for j, G in enumerate(gaps):
                extra = dict(key_mode=s.key_mode, write_count=s.write_count, pre_gap_override=s.pre_gap_override, gap=G)
                common = dict(episode_id=ep.episode_id, horizon=int(probes[j]) + 1, window_start=0, window_end=int(probes[j]) + 1,
                              stratum=f"{stratum}/G{G}", stream_hash=public_stream_hash(ep), **extra)
                result.stratum_records.append(rctx.record(metric_name="accuracy", numerator=float(scores.correct[j]), denominator=1, **common))
                result.stratum_records.append(
                    rctx.record(metric_name="nll", numerator=None if scores.nll is None else float(scores.nll[j]), denominator=1, **common)
                )
    summary = {}
    for (key_mode, W, override), parts in sorted(cells.items()):
        gaps = episodes[0].gaps
        stats = idle_gap_summary(
            np.stack(parts["correct"]), np.stack(parts["pred"]), np.stack(parts["nll"]) if parts["nll"] else None, gaps
        )
        label = f"idle_gap_summary/{key_mode}/W{W}/override{int(override)}"
        summary[label] = {str(G): {k: v for k, v in row.items()} for G, row in stats.items()}
        for G, row in stats.items():
            for metric, (num, den) in row.items():
                result.stratum_records.append(
                    rctx.record(
                        episode_id=POOLED_EPISODE_ID, horizon=0, window_start=0, window_end=0, stratum=f"{label}/G{G}",
                        metric_name=metric, numerator=num, denominator=den, stream_hash=None,
                        key_mode=key_mode, write_count=W, pre_gap_override=override, gap=G,
                    )
                )
    result.summary["idle_gap"] = summary
    return result
