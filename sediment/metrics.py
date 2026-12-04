"""Query scoring, exact ratio accumulators, strata, diagnostics, and metric records.

Every reported metric is an exact ``float64`` numerator over an integer denominator
(the number of scored queries, observations, cases, or probes). Aggregation sums
numerators and denominators; batch means with unequal denominators are never
averaged. Per-episode records keep both parts so later analysis can compute
episode-macro means (mean of per-episode values) and query-weighted micro means
(ratio of sums).

Probabilities:

* neural methods: ``softmax(logits)``; logits already include the fixed scale
  ``tau`` (it is never applied again here);
* ``bayes_known_*``: logits are floored (``1e-12``), renormalized float64
  log-probabilities, so ``softmax(logits) == exp(logits)``;
* ``table_threshold``: accuracy and tie frequency only; NLL, Brier and ECE are
  ``None`` (not applicable);
* ``chance``: analytical expectations (accuracy ``1/V``, NLL ``log V``, Brier
  ``1 - 1/V``, ECE ``0``); argmax-based quantities (ties, persistence) are ``None``.

Window convention: ``window_start`` is inclusive and ``window_end`` is exclusive
(the terminal quarter of a 16,384-event stream is ``[12288, 16384)``, i.e. event
indices ``12288..16383``).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from sediment import SCHEMA_VERSION
from sediment.data.events import EpisodeData, EventKind, TransitionKind
from sediment.statistics import BootstrapResult, EpisodeMatrix, paired_bootstrap

OBSERVE = int(EventKind.OBSERVE)
QUERY_CURRENT = int(EventKind.QUERY_CURRENT)
QUERY_STABLE = int(EventKind.QUERY_STABLE)

REQUIRED_FIELDS: tuple[str, ...] = (
    "schema_version", "run_id", "method_id", "config_id", "seed", "split", "environment", "episode_id",
    "horizon", "window_start", "window_end", "stratum", "metric_name", "numerator", "denominator",
    "value", "stream_hash",
)
TARGETED_FIELDS: tuple[str, ...] = ("censored", "probe_count", "burst_length", "distractor_count", "branch")
POOLED_EPISODE_ID = "pooled"

QUERY_METRICS: tuple[str, ...] = ("accuracy", "tie_frequency", "nll", "brier", "ece")
# Compact record set: accuracy and NLL only (calibration metrics stay on the main windows).
CORE_QUERY_METRICS: tuple[str, ...] = ("accuracy", "nll")
PROBABILITY_METRICS: frozenset[str] = frozenset({"nll", "brier", "ece"})
ECE_BINS = 10

RECENT_PERMANENT_MAX_AGE = 16
# (label, lo, hi) with inclusive bounds; hi None is open-ended.
POST_REVERSION_BINS: tuple[tuple[str, int, int | None], ...] = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5+", 5, None))
POST_PERMANENT_BINS: tuple[tuple[str, int, int | None], ...] = (
    ("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-8", 5, 8), ("9-16", 9, 16), ("17+", 17, None),
)
GLOBAL_EVENT_AGE_BINS: tuple[tuple[str, int, int | None], ...] = (("0-15", 0, 15), ("16-63", 16, 63), ("64-255", 64, 255), ("256+", 256, None))
# (stratum, has wrong-old-value rate) in the order ``conditional_strata`` emits them.
CONDITIONAL_STRATA: tuple[tuple[str, bool], ...] = (
    ("stable_regime", False),
    ("ordinary_stable", False),
    ("recent_permanent", True),
    ("active_temporary", False),
    ("rapid_tracking", False),
    *((f"post_reversion/{lab}", False) for lab, _, _ in POST_REVERSION_BINS),
    *((f"post_permanent_all/{lab}", True) for lab, _, _ in POST_PERMANENT_BINS),
    *((f"post_permanent_clean/{lab}", True) for lab, _, _ in POST_PERMANENT_BINS),
    *((f"global_event_age/{lab}", False) for lab, _, _ in GLOBAL_EVENT_AGE_BINS),
)
SLOW_STATE_CHECKPOINTS: tuple[int, ...] = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
RESIDUAL_QUANTILES: tuple[tuple[str, float], ...] = (("p50", 0.50), ("p90", 0.90), ("p99", 0.99))

GATE_CLASSES: tuple[str, ...] = ("initial", "ordinary", "permanent_continue", "temp_start", "temp_continue", "temp_end", "permanent")
GATE_LOW, GATE_HIGH = 0.01, 0.99
GATE_GAP_Z_WARNING = 3.0

# Targeted suite (FINAL_PLAN.md 1.1 H2, 4.4; A7)
DELAY_WINDOW = 16
DELAY_CONFIRM_PROBES = 3
H2_BURSTS: tuple[int, ...] = (1, 2, 4, 8)
H2_DISTRACTOR_COUNTS: tuple[int, ...] = (0, 8, 32)
OUT_OF_RANGE_BURST = 16


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------


def _finite_or_none(x: float | None, what: str) -> float | None:
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        raise ValueError(f"{what} must be finite, got {x}")
    return x


def make_record(
    *,
    run_id: str,
    method_id: str,
    config_id: str,
    seed: int | None,
    split: str,
    environment: str,
    episode_id: str,
    horizon: int,
    window_start: int,
    window_end: int,
    stratum: str,
    metric_name: str,
    numerator: float | None,
    denominator: int,
    stream_hash: str | None,
    value: float | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Canonical metric record (schema ``SCHEMA_VERSION``).

    ``value`` defaults to ``numerator / denominator`` (``None`` if the denominator is
    zero or the metric is not applicable). Pass ``value`` explicitly only for
    statistics that are not ratios (quantiles, norms), with ``numerator=None``.
    """
    if isinstance(denominator, bool) or not isinstance(denominator, (int, np.integer)) or denominator < 0:
        raise ValueError(f"denominator must be a non-negative int, got {denominator!r}")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, (int, np.integer))):
        raise ValueError(f"seed must be int or None, got {seed!r}")
    if not 0 <= window_start <= window_end:
        raise ValueError(f"invalid window [{window_start}, {window_end})")
    numerator = _finite_or_none(numerator, "numerator")
    if value is None and numerator is not None and denominator > 0:
        value = numerator / int(denominator)
    value = _finite_or_none(value, "value")
    # ``branch`` alone is also used by paired-prefix records; any other targeted field
    # marks a targeted-suite record, which must carry all of them.
    if any(k in extra for k in TARGETED_FIELDS if k != "branch") and not all(k in extra for k in TARGETED_FIELDS):
        raise ValueError(f"targeted records need all of {TARGETED_FIELDS}")
    reserved = set(REQUIRED_FIELDS) & set(extra)
    if reserved:
        raise ValueError(f"extra fields shadow required fields: {sorted(reserved)}")
    record = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "method_id": method_id,
        "config_id": config_id,
        "seed": None if seed is None else int(seed),
        "split": split,
        "environment": environment,
        "episode_id": episode_id,
        "horizon": int(horizon),
        "window_start": int(window_start),
        "window_end": int(window_end),
        "stratum": stratum,
        "metric_name": metric_name,
        "numerator": numerator,
        "denominator": int(denominator),
        "value": value,
        "stream_hash": stream_hash,
    }
    record.update(extra)
    return record


@dataclass(frozen=True)
class RecordContext:
    """Fields shared by every record of one (method, config, seed) evaluation."""

    run_id: str
    method_id: str
    config_id: str
    seed: int | None
    split: str
    environment: str

    def record(self, **fields: Any) -> dict[str, Any]:
        return make_record(
            run_id=self.run_id,
            method_id=self.method_id,
            config_id=self.config_id,
            seed=self.seed,
            split=self.split,
            environment=self.environment,
            **fields,
        )


# ---------------------------------------------------------------------------
# Exact accumulators
# ---------------------------------------------------------------------------


def exact_sum(values: np.ndarray | Sequence[float]) -> float:
    """Correctly rounded float64 sum (order independent)."""
    return math.fsum(np.asarray(values, dtype=np.float64).ravel().tolist())


@dataclass
class Ratio:
    """Exact float64 numerator over an integer denominator."""

    numerator: float = 0.0
    denominator: int = 0

    def add(self, numerator: float, denominator: int) -> None:
        self.numerator = math.fsum((self.numerator, float(numerator)))
        self.denominator += int(denominator)

    def add_values(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float64)
        self.add(exact_sum(values), int(values.size))

    @property
    def value(self) -> float | None:
        return self.numerator / self.denominator if self.denominator else None


# ---------------------------------------------------------------------------
# Query scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class QueryScores:
    """Per-query scores. ``correct`` is 0/1 (or the expected value for ``chance``).
    Probability fields are ``None`` when not applicable."""

    correct: np.ndarray
    pred: np.ndarray | None
    tie: np.ndarray | None
    log_probs: np.ndarray | None
    nll: np.ndarray | None
    brier: np.ndarray | None
    confidence: np.ndarray | None
    num_values: int

    @property
    def size(self) -> int:
        return int(self.correct.shape[0])

    @property
    def probabilistic(self) -> bool:
        return self.nll is not None

    def subset(self, mask: np.ndarray) -> "QueryScores":
        def pick(x: np.ndarray | None) -> np.ndarray | None:
            return None if x is None else x[mask]

        return QueryScores(
            correct=self.correct[mask], pred=pick(self.pred), tie=pick(self.tie), log_probs=pick(self.log_probs),
            nll=pick(self.nll), brier=pick(self.brier), confidence=pick(self.confidence), num_values=self.num_values,
        )

    def prob_of(self, values: np.ndarray) -> np.ndarray | None:
        """``p(values[i])`` per query (``None`` for non-probabilistic scores)."""
        if self.log_probs is None:
            if self.pred is None and self.nll is not None:  # chance
                return np.full(values.shape[0], 1.0 / self.num_values)
            return None
        return np.exp(np.take_along_axis(self.log_probs, np.asarray(values, dtype=np.int64)[:, None], axis=1)[:, 0])


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    shifted = x - m
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def score_logits(logits: np.ndarray, targets: np.ndarray, *, probabilistic: bool) -> QueryScores:
    """Score query logits ``[n, V]`` against integer targets ``[n]``.

    Predictions use deterministic argmax (first maximal index); a tie is any query
    whose maximum logit is attained by more than one value.
    """
    x = np.asarray(logits, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("logits must be [n, V]")
    t = np.asarray(targets, dtype=np.int64)
    n, V = x.shape
    if t.shape != (n,) or (n and (t.min() < 0 or t.max() >= V)):
        raise ValueError("targets must be [n] values in 0..V-1")
    if not np.all(np.isfinite(x)):
        raise ValueError("logits must be finite")
    pred = np.argmax(x, axis=1) if n else np.zeros(0, dtype=np.int64)
    tie = (np.sum(x == x.max(axis=1, keepdims=True), axis=1) > 1).astype(np.float64) if n else np.zeros(0)
    correct = (pred == t).astype(np.float64)
    if not probabilistic:
        return QueryScores(correct, pred, tie, None, None, None, None, V)
    log_probs = _log_softmax(x) if n else np.zeros((0, V))
    probs = np.exp(log_probs)
    nll = -log_probs[np.arange(n), t]
    brier = (probs**2).sum(axis=1) - 2.0 * probs[np.arange(n), t] + 1.0
    return QueryScores(correct, pred, tie, log_probs, nll, brier, probs.max(axis=1) if n else np.zeros(0), V)


def chance_scores(n: int, V: int) -> QueryScores:
    """Analytical uniform predictor: expectations ``1/V``, ``log V``, ``1 - 1/V``."""
    return QueryScores(
        correct=np.full(n, 1.0 / V),
        pred=None,
        tie=None,
        log_probs=None,
        nll=np.full(n, math.log(V)),
        brier=np.full(n, 1.0 - 1.0 / V),
        confidence=np.full(n, 1.0 / V),
        num_values=V,
    )


def ece_parts(confidence: np.ndarray, correct: np.ndarray, bins: int = ECE_BINS) -> tuple[float, int]:
    """``(sum_b |sum correct_b - sum confidence_b|, n)``; ``ECE = first / n``.

    Equal-width bins on ``[0, 1]``; confidence 1.0 falls in the last bin.
    """
    conf = np.asarray(confidence, dtype=np.float64)
    corr = np.asarray(correct, dtype=np.float64)
    idx = np.minimum((conf * bins).astype(np.int64), bins - 1)
    total = math.fsum(
        abs(exact_sum(corr[idx == b]) - exact_sum(conf[idx == b])) for b in range(bins) if np.any(idx == b)
    )
    return total, int(conf.size)


def metric_parts(scores: QueryScores, name: str) -> tuple[float | None, int]:
    """``(numerator, denominator)`` of one query metric (numerator ``None`` = N/A)."""
    n = scores.size
    if name == "accuracy":
        return exact_sum(scores.correct), n
    if name == "tie_frequency":
        return (None if scores.tie is None else exact_sum(scores.tie)), n
    if name == "nll":
        return (None if scores.nll is None else exact_sum(scores.nll)), n
    if name == "brier":
        return (None if scores.brier is None else exact_sum(scores.brier)), n
    if name == "ece":
        if scores.confidence is None:
            return None, n
        return ece_parts(scores.confidence, scores.correct)
    raise KeyError(name)


def wrong_value_parts(scores: QueryScores, wrong_values: np.ndarray) -> tuple[float | None, int]:
    """Rate of predicting ``wrong_values`` (rows with ``wrong_values < 0`` excluded)."""
    ok = np.asarray(wrong_values) >= 0
    n = int(ok.sum())
    if scores.pred is None:
        return (n / scores.num_values if scores.nll is not None else None), n
    return float(np.sum(scores.pred[ok] == np.asarray(wrong_values)[ok])), n


# ---------------------------------------------------------------------------
# Episode query views and natural-stream strata
# ---------------------------------------------------------------------------


def previous_stable_values(episode: EpisodeData) -> np.ndarray:
    """Per event: the stable value of its key before that key's most recent permanent
    change (``-1`` before any permanent change).

    The simulator logs the post-update stable value, so the old value of a
    ``PERMANENT`` observation is the stable value logged at the key's previous event.
    """
    key = episode.key_id
    stable = episode.private_array("stable_value")
    transition = episode.private_array("transition")
    out = np.full(episode.length, -1, dtype=np.int64)
    last_stable: dict[int, int] = {}
    previous: dict[int, int] = {}
    perm = int(TransitionKind.PERMANENT)
    for t in range(episode.length):
        k = int(key[t])
        if k < 0:
            continue
        if int(transition[t]) == perm:
            previous[k] = last_stable[k]
        out[t] = previous.get(k, -1)
        last_stable[k] = int(stable[t])
    return out


_QUERY_FIELDS = (
    "in_temp_mode", "perm_change_obs_age", "intervening_temp_since_perm", "reversion_obs_age", "events_since_last_obs",
)


@dataclass(frozen=True, eq=False)
class EpisodeQueries:
    """Scored queries of one episode (rows sorted by event index)."""

    episode_id: str
    stream_hash: str
    length: int
    event_index: np.ndarray
    kind: np.ndarray
    target: np.ndarray
    previous_stable: np.ndarray
    private: Mapping[str, np.ndarray]
    scores: QueryScores

    @classmethod
    def build(
        cls,
        episode: EpisodeData,
        stream_hash: str,
        *,
        logits: np.ndarray | None,
        probabilistic: bool,
        num_values: int,
        previous_stable: np.ndarray | None = None,
    ) -> "EpisodeQueries":
        """``logits`` are the query-row logits in event order (``None`` for chance)."""
        kind = episode.kind
        idx = np.flatnonzero((kind == QUERY_CURRENT) | (kind == QUERY_STABLE))
        target = episode.private_array("target")[idx]
        if logits is None:
            scores = chance_scores(idx.size, num_values)
        else:
            if logits.shape[0] != idx.size:
                raise ValueError(f"{episode.episode_id}: {logits.shape[0]} logit rows for {idx.size} queries")
            scores = score_logits(logits, target, probabilistic=probabilistic)
        prev = previous_stable_values(episode) if previous_stable is None else previous_stable
        return cls(
            episode_id=episode.episode_id,
            stream_hash=stream_hash,
            length=episode.length,
            event_index=idx,
            kind=kind[idx],
            target=target,
            previous_stable=prev[idx],
            private={name: episode.private_array(name)[idx] for name in _QUERY_FIELDS},
            scores=scores,
        )


def _in_bin(x: np.ndarray, lo: int, hi: int | None) -> np.ndarray:
    return (x >= lo) if hi is None else ((x >= lo) & (x <= hi))


def conditional_strata(q: EpisodeQueries) -> list[tuple[str, np.ndarray, bool]]:
    """``(stratum, query mask, report wrong-old-value)`` for event-aligned strata.

    Strata overlap by design: permanent-change age and temporary/reversion status are
    independent axes (research.md 8.2).
    """
    stable = q.kind == QUERY_STABLE
    current = q.kind == QUERY_CURRENT
    temp = q.private["in_temp_mode"]
    age = q.private["perm_change_obs_age"]
    clean = ~q.private["intervening_temp_since_perm"]
    rev = q.private["reversion_obs_age"]
    esl = q.private["events_since_last_obs"]
    recent = (age >= 1) & (age <= RECENT_PERMANENT_MAX_AGE)
    regime = stable & ~temp
    out: list[tuple[str, np.ndarray, bool]] = [
        ("stable_regime", regime, False),
        ("ordinary_stable", regime & ~recent, False),
        ("recent_permanent", regime & recent, True),
        ("active_temporary", stable & temp, False),
        ("rapid_tracking", current & temp, False),
    ]
    out += [(f"post_reversion/{lab}", stable & _in_bin(rev, lo, hi), False) for lab, lo, hi in POST_REVERSION_BINS]
    out += [(f"post_permanent_all/{lab}", stable & _in_bin(age, lo, hi), True) for lab, lo, hi in POST_PERMANENT_BINS]
    out += [(f"post_permanent_clean/{lab}", stable & clean & _in_bin(age, lo, hi), True) for lab, lo, hi in POST_PERMANENT_BINS]
    out += [(f"global_event_age/{lab}", stable & _in_bin(esl, lo, hi), False) for lab, lo, hi in GLOBAL_EVENT_AGE_BINS]
    return out


def _query_metric_records(
    ctx: RecordContext,
    q: EpisodeQueries,
    mask: np.ndarray,
    *,
    stratum: str,
    horizon: int,
    window: tuple[int, int],
    wrong_old: bool,
    stream_hash: str,
    metrics: Sequence[str] = QUERY_METRICS,
) -> list[dict[str, Any]]:
    sub = q.scores.subset(mask)
    common = dict(episode_id=q.episode_id, horizon=horizon, window_start=window[0], window_end=window[1], stratum=stratum, stream_hash=stream_hash)
    out = []
    for name in metrics:
        num, den = metric_parts(sub, name)
        out.append(ctx.record(metric_name=name, numerator=num, denominator=den, **common))
    if wrong_old:
        num, den = wrong_value_parts(sub, q.previous_stable[mask])
        out.append(ctx.record(metric_name="wrong_old_value_rate", numerator=num, denominator=den, **common))
    return out


def window_bounds(horizon: int) -> dict[str, tuple[int, int]]:
    """Cumulative and terminal-quarter windows of a horizon prefix."""
    return {"all": (0, horizon), "final_quarter": (3 * horizon // 4, horizon)}


def quarter_bounds(horizon: int) -> list[tuple[str, int, int]]:
    return [(f"Q{i + 1}", i * horizon // 4, (i + 1) * horizon // 4) for i in range(4)]


def natural_episode_records(
    ctx: RecordContext,
    q: EpisodeQueries,
    *,
    horizons: Sequence[int],
    quarter_horizon: int | None,
    stream_hashes: Mapping[int, str] | None = None,
    strata_horizons: Sequence[int] | None = None,
    window_metrics: Sequence[str] = QUERY_METRICS,
    strata_metrics: Sequence[str] = QUERY_METRICS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Window records (``all``, ``final_quarter``, stream quarters) and conditional
    stratum records for every horizon prefix of one episode.

    Returns ``(episode_records, stratum_records)``. Stream quarters are emitted only
    for ``quarter_horizon`` (the maximum horizon of a single-pass evaluation). Records
    of horizon ``H`` carry ``stream_hashes[H]`` (the hash of the length-``H`` prefix);
    the default is ``q.stream_hash`` for every horizon. Conditional strata are
    emitted for ``strata_horizons`` only (default: every horizon). ``window_metrics``
    and ``strata_metrics`` select the query metrics written per window and stratum.
    """
    episode_records: list[dict[str, Any]] = []
    stratum_records: list[dict[str, Any]] = []
    qtypes = (("stable", QUERY_STABLE), ("current", QUERY_CURRENT))
    for H in horizons:
        if H > q.length:
            raise ValueError(f"horizon {H} exceeds episode length {q.length}")
        in_h = q.event_index < H
        h_hash = q.stream_hash if stream_hashes is None else stream_hashes[H]
        windows = [(name, lo, hi) for name, (lo, hi) in window_bounds(H).items()]
        if quarter_horizon is not None and H == quarter_horizon:
            windows += quarter_bounds(H)
        for wname, lo, hi in windows:
            in_w = (q.event_index >= lo) & (q.event_index < hi)
            for qname, qkind in qtypes:
                episode_records += _query_metric_records(
                    ctx, q, in_w & (q.kind == qkind), stratum=f"{wname}_{qname}", horizon=H, window=(lo, hi), wrong_old=False,
                    stream_hash=h_hash, metrics=window_metrics,
                )
        if strata_horizons is not None and H not in strata_horizons:
            continue
        for stratum, mask, wrong_old in conditional_strata(q):
            stratum_records += _query_metric_records(
                ctx, q, in_h & mask, stratum=stratum, horizon=H, window=(0, H), wrong_old=wrong_old, stream_hash=h_hash,
                metrics=strata_metrics,
            )
    return episode_records, stratum_records


def horizon_drop_record(
    ctx: RecordContext, q: EpisodeQueries, *, long_horizon: int, short_horizon: int, stream_hash: str | None = None
) -> dict[str, Any]:
    """``A_stable(final_quarter_long) - A_stable(final_quarter_short)`` for one episode
    (denominator 0 if either window has no stable query)."""
    accs = []
    for H in (long_horizon, short_horizon):
        lo, hi = window_bounds(H)["final_quarter"]
        mask = (q.kind == QUERY_STABLE) & (q.event_index >= lo) & (q.event_index < hi)
        accs.append(exact_sum(q.scores.correct[mask]) / mask.sum() if mask.any() else None)
    valid = accs[0] is not None and accs[1] is not None
    lo, hi = window_bounds(long_horizon)["final_quarter"]
    return ctx.record(
        episode_id=q.episode_id,
        horizon=long_horizon,
        window_start=lo,
        window_end=hi,
        stratum="horizon_drop",
        metric_name="horizon_drop",
        numerator=(accs[0] - accs[1]) if valid else None,
        denominator=1 if valid else 0,
        stream_hash=q.stream_hash if stream_hash is None else stream_hash,
        reference_horizon=short_horizon,
    )


# ---------------------------------------------------------------------------
# Long-horizon online diagnostics: slow state and gates
# ---------------------------------------------------------------------------


def latent_stable_at(episode: EpisodeData, t: int) -> np.ndarray:
    """Latent stable value of every key after events ``[0, t)`` (``-1`` if unseen)."""
    K = episode.num_keys
    last = np.full(K, -1, dtype=np.int64)
    keys = episode.key_id[:t]
    np.maximum.at(last, keys[keys >= 0], np.flatnonzero(keys >= 0))
    stable = episode.private_array("stable_value")
    return np.where(last >= 0, stable[np.maximum(last, 0)], -1)


def slow_state_parts(bank: np.ndarray, codebook: np.ndarray, stable: np.ndarray) -> tuple[float, np.ndarray]:
    """``(||bank||_F, per-key read residuals ||bank c_k - e_{stable_k}||_2)`` for one
    stream; keys with unknown stable value are excluded."""
    bank = np.asarray(bank, dtype=np.float64)
    reads = np.asarray(codebook, dtype=np.float64) @ bank.T  # [K, V]
    known = stable >= 0
    target = np.zeros_like(reads)
    target[np.flatnonzero(known), stable[known]] = 1.0
    residual = np.linalg.norm(reads - target, axis=1)[known]
    return float(np.linalg.norm(bank)), residual


def slow_state_records(
    ctx: RecordContext, *, episode_id: str, stream_hash: str, checkpoint: int, bank: np.ndarray, codebook: np.ndarray, stable: np.ndarray, bank_name: str
) -> list[dict[str, Any]]:
    norm, residual = slow_state_parts(bank, codebook, stable)
    common = dict(episode_id=episode_id, horizon=checkpoint, window_start=0, window_end=checkpoint, stratum=f"slow_state/t{checkpoint}", stream_hash=stream_hash, bank=bank_name)
    out = [ctx.record(metric_name="frobenius_norm", numerator=None, denominator=1, value=norm, **common)]
    for label, q in RESIDUAL_QUANTILES:
        val = float(np.quantile(residual, q)) if residual.size else None
        out.append(ctx.record(metric_name=f"read_residual_{label}", numerator=None, denominator=int(residual.size), value=val, **common))
    return out


def gate_classes(transition: np.ndarray, perm_change_obs_age: np.ndarray) -> np.ndarray:
    """Post-hoc class index into ``GATE_CLASSES`` per observation (-1 for non-observe).

    ``ordinary``: ``NORMAL`` with permanent-change age ``-1`` or ``>= 17``;
    ``permanent_continue``: ``NORMAL`` with age ``2..16``.
    """
    tr = np.asarray(transition)
    age = np.asarray(perm_change_obs_age)
    out = np.full(tr.shape, -1, dtype=np.int64)
    normal = tr == int(TransitionKind.NORMAL)
    recent = (age >= 2) & (age <= RECENT_PERMANENT_MAX_AGE)
    out[tr == int(TransitionKind.INITIAL)] = GATE_CLASSES.index("initial")
    out[normal & ~recent] = GATE_CLASSES.index("ordinary")
    out[normal & recent] = GATE_CLASSES.index("permanent_continue")
    out[tr == int(TransitionKind.TEMP_START)] = GATE_CLASSES.index("temp_start")
    out[tr == int(TransitionKind.TEMP_CONTINUE)] = GATE_CLASSES.index("temp_continue")
    out[tr == int(TransitionKind.TEMP_END)] = GATE_CLASSES.index("temp_end")
    out[tr == int(TransitionKind.PERMANENT)] = GATE_CLASSES.index("permanent")
    return out


def _gate_metric_records(ctx: RecordContext, g: np.ndarray, *, stratum: str, common: Mapping[str, Any], write_mass: bool) -> list[dict[str, Any]]:
    n = int(g.size)
    out = [
        ctx.record(metric_name="gate_mean", numerator=exact_sum(g), denominator=n, stratum=stratum, **common),
        ctx.record(metric_name="gate_low_fraction", numerator=float(np.sum(g < GATE_LOW)), denominator=n, stratum=stratum, **common),
        ctx.record(metric_name="gate_high_fraction", numerator=float(np.sum(g > GATE_HIGH)), denominator=n, stratum=stratum, **common),
    ]
    if write_mass:
        out.append(ctx.record(metric_name="write_mass_per_1000_obs", numerator=1000.0 * exact_sum(g), denominator=n, stratum=stratum, **common))
    return out


def gate_episode_records(
    ctx: RecordContext,
    *,
    episode_id: str,
    stream_hashes: Mapping[int, str],
    gate: np.ndarray,
    observe: np.ndarray,
    classes: np.ndarray,
    horizons: Sequence[int],
) -> list[dict[str, Any]]:
    """Mean gate, saturation fractions, write mass per 1,000 observations, and
    per-transition-class gate summaries for each horizon prefix of one episode."""
    out = []
    for H in horizons:
        obs = observe[:H]
        common = dict(episode_id=episode_id, horizon=H, window_start=0, window_end=H, stream_hash=stream_hashes[H])
        out += _gate_metric_records(ctx, gate[:H][obs], stratum="observe/all", common=common, write_mass=True)
        for c, name in enumerate(GATE_CLASSES):
            sel = obs & (classes[:H] == c)
            out += _gate_metric_records(ctx, gate[:H][sel], stratum=f"gate_class/{name}", common=common, write_mass=False)
    return out


def never_changed_share(episodes: Iterable[EpisodeData], window: tuple[int, int] | None = None) -> dict[str, Any]:
    """Share of stable queries whose key had no permanent change before the query
    (private ``perm_change_obs_age < 0``), pooled over episodes. ``window`` restricts
    the count to queries with event index in ``[start, end)``."""
    num = den = 0
    for ep in episodes:
        sel = ep.kind == QUERY_STABLE
        if window is not None:
            idx = np.arange(ep.length)
            sel &= (idx >= window[0]) & (idx < window[1])
        num += int((sel & (ep.private_array("perm_change_obs_age") < 0)).sum())
        den += int(sel.sum())
    return {"numerator": num, "denominator": den, "value": num / den if den else None}


def mix_episode_records(
    ctx: RecordContext,
    *,
    episode_id: str,
    stream_hashes: Mapping[int, str],
    mix: np.ndarray,
    observe: np.ndarray,
    classes: np.ndarray,
    horizons: Sequence[int],
) -> list[dict[str, Any]]:
    """Mean source mix ``a`` of the two-path memory (``mix_mean``) over all observations
    and per transition class, for each horizon prefix of one episode."""
    out = []
    for H in horizons:
        obs = observe[:H]
        common = dict(episode_id=episode_id, horizon=H, window_start=0, window_end=H, stream_hash=stream_hashes[H])
        strata = [("observe/all", obs)] + [(f"gate_class/{name}", obs & (classes[:H] == c)) for c, name in enumerate(GATE_CLASSES)]
        for stratum, sel in strata:
            out.append(ctx.record(metric_name="mix_mean", numerator=exact_sum(mix[:H][sel]), denominator=int(sel.sum()),
                                  stratum=stratum, **common))
    return out


class GateEvidenceAccumulator:
    """Pooled gate value by (transition class, evidence bin ``round(r_new)``, observed
    agreement ``m_f >= 0.5``) for Figure 5. Features come from the diagnostic ``z``,
    which is the gate input before any feature mask (``pre_mask_features=True``)."""

    def __init__(self, R: int) -> None:
        self.R = int(R)
        self.sum = np.zeros((len(GATE_CLASSES), self.R, 2))
        self.count = np.zeros((len(GATE_CLASSES), self.R, 2), dtype=np.int64)

    def add(self, gate: np.ndarray, r_new: np.ndarray, m_f: np.ndarray, classes: np.ndarray) -> None:
        sel = classes >= 0
        c = classes[sel]
        r = np.clip(np.rint(r_new[sel]).astype(np.int64), 1, self.R) - 1
        a = (m_f[sel] >= 0.5).astype(np.int64)
        np.add.at(self.sum, (c, r, a), gate[sel].astype(np.float64))
        np.add.at(self.count, (c, r, a), 1)

    def records(self, ctx: RecordContext, *, horizon: int) -> list[dict[str, Any]]:
        out = []
        for c, name in enumerate(GATE_CLASSES):
            for r in range(self.R):
                for a in (0, 1):
                    n = int(self.count[c, r, a])
                    if n == 0:
                        continue
                    out.append(
                        ctx.record(
                            episode_id=POOLED_EPISODE_ID, horizon=horizon, window_start=0, window_end=horizon,
                            stratum=f"gate_evidence/{name}/r{r + 1}/agree{a}", metric_name="gate_mean",
                            numerator=float(self.sum[c, r, a]), denominator=n, stream_hash=None,
                            pre_mask_features=True, evidence_bin=r + 1, agreement=bool(a), gate_class=name,
                        )
                    )
        return out


def temp_start_vs_permanent_gate_gap(g_temp_start: np.ndarray, g_permanent: np.ndarray) -> dict[str, Any]:
    """Leak check (M13): ``TEMP_START`` and ``PERMANENT`` observations have identically
    distributed public histories, so their mean gates should agree. Welch ``z`` over
    observations; ``warning`` if ``|z| > 3``."""
    a = np.asarray(g_temp_start, dtype=np.float64)
    b = np.asarray(g_permanent, dtype=np.float64)
    if a.size < 2 or b.size < 2:
        return {"diff": None, "se": None, "z": None, "warning": False, "n_temp_start": int(a.size), "n_permanent": int(b.size)}
    diff = float(a.mean() - b.mean())
    se = float(math.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
    if se == 0.0:
        z = 0.0 if diff == 0.0 else math.copysign(math.inf, diff)
    else:
        z = diff / se
    return {
        "diff": diff,
        "se": se,
        "z": z if math.isfinite(z) else None,
        "warning": bool(abs(z) > GATE_GAP_Z_WARNING),
        "n_temp_start": int(a.size),
        "n_permanent": int(b.size),
    }


def neural_vs_bayes_ceiling_check(
    neural: EpisodeMatrix,
    bayes: EpisodeMatrix,
    *,
    suite: str,
    environment: str,
    id_environment: str,
) -> dict[str, Any]:
    """Leak check (M13): warn if a neural method beats ``bayes_known_exact`` on ID
    natural-stream final-quarter stable accuracy beyond bootstrap noise.

    Applies ONLY to ID natural streams: targeted and idle-gap suites deliberately
    contain designs outside the Bayesian prior (e.g. ``D = 16``).
    """
    if suite != "natural" or environment != id_environment:
        raise ValueError("neural_vs_bayes_ceiling_check applies only to ID natural streams")
    result = paired_bootstrap(neural, bayes)
    return {"warning": bool(result.ci_low is not None and result.ci_low > 0), **_bootstrap_brief(result)}


def _bootstrap_brief(result: BootstrapResult) -> dict[str, Any]:
    return {"diff": result.estimate, "ci": [result.ci_low, result.ci_high], "dropped_draws": result.dropped_draws}


# ---------------------------------------------------------------------------
# Targeted stability-plasticity suite
# ---------------------------------------------------------------------------


def adaptation_delay(correct_new: Sequence[bool], *, window: int = DELAY_WINDOW, confirm: int = DELAY_CONFIRM_PROBES) -> tuple[float, bool]:
    """Earliest 1-indexed probe ``d`` in ``1..window`` whose stable prediction equals the
    new value at probes ``d .. d + confirm - 1``. Probes beyond the window confirm
    late delays (probes 17 and 18 confirm ``d = 15, 16``). Returns ``(delay, censored)``;
    a censored case is capped at ``float(window)``."""
    c = np.asarray(correct_new, dtype=bool)
    if c.size < window + confirm - 1:
        raise ValueError(f"need at least {window + confirm - 1} probes, got {c.size}")
    for d in range(1, window + 1):
        if c[d - 1 : d - 1 + confirm].all():
            return float(d), False
    return float(window), True


def temporary_retention(correct_old: Sequence[bool], burst_length: int) -> float:
    """Fraction of probes ``1..D`` whose stable prediction equals the old value."""
    c = np.asarray(correct_old, dtype=np.float64)
    if not 1 <= burst_length <= c.size:
        raise ValueError("burst_length must be in 1..len(probes)")
    return exact_sum(c[:burst_length]) / burst_length


def aggregate_temporary_retention(per_case: Mapping[tuple[int, int], Sequence[float]]) -> dict[str, Any]:
    """A7 rule: average per-case retention within each ``(D, distractor_count)`` cell,
    then take the unweighted mean over the 12 ID-range cells (``D in {1, 2, 4, 8}``,
    ``distractor_count in {0, 8, 32}``). ``D = 16`` is reported separately."""
    cells = {cell: exact_sum(v) / len(v) for cell, v in per_case.items() if len(v)}
    h2_cells = [(D, dc) for D in H2_BURSTS for dc in H2_DISTRACTOR_COUNTS]
    missing = [c for c in h2_cells if c not in cells]
    d16 = [cells[c] for c in cells if c[0] == OUT_OF_RANGE_BURST]
    return {
        "h2_temporary_retention": None if missing else math.fsum(cells[c] for c in h2_cells) / len(h2_cells),
        "missing_cells": missing,
        "cells": {f"D{D}/dc{dc}": v for (D, dc), v in sorted(cells.items())},
        "out_of_range_D16": math.fsum(d16) / len(d16) if d16 else None,
        "out_of_range_D16_cells": {f"D16/dc{dc}": cells[(16, dc)] for (D, dc) in sorted(cells) if D == OUT_OF_RANGE_BURST},
    }


def restricted_mean_delay(delays: Sequence[float], censored: Sequence[bool], *, window: int = DELAY_WINDOW) -> dict[str, Any]:
    """Restricted mean over the fixed window (censored cases count as ``window``) and
    the censoring fraction; never the mean of successful cases alone."""
    d = np.asarray(delays, dtype=np.float64)
    c = np.asarray(censored, dtype=bool)
    if d.shape != c.shape:
        raise ValueError("delays and censored must align")
    if np.any(d > window) or np.any(d < 1) or np.any(c & (d != window)):
        raise ValueError(f"delays must be in 1..{window}, censored cases capped at {window}")
    n = int(d.size)
    return {
        "restricted_mean_delay": exact_sum(d) / n if n else None,
        "censoring_fraction": float(c.sum()) / n if n else None,
        "n_cases": n,
        "n_censored": int(c.sum()),
    }


# ---------------------------------------------------------------------------
# Paired-prefix and idle-gap suites
# ---------------------------------------------------------------------------


def mixture_metrics(scores: QueryScores, v_old: np.ndarray, v_new: np.ndarray) -> dict[str, np.ndarray | None]:
    """Pre-divergence branch-mixture metrics per probe:
    ``NLL_mix = -0.5 log p(v_old) - 0.5 log p(v_new)``,
    ``acc_mix = 0.5 [argmax == v_old] + 0.5 [argmax == v_new]``, confidence
    ``max_v p(v)`` and entropy ``H(p)`` (probability metrics ``None`` if N/A)."""
    v_old = np.asarray(v_old, dtype=np.int64)
    v_new = np.asarray(v_new, dtype=np.int64)
    if scores.pred is None:
        acc = np.full(scores.size, 1.0 / scores.num_values)
    else:
        acc = 0.5 * (scores.pred == v_old) + 0.5 * (scores.pred == v_new)
    if scores.log_probs is not None:
        lp = scores.log_probs
        rows = np.arange(scores.size)
        nll_mix = -0.5 * lp[rows, v_old] - 0.5 * lp[rows, v_new]
        probs = np.exp(lp)
        entropy = -(probs * lp).sum(axis=1)
        confidence = probs.max(axis=1)
    elif scores.nll is not None:  # chance
        V = scores.num_values
        nll_mix = np.full(scores.size, math.log(V))
        entropy = np.full(scores.size, math.log(V))
        confidence = np.full(scores.size, 1.0 / V)
    else:
        nll_mix = entropy = confidence = None
    return {"nll_mix": nll_mix, "acc_mix": acc.astype(np.float64), "confidence": confidence, "entropy": entropy}


def idle_gap_summary(correct: np.ndarray, pred: np.ndarray | None, nll: np.ndarray | None, gaps: Sequence[int]) -> dict[int, dict[str, tuple[float | None, int]]]:
    """Per gap ``G``: ``(numerator, denominator)`` of accuracy, NLL, conditional
    retention given a correct ``G = 0`` prediction, its coverage, and prediction
    persistence ``[pred_G == pred_0]``. Arrays are ``[cases, gaps]`` with gap 0 first."""
    gaps = list(gaps)
    if gaps[0] != 0:
        raise ValueError("gaps must start with G = 0")
    correct = np.asarray(correct, dtype=np.float64)
    n = int(correct.shape[0])
    base = correct[:, 0] == 1.0
    out: dict[int, dict[str, tuple[float | None, int]]] = {}
    for j, G in enumerate(gaps):
        row: dict[str, tuple[float | None, int]] = {
            "accuracy": (exact_sum(correct[:, j]), n),
            "nll": ((exact_sum(nll[:, j]) if nll is not None else None), n),
            "conditional_retention": (float(np.sum(correct[base, j])), int(base.sum())),
            "conditional_coverage": (float(base.sum()), n),
            "persistence": ((float(np.sum(pred[:, j] == pred[:, 0])) if pred is not None else None), n),
        }
        out[G] = row
    return out


def summarize_records(records: Iterable[Mapping[str, Any]], **match: Any) -> dict[str, float | int | None]:
    """Macro (mean of per-record values) and micro (ratio of sums) over matching
    records with a positive denominator."""
    rows = [r for r in records if all(r.get(k) == v for k, v in match.items()) and r["denominator"] > 0]
    vals = [r["value"] for r in rows if r["value"] is not None]
    nums = [r["numerator"] for r in rows if r["numerator"] is not None]
    den = sum(r["denominator"] for r in rows if r["numerator"] is not None)
    return {
        "macro": math.fsum(vals) / len(vals) if vals else None,
        "micro": math.fsum(nums) / den if den else None,
        "episodes": len(rows),
    }
