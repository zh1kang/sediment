"""Two-way paired bootstrap over (training seed x episode) and hypothesis decisions.

Per-episode metrics are held as ``EpisodeMatrix`` (``numerator [S, E]``,
``denominator [S, E]``). An entry is valid when ``denominator > 0``; invalid
entries (empty strata, missing seeds) are masked, never scored as zero.

Each bootstrap draw resamples ``S`` seed indices and ``E`` episode indices
independently with replacement and averages the paired difference over the valid
resampled ``(s, e)`` entries. A draw with no valid entry is dropped and counted in
``dropped_draws``. A deterministic comparator (``S_B == 1``) is broadcast across the
learned seeds; two learned methods are paired by matching seed. Pure NumPy.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sediment.rng import STATISTICS_SEED

N_BOOT = 5000
CONFIDENCE = 0.95
_DRAW_CHUNK = 250  # draws per vectorized block; fixed so results do not depend on memory

H1_THRESHOLD_PP = 2.0
H2_RETENTION_THRESHOLD_PP = 2.0
H2_DELAY_MARGIN = 1.0
# Protocol 1.1.0 (amendment section 5).
H3_MIN_EFFECT_PP = 1.0
EQUIVALENCE_MARGIN_PP = 2.0
H4_FINAL_QUARTER_HORIZONS: tuple[int, ...] = (4096, 16384)


@dataclass(frozen=True, eq=False)
class EpisodeMatrix:
    """Per-(seed, episode) ratio components. ``seeds`` is ``(None,)`` for a
    deterministic method; ``denominator == 0`` marks an invalid entry."""

    numerator: np.ndarray
    denominator: np.ndarray
    seeds: tuple[int | None, ...]
    episode_ids: tuple[str, ...]
    label: str = ""

    def __post_init__(self) -> None:
        num = np.asarray(self.numerator, dtype=np.float64)
        den = np.asarray(self.denominator, dtype=np.float64)
        if num.ndim != 2 or num.shape != den.shape:
            raise ValueError("numerator and denominator must both be [S, E]")
        if num.shape != (len(self.seeds), len(self.episode_ids)):
            raise ValueError(f"shape {num.shape} does not match seeds x episodes ({len(self.seeds)}, {len(self.episode_ids)})")
        if len(set(self.episode_ids)) != len(self.episode_ids) or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds and episode ids must be unique")
        if np.any(den < 0) or not np.all(np.isfinite(num[den > 0])):
            raise ValueError("denominators must be >= 0 and valid numerators finite")
        num = np.where(den > 0, num, 0.0)
        object.__setattr__(self, "numerator", num)
        object.__setattr__(self, "denominator", den)

    @classmethod
    def from_values(
        cls,
        values: np.ndarray,
        *,
        valid: np.ndarray | None = None,
        seeds: Sequence[int | None] | None = None,
        episode_ids: Sequence[str] | None = None,
        label: str = "",
    ) -> "EpisodeMatrix":
        """Per-entry values with unit weight (``valid`` defaults to finite entries)."""
        values = np.atleast_2d(np.asarray(values, dtype=np.float64))
        mask = np.isfinite(values) if valid is None else np.asarray(valid, dtype=bool) & np.isfinite(values)
        S, E = values.shape
        return cls(
            numerator=np.where(mask, values, 0.0),
            denominator=mask.astype(np.float64),
            seeds=tuple(seeds) if seeds is not None else ((None,) if S == 1 else tuple(range(S))),
            episode_ids=tuple(episode_ids) if episode_ids is not None else tuple(str(e) for e in range(E)),
            label=label,
        )

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]],
        *,
        episode_ids: Sequence[str],
        seeds: Sequence[int | None] | None = None,
        label: str = "",
        **match: Any,
    ) -> "EpisodeMatrix":
        """Collect matching metric records (one per seed and episode).

        ``match`` filters on record fields (e.g. ``method_id``, ``stratum``,
        ``metric_name``, ``horizon``). Missing (seed, episode) pairs stay invalid. A
        matching record with a null numerator and positive denominator (a metric that
        does not apply, such as NLL for ``table_threshold``) raises ``ValueError``.
        """
        rows = [r for r in records if all(r.get(k) == v for k, v in match.items())]
        if seeds is None:
            seeds = sorted({r["seed"] for r in rows}, key=lambda s: (s is not None, s if s is not None else 0))
        seed_pos = {s: i for i, s in enumerate(seeds)}
        ep_pos = {e: j for j, e in enumerate(episode_ids)}
        num = np.zeros((len(seeds), len(episode_ids)))
        den = np.zeros_like(num)
        seen: set[tuple[int, int]] = set()
        for r in rows:
            if r["seed"] not in seed_pos or r["episode_id"] not in ep_pos:
                continue
            key = (seed_pos[r["seed"]], ep_pos[r["episode_id"]])
            if key in seen:
                raise ValueError(f"duplicate record for seed {r['seed']!r}, episode {r['episode_id']!r} matching {match}")
            seen.add(key)
            if r["denominator"] > 0 and r["numerator"] is None:
                raise ValueError(f"metric {r.get('metric_name')!r} is not applicable to {r.get('method_id')!r}")
            if r["denominator"] > 0:
                num[key], den[key] = float(r["numerator"]), float(r["denominator"])
        return cls(num, den, tuple(seeds), tuple(episode_ids), label=label)

    @property
    def num_seeds(self) -> int:
        return len(self.seeds)

    @property
    def num_episodes(self) -> int:
        return len(self.episode_ids)

    @property
    def valid(self) -> np.ndarray:
        return self.denominator > 0

    @property
    def value(self) -> np.ndarray:
        """Per-entry ratio; ``nan`` where invalid."""
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.valid, self.numerator / np.where(self.valid, self.denominator, 1.0), np.nan)

    def observed_seeds(self) -> tuple[int | None, ...]:
        """Seeds with at least one valid episode."""
        return tuple(s for s, row in zip(self.seeds, self.valid) if row.any())

    def macro_mean(self) -> float | None:
        """Mean over valid entries (per-episode macro average pooled over seeds)."""
        v = self.valid
        return float(self.value[v].mean()) if v.any() else None

    def micro_mean(self) -> float | None:
        """Ratio of sums over valid entries (query-weighted)."""
        den = float(self.denominator.sum())
        return float(self.numerator.sum()) / den if den > 0 else None

    def per_seed_macro(self) -> dict[str, float | None]:
        out: dict[str, float | None] = {}
        for s, vals, ok in zip(self.seeds, self.value, self.valid):
            out[str(s)] = float(vals[ok].mean()) if ok.any() else None
        return out


@dataclass(frozen=True)
class BootstrapResult:
    """Paired bootstrap summary. ``estimate`` and the interval are on the raw metric
    scale (``A - B``, or ``A`` alone); ``*_pp`` helpers scale proportions by 100."""

    label_a: str
    label_b: str | None
    pairing: str  # single | seed_matched | broadcast
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    confidence: float
    n_boot: int
    dropped_draws: int
    statistics_seed: int
    mean_a: float | None
    mean_b: float | None
    micro_a: float | None
    micro_b: float | None
    micro_diff: float | None
    per_seed_a: dict[str, float | None]
    per_seed_b: dict[str, float | None] | None
    seeds_a: tuple[int | None, ...]
    observed_seeds_a: tuple[int | None, ...]
    valid_episodes: int
    total_episodes: int
    validity_mismatches: int
    valid_episodes_per_seed: dict[str, int]
    stratified: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def coverage(self) -> float:
        return self.valid_episodes / self.total_episodes if self.total_episodes else 0.0

    @property
    def estimate_pp(self) -> float | None:
        return None if self.estimate is None else 100.0 * self.estimate

    @property
    def ci_pp(self) -> tuple[float | None, float | None]:
        return (
            None if self.ci_low is None else 100.0 * self.ci_low,
            None if self.ci_high is None else 100.0 * self.ci_high,
        )

    def to_dict(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in self.__dataclass_fields__}
        out["seeds_a"] = [s for s in self.seeds_a]
        out["observed_seeds_a"] = [s for s in self.observed_seeds_a]
        out["coverage"] = self.coverage
        out["estimate_pp"] = self.estimate_pp
        out["ci_pp"] = list(self.ci_pp)
        return out


def _rng(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(int(seed))))


def _masked_mean(values: np.ndarray, valid: np.ndarray, axis: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    total = np.where(valid, values, 0.0).sum(axis=axis)
    count = valid.sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan), count


def _point(values: np.ndarray, valid: np.ndarray, groups: list[np.ndarray] | None) -> float | None:
    if groups is None:
        return float(values[valid].mean()) if valid.any() else None
    means = []
    for g in groups:
        v = valid[:, g]
        if not v.any():
            return None
        means.append(values[:, g][v].mean())
    return float(np.mean(means))


def paired_bootstrap(
    a: EpisodeMatrix,
    b: EpisodeMatrix | None = None,
    *,
    n_boot: int = N_BOOT,
    seed: int = STATISTICS_SEED,
    confidence: float = CONFIDENCE,
    episode_strata: Sequence[Any] | None = None,
) -> BootstrapResult:
    """Two-way paired bootstrap of ``mean(A - B)`` (or ``mean(A)`` if ``b`` is None).

    ``episode_strata`` (one label per episode) switches to a stratified statistic: the
    unweighted mean over strata of each stratum's masked mean, with episodes
    resampled within their stratum (used for the 12-cell H2 retention rule).
    """
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    values_a, valid = a.value, a.valid
    pairing = "single"
    values_b = None
    mismatches = 0
    if b is not None:
        if b.episode_ids != a.episode_ids:
            raise ValueError("paired comparison needs identical episode ids in identical order")
        if b.num_seeds == 1 and b.seeds == (None,):
            values_b = np.broadcast_to(b.value, values_a.shape)
            valid_b = np.broadcast_to(b.valid, valid.shape)
            pairing = "broadcast"
        elif b.seeds == a.seeds:
            values_b, valid_b = b.value, b.valid
            pairing = "seed_matched"
        else:
            raise ValueError(f"cannot pair seeds {a.seeds} with {b.seeds}; learned methods pair by matching seed")
        mismatches = int(np.sum(valid != valid_b))
        valid = valid & valid_b
    diff = values_a - values_b if values_b is not None else values_a
    diff = np.where(valid, diff, 0.0)

    S, E = diff.shape
    groups: list[np.ndarray] | None = None
    if episode_strata is not None:
        labels = list(episode_strata)
        if len(labels) != E:
            raise ValueError("episode_strata needs one label per episode")
        order = list(dict.fromkeys(labels))
        groups = [np.array([j for j, lab in enumerate(labels) if lab == g], dtype=np.int64) for g in order]

    rng = _rng(seed)
    stats: list[np.ndarray] = []
    dropped = 0
    remaining = n_boot
    while remaining > 0:
        nb = min(_DRAW_CHUNK, remaining)
        remaining -= nb
        s_idx = rng.integers(0, S, size=(nb, S))
        if groups is None:
            e_idx = rng.integers(0, E, size=(nb, E))
            sub = diff[s_idx[:, :, None], e_idx[:, None, :]]
            ok = valid[s_idx[:, :, None], e_idx[:, None, :]]
            stat, count = _masked_mean(sub, ok, (1, 2))
            good = count > 0
        else:
            per_group = []
            good = np.ones(nb, dtype=bool)
            for g in groups:
                e_idx = g[rng.integers(0, len(g), size=(nb, len(g)))]
                sub = diff[s_idx[:, :, None], e_idx[:, None, :]]
                ok = valid[s_idx[:, :, None], e_idx[:, None, :]]
                m, count = _masked_mean(sub, ok, (1, 2))
                good &= count > 0
                per_group.append(m)
            stat = np.mean(np.stack(per_group), axis=0)
        dropped += int(np.sum(~good))
        stats.append(stat[good])
    draws = np.concatenate(stats) if stats else np.empty(0)
    tail = 100.0 * (1.0 - confidence) / 2.0
    ci_low = ci_high = None
    if draws.size:
        lo, hi = np.percentile(draws, [tail, 100.0 - tail])
        ci_low, ci_high = float(lo), float(hi)

    a_valid_only = EpisodeMatrix(np.where(valid, a.numerator, 0.0), np.where(valid, a.denominator, 0.0), a.seeds, a.episode_ids)
    micro_a = a_valid_only.micro_mean()
    mean_b = micro_b = micro_diff = None
    per_seed_b = None
    if b is not None:
        b_num = np.broadcast_to(b.numerator, valid.shape) if pairing == "broadcast" else b.numerator
        b_den = np.broadcast_to(b.denominator, valid.shape) if pairing == "broadcast" else b.denominator
        den_b = float(np.where(valid, b_den, 0.0).sum())
        micro_b = float(np.where(valid, b_num, 0.0).sum()) / den_b if den_b > 0 else None
        mean_b = _point(values_b, valid, groups)
        micro_diff = None if micro_a is None or micro_b is None else micro_a - micro_b
        per_seed_b = b.per_seed_macro()
    return BootstrapResult(
        label_a=a.label,
        label_b=None if b is None else b.label,
        pairing=pairing,
        estimate=_point(diff, valid, groups),
        ci_low=ci_low,
        ci_high=ci_high,
        confidence=confidence,
        n_boot=n_boot,
        dropped_draws=dropped,
        statistics_seed=seed,
        mean_a=_point(values_a, valid, groups),
        mean_b=mean_b,
        micro_a=micro_a,
        micro_b=micro_b,
        micro_diff=micro_diff,
        per_seed_a=a.per_seed_macro(),
        per_seed_b=per_seed_b,
        seeds_a=a.seeds,
        observed_seeds_a=a.observed_seeds(),
        valid_episodes=int(valid.any(axis=0).sum()),
        total_episodes=E,
        validity_mismatches=mismatches,
        valid_episodes_per_seed={str(s): int(valid[i].sum()) for i, s in enumerate(a.seeds)},
        stratified=groups is not None,
    )


# ---------------------------------------------------------------------------
# Hypothesis decisions (FINAL_PLAN.md 1.1; amendment 1.1.0, section 5)
# ---------------------------------------------------------------------------
#
# Statuses: ``supported``, ``not_supported``, ``incomplete`` (research.md 9), plus
# ``practically_inconclusive`` (positive interval below the minimum effect),
# ``not_evaluated_h1_not_supported`` (H4 of 1.1.0 is conditional on H1),
# ``practically_equivalent`` / ``not_shown_equivalent`` (equivalence margin), and
# ``descriptive`` (a reported difference without a decision threshold, H1-rule of 1.1.0).
#
# ``missing_records`` lists every expected (method, config, seed, stratum, episode)
# record of the endpoint that is absent. The caller computes it against the manifest;
# a record with zero queries in its stratum is present. Any absence makes the decision
# ``incomplete``.

INCOMPLETE = "incomplete"
PRACTICALLY_INCONCLUSIVE = "practically_inconclusive"
H4_NOT_EVALUATED = "not_evaluated_h1_not_supported"
DESCRIPTIVE = "descriptive"
DECISION_STATUSES: tuple[str, ...] = (
    "supported", "not_supported", INCOMPLETE, PRACTICALLY_INCONCLUSIVE, H4_NOT_EVALUATED,
    "practically_equivalent", "not_shown_equivalent", DESCRIPTIVE,
)


def _missing_seeds(result: BootstrapResult, expected_seeds: Iterable[int]) -> list[int]:
    """Expected seeds absent from the comparison or with fewer valid paired episodes
    than another seed.

    Streams are shared across seeds, so validity differs between seeds only when
    records of a seed (or of its paired comparator seed) are absent. This guard cannot
    see an episode that is absent for every seed; ``missing_records`` covers that.
    """
    counts = result.valid_episodes_per_seed
    full = max(counts.values(), default=0)
    return sorted(s for s in expected_seeds if full == 0 or counts.get(str(s), 0) < full)


def _completeness(results: Sequence[BootstrapResult], expected_seeds: Iterable[int],
                  missing_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    expected = list(expected_seeds)
    seeds = sorted({s for r in results for s in _missing_seeds(r, expected)})
    records = [dict(m) for m in missing_records]
    return {"missing_seeds": seeds, "missing_records": records, "incomplete": bool(seeds or records)}


def _summary(result: BootstrapResult) -> dict[str, Any]:
    return {
        "estimate": result.estimate,
        "estimate_pp": result.estimate_pp,
        "ci": [result.ci_low, result.ci_high],
        "ci_pp": list(result.ci_pp),
        "coverage": result.coverage,
        "dropped_draws": result.dropped_draws,
        "pairing": result.pairing,
    }


def _decision_fields(c: Mapping[str, Any]) -> dict[str, Any]:
    """``missing_seeds`` always; ``missing_records`` only when a record is absent."""
    out: dict[str, Any] = {"missing_seeds": c["missing_seeds"]}
    if c["missing_records"]:
        out["missing_records"] = c["missing_records"]
    return out


def evaluate_h1(
    result: BootstrapResult,
    *,
    expected_seeds: Iterable[int],
    missing_records: Sequence[Mapping[str, Any]],
    threshold_pp: float = H1_THRESHOLD_PP,
    hypothesis: str = "H1",
    practically_inconclusive: bool = False,
) -> dict[str, Any]:
    """Primary: ``proposed - selected baseline >= threshold_pp`` and the 95% CI excludes 0.

    With ``practically_inconclusive`` (protocol 1.1.0, amendment section 5) a CI above 0
    with an estimate below ``threshold_pp`` is ``practically_inconclusive`` instead of
    ``not_supported``."""
    c = _completeness([result], expected_seeds, missing_records)
    if c["incomplete"] or result.estimate is None or result.ci_low is None:
        status = INCOMPLETE
    elif result.ci_low <= 0:
        status = "not_supported"
    elif result.estimate_pp >= threshold_pp:
        status = "supported"
    else:
        status = PRACTICALLY_INCONCLUSIVE if practically_inconclusive else "not_supported"
    return {"hypothesis": hypothesis, "status": status, **_decision_fields(c), "threshold_pp": threshold_pp, **_summary(result)}


def describe_difference(
    result: BootstrapResult,
    *,
    expected_seeds: Iterable[int],
    missing_records: Sequence[Mapping[str, Any]],
    hypothesis: str,
) -> dict[str, Any]:
    """A reported difference with its 95% CI and no decision threshold (H1-rule of
    protocol 1.1.0): ``descriptive``, or ``incomplete`` if an expected record is absent."""
    c = _completeness([result], expected_seeds, missing_records)
    status = INCOMPLETE if c["incomplete"] or result.estimate is None or result.ci_low is None else DESCRIPTIVE
    return {"hypothesis": hypothesis, "status": status, **_decision_fields(c), **_summary(result)}


def per_seed_differences(a: EpisodeMatrix, b: EpisodeMatrix) -> dict[str, float | None]:
    """Mean of ``A - B`` over the episodes valid for both, per seed of ``A``. A
    deterministic ``B`` (``seeds == (None,)``) is broadcast; learned methods pair by seed."""
    if b.episode_ids != a.episode_ids:
        raise ValueError("paired comparison needs identical episode ids in identical order")
    if b.seeds == (None,):
        values_b, valid_b = np.broadcast_to(b.value, a.value.shape), np.broadcast_to(b.valid, a.valid.shape)
    elif b.seeds == a.seeds:
        values_b, valid_b = b.value, b.valid
    else:
        raise ValueError(f"cannot pair seeds {a.seeds} with {b.seeds}; learned methods pair by matching seed")
    valid = a.valid & valid_b
    out: dict[str, float | None] = {}
    for i, s in enumerate(a.seeds):
        ok = valid[i]
        out[str(s)] = float((a.value[i, ok] - values_b[i, ok]).mean()) if ok.any() else None
    return out


def evaluate_h2(
    retention: BootstrapResult,
    delay: BootstrapResult,
    *,
    expected_seeds: Iterable[int],
    missing_records: Sequence[Mapping[str, Any]],
    retention_threshold_pp: float = H2_RETENTION_THRESHOLD_PP,
    delay_margin: float = H2_DELAY_MARGIN,
) -> dict[str, Any]:
    """Temporary retention improves by ``>= 2 pp`` and restricted mean adaptation delay
    (``A - B``, in designated-key observations) is at most ``+1.0`` worse."""
    c = _completeness([retention, delay], expected_seeds, missing_records)
    if c["incomplete"] or retention.estimate is None or delay.estimate is None:
        status = INCOMPLETE
    else:
        ok = retention.estimate_pp >= retention_threshold_pp and delay.estimate <= delay_margin
        status = "supported" if ok else "not_supported"
    return {
        "hypothesis": "H2",
        "status": status,
        **_decision_fields(c),
        "retention_threshold_pp": retention_threshold_pp,
        "delay_margin": delay_margin,
        "temporary_retention": _summary(retention),
        "restricted_mean_delay": _summary(delay),
    }


def evaluate_h3(
    result: BootstrapResult,
    *,
    expected_seeds: Iterable[int],
    missing_records: Sequence[Mapping[str, Any]],
    min_effect_pp: float | None = None,
    hypothesis: str = "H3",
) -> dict[str, Any]:
    """``proposed - ablation`` on the primary endpoint with a positive 95% CI.

    With ``min_effect_pp`` (protocol 1.1.0) the estimate must also reach that size; a
    positive interval with a smaller estimate is ``practically_inconclusive``."""
    c = _completeness([result], expected_seeds, missing_records)
    if c["incomplete"] or result.ci_low is None or result.estimate is None:
        status = INCOMPLETE
    elif result.ci_low <= 0:
        status = "not_supported"
    elif min_effect_pp is not None and result.estimate_pp < min_effect_pp:
        status = PRACTICALLY_INCONCLUSIVE
    else:
        status = "supported"
    out = {"hypothesis": hypothesis, "status": status, **_decision_fields(c), **_summary(result)}
    if min_effect_pp is not None:
        out["min_effect_pp"] = min_effect_pp
    return out


def evaluate_h4(
    final_quarter_max: BootstrapResult,
    later_windows: Mapping[str, BootstrapResult],
    *,
    expected_seeds: Iterable[int],
    missing_records: Sequence[Mapping[str, Any]],
    other_final_quarters: Mapping[str, BootstrapResult] | None = None,
    h1_status: str | None = None,
    horizon_drop: Mapping[str, BootstrapResult] | None = None,
    idle_gap: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The advantage holds at the maximum horizon (positive 95% CI on the final
    quarter) and is not confined to early windows (positive point difference in every
    later stream window, e.g. ``Q2..Q4``). ``horizon_drop`` and idle-gap retention are
    attached as descriptive characterization.

    Protocol 1.1.0 adds ``other_final_quarters`` (each needs a positive 95% CI too,
    e.g. the final quarter at 4,096 events) and ``h1_status``: H4 can be ``supported``
    only if H1 is; otherwise its status is ``not_evaluated_h1_not_supported`` and the
    numbers are still reported (``criteria_met``)."""
    others = dict(other_final_quarters or {})
    c = _completeness([final_quarter_max, *others.values(), *later_windows.values()], expected_seeds, missing_records)
    holds = final_quarter_max.ci_low is not None and final_quarter_max.ci_low > 0
    holds_other = {name: r.ci_low is not None and r.ci_low > 0 for name, r in others.items()}
    late = {name: r.estimate for name, r in later_windows.items()}
    not_confined = bool(late) and all(v is not None and v > 0 for v in late.values())
    criteria = holds and all(holds_other.values()) and not_confined
    if c["incomplete"] or final_quarter_max.ci_low is None or any(r.ci_low is None for r in others.values()):
        status = INCOMPLETE
    elif h1_status is not None and h1_status == INCOMPLETE:
        status = INCOMPLETE
    elif h1_status is not None and h1_status != "supported":
        status = H4_NOT_EVALUATED
    else:
        status = "supported" if criteria else "not_supported"
    out = {
        "hypothesis": "H4",
        "status": status,
        **_decision_fields(c),
        "holds_at_max_horizon": holds,
        "not_confined_to_early_windows": not_confined,
        "final_quarter_max_horizon": _summary(final_quarter_max),
        "later_window_estimates": late,
        "horizon_drop": {k: _summary(v) for k, v in (horizon_drop or {}).items()},
        "idle_gap": dict(idle_gap or {}),
    }
    if others or h1_status is not None:
        out["holds_at_other_horizons"] = holds_other
        out["other_final_quarters"] = {k: _summary(v) for k, v in others.items()}
        out["criteria_met"] = criteria
        out["conditional_on_h1"] = h1_status is not None
        out["h1_status"] = h1_status
    return out


def evaluate_equivalence(
    result: BootstrapResult,
    *,
    expected_seeds: Iterable[int],
    missing_records: Sequence[Mapping[str, Any]],
    margin_pp: float,
    hypothesis: str = "equivalence",
) -> dict[str, Any]:
    """``practically_equivalent`` if the 95% CI of ``A - B`` lies inside
    ``[-margin_pp, +margin_pp]``; otherwise ``not_shown_equivalent``."""
    c = _completeness([result], expected_seeds, missing_records)
    if c["incomplete"] or result.ci_low is None:
        status = INCOMPLETE
    else:
        lo, hi = result.ci_pp
        status = "practically_equivalent" if -margin_pp <= lo and hi <= margin_pp else "not_shown_equivalent"
    return {"hypothesis": hypothesis, "status": status, **_decision_fields(c), "margin_pp": margin_pp, **_summary(result)}
