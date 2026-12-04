"""Deterministic diagnostic suites (FINAL_PLAN.md section 4.4).

Every suite starts with the standard warm-up, scripts the designated key ``k*``, and
fills the gaps with distractor observations of keys ``!= k*`` under the environment's
transition law. Branches of one case share the seed, so codebooks, warm-up,
distractors, and query positions are bit-identical across branches. Scripted
choices (``k*`` and the changed values) come from the ``design`` substream.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from sediment.config import DEFAULT_IDLE_GAP_LENGTHS, EnvironmentConfig
from sediment.data.events import EpisodeData, EventKind
from sediment.data.generator import (
    LatentSimulator,
    episode_id_for,
    generate_episode,
    sample_other_key,
    sample_other_value,
    start_episode,
)
from sediment.rng import EpisodeStreams

_QUERY_STABLE = int(EventKind.QUERY_STABLE)

BRANCHES = ("permanent", "temporary")

# Paired-prefix ambiguity suite
PAIRED_PREFIX_M = (1, 2, 4, 8)
PAIRED_PRE_CHANGE_OBS = 4
PAIRED_DISTRACTORS = 4
PAIRED_POST_DIVERGENCE_CYCLES = 4

# Targeted stability-plasticity suite
TARGETED_BURSTS = (1, 2, 4, 8, 16)
TARGETED_DISTRACTOR_COUNTS = (0, 8, 32)
TARGETED_PRE_CHANGE_OBS = 4
TARGETED_PROBES = 32

# Long idle-gap retention suite
IDLE_GAP_KEY_MODES = ("orthogonal_qr", "random_unit")
IDLE_GAP_WRITE_COUNTS = (4, 8)
IDLE_GAP_OVERRIDE = (False, True)
IDLE_GAP_LENGTHS = DEFAULT_IDLE_GAP_LENGTHS
IDLE_GAP_SPACING = 4
IDLE_GAP_OVERRIDE_OBS = 4


@dataclass(frozen=True)
class _Design:
    designated_key: int
    v_old: int
    v_new: int


def _distract(sim: LatentSimulator, key_rng: np.random.Generator, k_star: int, count: int) -> None:
    for _ in range(count):
        sim.observe_natural(sample_other_key(key_rng, sim.env.K, k_star))


def _begin(env: EnvironmentConfig, streams: EpisodeStreams) -> tuple[LatentSimulator, np.ndarray, np.ndarray, _Design, np.random.Generator, np.random.Generator]:
    sim, codebook, codebook_wide = start_episode(env, streams)
    design_rng = streams.rng("design")
    k_star = int(design_rng.integers(0, env.K))
    v_old = sim.stable[k_star]
    v_new = sample_other_value(design_rng, env.V, v_old)
    return sim, codebook, codebook_wide, _Design(k_star, v_old, v_new), design_rng, streams.rng("key_select")


def _check_branch(branch: str) -> None:
    if branch not in BRANCHES:
        raise ValueError(f"branch must be one of {BRANCHES}, got {branch!r}")


def _changed_observation(sim: LatentSimulator, branch: str, k_star: int, j: int, v_new: int, duration: int) -> None:
    """Designated observation ``j`` (1-based) after the change."""
    if branch == "permanent":
        if j == 1:
            sim.observe_permanent(k_star, v_new)
        else:
            sim.observe_normal(k_star)
    elif j == 1:
        sim.observe_temp_start(k_star, v_new, duration)
    elif sim.temp[k_star]:
        sim.observe_temporary_step(k_star)
    else:
        sim.observe_normal(k_star)


# ---------------------------------------------------------------------------
# Paired-prefix ambiguity suite
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PairedPrefixCase:
    m: int
    case_index: int
    episode_index: str
    designated_key: int
    v_old: int
    v_new: int
    divergence_event_index: int
    probe_event_indices: tuple[int, ...]
    permanent: EpisodeData
    temporary: EpisodeData


def paired_prefix_episode_index(m: int, case_index: int) -> str:
    return f"paired/m{m}/{case_index}"


def paired_prefix_branch(
    env: EnvironmentConfig, *, master_seed: int, split: str, m: int, case_index: int, branch: str
) -> EpisodeData:
    """One branch: warm-up, 4 pre-change ``k*`` observations, ``m`` shared changed
    observations, then 4 post-divergence cycles. Every designated observation is
    preceded by 4 distractors; every changed-phase observation is followed by
    ``QUERY_STABLE(k*)``. The divergence event is changed observation ``m + 1``."""
    _check_branch(branch)
    if m < 1:
        raise ValueError("m must be >= 1")
    episode_index = paired_prefix_episode_index(m, case_index)
    streams = EpisodeStreams(master_seed, split, env.name, episode_index)
    sim, codebook, codebook_wide, design, _, key_rng = _begin(env, streams)
    k = design.designated_key
    for _ in range(PAIRED_PRE_CHANGE_OBS):
        _distract(sim, key_rng, k, PAIRED_DISTRACTORS)
        sim.observe_normal(k)
    probes: list[int] = []
    divergence = -1
    for j in range(1, m + PAIRED_POST_DIVERGENCE_CYCLES + 1):
        _distract(sim, key_rng, k, PAIRED_DISTRACTORS)
        if j == m + 1:
            divergence = sim.t
        _changed_observation(sim, branch, k, j, design.v_new, duration=m)
        probes.append(sim.t)
        sim.query(_QUERY_STABLE, k)
    metadata = {
        "suite": "paired_prefix",
        "branch": branch,
        "m": m,
        "case_index": case_index,
        "designated_key": k,
        "v_old": design.v_old,
        "v_new": design.v_new,
        "divergence_event_index": divergence,
        "probe_event_indices": tuple(probes),
    }
    return sim.build(
        episode_id=f"{episode_id_for(split, env.name, episode_index)}#{branch}",
        streams=streams,
        codebook=codebook,
        codebook_wide=codebook_wide,
        metadata=metadata,
    )


def iter_paired_prefix_suite(
    env: EnvironmentConfig,
    *,
    master_seed: int,
    split: str,
    num_cases: int = 128,
    m_values: Sequence[int] = PAIRED_PREFIX_M,
) -> Iterator[PairedPrefixCase]:
    for m in m_values:
        for c in range(num_cases):
            perm = paired_prefix_branch(env, master_seed=master_seed, split=split, m=m, case_index=c, branch="permanent")
            temp = paired_prefix_branch(env, master_seed=master_seed, split=split, m=m, case_index=c, branch="temporary")
            md = perm.metadata
            if md["probe_event_indices"] != temp.metadata["probe_event_indices"]:
                raise AssertionError("paired-prefix branches must share query positions")
            yield PairedPrefixCase(
                m=m,
                case_index=c,
                episode_index=paired_prefix_episode_index(m, c),
                designated_key=md["designated_key"],
                v_old=md["v_old"],
                v_new=md["v_new"],
                divergence_event_index=md["divergence_event_index"],
                probe_event_indices=md["probe_event_indices"],
                permanent=perm,
                temporary=temp,
            )


def generate_paired_prefix_suite(env: EnvironmentConfig, *, master_seed: int, split: str, num_cases: int = 128, m_values: Sequence[int] = PAIRED_PREFIX_M) -> list[PairedPrefixCase]:
    return list(iter_paired_prefix_suite(env, master_seed=master_seed, split=split, num_cases=num_cases, m_values=m_values))


# ---------------------------------------------------------------------------
# Targeted stability-plasticity suite
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TargetedCase:
    burst_length: int
    distractor_count: int
    case_index: int
    episode_index: str
    designated_key: int
    v_old: int
    v_new: int
    probe_event_indices: tuple[int, ...]
    permanent: EpisodeData
    temporary: EpisodeData


def targeted_episode_index(burst_length: int, distractor_count: int, case_index: int) -> str:
    return f"targeted/D{burst_length}/dc{distractor_count}/{case_index}"


def targeted_branch(
    env: EnvironmentConfig,
    *,
    master_seed: int,
    split: str,
    burst_length: int,
    distractor_count: int,
    case_index: int,
    branch: str,
) -> EpisodeData:
    """Warm-up, 4 pre-change ``k*`` observations, then exactly 32 post-change
    designated observations, each preceded by ``distractor_count`` distractors and
    followed by ``QUERY_STABLE(k*)``. Permanent: all 32 emit ``v_new``. Temporary:
    probes ``1..D`` emit ``v_new``, probe ``D+1`` reverts, ``D+2..32`` emit ``v_old``."""
    _check_branch(branch)
    if not 1 <= burst_length < TARGETED_PROBES:
        raise ValueError(f"burst_length must be in 1..{TARGETED_PROBES - 1}")
    if distractor_count < 0:
        raise ValueError("distractor_count must be >= 0")
    episode_index = targeted_episode_index(burst_length, distractor_count, case_index)
    streams = EpisodeStreams(master_seed, split, env.name, episode_index)
    sim, codebook, codebook_wide, design, _, key_rng = _begin(env, streams)
    k = design.designated_key
    for _ in range(TARGETED_PRE_CHANGE_OBS):
        _distract(sim, key_rng, k, distractor_count)
        sim.observe_normal(k)
    probes: list[int] = []
    for j in range(1, TARGETED_PROBES + 1):
        _distract(sim, key_rng, k, distractor_count)
        _changed_observation(sim, branch, k, j, design.v_new, duration=burst_length)
        probes.append(sim.t)
        sim.query(_QUERY_STABLE, k)
    metadata = {
        "suite": "targeted",
        "branch": branch,
        "burst_length": burst_length,
        "distractor_count": distractor_count,
        "case_index": case_index,
        "designated_key": k,
        "v_old": design.v_old,
        "v_new": design.v_new,
        "probe_event_indices": tuple(probes),
    }
    return sim.build(
        episode_id=f"{episode_id_for(split, env.name, episode_index)}#{branch}",
        streams=streams,
        codebook=codebook,
        codebook_wide=codebook_wide,
        metadata=metadata,
    )


def iter_targeted_suite(
    env: EnvironmentConfig,
    *,
    master_seed: int,
    split: str,
    num_cases: int = 128,
    burst_lengths: Sequence[int] = TARGETED_BURSTS,
    distractor_counts: Sequence[int] = TARGETED_DISTRACTOR_COUNTS,
) -> Iterator[TargetedCase]:
    for D in burst_lengths:
        for dc in distractor_counts:
            for c in range(num_cases):
                kwargs = dict(master_seed=master_seed, split=split, burst_length=D, distractor_count=dc, case_index=c)
                perm = targeted_branch(env, branch="permanent", **kwargs)
                temp = targeted_branch(env, branch="temporary", **kwargs)
                md = perm.metadata
                if md["probe_event_indices"] != temp.metadata["probe_event_indices"] or perm.length != temp.length:
                    raise AssertionError("targeted branches must share event count and query positions")
                yield TargetedCase(
                    burst_length=D,
                    distractor_count=dc,
                    case_index=c,
                    episode_index=targeted_episode_index(D, dc, c),
                    designated_key=md["designated_key"],
                    v_old=md["v_old"],
                    v_new=md["v_new"],
                    probe_event_indices=md["probe_event_indices"],
                    permanent=perm,
                    temporary=temp,
                )


def generate_targeted_suite(
    env: EnvironmentConfig,
    *,
    master_seed: int,
    split: str,
    num_cases: int = 128,
    burst_lengths: Sequence[int] = TARGETED_BURSTS,
    distractor_counts: Sequence[int] = TARGETED_DISTRACTOR_COUNTS,
) -> list[TargetedCase]:
    return list(
        iter_targeted_suite(
            env, master_seed=master_seed, split=split, num_cases=num_cases,
            burst_lengths=burst_lengths, distractor_counts=distractor_counts,
        )
    )


# ---------------------------------------------------------------------------
# Long idle-gap retention suite
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IdleGapSpec:
    key_mode: str
    write_count: int
    pre_gap_override: bool
    case_index: int

    @property
    def episode_index(self) -> str:
        return f"idle/{self.key_mode}/W{self.write_count}/override{int(self.pre_gap_override)}/{self.case_index}"


@dataclass(frozen=True, eq=False)
class IdleGapCase:
    spec: IdleGapSpec
    designated_key: int
    v0: int
    gap_start: int  # event index of the first gap event
    episodes: dict[int, EpisodeData]  # standalone episode per gap length G


def idle_gap_episode_id(split: str, env_name: str, episode_index: str, probe_gaps: Sequence[int]) -> str:
    """Episode id of an idle-gap stream: ``#multi`` for one stream probed at several
    gaps (the evaluated form), ``#G<gap>`` for a standalone single-gap stream."""
    gaps = list(probe_gaps)
    gap_tag = "multi" if len(gaps) > 1 else f"G{gaps[0]}"
    return f"{episode_id_for(split, env_name, episode_index)}#{gap_tag}"


def idle_gap_episode(
    env: EnvironmentConfig,
    spec: IdleGapSpec,
    *,
    master_seed: int,
    split: str,
    probe_gaps: Sequence[int],
) -> EpisodeData:
    """Warm-up (2 observations of ``(k*, v0)``); ``W - 2`` additional normal
    observations of ``(k*, v0)`` (where ``v0`` is the key's initial stable value,
    giving ``W`` total stable observations with no permanent-change ambiguity) each
    preceded by 4 distractors; for the override arm, 4 un-reverted temporary
    observations each preceded by 4 distractors; then a distractor-only gap of
    ``max(probe_gaps)`` events with ``QUERY_STABLE(k*)`` emitted when the gap reaches
    each length in ``probe_gaps``.

    ``probe_gaps=(G,)`` gives the standalone gap-``G`` episode. Because queries never
    change latent state or consume generator randomness, a multi-probe episode has the
    same observation subsequence as every standalone episode."""
    gaps = tuple(sorted(set(int(g) for g in probe_gaps)))
    if not gaps or gaps[0] < 0:
        raise ValueError("probe_gaps must be non-empty and non-negative")
    if spec.write_count < 2:
        raise ValueError("write_count must be >= 2 (includes the 2 warm-up observations)")
    env_k = dataclasses.replace(env, key_mode=spec.key_mode)
    streams = EpisodeStreams(master_seed, split, env.name, spec.episode_index)
    sim, codebook, codebook_wide, design, design_rng, key_rng = _begin(env_k, streams)
    k = design.designated_key
    v0 = design.v_old  # initial stable value of k* (already observed twice in warm-up)
    v_temp = sample_other_value(design_rng, env.V, v0)
    for _ in range(spec.write_count - 2):
        _distract(sim, key_rng, k, IDLE_GAP_SPACING)
        sim.observe_normal(k)
    if spec.pre_gap_override:
        for j in range(1, IDLE_GAP_OVERRIDE_OBS + 1):
            _distract(sim, key_rng, k, IDLE_GAP_SPACING)
            if j == 1:
                sim.observe_temp_start(k, v_temp, IDLE_GAP_OVERRIDE_OBS)
            else:
                sim.observe_temporary_step(k)
    gap_start = sim.t
    probes: list[int] = []
    pending = list(gaps)
    for g in range(gaps[-1] + 1):
        while pending and pending[0] == g:
            pending.pop(0)
            probes.append(sim.t)
            sim.query(_QUERY_STABLE, k)
        if g < gaps[-1]:
            sim.observe_natural(sample_other_key(key_rng, env.K, k))
    metadata = {
        "suite": "idle_gap",
        "key_mode": spec.key_mode,
        "write_count": spec.write_count,
        "pre_gap_override": spec.pre_gap_override,
        "case_index": spec.case_index,
        "designated_key": k,
        "v0": v0,
        "v_initial": design.v_old,
        "v_temp": v_temp if spec.pre_gap_override else None,
        "gap_start": gap_start,
        "probe_gaps": gaps,
        "probe_event_indices": tuple(probes),
    }
    return sim.build(
        episode_id=idle_gap_episode_id(split, env.name, spec.episode_index, gaps),
        streams=streams,
        codebook=codebook,
        codebook_wide=codebook_wide,
        metadata=metadata,
    )


def idle_gap_specs(
    num_cases: int = 64,
    key_modes: Sequence[str] = IDLE_GAP_KEY_MODES,
    write_counts: Sequence[int] = IDLE_GAP_WRITE_COUNTS,
    overrides: Sequence[bool] = IDLE_GAP_OVERRIDE,
) -> list[IdleGapSpec]:
    return [
        IdleGapSpec(key_mode, W, ov, c)
        for key_mode in key_modes
        for W in write_counts
        for ov in overrides
        for c in range(num_cases)
    ]


def iter_idle_gap_suite(
    env: EnvironmentConfig,
    *,
    master_seed: int,
    split: str,
    num_cases: int = 64,
    gaps: Sequence[int] = IDLE_GAP_LENGTHS,
    key_modes: Sequence[str] = IDLE_GAP_KEY_MODES,
    write_counts: Sequence[int] = IDLE_GAP_WRITE_COUNTS,
    overrides: Sequence[bool] = IDLE_GAP_OVERRIDE,
) -> Iterator[IdleGapCase]:
    for spec in idle_gap_specs(num_cases, key_modes, write_counts, overrides):
        episodes = {
            G: idle_gap_episode(env, spec, master_seed=master_seed, split=split, probe_gaps=(G,)) for G in gaps
        }
        md = episodes[gaps[0]].metadata
        yield IdleGapCase(spec=spec, designated_key=md["designated_key"], v0=md["v0"], gap_start=md["gap_start"], episodes=episodes)


def generate_idle_gap_suite(
    env: EnvironmentConfig,
    *,
    master_seed: int,
    split: str,
    num_cases: int = 64,
    gaps: Sequence[int] = IDLE_GAP_LENGTHS,
    key_modes: Sequence[str] = IDLE_GAP_KEY_MODES,
    write_counts: Sequence[int] = IDLE_GAP_WRITE_COUNTS,
    overrides: Sequence[bool] = IDLE_GAP_OVERRIDE,
) -> list[IdleGapCase]:
    return list(
        iter_idle_gap_suite(
            env, master_seed=master_seed, split=split, num_cases=num_cases, gaps=gaps,
            key_modes=key_modes, write_counts=write_counts, overrides=overrides,
        )
    )


# ---------------------------------------------------------------------------
# Orthogonal-key natural streams
# ---------------------------------------------------------------------------


def orthogonal_episode_index(j: int) -> str:
    return f"orthogonal/{j}"


def generate_orthogonal_suite(
    env: EnvironmentConfig, *, master_seed: int, split: str, num_episodes: int, horizon: int
) -> list[EpisodeData]:
    """Natural streams with orthonormal keys (isolates policy from interference)."""
    if env.key_mode != "orthogonal_qr":
        raise ValueError("orthogonal suite requires key_mode 'orthogonal_qr'")
    return [
        generate_episode(env, horizon, master_seed=master_seed, split=split, episode_index=orthogonal_episode_index(j))
        for j in range(num_episodes)
    ]
