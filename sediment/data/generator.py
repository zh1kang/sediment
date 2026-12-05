"""Codebooks, the per-key latent simulator, natural episode generation, and stream hashes.

The simulator implements FINAL_PLAN.md sections 4.1-4.2 exactly. All randomness comes
from per-episode substreams that never depend on the requested horizon, so a short
stream equals the exact prefix of a longer stream with the same seed.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Callable

import numpy as np

from sediment.config import EnvironmentConfig
from sediment.data.events import (
    PRIVATE_BOOL_FIELDS,
    PRIVATE_FIELDS,
    STORED_PRIVATE_FIELDS,
    EpisodeData,
    EventKind,
    TransitionKind,
)
from sediment.rng import (
    EpisodeStreams,
    numpy_generator,
    train_episode_index,
    train_split_name,
)

UNIT_NORM_TOL = 1e-6
ORTHOGONALITY_TOL = 1e-5

_OBSERVE = int(EventKind.OBSERVE)
_QUERY_CURRENT = int(EventKind.QUERY_CURRENT)
_QUERY_STABLE = int(EventKind.QUERY_STABLE)
_INITIAL = int(TransitionKind.INITIAL)
_NORMAL = int(TransitionKind.NORMAL)
_TEMP_START = int(TransitionKind.TEMP_START)
_TEMP_CONTINUE = int(TransitionKind.TEMP_CONTINUE)
_TEMP_END = int(TransitionKind.TEMP_END)
_PERMANENT = int(TransitionKind.PERMANENT)
_NONE = int(TransitionKind.NONE)


# ---------------------------------------------------------------------------
# Codebooks
# ---------------------------------------------------------------------------


def _check_unit_norm(C: np.ndarray) -> None:
    err = float(np.max(np.abs(np.linalg.norm(C.astype(np.float64), axis=1) - 1.0)))
    if err >= UNIT_NORM_TOL:
        raise AssertionError(f"codebook rows are not unit norm (max error {err:.3e})")


def random_unit_codebook(rng: np.random.Generator, K: int, d_k: int) -> np.ndarray:
    """Gaussian rows in float64, L2-normalized, cast to float32. Any K is allowed."""
    Z = rng.standard_normal((K, d_k))
    C = (Z / np.linalg.norm(Z, axis=1, keepdims=True)).astype(np.float32)
    _check_unit_norm(C)
    return C


def orthogonal_qr_codebook(rng: np.random.Generator, K: int, d_k: int) -> np.ndarray:
    """K orthonormal rows from a reduced QR with the sign convention diag(R) >= 0."""
    if K > d_k:
        raise ValueError(f"orthogonal_qr requires K <= d_k, got K={K}, d_k={d_k}")
    A = rng.standard_normal((d_k, K))
    Q, R = np.linalg.qr(A, mode="reduced")
    signs = np.where(np.diag(R) >= 0, 1.0, -1.0)
    C = (Q * signs[None, :]).T.astype(np.float32)
    _check_unit_norm(C)
    C64 = C.astype(np.float64)
    err = float(np.max(np.abs(C64 @ C64.T - np.eye(K))))
    if err >= ORTHOGONALITY_TOL:
        raise AssertionError(f"orthogonal codebook violates max|C C^T - I| < {ORTHOGONALITY_TOL} (got {err:.3e})")
    return C


def clustered_codebook(rng: np.random.Generator, K: int, d_k: int, rho: float, num_clusters: int) -> np.ndarray:
    """Rows ``normalize(sqrt(rho) * c_{i mod n} + sqrt(1 - rho) * z_i)`` with Gaussian
    centers ``c`` and noise ``z``. Within-cluster cosine similarity concentrates at
    ``rho`` as ``d_k`` grows; keys in different clusters are nearly orthogonal."""
    centers = rng.standard_normal((num_clusters, d_k))
    noise = rng.standard_normal((K, d_k))
    Z = np.sqrt(rho) * centers[np.arange(K) % num_clusters] + np.sqrt(1.0 - rho) * noise
    C = (Z / np.linalg.norm(Z, axis=1, keepdims=True)).astype(np.float32)
    _check_unit_norm(C)
    return C


def make_codebook(env: EnvironmentConfig, rng: np.random.Generator) -> np.ndarray:
    if env.key_mode == "random_unit":
        return random_unit_codebook(rng, env.K, env.d_k)
    if env.key_mode == "orthogonal_qr":
        return orthogonal_qr_codebook(rng, env.K, env.d_k)
    if env.key_mode == "clustered":
        assert env.cluster_corr is not None and env.num_clusters is not None
        return clustered_codebook(rng, env.K, env.d_k, env.cluster_corr, env.num_clusters)
    raise ValueError(f"unknown key_mode {env.key_mode!r}")


# ---------------------------------------------------------------------------
# Visitation
# ---------------------------------------------------------------------------


def zipf_key_probabilities(ranks: np.ndarray, exponent: float) -> np.ndarray:
    """``p(key) ∝ rank(key)^-exponent`` with 1-based ranks."""
    weights = ranks.astype(np.float64) ** (-exponent)
    return weights / weights.sum()


def make_key_sampler(env: EnvironmentConfig, streams: EpisodeStreams) -> tuple[Callable[[], int], np.ndarray | None]:
    """Return a key sampler and, for zipf visitation, the per-key 1-based ranks."""
    key_rng = streams.rng("key_select")
    K = env.K
    exponent = env.zipf_exponent
    if exponent is None:
        return (lambda: int(key_rng.integers(0, K))), None
    ranks = streams.rng("visitation_ranks").permutation(K) + 1
    cdf = np.cumsum(zipf_key_probabilities(ranks, exponent)).tolist()

    def sample() -> int:
        return min(bisect.bisect_right(cdf, float(key_rng.random())), K - 1)

    return sample, ranks


def sample_other_key(rng: np.random.Generator, K: int, excluded: int) -> int:
    """Uniform over ``{0..K-1} \\ {excluded}``."""
    j = int(rng.integers(0, K - 1))
    return j + 1 if j >= excluded else j


def sample_other_value(rng: np.random.Generator, V: int, excluded: int) -> int:
    """Uniform over ``{0..V-1} \\ {excluded}``."""
    x = int(rng.integers(0, V - 1))
    return x + 1 if x >= excluded else x


# ---------------------------------------------------------------------------
# Latent simulator
# ---------------------------------------------------------------------------


class LatentSimulator:
    """Per-key latent state plus the event log of one episode.

    ``observe_natural`` applies the ID transition law using the ``transition`` and
    ``duration`` substreams. ``observe_permanent`` / ``observe_temp_start`` /
    ``observe_normal`` / ``observe_temporary_step`` apply scripted transitions for
    diagnostic suites with identical bookkeeping. ``query`` never changes latent state.
    """

    def __init__(
        self,
        env: EnvironmentConfig,
        initial_stable: np.ndarray,
        transition_rng: np.random.Generator,
        duration_rng: np.random.Generator,
    ) -> None:
        K = env.K
        init = [int(v) for v in initial_stable]
        if len(init) != K or not all(0 <= v < env.V for v in init):
            raise ValueError("initial_stable must hold K values in 0..V-1")
        self.env = env
        self._trng = transition_rng
        self._drng = duration_rng
        self.initial_stable = tuple(init)
        self.stable = list(init)
        self.current = list(init)
        self.temp = [False] * K
        self.remaining = [0] * K
        self.observations = [0] * K
        self.phase = [0] * K
        self.last_obs = [-1] * K
        self.perm_age = [-1] * K
        self.interv = [False] * K
        self.rev_age = [-1] * K
        self._log: dict[str, list[int]] = {
            name: [] for name in ("kind", "key_id", "value", *STORED_PRIVATE_FIELDS)
        }

    @property
    def t(self) -> int:
        return len(self._log["kind"])

    def latent_snapshot(self) -> tuple[tuple, ...]:
        return (
            tuple(self.stable), tuple(self.current), tuple(self.temp), tuple(self.remaining),
            tuple(self.observations), tuple(self.phase), tuple(self.last_obs), tuple(self.perm_age),
            tuple(self.interv), tuple(self.rev_age),
        )

    # -- bookkeeping -------------------------------------------------------

    def _append(self, kind: int, i: int, value: int, target: int, transition: int, esl: int) -> None:
        log = self._log
        log["kind"].append(kind)
        log["key_id"].append(i)
        log["value"].append(value)
        log["target"].append(target)
        log["transition"].append(transition)
        log["stable_value"].append(self.stable[i])
        log["current_value"].append(self.current[i])
        log["in_temp_mode"].append(self.temp[i])
        log["remaining_temp"].append(self.remaining[i])
        log["phase_id"].append(self.phase[i])
        log["local_observation_count"].append(self.observations[i])
        log["events_since_last_obs"].append(esl)
        log["perm_change_obs_age"].append(self.perm_age[i])
        log["intervening_temp_since_perm"].append(self.interv[i])
        log["reversion_obs_age"].append(self.rev_age[i])

    def _record_observe(self, i: int, transition: int, emitted: int) -> None:
        t = self.t
        prev = self.last_obs[i]
        esl = t - prev - 1 if prev >= 0 else -1
        self.observations[i] += 1
        if transition != _PERMANENT and self.perm_age[i] >= 1:
            self.perm_age[i] += 1
        self.last_obs[i] = t
        self._append(_OBSERVE, i, emitted, -1, transition, esl)

    # -- transitions -------------------------------------------------------

    def observe_initial(self, i: int) -> None:
        if self.temp[i] or self.observations[i] >= 2:
            raise RuntimeError("warm-up observations require a normal key observed at most once")
        self.current[i] = self.stable[i]
        self._record_observe(i, _INITIAL, self.stable[i])

    def observe_normal(self, i: int) -> None:
        if self.temp[i]:
            raise RuntimeError(f"key {i} is temporary; use observe_temporary_step")
        self.current[i] = self.stable[i]
        if self.rev_age[i] >= 0:
            self.rev_age[i] += 1
        self._record_observe(i, _NORMAL, self.stable[i])

    def observe_permanent(self, i: int, new_value: int) -> None:
        if self.temp[i]:
            raise RuntimeError(f"key {i} is temporary; a permanent change needs normal mode")
        if not 0 <= new_value < self.env.V or new_value == self.stable[i]:
            raise ValueError("permanent value must differ from the stable value")
        self.stable[i] = self.current[i] = new_value
        self.phase[i] += 1
        self.perm_age[i] = 1
        self.interv[i] = False
        self.rev_age[i] = -1
        self._record_observe(i, _PERMANENT, new_value)

    def observe_temp_start(self, i: int, temp_value: int, duration: int) -> None:
        if self.temp[i]:
            raise RuntimeError(f"key {i} is already temporary")
        if not 0 <= temp_value < self.env.V or temp_value == self.stable[i]:
            raise ValueError("temporary value must differ from the stable value")
        if duration < 1:
            raise ValueError("temporary duration must be >= 1")
        self.current[i] = temp_value
        self.temp[i] = True
        self.remaining[i] = duration - 1
        self.rev_age[i] = -1
        if self.perm_age[i] >= 1:
            self.interv[i] = True
        self._record_observe(i, _TEMP_START, temp_value)

    def observe_temporary_step(self, i: int) -> int:
        """Deterministic step of a temporary key: continue, or revert when exhausted."""
        if not self.temp[i]:
            raise RuntimeError(f"key {i} is not temporary")
        if self.remaining[i] > 0:
            self.remaining[i] -= 1
            self._record_observe(i, _TEMP_CONTINUE, self.current[i])
            return _TEMP_CONTINUE
        self.current[i] = self.stable[i]
        self.temp[i] = False
        self.rev_age[i] = 0
        self._record_observe(i, _TEMP_END, self.stable[i])
        return _TEMP_END

    def observe_natural(self, i: int) -> int:
        """One observation of key ``i`` under the environment's transition law."""
        if self.temp[i]:
            return self.observe_temporary_step(i)
        env = self.env
        u = float(self._trng.random())
        if u < env.p_perm:
            self.observe_permanent(i, sample_other_value(self._trng, env.V, self.stable[i]))
            return _PERMANENT
        if u < env.p_perm + env.p_temp:
            temp_value = sample_other_value(self._trng, env.V, self.stable[i])
            duration = int(self._drng.integers(env.duration_min, env.duration_max + 1))
            self.observe_temp_start(i, temp_value, duration)
            return _TEMP_START
        self.observe_normal(i)
        return _NORMAL

    def query(self, kind: int, q: int) -> None:
        if kind == _QUERY_CURRENT:
            target = self.current[q]
        elif kind == _QUERY_STABLE:
            target = self.stable[q]
        else:
            raise ValueError(f"not a query kind: {kind}")
        last = self.last_obs[q]
        esl = self.t - last - 1 if last >= 0 else -1
        self._append(kind, q, -1, target, _NONE, esl)

    # -- output ------------------------------------------------------------

    def build(
        self,
        *,
        episode_id: str,
        streams: EpisodeStreams,
        codebook: np.ndarray,
        codebook_wide: np.ndarray,
        metadata: dict | None = None,
    ) -> EpisodeData:
        log = self._log
        private = {
            name: np.asarray(log[name], dtype=np.bool_ if name in PRIVATE_BOOL_FIELDS else np.int64)
            for name in STORED_PRIVATE_FIELDS
        }
        return EpisodeData(
            episode_id=episode_id,
            split=streams.split,
            env_name=streams.env_name,
            episode_index=str(streams.episode_index),
            master_seed=streams.master_seed,
            codebook=codebook,
            codebook_wide=codebook_wide,
            kind=np.asarray(log["kind"], dtype=np.int64),
            key_id=np.asarray(log["key_id"], dtype=np.int64),
            value=np.asarray(log["value"], dtype=np.int64),
            private=private,
            metadata=metadata or {},
        )


# ---------------------------------------------------------------------------
# Episode setup shared by natural streams and diagnostic suites
# ---------------------------------------------------------------------------


def episode_id_for(split: str, env_name: str, episode_index: int | str) -> str:
    return f"{split}/{env_name}/{episode_index}"


def start_episode(
    env: EnvironmentConfig, streams: EpisodeStreams
) -> tuple[LatentSimulator, np.ndarray, np.ndarray]:
    """Draw codebooks and initial values, then emit the 2*K-event warm-up."""
    codebook = make_codebook(env, streams.rng("codebook"))
    codebook_wide = make_codebook(env, streams.rng("codebook_wide"))
    init = streams.rng("init_values").integers(0, env.V, size=env.K)
    sim = LatentSimulator(env, init, streams.rng("transition"), streams.rng("duration"))
    warm = streams.rng("warmup_perm")
    for _ in range(2):
        for i in warm.permutation(env.K):
            sim.observe_initial(int(i))
    return sim, codebook, codebook_wide


def generate_episode(
    env: EnvironmentConfig,
    horizon: int,
    *,
    master_seed: int,
    split: str,
    episode_index: int | str,
) -> EpisodeData:
    """Generate one natural stream of exactly ``horizon`` public events."""
    env.validate_horizon(horizon)
    streams = EpisodeStreams(master_seed, split, env.name, episode_index)
    sim, codebook, codebook_wide = start_episode(env, streams)
    sample_key, ranks = make_key_sampler(env, streams)
    qrng = streams.rng("query")
    K = env.K
    p_query = env.p_query
    while sim.t < horizon:
        i = sample_key()
        sim.observe_natural(i)
        # The query substream advances identically whether or not a query fits.
        emit_q = float(qrng.random()) < p_query
        same_key = float(qrng.random()) < 0.5
        rand_key = int(qrng.integers(0, K))
        is_current = float(qrng.random()) < 0.5
        if sim.t < horizon and emit_q:
            sim.query(_QUERY_CURRENT if is_current else _QUERY_STABLE, i if same_key else rand_key)
    metadata: dict = {"suite": "natural"}
    if ranks is not None:
        metadata["visitation_ranks"] = [int(r) for r in ranks]
    return sim.build(
        episode_id=episode_id_for(split, env.name, episode_index),
        streams=streams,
        codebook=codebook,
        codebook_wide=codebook_wide,
        metadata=metadata,
    )


def train_batch_length(
    master_seed: int, train_seed: int, env_name: str, batch_idx: int, lengths: tuple[int, ...], *, development: bool = False
) -> int:
    """Episode length of training batch ``batch_idx``, uniform over ``lengths``."""
    rng = numpy_generator(master_seed, train_split_name(train_seed, development=development), env_name, str(batch_idx), "batch_length")
    return int(lengths[int(rng.integers(0, len(lengths)))])


def generate_train_batch(
    env: EnvironmentConfig,
    *,
    master_seed: int,
    train_seed: int,
    batch_idx: int,
    batch_size: int,
    lengths: tuple[int, ...],
    development: bool = False,
) -> list[EpisodeData]:
    """Training batch ``batch_idx``: identical for every model sharing ``train_seed``.
    ``development=True`` draws from the development training namespace."""
    length = train_batch_length(master_seed, train_seed, env.name, batch_idx, lengths, development=development)
    split = train_split_name(train_seed, development=development)
    return [
        generate_episode(env, length, master_seed=master_seed, split=split, episode_index=train_episode_index(batch_idx, s))
        for s in range(batch_size)
    ]


# ---------------------------------------------------------------------------
# Canonical stream hashes
# ---------------------------------------------------------------------------


def _hash_parts(tag: str, parts: list[tuple[str, np.ndarray]]) -> str:
    h = hashlib.sha256()
    h.update(tag.encode("ascii"))
    for name, arr in parts:
        a = np.ascontiguousarray(arr)
        h.update(f"|{name}|{a.dtype.str}|{','.join(map(str, a.shape))}|".encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def public_stream_hash(episode: EpisodeData) -> str:
    """SHA-256 over every public input: codebooks, event kinds, opaque key ids, values."""
    return _hash_parts(
        "sediment-public-v1",
        [
            ("codebook", episode.codebook.astype("<f4")),
            ("codebook_wide", episode.codebook_wide.astype("<f4")),
            ("kind", episode.kind.astype("<i8")),
            ("opaque_key_id", episode.key_id.astype("<i8")),
            ("value", episode.value.astype("<i8")),
        ],
    )


def target_stream_hash(episode: EpisodeData) -> str:
    """SHA-256 over every private label and diagnostic field (``key_id`` included)."""
    parts = []
    for name in PRIVATE_FIELDS:
        arr = episode.private_array(name)
        parts.append((name, arr.astype("|u1") if name in PRIVATE_BOOL_FIELDS else arr.astype("<i8")))
    return _hash_parts("sediment-private-v1", parts)
