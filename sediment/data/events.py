"""Event schemas, episode container, and the causality-firewall collator.

Public fields (event kind, key vector, observed value) are the only inputs a neural
model may receive. The opaque key id is a public input reserved for symbolic
comparators. Every other per-event field is private: it feeds the loss or the
evaluator after predictions are made, and never enters a forward pass.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from functools import cached_property
from types import MappingProxyType
from typing import Any

import numpy as np
import torch


class EventKind(IntEnum):
    OBSERVE = 0
    QUERY_CURRENT = 1
    QUERY_STABLE = 2
    PAD = 3


class TransitionKind(IntEnum):
    INITIAL = 0
    NORMAL = 1
    TEMP_START = 2
    TEMP_CONTINUE = 3
    TEMP_END = 4
    PERMANENT = 5
    NONE = -1


@dataclass(frozen=True)
class PublicEvent:
    kind: int
    key_vector: torch.Tensor  # [d_k] float32; zero for PAD
    value: int  # 0..V-1 for OBSERVE; -1 otherwise


@dataclass(frozen=True)
class PrivateEvent:
    key_id: int
    target: int
    transition: int
    stable_value: int
    current_value: int
    in_temp_mode: bool
    remaining_temp: int
    phase_id: int
    event_index: int
    local_observation_count: int
    events_since_last_obs: int
    perm_change_obs_age: int
    intervening_temp_since_perm: bool
    reversion_obs_age: int


PRIVATE_FIELDS: tuple[str, ...] = tuple(f.name for f in dataclasses.fields(PrivateEvent))
PRIVATE_BOOL_FIELDS: frozenset[str] = frozenset({"in_temp_mode", "intervening_temp_since_perm"})
# Private fields stored per episode. ``event_index`` is implied by position and the
# private ``key_id`` label is the episode's opaque key id, stored once as public data.
DERIVED_PRIVATE_FIELDS: frozenset[str] = frozenset({"event_index", "key_id"})
STORED_PRIVATE_FIELDS: tuple[str, ...] = tuple(f for f in PRIVATE_FIELDS if f not in DERIVED_PRIVATE_FIELDS)


def _readonly(arr: np.ndarray, dtype: Any) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=dtype)
    if out is arr or out.base is not None:
        out = out.copy()
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class EpisodeData:
    """One generated stream. Arrays are read-only and indexed by event position.

    ``key_id`` is the opaque key id (public input for symbolic comparators only); the
    private ``key_id`` label is derived from it. Key vectors are ``codebook[key_id]``
    and are materialized only by the collator.
    """

    episode_id: str
    split: str
    env_name: str
    episode_index: str
    master_seed: int
    codebook: np.ndarray  # [K, d_k] float32
    codebook_wide: np.ndarray  # [K, d_k] float32, independent substream
    kind: np.ndarray  # [T] int64
    key_id: np.ndarray  # [T] int64
    value: np.ndarray  # [T] int64, -1 for queries
    private: Mapping[str, np.ndarray]  # exactly STORED_PRIVATE_FIELDS
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        T = int(self.kind.shape[0])
        object.__setattr__(self, "codebook", _readonly(self.codebook, np.float32))
        object.__setattr__(self, "codebook_wide", _readonly(self.codebook_wide, np.float32))
        if self.codebook.shape != self.codebook_wide.shape or self.codebook.ndim != 2:
            raise ValueError("codebook and codebook_wide must both be [K, d_k]")
        for name in ("kind", "key_id", "value"):
            arr = _readonly(getattr(self, name), np.int64)
            if arr.shape != (T,):
                raise ValueError(f"{name} must have shape [{T}]")
            object.__setattr__(self, name, arr)
        if set(self.private) != set(STORED_PRIVATE_FIELDS):
            raise ValueError(f"private fields must be exactly {sorted(STORED_PRIVATE_FIELDS)}")
        private = {}
        for name in STORED_PRIVATE_FIELDS:
            arr = _readonly(self.private[name], np.bool_ if name in PRIVATE_BOOL_FIELDS else np.int64)
            if arr.shape != (T,):
                raise ValueError(f"private.{name} must have shape [{T}]")
            private[name] = arr
        object.__setattr__(self, "private", MappingProxyType(private))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def length(self) -> int:
        return int(self.kind.shape[0])

    @property
    def num_keys(self) -> int:
        return int(self.codebook.shape[0])

    @property
    def d_k(self) -> int:
        return int(self.codebook.shape[1])

    def private_array(self, name: str) -> np.ndarray:
        if name == "event_index":
            return np.arange(self.length, dtype=np.int64)
        if name == "key_id":
            return self.key_id
        return self.private[name]

    def prefix(self, length: int) -> "EpisodeData":
        if not 0 < length <= self.length:
            raise ValueError(f"prefix length must be in 1..{self.length}, got {length}")
        return dataclasses.replace(
            self,
            kind=self.kind[:length],
            key_id=self.key_id[:length],
            value=self.value[:length],
            private={k: v[:length] for k, v in self.private.items()},
        )

    def public_event(self, t: int) -> PublicEvent:
        kind = int(self.kind[t])
        if kind == EventKind.PAD:
            vec = torch.zeros(self.d_k, dtype=torch.float32)
        else:
            vec = torch.from_numpy(self.codebook[int(self.key_id[t])].copy())
        return PublicEvent(kind=kind, key_vector=vec, value=int(self.value[t]))

    def private_event(self, t: int) -> PrivateEvent:
        values = {}
        for name in PRIVATE_FIELDS:
            raw = self.private_array(name)[t]
            values[name] = bool(raw) if name in PRIVATE_BOOL_FIELDS else int(raw)
        return PrivateEvent(**values)


# ---------------------------------------------------------------------------
# Batched views
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PublicEventBatch:
    """Batched public inputs. ``key_vector_wide`` is only for ``delta_wide``;
    ``opaque_key_id`` is only for symbolic comparators. Both are ``None`` in the
    neural view. ``privileged_transition`` is a private generator label that only the
    privileged view of diagnostic oracles carries; it is ``None`` in every public view."""

    kind: torch.Tensor  # [B, T] int64
    key_vector: torch.Tensor  # [B, T, d_k] float32
    value: torch.Tensor  # [B, T] int64, -1 for non-OBSERVE
    key_vector_wide: torch.Tensor | None = None  # [B, T, 2*d_k] float32
    opaque_key_id: torch.Tensor | None = None  # [B, T] int64, -1 for PAD
    privileged_transition: torch.Tensor | None = None  # [B, T] int64 TransitionKind, -1 for PAD

    @property
    def batch_size(self) -> int:
        return int(self.kind.shape[0])

    @property
    def length(self) -> int:
        return int(self.kind.shape[1])

    def window(self, start: int, end: int) -> "PublicEventBatch":
        return PublicEventBatch(
            **{
                f.name: (None if getattr(self, f.name) is None else getattr(self, f.name)[:, start:end])
                for f in dataclasses.fields(self)
            }
        )

    def to(self, device: torch.device | str) -> "PublicEventBatch":
        return PublicEventBatch(
            **{
                f.name: (None if getattr(self, f.name) is None else getattr(self, f.name).to(device))
                for f in dataclasses.fields(self)
            }
        )


@dataclass(frozen=True, eq=False)
class PrivateEventBatch:
    """Batched private labels (loss/evaluation only). PAD rows hold -1 / False."""

    key_id: torch.Tensor
    target: torch.Tensor
    transition: torch.Tensor
    stable_value: torch.Tensor
    current_value: torch.Tensor
    in_temp_mode: torch.Tensor
    remaining_temp: torch.Tensor
    phase_id: torch.Tensor
    event_index: torch.Tensor
    local_observation_count: torch.Tensor
    events_since_last_obs: torch.Tensor
    perm_change_obs_age: torch.Tensor
    intervening_temp_since_perm: torch.Tensor
    reversion_obs_age: torch.Tensor

    def window(self, start: int, end: int) -> "PrivateEventBatch":
        return PrivateEventBatch(**{name: getattr(self, name)[:, start:end] for name in PRIVATE_FIELDS})

    def to(self, device: torch.device | str) -> "PrivateEventBatch":
        return PrivateEventBatch(**{name: getattr(self, name).to(device) for name in PRIVATE_FIELDS})


assert tuple(f.name for f in dataclasses.fields(PrivateEventBatch)) == PRIVATE_FIELDS


@dataclass(frozen=True, eq=False)
class CollatedEpisodes:
    """A padded batch of episodes with strictly separated input views.

    Pass ``public_neural`` to neural models, ``public_wide`` to ``delta_wide``,
    ``public_symbolic`` to symbolic comparators, ``privileged_view`` only to privileged
    diagnostic oracles, and ``private`` only to losses and evaluators. Key vectors are gathered lazily, so ``window`` is cheap for long streams.
    """

    episode_ids: tuple[str, ...]
    lengths: tuple[int, ...]
    kind: torch.Tensor  # [B, T] int64
    value: torch.Tensor  # [B, T] int64
    opaque_key_id: torch.Tensor  # [B, T] int64, -1 for PAD; never exposed in the neural view
    codebook: torch.Tensor  # [B, K, d_k] float32
    codebook_wide_scaled: torch.Tensor  # [B, K, 2*d_k] float32 = cat([k, k2]) / sqrt(2)
    private: PrivateEventBatch

    @property
    def batch_size(self) -> int:
        return int(self.kind.shape[0])

    @property
    def length(self) -> int:
        return int(self.kind.shape[1])

    def _gather(self, table: torch.Tensor) -> torch.Tensor:
        key = self.opaque_key_id.clamp(min=0)
        rows = torch.arange(self.batch_size)[:, None]
        out = table[rows, key]
        pad = (self.kind == EventKind.PAD)[..., None]
        return torch.where(pad, torch.zeros((), dtype=out.dtype), out)

    @cached_property
    def public_neural(self) -> PublicEventBatch:
        return PublicEventBatch(kind=self.kind, key_vector=self._gather(self.codebook), value=self.value)

    @cached_property
    def public_wide(self) -> PublicEventBatch:
        return PublicEventBatch(
            kind=self.kind,
            key_vector=self.public_neural.key_vector,
            value=self.value,
            key_vector_wide=self._gather(self.codebook_wide_scaled),
        )

    @cached_property
    def public_symbolic(self) -> PublicEventBatch:
        return PublicEventBatch(
            kind=self.kind,
            key_vector=self.public_neural.key_vector,
            value=self.value,
            opaque_key_id=self.opaque_key_id,
        )

    @cached_property
    def privileged_view(self) -> PublicEventBatch:
        """Symbolic view plus the private ``transition`` label. Only privileged
        diagnostic oracles receive it; it is never a public input."""
        return PublicEventBatch(
            kind=self.kind,
            key_vector=self.public_neural.key_vector,
            value=self.value,
            opaque_key_id=self.opaque_key_id,
            privileged_transition=self.private.transition,
        )

    def window(self, start: int, end: int) -> "CollatedEpisodes":
        if not 0 <= start < end <= self.length:
            raise ValueError(f"invalid window [{start}, {end}) for length {self.length}")
        return CollatedEpisodes(
            episode_ids=self.episode_ids,
            lengths=tuple(max(0, min(n, end) - start) for n in self.lengths),
            kind=self.kind[:, start:end],
            value=self.value[:, start:end],
            opaque_key_id=self.opaque_key_id[:, start:end],
            codebook=self.codebook,
            codebook_wide_scaled=self.codebook_wide_scaled,
            private=self.private.window(start, end),
        )


def wide_codebook(codebook: np.ndarray, codebook_wide: np.ndarray) -> np.ndarray:
    """``cat([k, k2]) / sqrt(2)`` per key, float32 (unit norm when k and k2 are)."""
    return (np.concatenate([codebook, codebook_wide], axis=1) / np.float32(math.sqrt(2.0))).astype(np.float32)


def collate_episodes(episodes: Sequence[EpisodeData], *, pad_to: int | None = None) -> CollatedEpisodes:
    """Stack episodes into a ``[B, T]`` batch, padding with ``PAD`` events.

    PAD rows have zero key vectors, value -1, and private fields -1 / False.
    """
    if not episodes:
        raise ValueError("collate_episodes needs at least one episode")
    shape = episodes[0].codebook.shape
    if any(ep.codebook.shape != shape for ep in episodes):
        raise ValueError("all episodes in a batch must share K and d_k")
    T = max(ep.length for ep in episodes)
    if pad_to is not None:
        if pad_to < T:
            raise ValueError(f"pad_to={pad_to} is shorter than the longest episode ({T})")
        T = pad_to
    B = len(episodes)

    kind = np.full((B, T), int(EventKind.PAD), dtype=np.int64)
    value = np.full((B, T), -1, dtype=np.int64)
    key_id = np.full((B, T), -1, dtype=np.int64)
    private = {
        name: (np.zeros((B, T), dtype=np.bool_) if name in PRIVATE_BOOL_FIELDS else np.full((B, T), -1, dtype=np.int64))
        for name in PRIVATE_FIELDS
    }
    for b, ep in enumerate(episodes):
        n = ep.length
        kind[b, :n] = ep.kind
        value[b, :n] = ep.value
        key_id[b, :n] = ep.key_id
        for name in PRIVATE_FIELDS:
            private[name][b, :n] = ep.private_array(name)

    codebook = np.stack([ep.codebook for ep in episodes])
    wide = np.stack([wide_codebook(ep.codebook, ep.codebook_wide) for ep in episodes])
    return CollatedEpisodes(
        episode_ids=tuple(ep.episode_id for ep in episodes),
        lengths=tuple(ep.length for ep in episodes),
        kind=torch.from_numpy(kind),
        value=torch.from_numpy(value),
        opaque_key_id=torch.from_numpy(key_id),
        codebook=torch.from_numpy(codebook),
        codebook_wide_scaled=torch.from_numpy(wide),
        private=PrivateEventBatch(**{name: torch.from_numpy(arr) for name, arr in private.items()}),
    )
