"""Recurrent memory state and persistent-byte accounting.

A ``MemoryState`` holds every tensor a model carries between events of one episode.
All tensors have a leading batch dimension ``B``. Byte accounting is per stream:

* ``allocated_bytes_per_stream``: every recurrent tensor the model allocates.
* ``unused_state_bytes_per_stream``: allocated tensors the policy never reads (for
  example ``E`` in ``dual_fixed``, kept so the matched-memory comparison allocates
  the same state).
* ``logical_used_bytes_per_stream``: allocated minus unused.

``aux`` holds bookkeeping counters (event counters, zero-support counts) that are
not associative or symbolic memory; they are reported separately and never counted
as recurrent memory.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

import torch
from torch import Tensor

BANK_NAMES: tuple[str, ...] = ("F", "S", "E", "M")


def _per_stream_bytes(t: Tensor) -> int:
    return int(t[0].numel()) * t.element_size() if t.shape[0] > 0 else 0


@dataclass(frozen=True, eq=False)
class MemoryState:
    """Recurrent state of an online memory.

    Shapes (``B`` streams): ``F``, ``S``: ``[B, V, d_k]``; ``E``: ``[B, 1, d_k]``;
    single bank ``M``: ``[B, V, d_k]`` or ``[B, V, 2*d_k]``. Symbolic comparators
    store their tables in ``symbolic`` (each ``[B, ...]``).
    """

    F: Tensor | None = None
    S: Tensor | None = None
    E: Tensor | None = None
    M: Tensor | None = None
    symbolic: Mapping[str, Tensor] = field(default_factory=dict)
    aux: Mapping[str, Tensor] = field(default_factory=dict)
    unused: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        overlap = set(self.symbolic) & set(BANK_NAMES)
        if overlap:
            raise ValueError(f"symbolic names collide with bank names: {sorted(overlap)}")
        unknown = set(self.unused) - set(self.recurrent())
        if unknown:
            raise ValueError(f"unused names are not allocated tensors: {sorted(unknown)}")
        sizes = {int(t.shape[0]) for t in (*self.recurrent().values(), *self.aux.values())}
        if len(sizes) > 1:
            raise ValueError(f"all state tensors must share the batch dimension, got {sorted(sizes)}")

    # -- access ----------------------------------------------------------------

    def recurrent(self) -> dict[str, Tensor]:
        """Every recurrent tensor by name (banks first, then symbolic tables)."""
        out = {name: getattr(self, name) for name in BANK_NAMES if getattr(self, name) is not None}
        out.update(self.symbolic)
        return out

    def _all(self) -> Iterator[tuple[str, Tensor]]:
        yield from self.recurrent().items()
        yield from (("aux:" + k, v) for k, v in self.aux.items())

    @property
    def batch_size(self) -> int:
        for _, t in self._all():
            return int(t.shape[0])
        raise ValueError("empty MemoryState has no batch size")

    @property
    def device(self) -> torch.device:
        for _, t in self._all():
            return t.device
        raise ValueError("empty MemoryState has no device")

    # -- functional transforms ------------------------------------------------

    def _map(self, fn) -> "MemoryState":
        return dataclasses.replace(
            self,
            **{name: fn(getattr(self, name)) for name in BANK_NAMES if getattr(self, name) is not None},
            symbolic={k: fn(v) for k, v in self.symbolic.items()},
            aux={k: fn(v) for k, v in self.aux.items()},
        )

    def detach(self) -> "MemoryState":
        """Cut the autograd history (TBPTT boundary); values are unchanged."""
        return self._map(lambda t: t.detach())

    def clone(self) -> "MemoryState":
        return self._map(lambda t: t.clone())

    def to(self, device: torch.device | str) -> "MemoryState":
        return self._map(lambda t: t.to(device))

    def replace(self, **changes) -> "MemoryState":
        return dataclasses.replace(self, **changes)

    def equal(self, other: "MemoryState", *, include_aux: bool = True) -> bool:
        """Bit-for-bit equality of every recurrent tensor (and of ``aux`` by default)."""
        if include_aux:
            a, b = dict(self._all()), dict(other._all())
        else:
            a, b = self.recurrent(), other.recurrent()
        return a.keys() == b.keys() and all(
            a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and torch.equal(a[k], b[k]) for k in a
        )

    # -- byte accounting -----------------------------------------------------

    def allocated_bytes_per_stream(self) -> int:
        return sum(_per_stream_bytes(t) for t in self.recurrent().values())

    def unused_state_bytes_per_stream(self) -> int:
        rec = self.recurrent()
        return sum(_per_stream_bytes(rec[name]) for name in self.unused)

    def logical_used_bytes_per_stream(self) -> int:
        return self.allocated_bytes_per_stream() - self.unused_state_bytes_per_stream()

    def auxiliary_bytes_per_stream(self) -> int:
        return sum(_per_stream_bytes(t) for t in self.aux.values())

    def byte_report(self) -> dict[str, object]:
        return {
            "allocated_bytes_per_stream": self.allocated_bytes_per_stream(),
            "logical_used_bytes_per_stream": self.logical_used_bytes_per_stream(),
            "unused_state_bytes_per_stream": self.unused_state_bytes_per_stream(),
            "unused_tensors": sorted(self.unused),
            "auxiliary_bytes_per_stream": self.auxiliary_bytes_per_stream(),
            "tensors": {
                name: {"shape": list(t.shape[1:]), "dtype": str(t.dtype).removeprefix("torch."), "bytes": _per_stream_bytes(t)}
                for name, t in self.recurrent().items()
            },
        }
