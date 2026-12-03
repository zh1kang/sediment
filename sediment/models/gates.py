"""Slow-write gates for the dual-bank memory (research.md 4.5, 5.1, 5.4).

Every gate maps the observation features ``z: [B, 7]`` and the evidence estimate
``r_new: [B, 1]`` to a write strength ``g: [B, 1]`` in ``[0, 1]``. ``reads_evidence``
states whether the gate's output can depend on the evidence trace ``E``; the memory
uses it to report ``E`` as allocated-but-unused state.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from sediment.models.evidence import (
    EVIDENCE_FEATURE_INDEX,
    NUM_FEATURES,
    SLOW_FEATURE_INDICES,
)

GATE_HIDDEN = 32
INITIAL_WRITE = 0.25
FINAL_WEIGHT_STD = 0.01
# float32 orthogonal-key runs leave r_new up to ~1.5e-5 below an integer run length;
# the tolerance keeps the threshold decision equal to the exact integer comparison.
THRESHOLD_TOL = 1e-3

DUAL_INSTANT_MASK: tuple[int, ...] = (EVIDENCE_FEATURE_INDEX,)
NO_SLOW_FEATURES_MASK: tuple[int, ...] = SLOW_FEATURE_INDICES


def logit(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"logit needs p in (0, 1), got {p}")
    return math.log(p / (1.0 - p))


class Gate(nn.Module):
    reads_evidence: bool = False

    def forward(self, z: Tensor, r_new: Tensor) -> Tensor:  # pragma: no cover - interface
        raise NotImplementedError


class LearnedGateMLP(Gate):
    """``sigmoid(Linear(7, 32) -> SiLU -> Linear(32, 1))``: 289 trainable parameters.

    Layer 0 keeps PyTorch's default initialization (seed it via the caller's RNG);
    layer 2 weights are ``N(0, 0.01)`` and its bias is ``logit(0.25)``.
    ``zero_features`` lists feature indices replaced by zero before the MLP
    (``dual_instant``: ``(4,)``; ``sediment_no_slow_features``: ``(1, 3, 6)``).
    """

    def __init__(self, zero_features: Sequence[int] = ()) -> None:
        super().__init__()
        zero = tuple(sorted(set(int(i) for i in zero_features)))
        if any(not 0 <= i < NUM_FEATURES for i in zero):
            raise ValueError(f"feature indices must be in 0..{NUM_FEATURES - 1}, got {zero}")
        self.zero_features = zero
        self.net = nn.Sequential(nn.Linear(NUM_FEATURES, GATE_HIDDEN), nn.SiLU(), nn.Linear(GATE_HIDDEN, 1))
        with torch.no_grad():
            nn.init.normal_(self.net[2].weight, mean=0.0, std=FINAL_WEIGHT_STD)
            nn.init.constant_(self.net[2].bias, logit(INITIAL_WRITE))
        mask = torch.ones(NUM_FEATURES)
        mask[list(zero)] = 0.0
        self.register_buffer("feature_mask", mask, persistent=False)
        self.reads_evidence = EVIDENCE_FEATURE_INDEX not in zero

    def forward(self, z: Tensor, r_new: Tensor) -> Tensor:
        return torch.sigmoid(self.net(z * self.feature_mask))


class TrainableConstantGate(Gate):
    """``dual_trainable_constant``: ``g = sigmoid(a)`` with ``a`` initialized to ``logit(0.25)``."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Parameter(torch.tensor(logit(INITIAL_WRITE)))

    def forward(self, z: Tensor, r_new: Tensor) -> Tensor:
        return torch.sigmoid(self.a).to(z.dtype).expand(z.shape[0], 1)


class FixedGate(Gate):
    """``dual_fixed``: constant ``g = c``."""

    def __init__(self, c: float) -> None:
        super().__init__()
        if not 0.0 <= c <= 1.0:
            raise ValueError(f"c must be in [0, 1], got {c}")
        self.c = float(c)

    def forward(self, z: Tensor, r_new: Tensor) -> Tensor:
        return torch.full((z.shape[0], 1), self.c, dtype=z.dtype, device=z.device)

    def extra_repr(self) -> str:
        return f"c={self.c}"


class SurpriseGate(Gate):
    """``dual_surprise``: ``sigmoid(logit(c0) + b * z[:, 3])`` (slow-memory residual)."""

    def __init__(self, c0: float, b: float) -> None:
        super().__init__()
        self.c0, self.b = float(c0), float(b)
        self.a = logit(self.c0)

    def forward(self, z: Tensor, r_new: Tensor) -> Tensor:
        return torch.sigmoid(self.a + self.b * z[:, 3:4])

    def extra_repr(self) -> str:
        return f"c0={self.c0}, b={self.b}"


class EvidenceSigmoidGate(Gate):
    """``dual_evidence``: ``sigmoid(a * (r_new - h))``."""

    reads_evidence = True

    def __init__(self, h: float, a: float) -> None:
        super().__init__()
        self.h, self.a = float(h), float(a)

    def forward(self, z: Tensor, r_new: Tensor) -> Tensor:
        return torch.sigmoid(self.a * (r_new - self.h))

    def extra_repr(self) -> str:
        return f"h={self.h}, a={self.a}"


class ThresholdGate(Gate):
    """``dual_threshold``: ``g = 1[r_new >= h - tol]`` with ``tol = 1e-3`` (float32 slack).

    With ``h >= 4`` the slow bank stays zero for a key until its first run of ``h``
    equal observations, unlike ``table_threshold``, which commits on the first
    observation. This cold-start difference is a property of the matched design.
    """

    reads_evidence = True

    def __init__(self, h: float, tol: float = THRESHOLD_TOL) -> None:
        super().__init__()
        self.h, self.tol = float(h), float(tol)

    def forward(self, z: Tensor, r_new: Tensor) -> Tensor:
        return (r_new >= (self.h - self.tol)).to(r_new.dtype)

    def extra_repr(self) -> str:
        return f"h={self.h}, tol={self.tol}"


class MeanWriteMatchedGate(Gate):
    """Eval-only ``sediment_mean_write_matched``: frozen validation mean gate value."""

    def __init__(self, mean_g: float) -> None:
        super().__init__()
        if not 0.0 <= mean_g <= 1.0:
            raise ValueError(f"mean_g must be in [0, 1], got {mean_g}")
        self.mean_g = float(mean_g)

    def forward(self, z: Tensor, r_new: Tensor) -> Tensor:
        return torch.full((z.shape[0], 1), self.mean_g, dtype=z.dtype, device=z.device)

    def extra_repr(self) -> str:
        return f"mean_g={self.mean_g}"


class ShuffleEvidenceContext:
    """Eval-only shuffled-evidence intervention (research.md 5.4, FINAL_PLAN M11).

    At each event, rows observing in that event are permuted by a permutation
    seeded from ``(method_id, seed, event_index)``; only the evidence feature
    ``z[:, 4]`` supplied to the gate is replaced. The ``E`` update, keys, and values
    are untouched. Events with fewer than two observing rows are left unchanged.
    Counters are cumulative across calls; ``coverage()`` reports them.
    """

    def __init__(self, method_id: str, seed: int) -> None:
        if "|" in method_id:
            raise ValueError("method_id must not contain '|'")
        self.method_id = method_id
        self.seed = int(seed)
        self.reset_counters()

    def reset_counters(self) -> None:
        self.observe_count = 0
        self.active_obs_count = 0
        self.rows_moved_count = 0
        self.rows_value_changed_count = 0
        self.events_shuffled = 0

    def permutation(self, event_index: int, n: int) -> np.ndarray:
        preimage = f"shuffle_evidence|{self.method_id}|{self.seed}|{int(event_index)}".encode("utf-8")
        seed = int.from_bytes(hashlib.blake2b(preimage, digest_size=16).digest(), "little")
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed))).permutation(n)

    def apply(self, z: Tensor, observe: Tensor, event_index: int) -> Tensor:
        rows = torch.nonzero(observe, as_tuple=False).flatten()
        n = int(rows.numel())
        self.observe_count += n
        if n < 2:
            return z
        perm = torch.from_numpy(self.permutation(event_index, n)).to(rows.device)
        src = rows[perm]
        col = z[:, EVIDENCE_FEATURE_INDEX]
        new_col = col.clone()
        new_col[rows] = col[src]
        self.active_obs_count += n
        self.events_shuffled += 1
        self.rows_moved_count += int((src != rows).sum())
        self.rows_value_changed_count += int((new_col[rows] != col[rows]).sum())
        out = z.clone()
        out[:, EVIDENCE_FEATURE_INDEX] = new_col
        return out

    def coverage(self) -> dict[str, float | int]:
        def frac(x: int) -> float:
            return x / self.observe_count if self.observe_count else 0.0

        return {
            "observe_count": self.observe_count,
            "active_obs_count": self.active_obs_count,
            "rows_moved_count": self.rows_moved_count,
            "rows_value_changed_count": self.rows_value_changed_count,
            "events_shuffled": self.events_shuffled,
            "active_obs_fraction": frac(self.active_obs_count),
            "rows_moved_fraction": frac(self.rows_moved_count),
            "rows_value_changed_fraction": frac(self.rows_value_changed_count),
        }
