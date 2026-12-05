"""Slow-write gates for the dual-bank memory (research.md 4.5, 5.1, 5.4) and the
two-path memory (amendment 1.1.0, sections 2.1-2.3).

Every ``Gate`` maps the observation features ``z: [B, 7]`` and the evidence estimate
``r_new: [B, 1]`` to a write strength ``g: [B, 1]`` in ``[0, 1]``. Every
``TwoPathGate`` maps ``z: [B, 8]`` (the 7 features and ``clip(<f_old, s>, 0, 1)``)
and ``r_new`` to ``(g, a)``: write strength and source mix, both ``[B, 1]`` in
``[0, 1]``. ``reads_evidence`` states whether the gate's output can depend on the
evidence trace ``E``; the memory uses it to report ``E`` as allocated-but-unused state.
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
    FAST_SLOW_AGREEMENT_INDEX,
    NUM_FEATURES,
    NUM_TWO_PATH_FEATURES,
    SLOW_FEATURE_INDICES,
)

GATE_HIDDEN = 32
INITIAL_WRITE = 0.25
INITIAL_MIX = 0.05
# Cut points of the hand rules on bounded features (amendment 1.1.0, section 2.3).
COLD_SLOW_MAX = 0.3
AGREEMENT_CUT = 0.5
FINAL_WEIGHT_STD = 0.01
# float32 orthogonal-key runs leave r_new up to ~1.5e-5 below an integer run length;
# the tolerance keeps the threshold decision equal to the exact integer comparison.
THRESHOLD_TOL = 1e-3

DUAL_INSTANT_MASK: tuple[int, ...] = (EVIDENCE_FEATURE_INDEX,)
NO_SLOW_FEATURES_MASK: tuple[int, ...] = SLOW_FEATURE_INDICES
TWO_PATH_NO_FEATURE_MASK: tuple[int, ...] = (FAST_SLOW_AGREEMENT_INDEX,)
TWO_PATH_NO_EVIDENCE_MASK: tuple[int, ...] = (EVIDENCE_FEATURE_INDEX,)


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


class NoveltyGate(Gate):
    """``dual_novelty``: ``g = g_hi`` if ``z[:, 0] < 0.5`` (the observed value differs
    from the fast read), else ``g = g_lo``. Reads only the fast bank."""

    def __init__(self, g_hi: float, g_lo: float) -> None:
        super().__init__()
        for name, value in (("g_hi", g_hi), ("g_lo", g_lo)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        self.g_hi, self.g_lo = float(g_hi), float(g_lo)

    def forward(self, z: Tensor, r_new: Tensor) -> Tensor:
        changed = z[:, 0:1] < AGREEMENT_CUT
        return torch.where(changed, torch.full_like(z[:, 0:1], self.g_hi), torch.full_like(z[:, 0:1], self.g_lo))

    def extra_repr(self) -> str:
        return f"g_hi={self.g_hi}, g_lo={self.g_lo}"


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


class TwoPathGate(nn.Module):
    """Base of the two-path gates: ``forward(z [B, 8], r_new [B, 1]) -> (g, a)``."""

    reads_evidence: bool = False

    def forward(self, z: Tensor, r_new: Tensor) -> tuple[Tensor, Tensor]:  # pragma: no cover - interface
        raise NotImplementedError


class TwoPathMLP(TwoPathGate):
    """``sigmoid(Linear(n, 32) -> SiLU -> Linear(32, n_out))`` (amendment 1.1.0, 2.1-2.2).

    ``n = num_features`` (8 for the two-path features). ``mix=True``: two outputs
    ``(g, a)``, 354 trainable parameters at ``n = 8``. ``mix=False``: one output ``g``
    and the constant ``a = fixed_mix`` (``sediment_twopath_nomix``: ``fixed_mix = 0``),
    321 parameters at ``n = 8``. Layer 0 keeps PyTorch's default initialization (seed it
    via the caller's RNG); layer 2 weights are ``N(0, 0.01)``, biases ``logit(0.25)``
    for ``g`` and ``logit(0.05)`` for ``a``. ``zero_features`` lists feature indices
    replaced by zero before the MLP (``nofeat``: ``(7,)``; ``noevid``: ``(4,)``).
    """

    def __init__(
        self,
        *,
        mix: bool = True,
        zero_features: Sequence[int] = (),
        num_features: int = NUM_TWO_PATH_FEATURES,
        fixed_mix: float = 0.0,
    ) -> None:
        super().__init__()
        zero = tuple(sorted(set(int(i) for i in zero_features)))
        if any(not 0 <= i < num_features for i in zero):
            raise ValueError(f"feature indices must be in 0..{num_features - 1}, got {zero}")
        if mix and fixed_mix != 0.0:
            raise ValueError("a learned mix takes no fixed_mix")
        if not 0.0 <= fixed_mix <= 1.0:
            raise ValueError(f"fixed_mix must be in [0, 1], got {fixed_mix}")
        self.mix = bool(mix)
        self.fixed_mix = float(fixed_mix)
        self.zero_features = zero
        n_out = 2 if self.mix else 1
        self.net = nn.Sequential(nn.Linear(num_features, GATE_HIDDEN), nn.SiLU(), nn.Linear(GATE_HIDDEN, n_out))
        with torch.no_grad():
            nn.init.normal_(self.net[2].weight, mean=0.0, std=FINAL_WEIGHT_STD)
            bias = [logit(INITIAL_WRITE), logit(INITIAL_MIX)][:n_out]
            self.net[2].bias.copy_(torch.tensor(bias))
        mask = torch.ones(num_features)
        mask[list(zero)] = 0.0
        self.register_buffer("feature_mask", mask, persistent=False)
        self.reads_evidence = EVIDENCE_FEATURE_INDEX not in zero

    def forward(self, z: Tensor, r_new: Tensor) -> tuple[Tensor, Tensor]:
        out = torch.sigmoid(self.net(z * self.feature_mask))
        g = out[:, 0:1]
        a = out[:, 1:2] if self.mix else torch.full_like(g, self.fixed_mix)
        return g, a


class TwoPathRuleGate(TwoPathGate):
    """``dual_twopath_rule`` (amendment 1.1.0, section 2.3), first matching rule wins:

    1. cold key (``z[6] = max_s < 0.3``): ``g = 1, a = 0``;
    2. observed value is the slow winner (``z[1] = m_s > 0.5``): ``g = 1, a = 0``;
    3. observed value differs from the slow and the previous fast winner, and the
       previous fast winner differs from the slow winner (``m_s <= 0.5``,
       ``z[0] = m_f <= 0.5``, ``z[7] <= 0.5``): commit the previous value, ``g = 1, a = 1``;
    4. observed value repeats the fast winner (``m_f > 0.5``) and
       ``r_new >= h - 1e-3``: ``g = 1, a = 0``;
    5. otherwise hold: ``g = 0, a = 0``.
    """

    reads_evidence = True

    def __init__(self, h: float, tol: float = THRESHOLD_TOL) -> None:
        super().__init__()
        self.h, self.tol = float(h), float(tol)

    def forward(self, z: Tensor, r_new: Tensor) -> tuple[Tensor, Tensor]:
        m_f, m_s, max_s = z[:, 0:1], z[:, 1:2], z[:, 6:7]
        fast_is_slow = z[:, FAST_SLOW_AGREEMENT_INDEX : FAST_SLOW_AGREEMENT_INDEX + 1] > AGREEMENT_CUT
        cold = max_s < COLD_SLOW_MAX
        refresh = m_s > AGREEMENT_CUT
        repeat = m_f > AGREEMENT_CUT
        commit_previous = ~cold & ~refresh & ~repeat & ~fast_is_slow
        commit_run = ~cold & ~refresh & repeat & (r_new >= self.h - self.tol)
        write = cold | refresh | commit_previous | commit_run
        return write.to(z.dtype), commit_previous.to(z.dtype)

    def extra_repr(self) -> str:
        return f"h={self.h}, tol={self.tol}"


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
