"""Architectural context baselines and references (research.md 5.2, 5.3).

* ``delta_single``: one ``[V, d_k]`` bank, ``alpha = beta = 1``; both query kinds read it.
* ``gated_delta_single``: one ``[V, d_k]`` bank with data-dependent ``(alpha, beta)``
  from a ``3 -> 32 -> 2`` SiLU MLP (194 parameters); decay and write apply only on
  observations.
* ``delta_wide``: one ``[V, 2*d_k]`` bank addressed by the unit-norm wide key
  ``cat([k, k2]) / sqrt(2)``; element count matches ``F`` + ``S``.
* ``generic_twobank`` (protocol 2.0.0, development): ``F``, ``S`` and ``E`` of the dual
  bank, every write strength and decay a learned function of the raw reads (no gate
  features, no deferred path).
* ``table_threshold``: exact opaque-key table with consecutive-run evidence.
* ``table_refute``: the same table with the three-rule policy of amendment 1.1.0
  (section 2.3) on exact keys and integer run counts.
* ``oracle``: returns private targets (metric plumbing and ceiling only).
* ``chance``: analytical uniform reference.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from sediment.models.delta import delta_write, read
from sediment.models.evidence import (
    R_DEFAULT,
    agreement_feature,
    max_feature,
    residual_feature,
)
from sediment.models.gates import FINAL_WEIGHT_STD, GATE_HIDDEN, logit
from sediment.models.memory import (
    OBSERVE,
    QUERY_CURRENT,
    QUERY_STABLE,
    TAU,
    EventStep,
    OnlineMemory,
    query_logits,
    safe_one_hot,
)
from sediment.models.state import MemoryState

GATED_DELTA_INITIAL_ALPHA = 0.99
GATED_DELTA_INITIAL_BETA = 0.75
GENERIC_HIDDEN = 64
# Initial (beta_F, alpha_F, beta_S, alpha_S, beta_E, e_value) of ``generic_twobank``.
GENERIC_INITIAL_OUTPUTS: tuple[float, ...] = (0.95, 0.999, 0.25, 0.999, 0.5, 0.5)
TABLE_THRESHOLD_GRID: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16)
TABLE_REFUTE_GRID: tuple[int, ...] = (7, 8, 9, 10, 12)
ORACLE_LOGIT = 64.0


class SingleBankMemory(OnlineMemory):
    """``delta_single`` (``wide=False``) or ``delta_wide`` (``wide=True``)."""

    def __init__(self, method_id: str, *, V: int, d_k: int, wide: bool = False, tau: float = TAU, state_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.method_id = method_id
        self.num_values = int(V)
        self.wide = bool(wide)
        self.key_dim = 2 * int(d_k) if wide else int(d_k)
        self.input_view = "wide" if wide else "neural"
        self.tau = float(tau)
        self.state_dtype = state_dtype

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> MemoryState:
        return MemoryState(M=torch.zeros(batch_size, self.num_values, self.key_dim, device=device, dtype=self.state_dtype))

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        self.check_event(event)
        M = state.M
        observe, v = safe_one_hot(event.kind, event.value, self.num_values, M.dtype)
        k = (event.key_vector_wide if self.wide else event.key_vector).to(M.dtype)
        r = read(M, k)
        ones = torch.ones(M.shape[0], 1, dtype=M.dtype, device=M.device)
        M_next = torch.where(observe[:, None, None], delta_write(M, k, v, ones), M)
        logits = query_logits(event.kind, self.tau * r, self.tau * r)
        diag = {"observe": observe} if diagnostics != "none" else {}
        return logits, state.replace(M=M_next), diag


class GatedDeltaSingleMemory(OnlineMemory):
    """``gated_delta_single``: ``M <- delta(M, k, v, beta, alpha)`` on observations.

    Features of the old read ``r = M k``: ``[clip(<v, r>, 0, 1),
    clip(||v - r|| / sqrt(2), 0, 2) / 2, clip(max(r), 0, 1)]`` (exact norm, kept in
    autograd). Final-layer weights ``N(0, 0.01)``, biases ``[logit(0.99), logit(0.75)]``.
    """

    summary_keys = ("alpha", "beta")

    def __init__(self, *, V: int, d_k: int, tau: float = TAU, state_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.method_id = "gated_delta_single"
        self.num_values = int(V)
        self.d_k = int(d_k)
        self.tau = float(tau)
        self.state_dtype = state_dtype
        self.net = nn.Sequential(nn.Linear(3, GATE_HIDDEN), nn.SiLU(), nn.Linear(GATE_HIDDEN, 2))
        with torch.no_grad():
            nn.init.normal_(self.net[2].weight, mean=0.0, std=FINAL_WEIGHT_STD)
            self.net[2].bias.copy_(torch.tensor([logit(GATED_DELTA_INITIAL_ALPHA), logit(GATED_DELTA_INITIAL_BETA)]))

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> MemoryState:
        return MemoryState(M=torch.zeros(batch_size, self.num_values, self.d_k, device=device, dtype=self.state_dtype))

    @staticmethod
    def features(r: Tensor, v: Tensor) -> Tensor:
        return torch.cat([agreement_feature(v, r), residual_feature(v, r), max_feature(r)], dim=-1)

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        self.check_event(event)
        M = state.M
        observe, v = safe_one_hot(event.kind, event.value, self.num_values, M.dtype)
        k = event.key_vector.to(M.dtype)
        r = read(M, k)
        ab = torch.sigmoid(self.net(self.features(r, v)))
        alpha, beta = ab[:, 0:1], ab[:, 1:2]
        M_next = torch.where(observe[:, None, None], delta_write(M, k, v, beta, alpha), M)
        logits = query_logits(event.kind, self.tau * r, self.tau * r)
        diag: dict[str, Tensor] = {}
        if diagnostics != "none":
            diag = {"observe": observe, "alpha": alpha.detach()[:, 0], "beta": beta.detach()[:, 0]}
        return logits, state.replace(M=M_next), diag


class GenericTwoBankMemory(OnlineMemory):
    """``generic_twobank``: a gated delta-rule controller over the matched state.

    State as ``DualBankMemory`` (``F``, ``S``: ``[V, d_k]``; ``E``: ``[1, d_k]``). On an
    observation, ``x = [v, F k, S k, E k]`` (``3 V + 1`` raw values, all in autograd)
    feeds ``sigmoid(Linear(3V+1, 64) -> SiLU -> Linear(64, 6))``, which gives
    ``(beta_F, alpha_F, beta_S, alpha_S, beta_E, e)``. Then
    ``F <- delta(F, k, v, beta_F, alpha_F)``, ``S <- delta(S, k, v, beta_S, alpha_S)``,
    ``E <- delta(E, k, e, beta_E)``. Current queries read ``tau F k``, stable queries
    ``tau S k``. Both banks only ever write the observed value: there is no deferred
    path and no hand-made gate feature. The key enters only through the reads.
    Final-layer weights ``N(0, 0.01)``, biases the logits of ``GENERIC_INITIAL_OUTPUTS``.
    """

    summary_keys = ("beta_s", "alpha_s")

    def __init__(self, *, V: int, d_k: int, tau: float = TAU, state_dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.method_id = "generic_twobank"
        self.num_values = int(V)
        self.d_k = int(d_k)
        self.tau = float(tau)
        self.state_dtype = state_dtype
        n_in = 3 * self.num_values + 1
        self.net = nn.Sequential(nn.Linear(n_in, GENERIC_HIDDEN), nn.SiLU(), nn.Linear(GENERIC_HIDDEN, len(GENERIC_INITIAL_OUTPUTS)))
        with torch.no_grad():
            nn.init.normal_(self.net[2].weight, mean=0.0, std=FINAL_WEIGHT_STD)
            self.net[2].bias.copy_(torch.tensor([logit(p) for p in GENERIC_INITIAL_OUTPUTS]))

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> MemoryState:
        def zeros(*shape: int) -> Tensor:
            return torch.zeros(batch_size, *shape, device=device, dtype=self.state_dtype)

        return MemoryState(F=zeros(self.num_values, self.d_k), S=zeros(self.num_values, self.d_k), E=zeros(1, self.d_k))

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        self.check_event(event)
        F, S, E = state.F, state.S, state.E
        observe, v = safe_one_hot(event.kind, event.value, self.num_values, S.dtype)
        k = event.key_vector.to(S.dtype)
        f, s, e = read(F, k), read(S, k), read(E, k)
        h = self.net(torch.cat([v, f, s, e], dim=-1))
        # One sigmoid per output column: a vectorized sigmoid over [B, 6] can round equal
        # rows differently (SIMD body and tail), which would break row independence.
        beta_f, alpha_f, beta_s, alpha_s, beta_e, e_value = (torch.sigmoid(h[:, j : j + 1]) for j in range(h.shape[1]))
        mask = observe[:, None, None]
        F_next = torch.where(mask, delta_write(F, k, v, beta_f, alpha_f), F)
        S_next = torch.where(mask, delta_write(S, k, v, beta_s, alpha_s), S)
        E_next = torch.where(mask, delta_write(E, k, e_value, beta_e), E)
        logits = query_logits(event.kind, self.tau * f, self.tau * s)
        diag: dict[str, Tensor] = {}
        if diagnostics != "none":
            diag = {"observe": observe, "beta_s": beta_s.detach()[:, 0], "alpha_s": alpha_s.detach()[:, 0]}
        return logits, state.replace(F=F_next, S=S_next, E=E_next), diag


class TableThresholdBaseline(OnlineMemory):
    """``table_threshold``: exact per-key table addressed by the opaque key id.

    Per key: ``last_val`` (int32, -1), ``stable_val`` (int32, -1), ``run_count``
    (int32, 0, capped at ``R``), ``valid`` (bool). The first observation commits its
    value; later observations commit when ``run_count >= h``. Logical state is
    ``13 * K`` bytes per stream, equal to the tensor allocation. Outputs are one-hot
    scores (logit 1 on the predicted value), so probability metrics do not apply.
    """

    input_view = "symbolic"
    probabilistic = False
    method_name = "table_threshold"

    def __init__(self, *, K: int, V: int, h: int, R: int = R_DEFAULT) -> None:
        super().__init__()
        if not 1 <= h <= R:
            raise ValueError(f"h must be in 1..{R}, got {h}")
        self.method_id = self.method_name
        self.K, self.num_values, self.h, self.R = int(K), int(V), int(h), int(R)

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> MemoryState:
        def full(value: int, dtype: torch.dtype) -> Tensor:
            return torch.full((batch_size, self.K), value, dtype=dtype, device=device)

        return MemoryState(
            symbolic={
                "last_val": full(-1, torch.int32),
                "stable_val": full(-1, torch.int32),
                "run_count": full(0, torch.int32),
                "valid": full(False, torch.bool),
            }
        )

    def logical_bytes_per_stream(self) -> int:
        return 13 * self.K

    def _begin_forward(self, state: MemoryState) -> MemoryState:
        return state.clone()

    def _forward_step(self, event: EventStep, state: MemoryState, diagnostics: str) -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        return self._advance_(event, state, diagnostics)

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        return self._advance_(event, state.clone(), diagnostics)

    def _advance_(self, event: EventStep, state: MemoryState, diagnostics: str) -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        """Update ``state`` (a private copy) in place."""
        self.check_event(event)
        tab = state.symbolic
        B = event.kind.shape[0]
        rows = torch.arange(B, device=event.kind.device)
        key = event.opaque_key_id.clamp(0, self.K - 1)
        observe = event.kind == OBSERVE
        y = event.value.clamp(min=0).to(torch.int32)
        last, stable = tab["last_val"][rows, key], tab["stable_val"][rows, key]
        run, valid = tab["run_count"][rows, key], tab["valid"][rows, key]

        same = valid & (y == last)
        run_new = torch.where(same, (run + 1).clamp(max=self.R), torch.ones_like(run))
        commit, value = self._commit(y, last, stable, valid, same, run_new)
        stable_new = torch.where(commit, value, stable)
        tab["last_val"][rows, key] = torch.where(observe, y, last)
        tab["stable_val"][rows, key] = torch.where(observe, stable_new, stable)
        tab["run_count"][rows, key] = torch.where(observe, run_new, run)
        tab["valid"][rows, key] = valid | observe

        logits = query_logits(event.kind, self._one_hot(last), self._one_hot(stable))
        diag: dict[str, Tensor] = {}
        if diagnostics != "none":
            diag = {"observe": observe, "run_count": run_new, "commit": commit & observe}
        return logits, state, diag

    def _commit(self, y: Tensor, last: Tensor, stable: Tensor, valid: Tensor, same: Tensor, run_new: Tensor) -> tuple[Tensor, Tensor]:
        """``(commit, value)`` after observing ``y`` (``same``: ``y`` repeats ``last``)."""
        return ~valid | (run_new >= self.h), y

    def _one_hot(self, idx: Tensor) -> Tensor:
        known = idx >= 0
        oh = nn.functional.one_hot(idx.clamp(min=0).to(torch.int64), self.num_values).to(torch.float32)
        return oh * known[:, None].to(torch.float32)


class TableRefuteBaseline(TableThresholdBaseline):
    """``table_refute``: exact-key table with the three-rule policy (amendment 1.1.0, 2.3).

    State and accounting equal ``table_threshold`` (``13 * K`` bytes per stream). On an
    observation ``y`` of a key with committed value ``stable`` and last value ``last``:

    1. first observation of the key: commit ``y``;
    2. ``y == stable``: keep;
    3. ``y != last`` and ``last != stable``: commit ``last`` (the previous candidate
       outlasted a temporary value, so it was permanent);
    4. ``y == last`` and the run of ``y`` reaches ``h``: commit ``y``;
    5. otherwise keep.

    Run counts are integers capped at ``R``; ``h <= R`` keeps rule 4 exact.
    """

    method_name = "table_refute"

    def _commit(self, y: Tensor, last: Tensor, stable: Tensor, valid: Tensor, same: Tensor, run_new: Tensor) -> tuple[Tensor, Tensor]:
        hold = valid & (y == stable)
        commit_last = valid & ~hold & ~same & (last != stable)
        commit_run = valid & ~hold & same & (run_new >= self.h)
        return ~valid | commit_last | commit_run, torch.where(commit_last, last, y)


class OracleBaseline:
    """``oracle``: reads private query targets. Metric plumbing and ceiling only.

    It is not an ``OnlineMemory``: it consumes private labels by design and must never
    train, tune, or feed any learned or tuned method. Query rows get logit
    ``ORACLE_LOGIT`` on the target and 0 elsewhere; other rows get zeros.
    """

    method_id = "oracle"
    probabilistic = True

    def __init__(self, V: int) -> None:
        self.num_values = int(V)

    def predict(self, kind: Tensor, target: Tensor) -> Tensor:
        is_query = (kind == QUERY_CURRENT) | (kind == QUERY_STABLE)
        idx = torch.where(is_query, target, torch.zeros_like(target)).clamp(0, self.num_values - 1)
        oh = nn.functional.one_hot(idx, self.num_values).to(torch.float32) * ORACLE_LOGIT
        return oh * is_query[..., None].to(torch.float32)


@dataclass(frozen=True)
class ChanceReference:
    """Analytical uniform predictor: accuracy ``1/V``, NLL ``log V``, Brier ``1 - 1/V``."""

    V: int

    @property
    def accuracy(self) -> float:
        return 1.0 / self.V

    @property
    def nll(self) -> float:
        return math.log(self.V)

    @property
    def brier(self) -> float:
        return 1.0 - 1.0 / self.V
