"""Online memory API and the dual-bank memory (research.md 4.3-4.6, 5.1, 5.4).

``step`` consumes one event per stream and returns ``(logits [B, V], next_state,
diagnostics)``. ``forward`` is exactly repeated ``step`` in temporal order and accepts
an initial state, so chunked inference and TBPTT segments reproduce an
uninterrupted run. Only query rows receive non-zero logits. ``OBSERVE`` is the only
event kind that changes recurrent state; ``QUERY_CURRENT``, ``QUERY_STABLE`` and
``PAD`` leave every recurrent tensor bit-for-bit unchanged.

Diagnostics (detached, never fed back into the state):

* ``"none"``: nothing is collected.
* ``"summary"``: per-stream online sums over ``OBSERVE`` rows of each summary key
  (``<key>_sum``, ``<key>_sq_sum``, ``<key>_low_count`` (< 0.01),
  ``<key>_high_count`` (> 0.99)) and ``observe_count``.
* ``"full"``: every per-step diagnostic stacked to ``[B, T, ...]`` together with the
  ``observe`` mask; values on non-observe rows are computed on a masked sentinel
  input and carry no meaning.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import NamedTuple

import torch
from torch import Tensor, nn

from sediment.data.events import EventKind, PublicEventBatch
from sediment.models.delta import delta_write
from sediment.models.evidence import R_DEFAULT, compute_evidence, two_path_features
from sediment.models.gates import Gate, ShuffleEvidenceContext, TwoPathGate
from sediment.models.state import MemoryState

TAU = 8.0
DIAGNOSTIC_MODES = ("none", "summary", "full")
GATE_LOW, GATE_HIGH = 0.01, 0.99
INPUT_VIEWS = ("neural", "wide", "symbolic", "privileged")

OBSERVE = int(EventKind.OBSERVE)
QUERY_CURRENT = int(EventKind.QUERY_CURRENT)
QUERY_STABLE = int(EventKind.QUERY_STABLE)
PAD = int(EventKind.PAD)


class EventStep(NamedTuple):
    """One event per stream: ``kind [B]``, ``key_vector [B, d_k]``, ``value [B]``."""

    kind: Tensor
    key_vector: Tensor
    value: Tensor
    key_vector_wide: Tensor | None = None
    opaque_key_id: Tensor | None = None
    privileged_transition: Tensor | None = None

    @classmethod
    def at(cls, batch: PublicEventBatch, t: int) -> "EventStep":
        return cls(
            kind=batch.kind[:, t],
            key_vector=batch.key_vector[:, t],
            value=batch.value[:, t],
            key_vector_wide=None if batch.key_vector_wide is None else batch.key_vector_wide[:, t],
            opaque_key_id=None if batch.opaque_key_id is None else batch.opaque_key_id[:, t],
            privileged_transition=None if batch.privileged_transition is None else batch.privileged_transition[:, t],
        )


def iter_steps(batch: PublicEventBatch) -> Iterator[EventStep]:
    cols = [
        batch.kind.unbind(1),
        batch.key_vector.unbind(1),
        batch.value.unbind(1),
        None if batch.key_vector_wide is None else batch.key_vector_wide.unbind(1),
        None if batch.opaque_key_id is None else batch.opaque_key_id.unbind(1),
        None if batch.privileged_transition is None else batch.privileged_transition.unbind(1),
    ]
    for t in range(batch.length):
        yield EventStep(*(None if c is None else c[t] for c in cols))


def safe_one_hot(kind: Tensor, value: Tensor, V: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """``(observe mask [B], one-hot [B, V])``; non-observe sentinels map to value 0."""
    observe = kind == OBSERVE
    idx = torch.where(observe, value, torch.zeros_like(value)).clamp(0, V - 1)
    return observe, nn.functional.one_hot(idx, V).to(dtype)


def query_logits(kind: Tensor, current: Tensor, stable: Tensor) -> Tensor:
    """Current-query rows take ``current``, stable-query rows ``stable``, others exact zeros."""
    zeros = torch.zeros((), dtype=stable.dtype, device=stable.device)
    return torch.where(
        (kind == QUERY_CURRENT)[:, None], current, torch.where((kind == QUERY_STABLE)[:, None], stable, zeros)
    )


def check_view(view: str, *, has_wide: bool, has_opaque: bool, method_id: str, has_privileged: bool = False) -> None:
    """Causality firewall: each model receives exactly its permitted view. Only the
    ``privileged`` view of diagnostic oracles carries a private label."""
    expected = {
        "neural": (False, False, False),
        "wide": (True, False, False),
        "symbolic": (False, True, False),
        "privileged": (False, True, True),
    }[view]
    if (has_wide, has_opaque, has_privileged) != expected:
        raise ValueError(
            f"{method_id} expects the {view!r} view "
            f"(key_vector_wide={'set' if expected[0] else 'None'}, opaque_key_id={'set' if expected[1] else 'None'}, "
            f"privileged_transition={'set' if expected[2] else 'None'})"
        )


class _DiagnosticsAccumulator:
    def __init__(self, mode: str, summary_keys: tuple[str, ...]) -> None:
        if mode not in DIAGNOSTIC_MODES:
            raise ValueError(f"diagnostics must be one of {DIAGNOSTIC_MODES}, got {mode!r}")
        self.mode = mode
        self.summary_keys = summary_keys
        self.full: dict[str, list[Tensor]] = {}
        self.summary: dict[str, Tensor] = {}

    def add(self, diag: dict[str, Tensor]) -> None:
        if self.mode == "full":
            for k, v in diag.items():
                self.full.setdefault(k, []).append(v)
        elif self.mode == "summary" and "observe" in diag:
            obs = diag["observe"]
            acc = self.summary
            if not acc:
                acc["observe_count"] = torch.zeros(obs.shape[0], dtype=torch.int64, device=obs.device)
            acc["observe_count"] = acc["observe_count"] + obs.to(torch.int64)
            for key in self.summary_keys:
                x = diag[key].to(torch.float64)
                zero = torch.zeros_like(x)
                parts = {
                    "sum": torch.where(obs, x, zero),
                    "sq_sum": torch.where(obs, x * x, zero),
                    "low_count": (obs & (x < GATE_LOW)).to(torch.int64),
                    "high_count": (obs & (x > GATE_HIGH)).to(torch.int64),
                }
                for name, val in parts.items():
                    full_name = f"{key}_{name}"
                    acc[full_name] = acc[full_name] + val if full_name in acc else val

    def result(self) -> dict[str, Tensor]:
        if self.mode == "full":
            return {k: torch.stack(v, dim=1) for k, v in self.full.items()}
        return dict(self.summary)


class OnlineMemory(nn.Module):
    """Base API. Subclasses implement ``initial_state`` and ``step``."""

    method_id: str = "online_memory"
    input_view: str = "neural"
    num_values: int
    summary_keys: tuple[str, ...] = ()
    probabilistic: bool = True

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> MemoryState:
        raise NotImplementedError

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        raise NotImplementedError

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def check_event_batch(self, batch: PublicEventBatch) -> None:
        check_view(
            self.input_view,
            has_wide=batch.key_vector_wide is not None,
            has_opaque=batch.opaque_key_id is not None,
            has_privileged=batch.privileged_transition is not None,
            method_id=self.method_id,
        )

    def check_event(self, event: EventStep) -> None:
        check_view(
            self.input_view,
            has_wide=event.key_vector_wide is not None,
            has_opaque=event.opaque_key_id is not None,
            has_privileged=event.privileged_transition is not None,
            method_id=self.method_id,
        )

    # Symbolic comparators override these two hooks to update a private copy in place.
    def _begin_forward(self, state: MemoryState) -> MemoryState:
        return state

    def _forward_step(self, event: EventStep, state: MemoryState, diagnostics: str) -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        return self.step(event, state, diagnostics=diagnostics)

    def forward(
        self, public_events: PublicEventBatch, state: MemoryState | None = None, *, diagnostics: str = "none"
    ) -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        self.check_event_batch(public_events)
        acc = _DiagnosticsAccumulator(diagnostics, self.summary_keys)
        B = public_events.batch_size
        if state is None:
            state = self.initial_state(B, public_events.kind.device)
        elif state.batch_size != B:
            raise ValueError(f"state batch size {state.batch_size} != event batch size {B}")
        state = self._begin_forward(state)
        logits: list[Tensor] = []
        for event in iter_steps(public_events):
            lg, state, diag = self._forward_step(event, state, diagnostics)
            logits.append(lg)
            acc.add(diag)
        if logits:
            out = torch.stack(logits, dim=1)
        else:
            out = torch.zeros(B, 0, self.num_values, device=public_events.kind.device)
        return out, state, acc.result()


class DualBankMemory(OnlineMemory):
    """Fast bank ``F``, slow bank ``S``, evidence trace ``E`` and a slow-write gate.

    Per observation: features from the old state; ``g = gate(z, r_new)``;
    ``F <- delta(F, k, v, 1)``, ``E <- delta(E, k, r_new / R, 1)``,
    ``S <- delta(S, k, v, g)``. Current queries return ``tau * F k``, stable queries
    ``tau * S k``. All variants share the identical ``F``/``E`` recurrence; only the
    gate (and, for ``sediment_reset_trace``, ``r_old = 0``) differs.
    """

    summary_keys = ("gate",)

    def __init__(
        self,
        method_id: str,
        gate: Gate,
        *,
        V: int,
        d_k: int,
        R: int = R_DEFAULT,
        tau: float = TAU,
        reset_trace: bool = False,
        shuffle: ShuffleEvidenceContext | None = None,
        state_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.method_id = method_id
        self.gate = gate
        self.num_values = int(V)
        self.d_k = int(d_k)
        self.R = int(R)
        self.tau = float(tau)
        self.reset_trace = bool(reset_trace)
        if shuffle is not None and not gate.reads_evidence:
            raise ValueError("the shuffled-evidence intervention needs a gate that reads the evidence feature")
        self.shuffle = shuffle
        self.state_dtype = state_dtype

    @property
    def uses_evidence_trace(self) -> bool:
        return self.gate.reads_evidence and not self.reset_trace

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> MemoryState:
        def zeros(*shape: int) -> Tensor:
            return torch.zeros(batch_size, *shape, device=device, dtype=self.state_dtype)

        aux = {"event_index": torch.zeros(batch_size, dtype=torch.int64, device=device)} if self.shuffle else {}
        return MemoryState(
            F=zeros(self.num_values, self.d_k),
            S=zeros(self.num_values, self.d_k),
            E=zeros(1, self.d_k),
            aux=aux,
            unused=frozenset() if self.uses_evidence_trace else frozenset({"E"}),
        )

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        self.check_event(event)
        F, S, E = state.F, state.S, state.E
        observe, v = safe_one_hot(event.kind, event.value, self.num_values, S.dtype)
        k = event.key_vector.to(S.dtype)

        ev = compute_evidence(F, S, E, k, v, R=self.R, reset_trace=self.reset_trace)
        z_gate = ev.z
        aux = state.aux
        if self.shuffle is not None:
            position = aux["event_index"]
            z_gate = self.shuffle.apply(ev.z, observe, int(position[0]))
            aux = {**aux, "event_index": position + 1}
        g = self.gate(z_gate, ev.r_new)

        mask = observe[:, None, None]
        with torch.no_grad():
            ones = torch.ones_like(ev.r_new)
            F_next = torch.where(mask, delta_write(F, k, v, ones), F)
            E_next = torch.where(mask, delta_write(E, k, ev.r_new / self.R, ones), E)
        S_next = torch.where(mask, delta_write(S, k, v, g), S)

        logits = query_logits(event.kind, self.tau * ev.f, self.tau * ev.s)
        next_state = state.replace(F=F_next, S=S_next, E=E_next, aux=aux)
        diag: dict[str, Tensor] = {}
        if diagnostics != "none":
            diag = {
                "observe": observe,
                "gate": g.detach()[:, 0],
                "r_new": ev.r_new[:, 0],
                "z": z_gate.detach(),
            }
        return logits, next_state, diag


class TwoPathMemory(DualBankMemory):
    """Two-path consolidation (amendment 1.1.0, section 2.1).

    Same ``F``/``S``/``E`` state, ``F``/``E`` recurrence and query reads as
    ``DualBankMemory``. The gate reads ``z: [B, 8]`` (the 7 registered features and
    ``clip(<f_old, s>, 0, 1)``, with ``f_old`` the fast read before the write) and
    returns ``(g, a)``; the slow write is
    ``S <- S + g ((1 - a) v + a f_old - S k) k^T``. With ``a = 0`` every step is
    bit-for-bit the ``DualBankMemory`` step with the same ``g``. ``f_old`` carries no
    gradient (``F`` has no trainable parameters); ``s`` stays in autograd.
    """

    summary_keys = ("gate", "mix")

    def __init__(
        self,
        method_id: str,
        gate: TwoPathGate,
        *,
        V: int,
        d_k: int,
        R: int = R_DEFAULT,
        tau: float = TAU,
        state_dtype: torch.dtype = torch.float32,
    ) -> None:
        if not isinstance(gate, TwoPathGate):
            raise TypeError("TwoPathMemory needs a TwoPathGate")
        super().__init__(method_id, gate, V=V, d_k=d_k, R=R, tau=tau, state_dtype=state_dtype)

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        self.check_event(event)
        F, S, E = state.F, state.S, state.E
        observe, v = safe_one_hot(event.kind, event.value, self.num_values, S.dtype)
        k = event.key_vector.to(S.dtype)

        ev = compute_evidence(F, S, E, k, v, R=self.R, reset_trace=self.reset_trace)
        z = two_path_features(ev)
        g, a = self.gate(z, ev.r_new)
        target = (1 - a) * v + a * ev.f

        mask = observe[:, None, None]
        with torch.no_grad():
            ones = torch.ones_like(ev.r_new)
            F_next = torch.where(mask, delta_write(F, k, v, ones), F)
            E_next = torch.where(mask, delta_write(E, k, ev.r_new / self.R, ones), E)
        S_next = torch.where(mask, delta_write(S, k, target, g), S)

        logits = query_logits(event.kind, self.tau * ev.f, self.tau * ev.s)
        next_state = state.replace(F=F_next, S=S_next, E=E_next)
        diag: dict[str, Tensor] = {}
        if diagnostics != "none":
            diag = {
                "observe": observe,
                "gate": g.detach()[:, 0],
                "mix": a.detach()[:, 0],
                "r_new": ev.r_new[:, 0],
                "z": z.detach(),
            }
        return logits, next_state, diag
