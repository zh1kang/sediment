"""Two-path memory with denoised gate inputs (protocol 2.0.0, development).

Same ``F``/``S``/``E`` state, ``F`` recurrence and query reads as ``TwoPathMemory``.
Three changes, each with a switch for its trained ablation:

* ``features``: the gate reads 13 inputs, the 8 two-path features and five categorical
  ones from the old reads: ``1[y == p]``, ``1[y == w]``, ``1[p == w]`` and the top-2
  margins ``clip(top1 - top2, 0, 1)`` of ``f_old`` and ``s``. ``y`` is the observed
  value, ``p = argmax f_old`` the previous fast winner, ``w = argmax s`` the slow
  winner. With ``features=False`` the five inputs are zero.
* ``trace``: the evidence trace counts challenger runs only, as in
  ``dual_challenger_rule``. A key is cold while ``max(s) < 0.35``; on an observation
  of a known key with ``y != w``, ``E`` stores ``run / R`` with
  ``run = min(R, 1 + 1[y == p] r_old)``; otherwise it stores ``0``. ``z[4]`` is
  ``run / R``. With ``trace=False`` the trace and ``z[4]`` are the registered ones
  (``r_new = min(R, 1 + m_f r_old)`` on every observation).
* ``cleanup``: the deferred target is ``onehot(p)``; with ``cleanup=False`` it is the
  raw fast read ``f_old``, as in ``TwoPathMemory``.

The slow write is ``S <- S + g ((1 - a) v + a target_prev - S k) k^T`` with ``(g, a)``
from a ``TwoPathMLP`` over the 13 inputs (514 trainable parameters, equal in every
ablation). The S-derived inputs (``z[1]``, ``z[3]``, ``z[6]``, ``z[7]`` and the slow
margin) stay in autograd; the categorical indicators carry no gradient.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from sediment.models.delta import delta_write
from sediment.models.evidence import (
    EVIDENCE_FEATURE_INDEX,
    NUM_TWO_PATH_FEATURES,
    R_DEFAULT,
    Evidence,
    compute_evidence,
    two_path_features,
)
from sediment.models.gates import TwoPathMLP
from sediment.models.memory import TAU, DualBankMemory, EventStep, query_logits, safe_one_hot
from sediment.models.rules import RULE_COLD_SLOW_MAX
from sediment.models.state import MemoryState

NUM_DENOISED_FEATURES = NUM_TWO_PATH_FEATURES + 5
DENOISED_FEATURE_NAMES: tuple[str, ...] = (
    "m_f", "m_s", "res_f", "res_s", "evidence_over_R", "max_f", "max_s", "fast_slow_agreement",
    "y_is_prev", "y_is_slow", "prev_is_slow", "margin_f", "margin_s",
)
CATEGORICAL_FEATURE_INDICES: tuple[int, ...] = tuple(range(NUM_TWO_PATH_FEATURES, NUM_DENOISED_FEATURES))


def top2_margin(x: Tensor) -> Tensor:
    """``clip(top1 - top2, 0, 1)`` as ``[B, 1]``."""
    top = torch.topk(x, 2, dim=-1).values
    return (top[:, 0:1] - top[:, 1:2]).clamp(0.0, 1.0)


class DenoisedTwoPathMemory(DualBankMemory):
    summary_keys = ("gate", "mix")

    def __init__(
        self,
        method_id: str,
        *,
        V: int,
        d_k: int,
        features: bool = True,
        trace: bool = True,
        cleanup: bool = True,
        R: int = R_DEFAULT,
        tau: float = TAU,
        state_dtype: torch.dtype = torch.float32,
    ) -> None:
        zero = () if features else CATEGORICAL_FEATURE_INDICES
        gate = TwoPathMLP(num_features=NUM_DENOISED_FEATURES, zero_features=zero)
        super().__init__(method_id, gate, V=V, d_k=d_k, R=R, tau=tau, state_dtype=state_dtype)
        self.features, self.trace, self.cleanup = bool(features), bool(trace), bool(cleanup)

    def gate_inputs(self, F: Tensor, S: Tensor, E: Tensor, k: Tensor, v: Tensor) -> tuple[Evidence, Tensor, Tensor, Tensor, Tensor]:
        """``(reads, z [B, 13], evidence [B, 1], e_target [B, 1], prev [B])`` from the old state."""
        ev = compute_evidence(F, S, E, k, v, R=self.R)
        y, prev, slow = v.argmax(dim=-1), ev.f.argmax(dim=-1), ev.s.argmax(dim=-1)
        if self.trace:
            cold = ev.s.detach().amax(dim=-1) < RULE_COLD_SLOW_MAX
            challenger = ~cold & (y != slow)
            run = (1.0 + (y == prev)[:, None].to(ev.r_old.dtype) * ev.r_old).clamp(1.0, float(self.R))
            evidence = run
            e_target = torch.where(challenger[:, None], run, torch.zeros_like(run)) / self.R
        else:
            evidence = ev.r_new
            e_target = ev.r_new / self.R
        z8 = two_path_features(ev)
        z8 = torch.cat([z8[:, :EVIDENCE_FEATURE_INDEX], evidence / self.R, z8[:, EVIDENCE_FEATURE_INDEX + 1 :]], dim=-1)
        dtype = z8.dtype
        categorical = torch.cat(
            [(y == prev)[:, None].to(dtype), (y == slow)[:, None].to(dtype), (prev == slow)[:, None].to(dtype),
             top2_margin(ev.f), top2_margin(ev.s)],
            dim=-1,
        )
        return ev, torch.cat([z8, categorical], dim=-1), evidence, e_target, prev

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        self.check_event(event)
        F, S, E = state.F, state.S, state.E
        observe, v = safe_one_hot(event.kind, event.value, self.num_values, S.dtype)
        k = event.key_vector.to(S.dtype)
        ev, z, evidence, e_target, prev = self.gate_inputs(F, S, E, k, v)
        g, a = self.gate(z, evidence)
        previous = nn.functional.one_hot(prev, self.num_values).to(S.dtype) if self.cleanup else ev.f
        target = (1 - a) * v + a * previous

        mask = observe[:, None, None]
        with torch.no_grad():
            ones = torch.ones_like(g)
            F_next = torch.where(mask, delta_write(F, k, v, ones), F)
            E_next = torch.where(mask, delta_write(E, k, e_target.detach(), ones), E)
        S_next = torch.where(mask, delta_write(S, k, target, g), S)

        logits = query_logits(event.kind, self.tau * ev.f, self.tau * ev.s)
        next_state = state.replace(F=F_next, S=S_next, E=E_next)
        diag: dict[str, Tensor] = {}
        if diagnostics != "none":
            diag = {"observe": observe, "gate": g.detach()[:, 0], "mix": a.detach()[:, 0], "r_new": evidence[:, 0].detach(),
                    "z": z.detach()}
        return logits, next_state, diag

    def extra_repr(self) -> str:
        return f"features={self.features}, trace={self.trace}, cleanup={self.cleanup}"


__all__ = ["CATEGORICAL_FEATURE_INDICES", "DENOISED_FEATURE_NAMES", "NUM_DENOISED_FEATURES", "DenoisedTwoPathMemory", "top2_margin"]
