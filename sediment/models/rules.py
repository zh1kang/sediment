"""Categorical consolidation rules and privileged oracle gates (protocol 2.0.0, development).

Every memory here allocates the physical ``F``/``S``/``E`` banks of ``DualBankMemory``
(2,112 float32 values per stream at the ID configuration) and uses the same ``F``
recurrence and query reads. The slow write is the two-path delta write
``S <- S + g (target - S k) k^T`` with ``g`` in ``{0, 1}``. ``target`` is the observed
value ``v`` or, for a deferred commit, the previous fast winner. With ``cleanup=True``
(the registered rules) the deferred target is ``onehot(argmax f_old)``; with
``cleanup=False`` it is the raw fast read ``f_old``, as in ``TwoPathMemory``.

Decisions compare argmax winners of the old reads, not bounded agreement features:
``y`` is the observed value, ``p = argmax f_old`` the previous fast winner,
``w = argmax s`` the slow winner, and a key is cold while ``max(s) < cold`` (the cut
``cold`` is ``0.35`` unless a configuration sets it).

``dual_challenger_rule`` (threshold ``h``), first matching rule wins:

1. cold key, or ``y == w``: write ``y``;
2. ``y != p``, ``p != w``, ``y != w`` and ``max(f_old) > 0.5``: write ``p`` (deferred
   commit: the previous challenger outlasted a newer value);
3. ``y == p != w`` and the challenger run ``>= h - 1e-3``: write ``y``;
4. otherwise hold.

Its evidence trace counts challenger values only. On an observation of a known key that
disagrees with the slow winner, ``E`` stores ``run / R`` with
``run = min(R, 1 + 1[y == p] r_old)`` and ``r_old = R clip(E k, 0, 1)``; on an
observation that agrees with the slow winner (or of a cold key) it stores ``0``.
``dual_challenger_nocount`` has no rule 3; its ``E`` is allocated but unused.

``dual_soft_challenger`` (threshold ``h``, commit gain ``c``, background gain ``b``)
makes the same decisions and keeps the same trace, but writes with three gains:
``g = 1`` for rule 1, ``g = c`` for the challenger commits of rules 2 and 3, and
``g = b`` toward ``y`` when rule 4 holds. With ``c = 1`` and ``b = 0`` it is
``dual_challenger_rule``.

Privileged diagnostics. They are never trained, tuned or placed in a comparator pool:

* ``oracle_prev_or_current`` advances the known-dynamics causal Bayesian filter
  (``bayes_known_smoothed``) on the symbolic view. After each observation it writes
  the MAP stable value if that value is ``y`` (``a = 0``) or ``p`` (``a = 1``), and
  holds otherwise. Its float64 posterior is extra state.
* ``oracle_persistence`` reads the private generator label ``transition``. It writes
  ``y`` at the first observation of a permanent change, on a cold key, or when
  ``y == w``, and holds otherwise. It never defers.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor, nn

from sediment.data.events import TransitionKind
from sediment.models.bayes import (
    ID_PRIOR,
    SMOOTHED_EPS,
    BayesPrior,
    CausalBayesianFilter,
)
from sediment.models.delta import delta_write
from sediment.models.evidence import (
    R_DEFAULT,
    Evidence,
    compute_evidence,
    two_path_features,
)
from sediment.models.gates import THRESHOLD_TOL, Gate
from sediment.models.memory import (
    TAU,
    DualBankMemory,
    EventStep,
    query_logits,
    safe_one_hot,
)
from sediment.models.state import MemoryState

# Cut points of the categorical rules.
RULE_COLD_SLOW_MAX = 0.35
FAST_CONFIDENT = 0.5
CHALLENGER_H_GRID: tuple[float | int, ...] = (7.5, 8, 8.5, 9, 9.5, 10)
_PERMANENT = int(TransitionKind.PERMANENT)


class RuleInputs(NamedTuple):
    """Old-state reads and argmax winners of one event (``[B]`` unless noted)."""

    ev: Evidence  # f, s: [B, V]; r_old, r_new: [B, 1]
    observe: Tensor
    y: Tensor  # observed value (0 on non-observe rows)
    prev: Tensor  # argmax f_old
    slow: Tensor  # argmax s
    cold: Tensor  # max(s) < RULE_COLD_SLOW_MAX


class RuleDecision(NamedTuple):
    write: Tensor  # [B] bool: g = 1
    defer: Tensor  # [B] bool: target is the previous fast winner (a = 1)
    run: Tensor  # [B, 1] evidence estimate reported as ``r_new``
    e_target: Tensor  # [B, 1] value written into E (strength 1)
    gain: Tensor | None = None  # [B] write strength in [0, 1]; None: ``write`` as 0 or 1


class ChallengerRules(NamedTuple):
    """Disjoint rule masks of the challenger family (``[B]`` bool unless noted)."""

    refresh: Tensor  # rule 1: cold key or ``y == w``
    defer: Tensor  # rule 2: deferred commit of the previous fast winner
    commit: Tensor  # rule 3: the challenger run reached ``h``
    challenger: Tensor  # known key with ``y != w``
    run: Tensor  # [B, 1]


class RulePolicy(Gate):
    """Placeholder gate of the rule memories: they decide in ``decide``, not ``forward``."""

    def __init__(self, reads_evidence: bool) -> None:
        super().__init__()
        self.reads_evidence = bool(reads_evidence)

    def forward(self, z: Tensor, r_new: Tensor) -> Tensor:
        raise TypeError("rule memories decide in their step; the policy is not a feature gate")


class CategoricalRuleMemory(DualBankMemory):
    """Base of the rule memories: argmax inputs, ``{0, 1}`` writes, deferred target."""

    summary_keys = ("gate", "mix")

    def __init__(
        self,
        method_id: str,
        *,
        V: int,
        d_k: int,
        R: int = R_DEFAULT,
        tau: float = TAU,
        reads_evidence: bool,
        cleanup: bool = True,
        cold: float = RULE_COLD_SLOW_MAX,
        state_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(method_id, RulePolicy(reads_evidence), V=V, d_k=d_k, R=R, tau=tau, state_dtype=state_dtype)
        if not 0.0 < float(cold) < 1.0:
            raise ValueError(f"the cold cut must be in (0, 1), got {cold}")
        self.cleanup = bool(cleanup)
        self.cold = float(cold)

    def decide(self, event: EventStep, state: MemoryState, inputs: RuleInputs) -> RuleDecision:  # pragma: no cover - interface
        raise NotImplementedError

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        return self._advance(event, state, diagnostics)

    def _advance(self, event: EventStep, state: MemoryState, diagnostics: str) -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        self.check_event(event)
        F, S, E = state.F, state.S, state.E
        observe, v = safe_one_hot(event.kind, event.value, self.num_values, S.dtype)
        k = event.key_vector.to(S.dtype)
        ev = compute_evidence(F, S, E, k, v, R=self.R)
        inputs = RuleInputs(
            ev=ev,
            observe=observe,
            y=v.argmax(dim=-1),
            prev=ev.f.argmax(dim=-1),
            slow=ev.s.argmax(dim=-1),
            cold=ev.s.amax(dim=-1) < self.cold,
        )
        dec = self.decide(event, state, inputs)
        g = (dec.write if dec.gain is None else dec.gain).to(S.dtype)[:, None]
        a = dec.defer.to(S.dtype)[:, None]
        previous = nn.functional.one_hot(inputs.prev, self.num_values).to(S.dtype) if self.cleanup else ev.f
        target = torch.where(dec.defer[:, None], previous, v)

        mask = observe[:, None, None]
        with torch.no_grad():
            ones = torch.ones_like(ev.r_new)
            F_next = torch.where(mask, delta_write(F, k, v, ones), F)
            E_next = torch.where(mask, delta_write(E, k, dec.e_target, ones), E)
        S_next = torch.where(mask, delta_write(S, k, target, g), S)

        logits = query_logits(event.kind, self.tau * ev.f, self.tau * ev.s)
        next_state = state.replace(F=F_next, S=S_next, E=E_next)
        diag: dict[str, Tensor] = {}
        if diagnostics != "none":
            diag = {"observe": observe, "gate": g.detach()[:, 0], "mix": a.detach()[:, 0], "r_new": dec.run[:, 0],
                    "z": two_path_features(ev).detach()}
        return logits, next_state, diag


class ChallengerRuleMemory(CategoricalRuleMemory):
    """``dual_challenger_rule`` (``count=True``) and ``dual_challenger_nocount``."""

    def __init__(self, method_id: str, *, h: float | None, count: bool = True, tol: float = THRESHOLD_TOL, **kw) -> None:
        if count and (h is None or not 1.0 <= float(h) <= kw.get("R", R_DEFAULT)):
            raise ValueError(f"the challenger count needs h in [1, R], got {h}")
        if not count and h is not None:
            raise ValueError("the no-count rule takes no threshold")
        super().__init__(method_id, reads_evidence=count, **kw)
        self.h = None if h is None else float(h)
        self.count = bool(count)
        self.tol = float(tol)

    def rules(self, inputs: RuleInputs) -> ChallengerRules:
        ev, y, prev, slow, cold = inputs.ev, inputs.y, inputs.prev, inputs.slow, inputs.cold
        agree = slow == y
        repeat = prev == y
        challenger = ~cold & ~agree
        run = (1.0 + repeat[:, None].to(ev.r_old.dtype) * ev.r_old).clamp(1.0, float(self.R))
        defer = challenger & ~repeat & (prev != slow) & (ev.f.amax(dim=-1) > FAST_CONFIDENT)
        commit = challenger & repeat & (run[:, 0] >= self.h - self.tol) if self.count else torch.zeros_like(defer)
        return ChallengerRules(refresh=cold | agree, defer=defer, commit=commit, challenger=challenger, run=run)

    def gains(self, r: ChallengerRules) -> Tensor | None:
        """Write strengths ``[B]``; ``None``: every write has strength 1."""
        return None

    def decide(self, event: EventStep, state: MemoryState, inputs: RuleInputs) -> RuleDecision:
        r = self.rules(inputs)
        e_target = torch.where(r.challenger[:, None], r.run, torch.zeros_like(r.run)) / self.R
        gain = self.gains(r)
        write = r.refresh | r.defer | r.commit if gain is None else gain > 0
        return RuleDecision(write=write, defer=r.defer, run=r.run, e_target=e_target, gain=gain)

    def extra_repr(self) -> str:
        return f"h={self.h}, count={self.count}, cold={self.cold}, cleanup={self.cleanup}"


class SoftChallengerRuleMemory(ChallengerRuleMemory):
    """``dual_soft_challenger``: the decisions of ``dual_challenger_rule`` with commit
    gain ``c`` (rules 2 and 3) and background gain ``b`` toward ``y`` on held rows."""

    def __init__(self, method_id: str, *, h: float, c: float, b: float, **kw) -> None:
        for name, value in (("c", c), ("b", b)):
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        super().__init__(method_id, h=h, count=True, **kw)
        self.c, self.b = float(c), float(b)

    def gains(self, r: ChallengerRules) -> Tensor:
        one, c, b = (torch.full_like(r.run[:, 0], x) for x in (1.0, self.c, self.b))
        return torch.where(r.refresh, one, torch.where(r.defer | r.commit, c, b))

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, c={self.c}, b={self.b}"


class PersistenceOracleMemory(CategoricalRuleMemory):
    """``oracle_persistence``: privileged label ``transition == PERMANENT``."""

    input_view = "privileged"

    def __init__(self, method_id: str = "oracle_persistence", **kw) -> None:
        super().__init__(method_id, reads_evidence=False, **kw)

    def decide(self, event: EventStep, state: MemoryState, inputs: RuleInputs) -> RuleDecision:
        permanent = event.privileged_transition == _PERMANENT
        write = inputs.cold | (inputs.slow == inputs.y) | permanent
        ev = inputs.ev
        return RuleDecision(write=write, defer=torch.zeros_like(write), run=ev.r_new, e_target=ev.r_new / self.R)


class PosteriorOracleMemory(CategoricalRuleMemory):
    """``oracle_prev_or_current``: MAP of the known-dynamics posterior, restricted to
    ``{y, p}``. The posterior tensors live in ``state.symbolic``/``state.aux``;
    ``forward`` copies the initial state once and advances that copy in place, as
    ``CausalBayesianFilter`` does."""

    input_view = "symbolic"

    def __init__(
        self,
        method_id: str = "oracle_prev_or_current",
        *,
        K: int,
        prior: BayesPrior = ID_PRIOR,
        eps: float = SMOOTHED_EPS,
        **kw,
    ) -> None:
        super().__init__(method_id, reads_evidence=False, **kw)
        self.K = int(K)
        self.posterior = CausalBayesianFilter(K=K, V=self.num_values, prior=prior, eps=eps, method_id=method_id)
        self._posterior_aux = tuple(self.posterior.initial_state(1).aux)

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> MemoryState:
        banks = super().initial_state(batch_size, device)
        post = self.posterior.initial_state(batch_size, device)
        return banks.replace(symbolic=dict(post.symbolic), aux={**banks.aux, **post.aux})

    def _begin_forward(self, state: MemoryState) -> MemoryState:
        return state.clone()

    def _forward_step(self, event: EventStep, state: MemoryState, diagnostics: str) -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        return self._advance(event, state, diagnostics)

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        return self._advance(event, state.clone(), diagnostics)

    def decide(self, event: EventStep, state: MemoryState, inputs: RuleInputs) -> RuleDecision:
        sub = MemoryState(symbolic=state.symbolic, aux={k: state.aux[k] for k in self._posterior_aux})
        self.posterior._advance_(event, sub, "none")
        rows = torch.arange(event.kind.shape[0], device=event.kind.device)
        key = event.opaque_key_id.clamp(0, self.K - 1)
        N, T = state.symbolic["normal"][rows, key], state.symbolic["temp"][rows, key]
        best = CausalBayesianFilter.stable_marginal(N, T).argmax(dim=-1)
        current = best == inputs.y
        defer = ~current & (best == inputs.prev)
        ev = inputs.ev
        return RuleDecision(write=current | defer, defer=defer, run=ev.r_new, e_target=ev.r_new / self.R)


__all__ = [
    "CHALLENGER_H_GRID",
    "CategoricalRuleMemory",
    "ChallengerRuleMemory",
    "ChallengerRules",
    "PersistenceOracleMemory",
    "PosteriorOracleMemory",
    "RuleDecision",
    "RuleInputs",
    "SoftChallengerRuleMemory",
]
