"""Exact causal Bayesian filter ``bayes_known`` (research.md 5.3, FINAL_PLAN 5.3).

Per key, the posterior over latent states is held in float64:

* ``normal[b, i, s]``: ``N(s)``, normal mode with stable (and current) value ``s``.
* ``temp[b, i, s, u, r]``: ``T(s, u, r)``, stable ``s``, temporary value ``u != s``,
  ``r`` further temporary emissions remaining (``r = 0 .. D_max - 1``). The diagonal
  ``u == s`` is identically zero.

For an observation ``y`` of key ``i`` (after warm-up), with emission likelihood
``L(e) = p(y | emitted e)`` (``1[e == y]`` exact; ``(1 - eps) 1[e == y] + eps / V``
smoothed)::

    N'(s)      = L(s) * [ N(s) (1 - p_perm - p_temp)
                          + p_perm / (V - 1) * sum_{s' != s} N(s')
                          + sum_u T(s, u, 0) ]
    T'(s,u,r)  = L(u) * [ N(s) p_temp / ((V - 1) n_D) 1[D_min <= r + 1 <= D_max] 1[u != s]
                          + T(s, u, r + 1) ]

then normalize. The update is observation-conditioned and factored per state
(``O(V^2 D_max)`` per observation), never a dense state-to-state matrix. Warm-up
convention: while fewer than ``2 K`` observations have been processed in the stream
(or on a key's first observation) the posterior is set to ``N(y)`` without hazards.
Every stream starts with ``2 K`` warm-up observations, so this equals the shared
``event_index < 2 K`` rule while counting only observations; queries and padding
leave every state tensor, including the counters, unchanged.

``zero_support`` marks post-warm-up observations with zero likelihood under the
unsmoothed prior given the history. The exact filter (``eps = 0``) raises on such an
observation because its posterior is undefined. The smoothed filter's posterior has
full support, so it tracks the exact-prior support separately as boolean shadow
state (``aux``, not counted as recurrent memory): the support propagates through
the same transitions and keeps only states that emit ``y``. When no supported state
can emit ``y``, the event is counted and the support restarts at every state that
emits ``y`` (``N(y)`` and all ``T(s, y, r)``). The smoothed posterior itself stays
normalized. Under the ID prior (``p_perm > 0``) a permanent change can explain any
emission, so the count is zero on every stream; it becomes positive only for priors
that exclude a transition.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from sediment.models.memory import OBSERVE, EventStep, OnlineMemory, query_logits
from sediment.models.state import MemoryState

PROBABILITY_FLOOR = 1e-12
SMOOTHED_EPS = 1e-6


class ZeroSupportError(RuntimeError):
    """An observation has zero likelihood under the exact (unsmoothed) prior."""


@dataclass(frozen=True)
class BayesPrior:
    p_perm: float = 0.04
    p_temp: float = 0.12
    duration_min: int = 1
    duration_max: int = 8

    def __post_init__(self) -> None:
        if not (0.0 <= self.p_perm and 0.0 <= self.p_temp and self.p_perm + self.p_temp < 1.0):
            raise ValueError("need p_perm, p_temp >= 0 and p_perm + p_temp < 1")
        if not 1 <= self.duration_min <= self.duration_max:
            raise ValueError("need 1 <= duration_min <= duration_max")

    @property
    def num_durations(self) -> int:
        return self.duration_max - self.duration_min + 1


# Frozen ID transition law used for every bayes_known evaluation (including OOD).
ID_PRIOR = BayesPrior()


def floor_renormalize(p: Tensor, floor: float = PROBABILITY_FLOOR) -> Tensor:
    """Reporting helper: ``max(p, floor)`` renormalized over the last dimension."""
    q = p.clamp_min(floor)
    return q / q.sum(dim=-1, keepdim=True)


class CausalBayesianFilter(OnlineMemory):
    """Vectorized float64 posterior filter over a batch of streams.

    ``step`` is functional (it updates a copy). ``forward`` copies the initial state
    once and then advances that private copy in place, which is arithmetically
    identical to repeated ``step``.
    """

    input_view = "symbolic"

    def __init__(self, *, K: int, V: int, prior: BayesPrior = ID_PRIOR, eps: float = 0.0, method_id: str | None = None) -> None:
        super().__init__()
        if V < 2:
            raise ValueError("V must be >= 2")
        if not 0.0 <= eps < 1.0:
            raise ValueError("eps must be in [0, 1)")
        self.K, self.num_values, self.prior, self.eps = int(K), int(V), prior, float(eps)
        self.method_id = method_id or ("bayes_known_exact" if eps == 0.0 else "bayes_known_smoothed")
        self.D = prior.duration_max
        V_, D = self.num_values, self.D
        offdiag = 1.0 - torch.eye(V_, dtype=torch.float64)
        r = torch.arange(D, dtype=torch.float64)
        dur = ((r + 1 >= prior.duration_min) & (r + 1 <= prior.duration_max)).to(torch.float64)
        temp_rate = prior.p_temp / ((V_ - 1) * prior.num_durations)
        # Entry weight N(s) -> T(s, u, r): [V, V, D].
        self.register_buffer("temp_entry", temp_rate * offdiag[:, :, None] * dur[None, None, :], persistent=False)
        self.register_buffer("offdiag", offdiag.to(torch.bool), persistent=False)

    @property
    def warmup_events(self) -> int:
        return 2 * self.K

    def initial_state(self, batch_size: int, device: torch.device | str | None = None) -> MemoryState:
        K, V, D = self.K, self.num_values, self.D
        f64 = dict(dtype=torch.float64, device=device)
        aux = {
            "observe_count": torch.zeros(batch_size, dtype=torch.int64, device=device),
            "zero_support_count": torch.zeros(batch_size, dtype=torch.int64, device=device),
        }
        if self.eps > 0.0:
            aux["support_normal"] = torch.zeros(batch_size, K, V, dtype=torch.bool, device=device)
            aux["support_temp"] = torch.zeros(batch_size, K, V, V, D, dtype=torch.bool, device=device)
        return MemoryState(
            symbolic={"normal": torch.zeros(batch_size, K, V, **f64), "temp": torch.zeros(batch_size, K, V, V, D, **f64)},
            aux=aux,
        )

    # -- posterior algebra ----------------------------------------------------

    def likelihood(self, y: Tensor) -> Tensor:
        """``L(e) = p(y | e)`` as ``[B, V]`` float64."""
        oh = nn.functional.one_hot(y, self.num_values).to(torch.float64)
        if self.eps == 0.0:
            return oh
        return (1.0 - self.eps) * oh + self.eps / self.num_values

    def predict_update(self, N: Tensor, T: Tensor) -> tuple[Tensor, Tensor]:
        """Prior-predictive masses by destination state, before the likelihood:
        ``base_N [n, V]`` (each emits ``s``) and ``base_T [n, V, V, D]`` (each emits ``u``)."""
        p = self.prior
        V = self.num_values
        sum_N = N.sum(dim=-1, keepdim=True)
        base_N = N * (1.0 - p.p_perm - p.p_temp) + (p.p_perm / (V - 1)) * (sum_N - N) + T[..., 0].sum(dim=-1)
        shifted = torch.cat([T[..., 1:], torch.zeros_like(T[..., :1])], dim=-1)
        base_T = N[:, :, None, None] * self.temp_entry + shifted
        return base_N, base_T

    @staticmethod
    def stable_marginal(N: Tensor, T: Tensor) -> Tensor:
        return N + T.sum(dim=(-2, -1))

    @staticmethod
    def current_marginal(N: Tensor, T: Tensor) -> Tensor:
        return N + T.sum(dim=(-3, -1))

    # -- stepping -----------------------------------------------------------

    def _begin_forward(self, state: MemoryState) -> MemoryState:
        return state.clone()

    def _forward_step(self, event: EventStep, state: MemoryState, diagnostics: str) -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        return self._advance_(event, state, diagnostics)

    def step(self, event: EventStep, state: MemoryState, *, diagnostics: str = "none") -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        return self._advance_(event, state.clone(), diagnostics)

    def _advance_(self, event: EventStep, state: MemoryState, diagnostics: str) -> tuple[Tensor, MemoryState, dict[str, Tensor]]:
        """Advance ``state`` (a private copy) in place."""
        self.check_event(event)
        normal, temp = state.symbolic["normal"], state.symbolic["temp"]
        count, zero_support = state.aux["observe_count"], state.aux["zero_support_count"]
        V = self.num_values
        kind = event.kind
        B = kind.shape[0]
        rows = torch.arange(B, device=kind.device)
        key = event.opaque_key_id.clamp(0, self.K - 1)
        observe = kind == OBSERVE
        y = torch.where(observe, event.value, torch.zeros_like(event.value)).clamp(0, V - 1)

        N, T = normal[rows, key], temp[rows, key]
        p_stable = self.stable_marginal(N, T)
        p_current = self.current_marginal(N, T)

        base_N, base_T = self.predict_update(N, T)
        L = self.likelihood(y)
        N_post = L * base_N
        T_post = L[:, None, :, None] * base_T
        Z = N_post.sum(dim=-1) + T_post.sum(dim=(1, 2, 3))

        first = (N.sum(dim=-1) + T.sum(dim=(1, 2, 3))) == 0
        reinit = (count < self.warmup_events) | first
        y_hot = nn.functional.one_hot(y, V).to(torch.bool)
        if self.eps == 0.0:
            support_N, support_T = base_N, base_T  # the exact posterior is its own support
        else:
            sup_N, sup_T = state.aux["support_normal"], state.aux["support_temp"]
            support_N, support_T = self.predict_update(sup_N[rows, key].to(torch.float64), sup_T[rows, key].to(torch.float64))
        emit_y = (support_N + support_T.sum(dim=(1, 3))).gather(1, y[:, None])[:, 0]
        unsupported = observe & ~reinit & ~(emit_y > 0)
        if self.eps > 0.0:
            restart = unsupported | reinit
            new_sup_N = torch.where(restart[:, None], y_hot, (support_N > 0) & y_hot)
            emits_y_T = (support_T > 0) & y_hot[:, None, :, None]
            # Warm-up and first observations restart at N(y) only; an unsupported
            # observation restarts at every state that emits y.
            restart_T = unsupported[:, None, None, None] & self.offdiag[None, :, :, None] & y_hot[:, None, :, None]
            new_sup_T = torch.where(restart[:, None, None, None], restart_T, emits_y_T)
            old_N, old_T = sup_N[rows, key], sup_T[rows, key]
            sup_N[rows, key] = torch.where(observe[:, None], new_sup_N, old_N)
            sup_T[rows, key] = torch.where(observe[:, None, None, None], new_sup_T, old_T)
        if self.eps == 0.0 and bool(unsupported.any()):
            raise ZeroSupportError(
                f"{self.method_id}: observation with zero likelihood under the exact prior "
                f"(rows {torch.nonzero(unsupported).flatten().tolist()}); use the smoothed filter"
            )
        Z_safe = torch.where(Z > 0, Z, torch.ones_like(Z))
        oh = y_hot.to(torch.float64)
        N_new = torch.where(reinit[:, None], oh, N_post / Z_safe[:, None])
        T_new = torch.where(reinit[:, None, None, None], torch.zeros_like(T_post), T_post / Z_safe[:, None, None, None])

        normal[rows, key] = torch.where(observe[:, None], N_new, N)
        temp[rows, key] = torch.where(observe[:, None, None, None], T_new, T)
        count += observe.to(torch.int64)
        zero_support += unsupported.to(torch.int64)

        logits = query_logits(
            kind, torch.log(floor_renormalize(p_current)), torch.log(floor_renormalize(p_stable))
        )
        diag: dict[str, Tensor] = {}
        if diagnostics != "none":
            diag = {"observe": observe, "zero_support": unsupported}
        return logits, state, diag

    def posterior(self, state: MemoryState, b: int, key: int) -> tuple[Tensor, Tensor]:
        """``(N [V], T [V, V, D])`` of one key in one stream (views into the state)."""
        return state.symbolic["normal"][b, key], state.symbolic["temp"][b, key]


def bytes_per_stream(K: int, V: int, D_max: int) -> int:
    """Float64 posterior bytes per stream: ``8 * (K V + K V^2 D_max)``."""
    return 8 * (K * V + K * V * V * D_max)

