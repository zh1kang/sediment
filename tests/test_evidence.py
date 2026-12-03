"""Evidence trace, gate features, and float64 gradient checks (research.md 4.4, 10; M6, M7)."""

from __future__ import annotations

import math

import pytest
import torch
from torch.func import functional_call

from sediment.models.delta import delta_write, read
from sediment.models.evidence import (
    FEATURE_NAMES,
    R_DEFAULT,
    assemble_features,
    compute_evidence,
    compute_fast_features,
    compute_slow_features,
)
from sediment.models.gates import LearnedGateMLP

f64 = torch.float64
V, D = 6, 8


def _onehot(i: int, n: int = V, dtype=f64) -> torch.Tensor:
    return torch.nn.functional.one_hot(torch.tensor([i]), n).to(dtype)


def _basis(i: int, d: int = D, dtype=f64) -> torch.Tensor:
    return torch.nn.functional.one_hot(torch.tensor([i]), d).to(dtype)


class _ExactAddressTrace:
    """Runs the F/E recurrence for one exactly addressed key (unit basis vector)."""

    def __init__(self, dtype=f64) -> None:
        self.F = torch.zeros(1, V, D, dtype=dtype)
        self.S = torch.zeros(1, V, D, dtype=dtype)
        self.E = torch.zeros(1, 1, D, dtype=dtype)
        self.k = _basis(0, dtype=dtype)
        self.dtype = dtype

    def observe(self, value: int, **kw) -> torch.Tensor:
        v = _onehot(value, dtype=self.dtype)
        ev = compute_evidence(self.F, self.S, self.E, self.k, v, **kw)
        ones = torch.ones(1, 1, dtype=self.dtype)
        self.F = delta_write(self.F, self.k, v, ones)
        self.E = delta_write(self.E, self.k, ev.r_new / R_DEFAULT, ones)
        return ev.r_new


def test_repeated_observations_count_up_to_R_and_reset():
    tr = _ExactAddressTrace()
    counts = [float(tr.observe(2)) for _ in range(R_DEFAULT + 5)]
    assert counts == [float(min(n, R_DEFAULT)) for n in range(1, R_DEFAULT + 6)]
    assert float(tr.observe(4)) == 1.0  # a changed value resets the run
    assert float(tr.observe(4)) == 2.0
    assert float(tr.observe(2)) == 1.0


def test_reset_trace_variant_keeps_r_new_at_one():
    tr = _ExactAddressTrace()
    assert [float(tr.observe(3, reset_trace=True)) for _ in range(5)] == [1.0] * 5


def test_evidence_uses_old_fast_memory():
    tr = _ExactAddressTrace()
    tr.observe(1)
    v = _onehot(5)
    ev = compute_evidence(tr.F, tr.S, tr.E, tr.k, v)
    # The old F holds value 1, so the new value 5 disagrees: m_f = 0, r_new = 1.
    assert float(ev.z[0, 0]) == 0.0 and float(ev.r_new) == 1.0
    assert torch.equal(ev.f, read(tr.F, tr.k))
    # Evidence from the already-written memory would confirm itself (m_f = 1).
    F_written = delta_write(tr.F, tr.k, v, torch.ones(1, 1, dtype=f64))
    assert float(compute_evidence(F_written, tr.S, tr.E, tr.k, v).z[0, 0]) == 1.0


def test_features_are_finite_and_bounded():
    gen = torch.Generator().manual_seed(0)
    for scale in (0.0, 0.1, 1.0, 10.0, 1e4):
        B = 64
        F = scale * torch.randn(B, V, D, generator=gen, dtype=f64)
        S = scale * torch.randn(B, V, D, generator=gen, dtype=f64)
        E = scale * torch.randn(B, 1, D, generator=gen, dtype=f64)
        k = torch.randn(B, D, generator=gen, dtype=f64)
        k = k / k.norm(dim=-1, keepdim=True)
        v = torch.nn.functional.one_hot(torch.randint(0, V, (B,), generator=gen), V).to(f64)
        ev = compute_evidence(F, S, E, k, v)
        assert ev.z.shape == (B, len(FEATURE_NAMES)) == (B, 7)
        assert torch.isfinite(ev.z).all()
        assert (ev.z >= 0).all() and (ev.z <= 1).all()
        assert (ev.r_new >= 1).all() and (ev.r_new <= R_DEFAULT).all()
        assert torch.allclose(ev.z[:, 4:5], ev.r_new / R_DEFAULT)


def test_feature_values_match_formula():
    f = torch.tensor([[0.2, 0.7, -0.1, 0.0, 0.3, 0.05]], dtype=f64)
    s = torch.tensor([[1.5, -0.2, 0.4, 0.1, 0.0, 0.2]], dtype=f64)
    e_read = torch.tensor([[0.25]], dtype=f64)
    v = _onehot(1)
    fast = compute_fast_features(f, e_read, v)
    z = assemble_features(fast.z, compute_slow_features(s, v))[0]
    r_new = min(max(1 + 0.7 * 16 * 0.25, 1), 16)
    expected = [
        0.7,
        0.0,  # <v, s> = -0.2 clipped to 0
        min(max(float(torch.linalg.vector_norm(v - f)) / math.sqrt(2), 0), 2) / 2,
        min(max(float(torch.linalg.vector_norm(v - s)) / math.sqrt(2), 0), 2) / 2,
        r_new / 16,
        0.7,
        1.0,  # max(s) = 1.5 clipped to 1
    ]
    assert torch.allclose(z, torch.tensor(expected, dtype=f64), atol=1e-14)


def test_autograd_boundary_fast_detached_slow_attached():
    gen = torch.Generator().manual_seed(1)
    F = torch.randn(2, V, D, generator=gen, dtype=f64, requires_grad=True)
    S = torch.randn(2, V, D, generator=gen, dtype=f64, requires_grad=True)
    E = torch.rand(2, 1, D, generator=gen, dtype=f64, requires_grad=True)
    k = torch.randn(2, D, generator=gen, dtype=f64)
    k = k / k.norm(dim=-1, keepdim=True)
    v = torch.eye(V, dtype=f64)[:2]
    ev = compute_evidence(F, S, E, k, v)
    assert not ev.f.requires_grad and not ev.r_new.requires_grad
    assert ev.s.requires_grad and ev.z.requires_grad
    (grad_S,) = torch.autograd.grad(ev.z[:, [1, 3, 6]].sum(), S, retain_graph=True)
    assert grad_S.abs().sum() > 0
    # Fast features carry no gradient path to S.
    (grad_fast,) = torch.autograd.grad(ev.z[:, [0, 2, 4, 5]].sum(), S, allow_unused=True, materialize_grads=True)
    assert torch.count_nonzero(grad_fast) == 0


def test_zero_residual_gradient_is_finite_zero():
    """At s == v exactly the exact-norm residual has a finite zero subgradient (M6)."""
    k = _basis(0)
    v = _onehot(2)
    S = (v[:, :, None] * k[:, None, :]).clone().requires_grad_(True)  # read(S, k) == v exactly
    s = read(S, k)
    assert torch.equal(s, v)
    feats = compute_slow_features(s, v)
    assert float(feats[0, 1].detach()) == 0.0
    (grad,) = torch.autograd.grad(feats[:, 1].sum(), S, retain_graph=True)
    assert torch.isfinite(grad).all() and torch.count_nonzero(grad) == 0
    # The full gate path is also finite.
    gate = LearnedGateMLP().double()
    z = assemble_features(torch.zeros(1, 4, dtype=f64), feats)
    (grad_full,) = torch.autograd.grad(gate(z, None).sum(), S)
    assert torch.isfinite(grad_full).all()


def _gradcheck_point(seed: int):
    """Random non-zero S with every feature away from clip boundaries and no max ties."""
    gen = torch.Generator().manual_seed(seed)
    B = 3
    k = torch.randn(B, D, generator=gen, dtype=f64)
    k = k / k.norm(dim=-1, keepdim=True)
    values = torch.tensor([0, 2, 5])
    v = torch.nn.functional.one_hot(values, V).to(f64)
    s_target = 0.15 + 0.6 * torch.rand(B, V, generator=gen, dtype=f64)
    S0 = 0.2 * torch.randn(B, V, D, generator=gen, dtype=f64)
    S = S0 + (s_target - read(S0, k))[:, :, None] * k[:, None, :]
    s = read(S, k)
    top2 = s.topk(2, dim=-1).values
    res = torch.linalg.vector_norm(v - s, dim=-1) / math.sqrt(2)
    m_s = (v * s).sum(-1)
    assert (top2[:, 0] - top2[:, 1] > 1e-3).all(), "max ties"
    assert ((m_s > 1e-2) & (m_s < 1 - 1e-2)).all()
    assert ((res > 1e-2) & (res < 2 - 1e-2)).all(), "residual away from 0 and the clip"
    assert ((top2[:, 0] > 1e-2) & (top2[:, 0] < 1 - 1e-2)).all()
    fast_z = torch.rand(B, 4, generator=gen, dtype=f64)
    return S, k, v, fast_z


def test_slow_feature_gradcheck_float64():
    S, k, v, _ = _gradcheck_point(2)
    S = S.requires_grad_(True)
    assert torch.autograd.gradcheck(lambda S_: compute_slow_features(read(S_, k), v), (S,))


def test_gate_and_slow_bank_gradcheck_float64():
    """M7: inputs are exactly (S, *gate_params); O(1) final weights so the check is
    sensitive; output is the slow bank after the gated write plus a later read."""
    S, k, v, fast_z = _gradcheck_point(3)
    gate = LearnedGateMLP().double()
    gen = torch.Generator().manual_seed(4)
    with torch.no_grad():
        gate.net[2].weight.copy_(torch.randn(1, 32, generator=gen, dtype=f64))
        gate.net[2].bias.fill_(0.3)
    names = [n for n, _ in gate.named_parameters()]
    params = [p.detach().clone().requires_grad_(True) for _, p in gate.named_parameters()]
    k_later = torch.roll(k, 1, dims=0)

    def fn(S_, *ps):
        z = assemble_features(fast_z, compute_slow_features(read(S_, k), v))
        g = functional_call(gate, dict(zip(names, ps)), (z, None))
        S_next = delta_write(S_, k, v, g)
        return S_next, read(S_next, k_later), g

    out = fn(S, *params)
    g = out[2]
    assert ((g > 0.05) & (g < 0.95)).all(), "gate in its sensitive range"
    S = S.requires_grad_(True)
    assert torch.autograd.gradcheck(fn, (S, *params))
    # Isolate the gradient through the S-derived gate features (d g / d S).
    (grad_g_S,) = torch.autograd.grad(fn(S, *params)[2].sum(), S)
    assert grad_g_S.abs().max() > 1e-3


@pytest.mark.parametrize("dtype", [torch.float32, f64])
def test_evidence_dtype_support(dtype):
    tr = _ExactAddressTrace(dtype=dtype)
    r = [float(tr.observe(1)) for _ in range(3)]
    assert r == [1.0, 2.0, 3.0]
    assert tr.F.dtype == dtype
