"""Delta-rule primitive (research.md 4.2, 10)."""

from __future__ import annotations

import torch

from sediment.models.delta import delta_write, read

f64 = torch.float64


def _unit(x: torch.Tensor) -> torch.Tensor:
    return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)


def _orthonormal(n: int, d: int, gen: torch.Generator, dtype=f64) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(d, n, generator=gen, dtype=f64))
    return q.T.to(dtype)  # [n, d]


def test_read_shapes_and_values():
    gen = torch.Generator().manual_seed(0)
    M = torch.randn(3, 5, 7, generator=gen, dtype=f64)
    k = torch.randn(3, 7, generator=gen, dtype=f64)
    out = read(M, k)
    assert out.shape == (3, 5)
    assert torch.allclose(out, torch.bmm(M, k[:, :, None])[:, :, 0], atol=1e-14)


def test_exact_recall_alpha1_beta1():
    gen = torch.Generator().manual_seed(1)
    for dtype, tol in ((f64, 1e-12), (torch.float32, 1e-5)):
        M = torch.randn(4, 16, 64, generator=gen, dtype=f64).to(dtype)
        k = _unit(torch.randn(4, 64, generator=gen, dtype=f64)).to(dtype)
        v = torch.nn.functional.one_hot(torch.tensor([0, 3, 15, 7]), 16).to(dtype)
        beta = torch.ones(4, 1, dtype=dtype)
        M2 = delta_write(M, k, v, beta)
        assert M2.dtype == dtype
        assert torch.allclose(read(M2, k), v, atol=tol)


def test_beta0_is_identity_and_inputs_unmodified():
    gen = torch.Generator().manual_seed(2)
    M = torch.randn(2, 4, 8, generator=gen, dtype=f64)
    M_copy = M.clone()
    k = _unit(torch.randn(2, 8, generator=gen, dtype=f64))
    v = torch.eye(4, dtype=f64)[:2]
    out = delta_write(M, k, v, torch.zeros(2, 1, dtype=f64))
    assert torch.equal(out, M)
    assert out.data_ptr() != M.data_ptr()
    delta_write(M, k, v, torch.full((2, 1), 0.5, dtype=f64), alpha=torch.full((2, 1), 0.9, dtype=f64))
    assert torch.equal(M, M_copy)  # purely functional


def test_scalar_and_tensor_alpha_agree():
    gen = torch.Generator().manual_seed(3)
    M = torch.randn(3, 4, 6, generator=gen, dtype=f64)
    k = _unit(torch.randn(3, 6, generator=gen, dtype=f64))
    v = torch.eye(4, dtype=f64)[:3]
    beta = torch.full((3, 1), 0.3, dtype=f64)
    a = delta_write(M, k, v, beta, alpha=0.7)
    b = delta_write(M, k, v, beta, alpha=torch.full((3, 1), 0.7, dtype=f64))
    assert torch.allclose(a, b, atol=1e-15)
    # Retention scales the old memory before the residual is computed.
    expected = 0.7 * M + 0.3 * (v - read(0.7 * M, k))[:, :, None] * k[:, None, :]
    assert torch.allclose(a, expected, atol=1e-14)


def test_orthogonal_keys_do_not_interfere():
    gen = torch.Generator().manual_seed(4)
    keys = _orthonormal(8, 16, gen)  # [8, 16]
    M = torch.zeros(1, 5, 16, dtype=f64)
    values = torch.randint(0, 5, (8,), generator=gen)
    for i in range(8):
        M = delta_write(M, keys[i : i + 1], torch.nn.functional.one_hot(values[i : i + 1], 5).to(f64), torch.ones(1, 1, dtype=f64))
    for i in range(8):
        assert torch.allclose(read(M, keys[i : i + 1]), torch.nn.functional.one_hot(values[i : i + 1], 5).to(f64), atol=1e-12)
    # Overwriting key 0 leaves every other read unchanged.
    before = torch.stack([read(M, keys[i : i + 1]) for i in range(1, 8)])
    M = delta_write(M, keys[:1], torch.eye(5, dtype=f64)[4:5], torch.ones(1, 1, dtype=f64))
    after = torch.stack([read(M, keys[i : i + 1]) for i in range(1, 8)])
    assert torch.allclose(before, after, atol=1e-12)


def test_nonorthogonal_cross_talk_matches_analytical_update():
    gen = torch.Generator().manual_seed(5)
    M = torch.randn(1, 4, 6, generator=gen, dtype=f64)
    k1 = _unit(torch.randn(1, 6, generator=gen, dtype=f64))
    k2 = _unit(torch.randn(1, 6, generator=gen, dtype=f64))
    v = torch.eye(4, dtype=f64)[2:3]
    beta = 0.6
    M2 = delta_write(M, k1, v, torch.full((1, 1), beta, dtype=f64))
    # read(M', k2) = read(M, k2) + beta * (v - read(M, k1)) * <k1, k2>
    expected = read(M, k2) + beta * (v - read(M, k1)) * (k1 * k2).sum()
    assert abs(float((k1 * k2).sum())) > 0.05
    assert torch.allclose(read(M2, k2), expected, atol=1e-14)


def test_delta_write_gradcheck_float64():
    gen = torch.Generator().manual_seed(6)
    M = torch.randn(2, 3, 5, generator=gen, dtype=f64, requires_grad=True)
    k = _unit(torch.randn(2, 5, generator=gen, dtype=f64)).requires_grad_(True)
    v = torch.rand(2, 3, generator=gen, dtype=f64, requires_grad=True)
    beta = (0.2 + 0.6 * torch.rand(2, 1, generator=gen, dtype=f64)).requires_grad_(True)
    alpha = (0.5 + 0.4 * torch.rand(2, 1, generator=gen, dtype=f64)).requires_grad_(True)
    assert torch.autograd.gradcheck(lambda *a: delta_write(*a), (M, k, v, beta, alpha))
    assert torch.autograd.gradcheck(lambda m, kk: read(m, kk), (M, k))
    assert torch.autograd.gradgradcheck(lambda *a: delta_write(*a), (M, k, v, beta, alpha))
