"""Functional delta-rule associative memory primitive (research.md section 4.2).

``M`` is ``[B, C, d]`` (``C`` output channels: ``V`` for value banks, 1 for the
evidence trace), ``k`` is ``[B, d]``, ``v`` is ``[B, C]``, ``beta`` and tensor
``alpha`` are ``[B, 1]``. Both functions are pure: they never mutate their inputs,
so they are safe inside autograd and under batched masking.
"""

from __future__ import annotations

import torch
from torch import Tensor


def read(M: Tensor, k: Tensor) -> Tensor:
    """``M @ k`` per stream: ``[B, C, d] x [B, d] -> [B, C]``."""
    return torch.einsum("bck,bk->bc", M, k)


def delta_write(M: Tensor, k: Tensor, v: Tensor, beta: Tensor, alpha: Tensor | float = 1.0) -> Tensor:
    """``M0 = alpha * M``; ``M' = M0 + beta * (v - M0 @ k) outer k``."""
    M0 = M * alpha if isinstance(alpha, (int, float)) else M * alpha[:, :, None]
    residual = v - read(M0, k)
    return M0 + beta[:, :, None] * residual[:, :, None] * k[:, None, :]
