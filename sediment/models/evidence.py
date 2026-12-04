"""Causal evidence trace and the 7-dimensional gate features (research.md 4.4).

Everything is computed from the OLD ``(F, S, E)`` before any write. ``F`` and ``E``
carry no trainable parameters, so their reads and features run under
``torch.no_grad()``. The ``S`` read and the S-derived features (``z[:, 1]``,
``z[:, 3]``, ``z[:, 6]``) stay inside autograd so that the gate receives a gradient
through its effect on later stable queries.

Feature layout (all bounded in ``[0, 1]``)::

    z[:, 0] = m_f = clip(<v, f>, 0, 1)
    z[:, 1] = m_s = clip(<v, s>, 0, 1)
    z[:, 2] = clip(||v - f||_2 / sqrt(2), 0, 2) / 2
    z[:, 3] = clip(||v - s||_2 / sqrt(2), 0, 2) / 2
    z[:, 4] = r_new / R
    z[:, 5] = clip(max(f), 0, 1)
    z[:, 6] = clip(max(s), 0, 1)

Norms use the exact ``torch.linalg.vector_norm`` (no epsilon); its subgradient at
``v == s`` is a finite zero.

The two-path memory (amendment 1.1.0, section 2.1) appends one feature::

    z[:, 7] = clip(<f, s>, 0, 1)

where ``f`` is the fast read before the write (no autograd) and ``s`` the
differentiable slow read: it is high when the previous fast winner equals the slow
winner.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import Tensor

from sediment.models.delta import read

R_DEFAULT = 16
NUM_FEATURES = 7
SLOW_FEATURE_INDICES: tuple[int, ...] = (1, 3, 6)
FAST_FEATURE_INDICES: tuple[int, ...] = (0, 2, 4, 5)
EVIDENCE_FEATURE_INDEX = 4
FEATURE_NAMES: tuple[str, ...] = ("m_f", "m_s", "res_f", "res_s", "r_new_over_R", "max_f", "max_s")
NUM_TWO_PATH_FEATURES = 8
FAST_SLOW_AGREEMENT_INDEX = 7

_SQRT2 = math.sqrt(2.0)


class FastFeatures(NamedTuple):
    f: Tensor  # [B, V] fast read
    m_f: Tensor  # [B, 1]
    r_old: Tensor  # [B, 1]
    r_new: Tensor  # [B, 1]
    z: Tensor  # [B, 4] features at FAST_FEATURE_INDICES


class Evidence(NamedTuple):
    f: Tensor  # [B, V]
    s: Tensor  # [B, V]
    r_old: Tensor  # [B, 1]
    r_new: Tensor  # [B, 1]
    z: Tensor  # [B, 7]


def residual_feature(v: Tensor, x: Tensor) -> Tensor:
    """``clip(||v - x||_2 / sqrt(2), 0, 2) / 2`` as ``[B, 1]``."""
    return (torch.linalg.vector_norm(v - x, dim=-1, keepdim=True) / _SQRT2).clamp(0.0, 2.0) / 2.0


def agreement_feature(v: Tensor, x: Tensor) -> Tensor:
    """``clip(<v, x>, 0, 1)`` as ``[B, 1]``."""
    return (v * x).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)


def max_feature(x: Tensor) -> Tensor:
    """``clip(max(x), 0, 1)`` as ``[B, 1]``."""
    return x.amax(dim=-1, keepdim=True).clamp(0.0, 1.0)


def compute_slow_features(s: Tensor, v: Tensor) -> Tensor:
    """Differentiable S-derived features ``[m_s, res_s, max_s]`` as ``[B, 3]``."""
    return torch.cat([agreement_feature(v, s), residual_feature(v, s), max_feature(s)], dim=-1)


def compute_fast_features(f: Tensor, e_read: Tensor, v: Tensor, *, R: int = R_DEFAULT, reset_trace: bool = False) -> FastFeatures:
    """Evidence recurrence and F-derived features from old reads ``f`` and ``e_read``."""
    m_f = agreement_feature(v, f)
    r_old = torch.zeros_like(m_f) if reset_trace else R * e_read.clamp(0.0, 1.0)
    r_new = (1.0 + m_f * r_old).clamp(1.0, float(R))
    z = torch.cat([m_f, residual_feature(v, f), r_new / R, max_feature(f)], dim=-1)
    return FastFeatures(f=f, m_f=m_f, r_old=r_old, r_new=r_new, z=z)


def assemble_features(fast_z: Tensor, slow_z: Tensor) -> Tensor:
    """Interleave ``[B, 4]`` fast and ``[B, 3]`` slow features into ``z: [B, 7]``."""
    return torch.stack(
        [fast_z[:, 0], slow_z[:, 0], fast_z[:, 1], slow_z[:, 1], fast_z[:, 2], fast_z[:, 3], slow_z[:, 2]], dim=-1
    )


def two_path_features(ev: "Evidence") -> Tensor:
    """``[B, 8]``: the 7 registered features and ``clip(<f, s>, 0, 1)``."""
    return torch.cat([ev.z, agreement_feature(ev.f, ev.s)], dim=-1)


def compute_evidence(
    F: Tensor, S: Tensor, E: Tensor, k: Tensor, v: Tensor, *, R: int = R_DEFAULT, reset_trace: bool = False
) -> Evidence:
    """All gate inputs from the old state; F/E work runs without autograd."""
    with torch.no_grad():
        fast = compute_fast_features(read(F, k), read(E, k), v, R=R, reset_trace=reset_trace)
    s = read(S, k)
    z = assemble_features(fast.z, compute_slow_features(s, v))
    return Evidence(f=fast.f, s=s, r_old=fast.r_old, r_new=fast.r_new, z=z)
