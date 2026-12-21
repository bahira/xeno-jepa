"""S4 JEPA-VAEKTOR-LIE: Block-SO(3) Rodrigues Lie-group latent transport.

Inspired by bahira/Vaektor SE(3)/SO(3) exponential maps: applies exact
orthogonal 3x3 rotations (via Rodrigues' formula with small-angle Taylor series)
on contiguous 3D subspaces of a D-dimensional JEPA latent vector (trailing
D % 3 coordinates pass through identically).

Guarantees:
- Norm preservation: ||R x||_2 == ||x||_2 (isometry) up to rounding (~1e-6 f32, ~1e-14 f64).
- Inner-product preservation: <R x, R y> == <x, y>, keeping cosine / dot-product
  attention and XPv4 retrieval rankings invariant.
- Compatibility with BF16 packing & XenoWorldMemory.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def rodrigues_so3(omega: np.ndarray) -> np.ndarray:
    """Compute exact 3x3 rotation matrix R = exp([omega]_x) in float64."""
    w = np.asarray(omega, dtype=np.float64)
    if w.shape != (3,):
        raise ValueError(f"omega must have shape (3,), got {w.shape}")
    theta2 = float(np.dot(w, w))
    theta = float(np.sqrt(theta2))
    # Small-angle Taylor series matching Vaektor/kernel-forge S1 certificates
    if theta < 1e-4:
        a = 1.0 - theta2 / 6.0 + (theta2 * theta2) / 120.0
        b = 0.5 - theta2 / 24.0 + (theta2 * theta2) / 720.0
    else:
        a = float(np.sin(theta)) / theta
        b = (1.0 - float(np.cos(theta))) / theta2
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    K = np.array(
        [[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + a * K + b * (K @ K)


def build_block_so3(omegas: np.ndarray, dim: int) -> np.ndarray:
    """Build a (dim, dim) block-diagonal SO(3) orthogonal matrix.

    ``omegas`` has shape ``(n_blocks, 3)`` where ``n_blocks <= dim // 3``.
    """
    om = np.asarray(omegas, dtype=np.float64)
    if om.ndim != 2 or om.shape[1] != 3:
        raise ValueError(f"omegas must have shape (n_blocks, 3), got {om.shape}")
    n_blocks = dim // 3
    if om.shape[0] > n_blocks:
        raise ValueError(f"Too many blocks ({om.shape[0]}) for dim={dim} (max {n_blocks})")
    R = np.eye(dim, dtype=np.float64)
    for b in range(om.shape[0]):
        s = 3 * b
        R[s : s + 3, s : s + 3] = rodrigues_so3(om[b])
    return R


def apply_block_so3(x: np.ndarray, omegas: np.ndarray) -> np.ndarray:
    """Transport latent vector(s) x (..., D) by block-SO(3) twists without building D x D matrix."""
    arr = np.asarray(x)
    dtype = arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32
    out = np.array(arr, dtype=np.float64, copy=True)
    om = np.asarray(omegas, dtype=np.float64)
    if om.ndim != 2 or om.shape[1] != 3:
        raise ValueError(f"omegas must have shape (n_blocks, 3), got {om.shape}")
    dim = out.shape[-1]
    if om.shape[0] > dim // 3:
        raise ValueError(f"Too many blocks ({om.shape[0]}) for dim={dim}")
    for b in range(om.shape[0]):
        s = 3 * b
        R = rodrigues_so3(om[b])
        out[..., s : s + 3] = out[..., s : s + 3] @ R.T
    return out.astype(dtype, copy=False)


def compose_so3_twists(w1: np.ndarray, w2: np.ndarray) -> np.ndarray:
    """Return the exact rotation matrix R = exp([w1]_x) @ exp([w2]_x) in float64."""
    return rodrigues_so3(w1) @ rodrigues_so3(w2)


def verify_isometry(x: np.ndarray, omegas: np.ndarray) -> Tuple[float, float]:
    """Return (max_norm_drift, max_dot_drift) under block-SO(3) transport."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    y = apply_block_so3(arr, omegas)
    n0 = np.linalg.norm(arr, axis=-1)
    n1 = np.linalg.norm(y, axis=-1)
    norm_drift = float(np.max(np.abs(n1 - n0)))
    g0 = arr @ arr.T
    g1 = y @ y.T
    dot_drift = float(np.max(np.abs(g1 - g0)))
    return norm_drift, dot_drift
