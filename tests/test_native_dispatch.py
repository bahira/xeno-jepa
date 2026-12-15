'''Native dispatch, BF16 codec and XPv4 world-memory checks.

Plain asserts, no pytest required:  python tests/test_native_dispatch.py
Exits with SKIP notes when no C compiler is available.
'''

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from xeno_jepa import XenoJepaPredictor, pack_bf16_xeno, sigreg_loss, sigreg_loss_native, unpack_bf16_xeno
from xeno_jepa._native import load_jepa_projection
from xeno_jepa.world_model import XenoWorldMemory


def _to_bf16_bits(x: np.ndarray) -> np.ndarray:
    '''Round FP32 to BF16 (round-to-nearest-even), return uint16 bit patterns.'''
    bits = x.astype(np.float32).view(np.uint32).copy()
    bits += np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))
    return (bits >> np.uint32(16)).astype(np.uint16)


def test_codec_roundtrip_and_sorted_lut() -> None:
    torch.manual_seed(0)
    w = torch.randn(64, 128)
    packed = pack_bf16_xeno(w)
    top = packed['top_exps']
    assert torch.all(top[1:] >= top[:-1]), 'top-15 exponents must be ascending (canonical C layout)'
    rt = unpack_bf16_xeno(packed)
    assert torch.equal(w.to(torch.bfloat16).view(torch.uint16), rt.view(torch.uint16)), 'BF16 roundtrip must be bit-exact'


def test_native_projection_matches_oracle() -> None:
    lib = load_jepa_projection()
    if lib is None:
        print('SKIP: native projection (no C compiler)')
        return
    rng = np.random.default_rng(7)
    m, n, batch = 37, 131, 5
    w = rng.standard_normal((m, n), dtype=np.float32)
    x = rng.standard_normal((batch, n), dtype=np.float32)
    x_bf16 = _to_bf16_bits(x)
    out = np.empty((batch, m), dtype=np.float32)
    fn = lib.xeno_jepa_predict_bf16_avx2
    f32 = ctypes.POINTER(ctypes.c_float)
    u16 = ctypes.POINTER(ctypes.c_uint16)
    for i in range(batch):
        fn(
            w.ctypes.data_as(f32),
            x_bf16[i].ctypes.data_as(u16),
            out[i].ctypes.data_as(f32),
            m,
            n,
        )
    x_f32 = (x_bf16.astype(np.uint32) << 16).view(np.float32)
    ref = x_f32.astype(np.float64) @ w.astype(np.float64).T
    err = np.abs(out - ref)
    tol = 2e-5 * (1.0 + np.abs(ref))
    assert np.all(err <= tol), f'native projection mismatch: max err {err.max():.3g}'


def test_predictor_native_forward() -> None:
    torch.manual_seed(1)
    pred = XenoJepaPredictor(64, 32, 64).eval()
    pred.pack_weights()
    x = torch.randn(4, 64)
    y = pred(x)
    assert y.shape == (4, 64)
    if pred._native is None:
        print('SKIP: native predictor forward (no C compiler)')
        return
    w1 = unpack_bf16_xeno(pred._packed_cache['w1']).double()
    w2 = unpack_bf16_xeno(pred._packed_cache['w2']).double()
    xb = x.to(torch.bfloat16).double()
    pre = xb @ w1.T + pred.fc1.bias.double()
    # tanh approximation, same as the native GELU
    h = 0.5 * pre * (1 + torch.tanh(0.7978845608028654 * (pre + 0.044715 * pre ** 3)))
    ref = h @ w2.T + pred.fc2.bias.double()
    max_err = (y.double() - ref).abs().max().item()
    assert max_err < 5e-3, f'native forward drifted from BF16 reference: {max_err:.3g}'


def test_sigreg_finite() -> None:
    loss = sigreg_loss(torch.randn(128, 16))
    assert torch.isfinite(loss)


def test_sigreg_native_parity() -> None:
    torch.manual_seed(3)
    z = torch.randn(256, 16)
    ref = sigreg_loss(z.to(torch.bfloat16).float())
    got = sigreg_loss_native(z)
    assert torch.isfinite(got)
    assert abs(got.item() - ref.item()) <= 1e-3 * (1 + abs(ref.item())), f'native SIGReg {got:.6g} vs torch {ref:.6g}'
    if load_jepa_projection() is not None:
        assert not got.requires_grad, 'native SIGReg must be inference-only'


def test_training_mode_gradients() -> None:
    pred = XenoJepaPredictor(16, 8, 16)
    x = torch.randn(4, 16)
    loss = sigreg_loss(pred(x))
    loss.backward()
    grads = [p.grad for p in pred.parameters()]
    assert all(g is not None for g in grads), 'training mode must keep every gradient'
    pred.eval().pack_weights()
    with torch.no_grad():
        y = pred(x)
    assert y.shape == (4, 16)


def test_world_memory_rollout() -> None:
    rng = np.random.default_rng(42)
    keys = rng.standard_normal((1024, 128), dtype=np.float32)
    next_s = rng.standard_normal((1024, 128), dtype=np.float32)
    vals = rng.standard_normal(1024, dtype=np.float32)
    mem = XenoWorldMemory(keys, next_s, vals)
    assert mem.check_recall_parity(keys[:8]) == 1.0, 'XPv4 argmax must match the brute-force oracle'
    traj, expected, stats = mem.rollout(keys[0], horizon=4, beta=8.0)
    assert traj.shape == (5, 128) and len(expected) == 4
    assert 0.0 <= stats['prune_ratio'] <= 1.0


if __name__ == '__main__':
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'PASS: {name}')
    print('PASS: native dispatch + codec + world memory')
