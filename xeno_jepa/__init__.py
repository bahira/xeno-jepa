'''xeno_jepa: Bit-exact BF16 XENO predictor and SIGReg isotropy loss.'''

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ._native import load_jepa_projection


def pack_bf16_xeno(weight: torch.Tensor) -> dict:
    '''Pack a 2D weight tensor into bit-exact BF16 Top-15 exponent XENO layout.'''
    bf16 = weight.detach().to(torch.bfloat16).contiguous()
    raw_u16 = bf16.view(torch.uint16).reshape(-1).to(torch.int32)
    exps = (raw_u16 >> 7) & 0xFF
    counts = torch.bincount(exps, minlength=256)
    # Ascending order matches the canonical C codec (xeno-prototypes/xeno.h) and
    # keeps the contiguous-exponent fast path usable by native decoders.
    top_exps = torch.sort(torch.topk(counts, k=15).indices).values.to(torch.uint8)

    lut = torch.full((256,), 15, dtype=torch.uint8)
    for idx, e in enumerate(top_exps.tolist()):
        lut[e] = idx
    codes = lut[exps.to(torch.long)]
    escapes = exps[codes == 15].to(torch.uint8)
    sign_mant = (((raw_u16 >> 15) & 1) << 7 | (raw_u16 & 0x7F)).to(torch.uint8)

    return {
        'shape': tuple(weight.shape),
        'top_exps': top_exps,
        'codes': codes,
        'sign_mant': sign_mant,
        'escapes': escapes,
    }


def unpack_bf16_xeno(packed: dict) -> torch.Tensor:
    '''Unpack bit-exact BF16 tensor from XENO layout.'''
    top_exps = packed['top_exps'].to(torch.int32)
    codes = packed['codes'].to(torch.long)
    sign_mant = packed['sign_mant'].to(torch.int32)
    escapes = packed['escapes'].to(torch.int32)

    exps = torch.empty_like(codes, dtype=torch.int32)
    mask = codes < 15
    exps[mask] = top_exps[codes[mask]]
    exps[~mask] = escapes

    s = (sign_mant >> 7) & 1
    m = sign_mant & 0x7F
    u16 = ((s << 15) | (exps << 7) | m).to(torch.uint16)
    return u16.view(torch.bfloat16).reshape(packed['shape'])


class XenoJepaPredictor(nn.Module):
    '''Drop-in 2-layer JEPA predictor backed by bit-exact BF16 XENO layout.'''

    def __init__(self, d_in: int, d_hid: int, d_out: int, bias: bool = True) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hid = d_hid
        self.d_out = d_out
        self.fc1 = nn.Linear(d_in, d_hid, bias=bias)
        self.fc2 = nn.Linear(d_hid, d_out, bias=bias)
        self._packed_cache: dict | None = None
        self._native = load_jepa_projection()

    def pack_weights(self) -> dict:
        self._packed_cache = {
            'w1': pack_bf16_xeno(self.fc1.weight),
            'w2': pack_bf16_xeno(self.fc2.weight),
        }
        return self._packed_cache

    def _native_available(self, x: torch.Tensor) -> bool:
        if self._native is None or x.dim() != 2 or x.device.type != 'cpu':
            return False
        return x.shape[1] == self.d_in

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and self._packed_cache is not None and self._native_available(x):
            return self._forward_native(x, self.fc1.bias, self.fc2.bias)
        if not self.training and self._packed_cache is not None:
            w1 = unpack_bf16_xeno(self._packed_cache['w1']).to(device=x.device, dtype=x.dtype)
            w2 = unpack_bf16_xeno(self._packed_cache['w2']).to(device=x.device, dtype=x.dtype)
            h = F.gelu(F.linear(x, w1, self.fc1.bias))
            return F.linear(h, w2, self.fc2.bias)
        return self.fc2(F.gelu(self.fc1(x)))

    def _forward_native(self, x: torch.Tensor, b1: torch.Tensor | None, b2: torch.Tensor | None) -> torch.Tensor:
        '''Two-layer native forward (BF16 activations, GELU tanh approximation).'''
        import ctypes

        import numpy as np

        w1 = unpack_bf16_xeno(self._packed_cache['w1']).to(torch.float32).contiguous().numpy()
        w2 = unpack_bf16_xeno(self._packed_cache['w2']).to(torch.float32).contiguous().numpy()
        d_in, d_hid, d_out = self.d_in, self.d_hid, self.d_out
        # The native path consumes BF16 activations: the documented numerical
        # difference with the pure-torch path.
        x_u16 = x.detach().to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        out = np.empty((x_u16.shape[0], d_out), dtype=np.float32)
        zero = np.zeros(1, dtype=np.float32)
        b1_np = b1.detach().cpu().numpy().astype(np.float32) if b1 is not None else zero
        b2_np = b2.detach().cpu().numpy().astype(np.float32) if b2 is not None else zero
        fn = self._native.xeno_jepa_forward_bf16_avx2
        f32 = ctypes.POINTER(ctypes.c_float)
        for i in range(x_u16.shape[0]):
            fn(
                w1.ctypes.data_as(f32), b1_np.ctypes.data_as(f32),
                w2.ctypes.data_as(f32), b2_np.ctypes.data_as(f32),
                x_u16[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                out[i].ctypes.data_as(f32),
                d_in, d_hid, d_out,
            )
        return torch.from_numpy(out).to(device=x.device, dtype=x.dtype)


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    '''Deterministic SIGReg covariance isotropy loss: ||Cov(Z) - I||_F^2 / D.

    Differentiable (torch). For the inference-only native version, see
    ``sigreg_loss_native``.
    '''
    n, d = z.shape
    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / float(n)
    eye = torch.eye(d, device=z.device, dtype=z.dtype)
    return torch.sum((cov - eye) ** 2) / float(d)


_sigreg_native = None


def sigreg_loss_native(z: torch.Tensor) -> torch.Tensor:
    '''Native C SIGReg loss (BF16 rows, double accumulation).

    Inference only: the result carries no gradient. Use ``sigreg_loss`` for
    training. Falls back to ``sigreg_loss`` when no compiler is available.
    '''
    global _sigreg_native
    if _sigreg_native is None:
        _sigreg_native = load_jepa_projection()
        if _sigreg_native is None:
            return sigreg_loss(z)
    if z.dim() != 2 or z.device.type != 'cpu':
        return sigreg_loss(z)
    import ctypes

    rows = z.detach().to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
    value = _sigreg_native.xeno_jepa_sigreg_bf16(
        rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)), int(rows.shape[0]), int(rows.shape[1])
    )
    return torch.tensor(value, dtype=z.dtype, device=z.device)


__all__ = ['XenoJepaPredictor', 'pack_bf16_xeno', 'unpack_bf16_xeno', 'sigreg_loss', 'sigreg_loss_native']
