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

    def _linear_native(self, x: torch.Tensor, packed: dict, bias: torch.nn.Parameter | None) -> torch.Tensor:
        '''One native BF16 x FP32 projection. Falls back to torch if shapes differ.'''
        import ctypes

        import numpy as np

        weight = unpack_bf16_xeno(packed).to(torch.float32).contiguous()
        w = weight.numpy()
        m, n = w.shape
        if x.dim() != 2 or x.shape[1] != n:
            return F.linear(x, weight, bias)
        # The native primitive consumes BF16 activations; this is the documented
        # numerical difference with the pure-torch path.
        x_u16 = x.detach().to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        out = np.empty((x_u16.shape[0], m), dtype=np.float32)
        w_ptr = w.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        fn = self._native.xeno_jepa_predict_bf16_avx2
        for i in range(x_u16.shape[0]):
            x_ptr = x_u16[i].ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            o_ptr = out[i].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            fn(w_ptr, x_ptr, o_ptr, m, n)
            if bias is not None:
                out[i] += bias.detach().cpu().numpy()
        y = torch.from_numpy(out).to(device=x.device, dtype=x.dtype)
        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and self._packed_cache is not None:
            if self._native is not None:
                h = F.gelu(self._linear_native(x, self._packed_cache['w1'], self.fc1.bias))
                return self._linear_native(h, self._packed_cache['w2'], self.fc2.bias)
            w1 = unpack_bf16_xeno(self._packed_cache['w1']).to(device=x.device, dtype=x.dtype)
            w2 = unpack_bf16_xeno(self._packed_cache['w2']).to(device=x.device, dtype=x.dtype)
            h = F.gelu(F.linear(x, w1, self.fc1.bias))
            return F.linear(h, w2, self.fc2.bias)
        return self.fc2(F.gelu(self.fc1(x)))


def sigreg_loss(z: torch.Tensor) -> torch.Tensor:
    '''Deterministic SIGReg covariance isotropy loss: ||Cov(Z) - I||_F^2 / D.'''
    n, d = z.shape
    z_centered = z - z.mean(dim=0, keepdim=True)
    cov = (z_centered.T @ z_centered) / float(n)
    eye = torch.eye(d, device=z.device, dtype=z.dtype)
    return torch.sum((cov - eye) ** 2) / float(d)


__all__ = ['XenoJepaPredictor', 'pack_bf16_xeno', 'unpack_bf16_xeno', 'sigreg_loss']
