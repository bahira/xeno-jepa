'''XenoWorldMemory: Exact D=128 XPv4 latent memory & LeWorldModel rollout accelerator.'''

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

XPV4_DIM = 128
XPV4_CHUNK_SIZE = 16
XPV4_SP_SIZE = 256


class _Xpv4Stats(ctypes.Structure):
    _fields_ = [
        ('chunks_total', ctypes.c_size_t),
        ('chunks_evaluated', ctypes.c_size_t),
        ('chunks_pruned', ctypes.c_size_t),
        ('sp_pruned', ctypes.c_size_t),
    ]


def _load_xpv4_lib() -> Optional[ctypes.CDLL]:
    '''Compile or load a lightweight C shared library wrapping core/xeno_xpv4_world.h.'''
    header = Path(__file__).resolve().parent.parent / 'core' / 'xeno_xpv4_world.h'
    if not header.exists():
        return None
    so_path = Path(tempfile.gettempdir()) / 'libxeno_xpv4_world.so'
    if not so_path.exists():
        c_src = f'''
#include "{header}"
void* xeno_py_create(const float* keys, const float* values, const uint32_t* next_idx, size_t n) {{
    xeno_xpv4_index_t* idx = (xeno_xpv4_index_t*)malloc(sizeof(xeno_xpv4_index_t));
    if (!idx) return NULL;
    if (xeno_xpv4_init(idx, keys, values, next_idx, n) != 0) {{ free(idx); return NULL; }}
    return idx;
}}
void xeno_py_destroy(void* p) {{
    if (!p) return;
    xeno_xpv4_free((xeno_xpv4_index_t*)p);
    free(p);
}}
size_t xeno_py_argmax(void* p, const float* q, float* best_score, xeno_xpv4_stats_t* st) {{
    return xeno_xpv4_search_argmax((const xeno_xpv4_index_t*)p, q, best_score, st);
}}
float xeno_py_gibbs(void* p, const float* q, float beta, xeno_xpv4_stats_t* st) {{
    return xeno_xpv4_search_gibbs((const xeno_xpv4_index_t*)p, q, beta, st);
}}
'''
        c_file = Path(tempfile.gettempdir()) / 'xeno_xpv4_world_wrap.c'
        c_file.write_text(c_src)
        try:
            subprocess.run(
                ['cc', '-O2', '-shared', '-fPIC', '-mavx2', '-mfma', str(c_file), '-lm', '-o', str(so_path)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            return None
    try:
        lib = ctypes.CDLL(str(so_path))
        lib.xeno_py_create.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_size_t,
        ]
        lib.xeno_py_create.restype = ctypes.c_void_p
        lib.xeno_py_destroy.argtypes = [ctypes.c_void_p]
        lib.xeno_py_argmax.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(_Xpv4Stats),
        ]
        lib.xeno_py_argmax.restype = ctypes.c_size_t
        lib.xeno_py_gibbs.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_float,
            ctypes.POINTER(_Xpv4Stats),
        ]
        lib.xeno_py_gibbs.restype = ctypes.c_float
        return lib
    except Exception:
        return None


class XenoWorldMemory:
    '''Exact D=128 latent transition memory for LeWorldModel rollouts.'''

    def __init__(self, keys: np.ndarray, next_states: np.ndarray, values: Optional[np.ndarray] = None) -> None:
        keys_f32 = np.ascontiguousarray(keys, dtype=np.float32)
        if keys_f32.ndim != 2 or keys_f32.shape[1] != XPV4_DIM:
            raise ValueError(f'Expected keys of shape (N, {XPV4_DIM}), got {keys_f32.shape}')
        self.keys = keys_f32
        self.next_states = np.ascontiguousarray(next_states, dtype=np.float32)
        self.n_states = keys_f32.shape[0]
        self.values = (
            np.ascontiguousarray(values, dtype=np.float32)
            if values is not None
            else np.zeros(self.n_states, dtype=np.float32)
        )
        self._next_idx = np.arange(self.n_states, dtype=np.uint32)
        self._lib = _load_xpv4_lib()
        self._handle = None
        if self._lib is not None:
            self._handle = self._lib.xeno_py_create(
                self.keys.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self.values.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                self._next_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                self.n_states,
            )

    def __del__(self) -> None:
        if getattr(self, '_lib', None) is not None and getattr(self, '_handle', None) is not None:
            self._lib.xeno_py_destroy(self._handle)
            self._handle = None

    def query_argmax(self, q: np.ndarray) -> Tuple[int, float, dict]:
        q_f32 = np.ascontiguousarray(q, dtype=np.float32).reshape(XPV4_DIM)
        if self._handle is not None:
            score = ctypes.c_float(0.0)
            st = _Xpv4Stats()
            idx = self._lib.xeno_py_argmax(
                self._handle,
                q_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.byref(score),
                ctypes.byref(st),
            )
            stats = {
                'chunks_total': st.chunks_total,
                'chunks_evaluated': st.chunks_evaluated,
                'chunks_pruned': st.chunks_pruned,
                'prune_ratio': st.chunks_pruned / max(1, st.chunks_total),
            }
            return int(idx), float(score.value), stats
        scores = self.keys @ q_f32
        idx = int(np.argmax(scores))
        return idx, float(scores[idx]), {'chunks_total': 1, 'chunks_evaluated': 1, 'chunks_pruned': 0, 'prune_ratio': 0.0}

    def query_gibbs(self, q: np.ndarray, beta: float = 10.0) -> Tuple[float, dict]:
        q_f32 = np.ascontiguousarray(q, dtype=np.float32).reshape(XPV4_DIM)
        if self._handle is not None:
            st = _Xpv4Stats()
            val = self._lib.xeno_py_gibbs(
                self._handle,
                q_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_float(beta),
                ctypes.byref(st),
            )
            stats = {
                'chunks_total': st.chunks_total,
                'chunks_evaluated': st.chunks_evaluated,
                'chunks_pruned': st.chunks_pruned,
                'prune_ratio': st.chunks_pruned / max(1, st.chunks_total),
            }
            return float(val), stats
        scores = self.keys @ q_f32
        s_max = float(np.max(scores))
        w = np.exp(beta * (scores - s_max))
        val = float(np.sum(w * self.values) / np.sum(w))
        return val, {'chunks_total': 1, 'chunks_evaluated': 1, 'chunks_pruned': 0, 'prune_ratio': 0.0}

    def rollout(self, z0: np.ndarray, horizon: int = 5, beta: float = 10.0) -> Tuple[np.ndarray, list, dict]:
        z = np.ascontiguousarray(z0, dtype=np.float32).reshape(XPV4_DIM)
        traj = [z.copy()]
        expected_vals = []
        total_pruned = 0
        total_chunks = 0
        for _ in range(horizon):
            idx, _, st1 = self.query_argmax(z)
            ev, st2 = self.query_gibbs(z, beta=beta)
            expected_vals.append(ev)
            total_pruned += st1['chunks_pruned'] + st2['chunks_pruned']
            total_chunks += st1['chunks_total'] + st2['chunks_total']
            z = self.next_states[idx].copy()
            traj.append(z)
        return np.stack(traj, axis=0), expected_vals, {'prune_ratio': total_pruned / max(1, total_chunks)}

    def check_recall_parity(self, queries: np.ndarray) -> float:
        matches = 0
        for q in queries:
            idx, _, _ = self.query_argmax(q)
            oracle_idx = int(np.argmax(self.keys @ q.astype(np.float32)))
            if idx == oracle_idx:
                matches += 1
        return matches / max(1, len(queries))
