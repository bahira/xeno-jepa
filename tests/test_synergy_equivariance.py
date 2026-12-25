"""Synergy equivariance tests (numpy-only, no PyTorch required)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


_lie = _load("lie_transport", ROOT / "xeno_jepa" / "lie_transport.py")
_roll = _load("certified_rollout", ROOT / "xeno_jepa" / "certified_rollout.py")
certified_rollout_topk = _roll.certified_rollout_topk
apply_block_so3 = _lie.apply_block_so3
verify_isometry = _lie.verify_isometry


def test_s4_so3_preserves_inner_products_and_argmax():
    rng = np.random.default_rng(123)
    keys = rng.standard_normal((256, 128))
    queries = rng.standard_normal((16, 128))
    omegas = rng.uniform(-1.0, 1.0, size=(42, 3))
    rk = apply_block_so3(keys, omegas)
    rq = apply_block_so3(queries, omegas)
    norm_d, dot_d = verify_isometry(keys[:32], omegas)
    assert norm_d < 1e-12
    assert dot_d < 1e-12
    assert np.array_equal(np.argmax(queries @ keys.T, axis=1), np.argmax(rq @ rk.T, axis=1))


def test_s5_rollout_zero_false_prune():
    rng = np.random.default_rng(456)
    n, h = 64, 12
    rewards = rng.uniform(-0.5, 0.1, size=(n, h))
    rewards[17] = rng.uniform(1.0, 1.5, size=h)
    lo, hi = rewards - 0.1, rewards + 0.1
    oracle = tuple(sorted(range(n), key=lambda i: (-float(np.sum(rewards[i])), i))[:3])
    got, used, saved = certified_rollout_topk(lambda i, t: float(rewards[i, t]), lo, hi, k=3)
    assert got == oracle
    assert saved > 0
    assert used + saved == n * h
