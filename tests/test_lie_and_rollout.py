"""Pure-NumPy unit tests & benchmark for S4 JEPA-VAEKTOR-LIE and S5 JEPA-OMEGA-ROLLOUT."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Import submodules directly without triggering torch import in xeno_jepa/__init__.py
import importlib.util


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


lie = _load("lie_transport", ROOT / "xeno_jepa" / "lie_transport.py")
roll = _load("certified_rollout", ROOT / "xeno_jepa" / "certified_rollout.py")


def test_lie_isometry_and_small_angle():
    rng = np.random.default_rng(7)
    x = rng.standard_normal((32, 128)).astype(np.float32)
    omegas = rng.standard_normal((128 // 3, 3)) * 1.2
    nd, dd = lie.verify_isometry(x, omegas)
    assert nd < 1e-12, f"norm drift {nd}"
    assert dd < 1e-12, f"dot drift {dd}"

    # Verify float32 output preserves norm within < 1e-5
    y = lie.apply_block_so3(x, omegas)
    assert y.dtype == np.float32
    f32_drift = float(np.max(np.abs(np.linalg.norm(y, axis=-1) - np.linalg.norm(x, axis=-1))))
    assert f32_drift < 1e-5, f"f32 norm drift {f32_drift}"

    # Small angle branch
    tiny = np.array([1e-6, -2e-6, 5e-7])
    R = lie.rodrigues_so3(tiny)
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-14)
    assert abs(np.linalg.det(R) - 1.0) < 1e-14

    # Block matrix equivalence
    om_small = rng.standard_normal((4, 3))
    M = lie.build_block_so3(om_small, 14)
    v = rng.standard_normal(14)
    assert np.allclose(lie.apply_block_so3(v, om_small), M @ v, atol=1e-12)
    print(f"PASS S4 lie_transport: f64_norm_drift={nd:.2e} f64_dot_drift={dd:.2e} f32_drift={f32_drift:.2e}")


def test_certified_rollout_clustered_and_flat():
    rng = np.random.default_rng(42)
    n, h, k = 128, 16, 3

    # Clustered rewards (tight bounds, strong winners)
    rewards = rng.uniform(-1.0, 0.2, size=(n, h))
    rewards[25] = rng.uniform(1.5, 2.0, size=h)
    rewards[73] = rng.uniform(1.4, 1.9, size=h)
    rewards[11] = rng.uniform(1.3, 1.8, size=h)
    lo = rewards - 0.15
    hi = rewards + 0.15
    topk, used, saved = roll.certified_rollout_topk(lambda i, t: float(rewards[i, t]), lo, hi, k=k)
    totals = rewards.sum(axis=1)
    expected = tuple(sorted(range(n), key=lambda i: (-totals[i], i))[:k])
    assert topk == expected, f"{topk} != {expected}"
    pct = 100.0 * saved / (n * h)
    assert pct >= 90.0, f"Expected >=90% rollout steps saved, got {pct:.1f}%"
    print(f"PASS S5 clustered: used={used}/{n*h} ({pct:.1f}% saved) topk={topk}")

    # Flat uniform bounds (honest 0% pruning control, still exact)
    r_flat = rng.uniform(0.0, 1.0, size=(n, h))
    lo_f = np.zeros_like(r_flat)
    hi_f = np.ones_like(r_flat)
    topk_f, used_f, saved_f = roll.certified_rollout_topk(lambda i, t: float(r_flat[i, t]), lo_f, hi_f, k=k)
    tot_f = r_flat.sum(axis=1)
    exp_f = tuple(sorted(range(n), key=lambda i: (-tot_f[i], i))[:k])
    assert topk_f == exp_f
    print(f"PASS S5 flat:      used={used_f}/{n*h} ({100.0*saved_f/(n*h):.1f}% saved) exact=True")


if __name__ == "__main__":
    test_lie_isometry_and_small_angle()
    test_certified_rollout_clustered_and_flat()
