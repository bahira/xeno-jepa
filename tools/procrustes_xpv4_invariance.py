#!/usr/bin/env python3
# Procrustes O(128) Orthogonal Invariance & XPv4 Exact Top-k Verifier for bahira/xeno-jepa.
# Zero external dependencies (pure Python stdlib). Emits a SHA-256 receipt compatible with xeno-audit-cli.
import argparse, hashlib, json, math, random, time

def canonical_sha256(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def dot(a, b):
    return sum(x * y for x, y in zip(a, b))

def norm(a):
    return math.sqrt(sum(x * x for x in a)) or 1e-12

def normalize(a):
    n = norm(a)
    return [x / n for x in a]

def householder_reflect(v, u):
    # Applies H = I - 2 u u^T (exact orthogonal reflection, H in O(d))
    s = 2.0 * dot(u, v)
    return [vi - s * ui for vi, ui in zip(v, u)]

def apply_orthogonal_chain(v, reflectors):
    out = v
    for u in reflectors:
        out = householder_reflect(out, u)
    return out

def quantize_lossy(v, bits: int = 4):
    # Simulates naive symmetric lossy quantization (alpha_quant < 1)
    m = max(abs(x) for x in v) or 1.0
    levels = (1 << (bits - 1)) - 1
    step = m / levels
    return [round(x / step) * step for x in v]

def topk_indices(query, db, k: int):
    scores = [(dot(query, row), idx) for idx, row in enumerate(db)]
    scores.sort(key=lambda t: (-t[0], t[1]))
    return [idx for _, idx in scores[:k]], scores[0][0]

def run_benchmark(dim: int = 128, n_db: int = 256, n_queries: int = 16, k: int = 8, n_reflectors: int = 6, seed: int = 42) -> dict:
    rng = random.Random(seed)
    db = [normalize([rng.gauss(0.0, 1.0) for _ in range(dim)]) for _ in range(n_db)]
    queries = [normalize([rng.gauss(0.0, 1.0) for _ in range(dim)]) for _ in range(n_queries)]
    reflectors = [normalize([rng.gauss(0.0, 1.0) for _ in range(dim)]) for _ in range(n_reflectors)]

    t0 = time.perf_counter()
    db_rot = [apply_orthogonal_chain(row, reflectors) for row in db]
    q_rot = [apply_orthogonal_chain(q, reflectors) for q in queries]
    rot_ms = (time.perf_counter() - t0) * 1000.0

    # Lossy baseline (4-bit) after rotation
    db_lossy = [quantize_lossy(row, bits=4) for row in db_rot]

    exact_top1 = 0
    exact_topk_recall = 0.0
    lossy_topk_recall = 0.0
    max_dot_err = 0.0

    for q, qr in zip(queries, q_rot):
        ref_idx, ref_s0 = topk_indices(q, db, k)
        rot_idx, rot_s0 = topk_indices(qr, db_rot, k)
        los_idx, _ = topk_indices(qr, db_lossy, k)

        max_dot_err = max(max_dot_err, abs(ref_s0 - rot_s0))
        exact_top1 += int(ref_idx[0] == rot_idx[0])
        exact_topk_recall += len(set(ref_idx) & set(rot_idx)) / k
        lossy_topk_recall += len(set(ref_idx) & set(los_idx)) / k

    exact_recall = round(exact_topk_recall / n_queries, 6)
    lossy_recall = round(lossy_topk_recall / n_queries, 6)

    payload = {
        "schema": "xeno_jepa_procrustes_v1",
        "dim": dim,
        "n_db": n_db,
        "n_queries": n_queries,
        "top_k": k,
        "n_householder_reflectors": n_reflectors,
        "seed": seed,
        "rotation_elapsed_ms": round(rot_ms, 3),
        "exact_bit_exact_path": {
            "alpha_quant": 1.0,
            "top1_invariance": round(exact_top1 / n_queries, 6),
            "topk_recall": exact_recall,
            "max_dot_abs_err": round(max_dot_err, 12),
            "xpv4_bounds_preserved": max_dot_err < 1e-10 and exact_recall == 1.0,
        },
        "lossy_int4_baseline": {
            "topk_recall": lossy_recall,
            "recall_drop": round(exact_recall - lossy_recall, 6),
        },
    }
    payload["receipt_sha256"] = canonical_sha256(payload)
    return payload

def main():
    p = argparse.ArgumentParser(description="Procrustes O(128) + XPv4 Exact Invariance Verifier")
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--n-db", type=int, default=256)
    p.add_argument("--n-queries", type=int, default=16)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    res = run_benchmark(dim=a.dim, n_db=a.n_db, n_queries=a.n_queries, k=a.k)
    if a.self_test:
        assert res["exact_bit_exact_path"]["xpv4_bounds_preserved"] is True
        assert res["exact_bit_exact_path"]["top1_invariance"] == 1.0
        assert len(res["receipt_sha256"]) == 64
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    main()
