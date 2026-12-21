"""S5 JEPA-OMEGA-ROLLOUT: Exact branch-and-bound pruning for candidate action rollouts.

Inspired by bahira/omega-inference interval certificates: given N candidate
action sequences of horizon H, step-wise reward evaluations return an exact
reward r(i, t) guaranteed to lie inside [lo[i, t], hi[i, t]].
As each candidate advances step by step, we maintain an exact remaining upper
bound:
    total_upper(i) = acc_reward(i) + sum_{t > cur_t} hi[i, t]
Once k candidates have completed the full horizon H, any incomplete candidate
whose total_upper <= k-th completed exact score (respecting lowest-index ties)
is provably unable to reach the top-k and stops rolling out immediately.

Guarantee: 0 top-k error vs full N * H rollout evaluation.
"""
from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np


def certified_rollout_topk(
    step_reward_fn: Callable[[int, int], float],
    lo_bounds: np.ndarray,
    hi_bounds: np.ndarray,
    k: int = 1,
) -> Tuple[Tuple[int, ...], int, int]:
    """Select exact top-k candidate action sequences with minimal predictor steps.

    Returns ``(topk_indices, steps_used, steps_saved)``.
    """
    lo = np.asarray(lo_bounds, dtype=np.float64)
    hi = np.asarray(hi_bounds, dtype=np.float64)
    if lo.ndim != 2 or lo.shape != hi.shape:
        raise ValueError("lo_bounds and hi_bounds must be 2D arrays of matching shape (N, H)")
    n, horizon = lo.shape
    if n == 0 or horizon == 0:
        raise ValueError("Empty candidate or horizon dimension")
    if k <= 0 or k > n:
        raise ValueError(f"k={k} out of range [1, {n}]")
    if np.any(lo > hi):
        raise ValueError("Found lo_bounds > hi_bounds")

    # Suffix upper bounds: rem_hi[i, t] = sum_{u >= t} hi[i, u]
    rem_hi = np.zeros((n, horizon + 1), dtype=np.float64)
    for t in range(horizon - 1, -1, -1):
        rem_hi[:, t] = rem_hi[:, t + 1] + hi[:, t]

    # Order candidates by optimistic full-horizon upper bound descending.
    order = sorted(range(n), key=lambda i: (-float(rem_hi[i, 0]), i))
    top: List[Tuple[float, int]] = []  # sorted (-score, idx)
    steps_used = 0

    for i in order:
        acc = 0.0
        pruned = False
        for t in range(horizon):
            if len(top) == k:
                kth_score, kth_idx = -top[-1][0], top[-1][1]
                ub = acc + float(rem_hi[i, t])
                if ub < kth_score or (ub == kth_score and i > kth_idx):
                    pruned = True
                    break
            r = float(step_reward_fn(i, t))
            steps_used += 1
            if r < lo[i, t] - 1e-12 or r > hi[i, t] + 1e-12:
                raise ValueError(f"Truthful bound violated at ({i}, {t}): {r} not in [{lo[i, t]}, {hi[i, t]}]")
            acc += r
        if not pruned:
            cand = (-acc, i)
            if len(top) < k:
                top.append(cand)
                top.sort()
            elif cand < top[-1]:
                top[-1] = cand
                top.sort()

    total_steps = n * horizon
    return tuple(idx for _, idx in top), steps_used, total_steps - steps_used
