"""Exact paired McNemar, paired bootstrap CIs, and multi-seed aggregation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def _as_binary_array(seq: Sequence[int], name: str) -> np.ndarray:
    arr = np.asarray(list(seq), dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if not np.all((arr == 0) | (arr == 1)):
        raise ValueError(f"{name} must contain binary 0/1 outcomes")
    return arr


def paired_mcnemar_exact(a: Sequence[int], b: Sequence[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test comparing binary outcomes ``b`` minus ``a``."""
    arr_a = _as_binary_array(a, "a")
    arr_b = _as_binary_array(b, "b")
    if arr_a.shape[0] != arr_b.shape[0]:
        raise ValueError(
            f"Length mismatch: len(a)={arr_a.shape[0]} vs len(b)={arr_b.shape[0]}"
        )
    n = int(arr_a.shape[0])
    b_only = int(np.sum((arr_a == 0) & (arr_b == 1)))
    a_only = int(np.sum((arr_a == 1) & (arr_b == 0)))
    disc = b_only + a_only
    if disc == 0:
        p_val = 1.0
    else:
        k = min(b_only, a_only)
        p_val = min(
            1.0,
            2.0 * sum(math.comb(disc, i) for i in range(k + 1)) / (2 ** disc),
        )
    a_acc = float(arr_a.mean()) if n > 0 else 0.0
    b_acc = float(arr_b.mean()) if n > 0 else 0.0
    return {
        "n": n,
        "a_acc": a_acc,
        "b_acc": b_acc,
        "diff_b_minus_a": b_acc - a_acc,
        "b_only": b_only,
        "a_only": a_only,
        "mcnemar_exact_p": float(p_val),
    }


def paired_bootstrap_compare(
    a: Sequence[int],
    b: Sequence[int],
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap comparison of binary outcomes ``b`` minus ``a``."""
    if n_boot < 1:
        raise ValueError(f"n_boot must be >= 1, got {n_boot}")
    mc = paired_mcnemar_exact(a, b)
    arr_a = _as_binary_array(a, "a")
    arr_b = _as_binary_array(b, "b")
    n = int(arr_a.shape[0])
    if n == 0:
        return {
            **mc,
            "n_boot": int(n_boot),
            "seed": int(seed),
            "ci_95": [0.0, 0.0],
            "p_b_gt_a": 0.0,
        }

    diff = (arr_b - arr_a).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        **mc,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "ci_95": [float(lo), float(hi)],
        "p_b_gt_a": float(np.mean(boot_means > 0.0)),
    }


def aggregate_multiseed(per_seed_values: Sequence[float]) -> dict[str, Any]:
    """Summarize scalar metrics across random seeds (mean and sample std)."""
    vals = [float(x) for x in per_seed_values]
    n = len(vals)
    if n == 0:
        raise ValueError("per_seed_values must be non-empty")
    arr = np.asarray(vals, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if n > 1 else 0.0
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "values": vals,
    }
