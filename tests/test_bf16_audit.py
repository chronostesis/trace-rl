from __future__ import annotations

import math

import numpy as np
import torch

from trace_rl.core.bf16_audit import (
    ULP_BUCKET_LABELS,
    audit_bf16_deadzone,
    polar_zero_fraction,
)


def test_polar_zero_fraction() -> None:
    assert math.isclose(polar_zero_fraction(0.0), 1.0, rel_tol=1e-12)
    assert math.isclose(polar_zero_fraction(1.0), 0.5, rel_tol=1e-12)
    arr = np.array([0.0, 1.0, np.inf])
    out = polar_zero_fraction(arr)
    assert isinstance(out, np.ndarray)
    assert np.allclose(out, [1.0, 0.5, 0.0], atol=1e-12)


def test_audit_bf16_deadzone_anticorrelation() -> None:
    rng = np.random.default_rng(0)
    d = 4096
    s = rng.normal(0.0, 1.0, size=d)
    u = rng.normal(0.0, 0.01, size=d)
    mask = np.abs(s) <= np.quantile(np.abs(s), 0.1)
    u_sparse = np.where(mask, u, 0.0)

    base = {"model.layers.0.self_attn.q_proj.weight": torch.from_numpy(s).reshape(64, 64)}
    ckpt = {
        "model.layers.0.self_attn.q_proj.weight": torch.from_numpy(s + u_sparse).reshape(64, 64)
    }

    report = audit_bf16_deadzone(base, ckpt)
    assert report["n_tensors"] == 1
    assert report["n_params"] == d
    assert report["frac_zero_delta"] > 0.85
    assert report["d_times_A_u"] < 0.1
    assert math.isclose(report["d_times_A_u"], report["global_anti_corr"], rel_tol=1e-9)
    assert set(report["ulp_histogram"].keys()) == set(ULP_BUCKET_LABELS)
    total_nz = round(report["frac_nonzero_delta"] * d)
    assert sum(report["ulp_histogram"].values()) == total_nz
