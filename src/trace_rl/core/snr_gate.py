"""Exact FP64 Gram-SVD rank-1 trajectory fitting with ev * R^2 coherence gating."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from trace_rl.core.fp32_tracker import coerce_state_dict, load_state_dict_any


@dataclass
class FitStats:
    """Aggregate diagnostics for a rank-1 SNR-gated trajectory fit."""

    n_tensors: int
    mean_r2: float
    median_r2: float
    n_r2_ge_0p90: int
    mean_ev: float
    median_ev: float
    mean_gate: float
    n_gated_active: int


def _gram_svd_rank1(M: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact rank-1 SVD via the small ``(K x K)`` Gram matrix ``M @ M.T`` in FP64."""
    M = np.asarray(M, dtype=np.float64)
    G = M @ M.T
    evals, evecs = np.linalg.eigh(G)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    evecs = evecs[:, order]

    total_var = float(np.sum(evals))
    top_var = float(evals[0])
    explained_var = top_var / total_var if total_var > 0.0 else 0.0
    s0 = math.sqrt(top_var)
    u0 = evecs[:, 0]
    if s0 > 0.0:
        v0 = (M.T @ u0) / s0
    else:
        v0 = np.zeros(M.shape[1], dtype=np.float64)
    c0 = u0 * s0

    if v0.size > 0:
        idx = int(np.argmax(np.abs(v0)))
        if v0[idx] < 0.0:
            v0 = -v0
            c0 = -c0
    return v0, c0, explained_var


def _fit_rank1_linear(
    deltas: np.ndarray, steps: np.ndarray
) -> tuple[np.ndarray, float, float, float, float]:
    """Return ``(v0, slope, intercept, r2, explained_var)`` for a ``(K, D)`` delta stack."""
    v0, c0, ev = _gram_svd_rank1(deltas)
    steps_arr = np.asarray(steps, dtype=np.float64)
    if np.allclose(c0, 0.0):
        return v0, 0.0, 0.0, 1.0, ev
    design = np.vstack([steps_arr, np.ones_like(steps_arr)]).T
    slope, intercept = np.linalg.lstsq(design, c0, rcond=None)[0]
    c_hat = slope * steps_arr + intercept
    ss_res = float(np.sum((c0 - c_hat) ** 2))
    ss_tot = float(np.sum((c0 - np.mean(c0)) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 0.0 else 1.0
    return v0, float(slope), float(intercept), float(r2), float(ev)


class Rank1SNRExtrapolator:
    """Per-tensor rank-1 linear trajectory denoiser and forward extrapolator.

    Supports both forward extrapolation (``target_step > obs_steps[-1]``) and
    pure rank-1 denoising (``target_step == obs_steps[-1]``). When ``snr_gate``
    is enabled, each tensor blends from the last observed snapshot ``d_cut``
    toward the rank-1 prediction using gate ``g = ev * R^2`` if ``R^2 >= r2_thresh``
    else ``0``.
    """

    def __init__(self, r2_thresh: float = 0.50, snr_gate: bool = True) -> None:
        self.r2_thresh = float(r2_thresh)
        self.snr_gate = bool(snr_gate)

    @torch.no_grad()
    def fit_and_extrapolate(
        self,
        base_dict_or_path: str | Path | Mapping[str, torch.Tensor],
        ckpt_paths: Sequence[str | Path],
        obs_steps: Sequence[float],
        target_step: float,
        keys: list[str] | None = None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> tuple[dict[str, torch.Tensor], FitStats]:
        """Fit a rank-1 linear trajectory across ``ckpt_paths`` and predict at ``target_step``."""
        if len(ckpt_paths) < 2:
            raise ValueError("Rank1SNRExtrapolator requires at least 2 checkpoints")
        if len(ckpt_paths) != len(obs_steps):
            raise ValueError(
                f"Length mismatch: got {len(ckpt_paths)} checkpoints and {len(obs_steps)} obs_steps"
            )

        steps_arr = np.asarray(obs_steps, dtype=np.float64)
        if np.allclose(steps_arr, steps_arr[0]):
            raise ValueError("obs_steps must contain at least two distinct values")

        base = coerce_state_dict(base_dict_or_path, keys=keys)
        target_keys = sorted(base.keys()) if keys is None else [k for k in keys if k in base]
        if not target_keys:
            raise ValueError("No matching tensor keys found for extrapolation")

        # Load snapshots on CPU; store in FP32 to avoid double-precision bloat across K snapshots.
        snaps = [load_state_dict_any(p, keys=target_keys, dtype=torch.float32) for p in ckpt_paths]

        out: dict[str, torch.Tensor] = {}
        r2s: list[float] = []
        evs: list[float] = []
        gates: list[float] = []
        n_active = 0
        target_f = float(target_step)

        for k in target_keys:
            w0_t = base[k].to(torch.float64)
            shape = w0_t.shape
            w0 = w0_t.numpy().ravel()
            M = np.stack(
                [sn[k].to(torch.float64).numpy().ravel() - w0 for sn in snaps],
                axis=0,
            )
            v0, slope, intercept, r2, ev = _fit_rank1_linear(M, steps_arr)
            pred_delta = (slope * target_f + intercept) * v0
            d_cut = M[-1]

            if self.snr_gate:
                if r2 >= self.r2_thresh:
                    gate = float(ev * max(0.0, r2))
                    delta = d_cut + gate * (pred_delta - d_cut)
                    n_active += 1
                else:
                    gate = 0.0
                    delta = d_cut
            else:
                gate = 1.0
                delta = pred_delta
                n_active += 1

            w_out = (w0 + delta).reshape(shape)
            out[k] = torch.from_numpy(w_out).to(out_dtype).contiguous()
            r2s.append(r2)
            evs.append(ev)
            gates.append(gate)

            # Release tensor slices eagerly to keep peak host RAM low.
            for sn in snaps:
                del sn[k]

        del snaps
        stats = FitStats(
            n_tensors=len(target_keys),
            mean_r2=float(np.mean(r2s)),
            median_r2=float(np.median(r2s)),
            n_r2_ge_0p90=int(sum(1 for x in r2s if x >= 0.90)),
            mean_ev=float(np.mean(evs)),
            median_ev=float(np.median(evs)),
            mean_gate=float(np.mean(gates)),
            n_gated_active=n_active,
        )
        return out, stats
