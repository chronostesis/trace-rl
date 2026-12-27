"""Streaming prefix EMA, Theorem 6D geometry diagnostics, and radial/norm-matched controls."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from trace_rl.core.fp32_tracker import coerce_state_dict, load_state_dict_any


@torch.no_grad()
def streaming_prefix_ema(
    ckpt_paths: Sequence[str | Path],
    keys: list[str] | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Compute uniform mean of checkpoints in FP32, loading ONE snapshot at a time.

    Parameters
    ----------
    ckpt_paths:
        Ordered sequence of checkpoint file/directory paths to average.
    keys:
        Optional subset of parameter keys to include.
    out_dtype:
        Output tensor dtype (default ``torch.bfloat16`` for low host RAM).
    """
    if not ckpt_paths:
        raise ValueError("ckpt_paths must be non-empty")

    acc: dict[str, torch.Tensor] = {}
    target_keys: list[str] | None = list(keys) if keys is not None else None
    inv = 1.0 / float(len(ckpt_paths))

    for i, path in enumerate(ckpt_paths):
        snap = load_state_dict_any(path, keys=target_keys, dtype=torch.float32)
        if i == 0:
            if target_keys is None:
                target_keys = sorted(snap.keys())
            for k in target_keys:
                acc[k] = snap[k].clone()
        else:
            assert target_keys is not None
            for k in target_keys:
                if k not in snap:
                    raise KeyError(f"Key {k!r} missing from checkpoint {path}")
                acc[k].add_(snap[k])
        del snap

    out = {k: (acc[k] * inv).to(out_dtype) for k in acc}
    del acc
    return out


def _theorem_6d_diagnostics(k_steps: int, alpha_ema: float) -> dict[str, Any]:
    """Exact Theorem 6D bias-variance crossover quantities for uniform K-point prefix EMA."""
    if k_steps < 1:
        raise ValueError(f"k_steps must be >= 1, got {k_steps}")
    k = float(k_steps)
    linear_alpha_ref = (k + 1.0) / (2.0 * k)
    variance_factor = (k + 1.0) * (2.0 * k + 1.0) / (6.0 * k * k)
    variance_cut_pct = (1.0 - variance_factor) * 100.0
    concavity_crossover_alpha = math.sqrt(variance_factor)
    regime = "concave" if alpha_ema > concavity_crossover_alpha else "linear"
    return {
        "k_steps": int(k_steps),
        "linear_alpha_ref": linear_alpha_ref,
        "variance_factor": variance_factor,
        "variance_cut_pct": variance_cut_pct,
        "concavity_crossover_alpha": concavity_crossover_alpha,
        "regime": regime,
        "recommended_operator": (
            "norm_matched_ema" if regime == "concave" else "prefix_ema"
        ),
    }


@torch.no_grad()
def compute_ema_geometry(
    base_path_or_dict: str | Path | Mapping[str, torch.Tensor],
    stop_path_or_dict: str | Path | Mapping[str, torch.Tensor],
    ema_dict: Mapping[str, torch.Tensor],
    k_steps: int | None = None,
) -> dict[str, Any]:
    """Compute streaming FP64 global Frobenius geometry between stop delta and EMA delta.

    Returns ``norm_stop``, ``norm_ema``, ``alpha_ema``, ``cos_stop_ema``,
    ``n_tensors``, and (when ``k_steps`` is given) Theorem 6D diagnostics:
    ``linear_alpha_ref``, ``variance_factor``, ``variance_cut_pct``,
    ``concavity_crossover_alpha``, ``regime`` (``"linear"`` or ``"concave"``),
    and ``recommended_operator`` (``"prefix_ema"`` or ``"norm_matched_ema"``).
    """
    keys = sorted(ema_dict.keys())
    if not keys:
        raise ValueError("ema_dict must be non-empty")

    base = coerce_state_dict(base_path_or_dict, keys=keys)
    stop = coerce_state_dict(stop_path_or_dict, keys=keys)

    sq_stop = 0.0
    sq_ema = 0.0
    dot_se = 0.0

    for k in keys:
        if k not in base:
            raise KeyError(f"Key {k!r} missing from base state")
        if k not in stop:
            raise KeyError(f"Key {k!r} missing from stop state")
        w0 = base[k].to(torch.float64)
        d_stop = (stop[k].to(torch.float64) - w0).reshape(-1)
        d_ema = (ema_dict[k].to(torch.float64) - w0).reshape(-1)
        sq_stop += float(torch.dot(d_stop, d_stop).item())
        sq_ema += float(torch.dot(d_ema, d_ema).item())
        dot_se += float(torch.dot(d_stop, d_ema).item())
        del w0, d_stop, d_ema

    norm_stop = math.sqrt(max(0.0, sq_stop))
    norm_ema = math.sqrt(max(0.0, sq_ema))
    alpha_ema = norm_ema / norm_stop if norm_stop > 0.0 else 0.0
    denom = norm_stop * norm_ema
    cos_stop_ema = dot_se / denom if denom > 0.0 else 0.0

    result: dict[str, Any] = {
        "n_tensors": len(keys),
        "norm_stop": norm_stop,
        "norm_ema": norm_ema,
        "alpha_ema": alpha_ema,
        "cos_stop_ema": cos_stop_ema,
    }
    if k_steps is not None:
        result.update(_theorem_6d_diagnostics(k_steps, alpha_ema))
    return result


@torch.no_grad()
def apply_radial_shrinkage(
    base_dict: str | Path | Mapping[str, torch.Tensor],
    target_dict: str | Path | Mapping[str, torch.Tensor],
    alpha: float,
    out_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Compute ``W0 + alpha * (W_target - W0)`` in FP32 and cast to ``out_dtype``."""
    alpha_f = float(alpha)
    target = coerce_state_dict(target_dict)
    keys = sorted(target.keys())
    base = coerce_state_dict(base_dict, keys=keys)

    out: dict[str, torch.Tensor] = {}
    for k in keys:
        if k not in base:
            raise KeyError(f"Key {k!r} missing from base state")
        w0 = base[k].to(torch.float32)
        wt = target[k].to(torch.float32)
        out[k] = (w0 + alpha_f * (wt - w0)).to(out_dtype)
    return out


@torch.no_grad()
def apply_norm_matched_ema(
    base_dict: str | Path | Mapping[str, torch.Tensor],
    stop_dict: str | Path | Mapping[str, torch.Tensor],
    ema_dict: Mapping[str, torch.Tensor],
    out_dtype: torch.dtype = torch.bfloat16,
) -> dict[str, torch.Tensor]:
    """Rescale ``ema - base`` to match the global Frobenius norm of ``stop - base``."""
    geom = compute_ema_geometry(base_dict, stop_dict, ema_dict)
    alpha_ema = float(geom["alpha_ema"])
    if alpha_ema <= 0.0:
        raise ValueError("Cannot norm-match EMA when ||ema - base|| == 0")
    return apply_radial_shrinkage(
        base_dict,
        ema_dict,
        alpha=1.0 / alpha_ema,
        out_dtype=out_dtype,
    )


@torch.no_grad()
def horizon_aware_prefix_ema(
    base_dict: str | Path | Mapping[str, torch.Tensor],
    stop_dict: str | Path | Mapping[str, torch.Tensor],
    ckpt_paths: Sequence[str | Path],
    k_steps: int | None = None,
    keys: list[str] | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Select the Theorem 6D regime-optimal EMA operator for the observed horizon.

    Computes the streaming prefix EMA over ``ckpt_paths`` and measures its
    global Frobenius geometry against ``stop_dict`` using Theorem 6D
    diagnostics. The operator is then chosen by regime:

    * ``"linear"`` regime (``alpha_ema <= sqrt((K+1)(2K+1)/(6K^2))``): returns
      the plain prefix EMA and sets
      ``geometry_info["selected_operator"] = "prefix_ema"``.
    * ``"concave"`` regime (``alpha_ema > sqrt((K+1)(2K+1)/(6K^2))``): returns
      the norm-matched EMA via :func:`apply_norm_matched_ema` and sets
      ``geometry_info["selected_operator"] = "norm_matched_ema"``.

    Returns
    -------
    (selected_dict, geometry_info):
        The selected checkpoint state dict and the :func:`compute_ema_geometry`
        diagnostics (including Theorem 6D keys and ``selected_operator``).
    """
    ema_dict = streaming_prefix_ema(ckpt_paths, keys=keys, out_dtype=out_dtype)
    geometry_info = compute_ema_geometry(
        base_dict,
        stop_dict,
        ema_dict,
        k_steps=k_steps or len(ckpt_paths),
    )
    if geometry_info["regime"] == "concave":
        selected_dict = apply_norm_matched_ema(
            base_dict,
            stop_dict,
            ema_dict,
            out_dtype=out_dtype,
        )
        geometry_info["selected_operator"] = "norm_matched_ema"
    else:
        selected_dict = ema_dict
        geometry_info["selected_operator"] = "prefix_ema"
    return selected_dict, geometry_info
