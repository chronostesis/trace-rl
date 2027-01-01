"""Online optimal stopping monitor for RLVR post-training (Paper 2 / TRACE-RL).

Combines four low-cost FP32 signals to detect the onset of over-training / collapse
without forward weight-space extrapolation:
  1. Held-out ``dev_nll`` rebound (primary signal, pure forward pass, zero generation).
  2. Policy safety guards (``kl_vs_base`` and ``truncation_rate``).
  3. Rollout efficiency saturation (``zero_var_waste`` when ``dev_nll`` stalls).
  4. Theorem 6D Unified Horizon Law operator choice (``prefix_ema`` vs ``norm_matched_ema``)
     computed strictly on FP32 master weights.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class StopSnapshot:
    """Single checkpoint diagnostic snapshot measured in FP32 master precision."""

    step: int
    dev_nll: float
    kl_vs_base: float = 0.0
    truncation_rate: float = 0.0
    zero_var_waste: float = 0.0
    alpha_ema: float | None = None
    sqrt_v_k: float | None = None


@dataclass(frozen=True)
class StopDecision:
    """Stopping recommendation returned by :meth:`OnlineStopMonitor.update`."""

    should_stop: bool
    reason: str
    best_step: int
    best_dev_nll: float
    recommended_operator: str
    metrics: dict[str, Any] = field(default_factory=dict)


class OnlineStopMonitor:
    """Stateful online stopping controller based on FP32 trajectory signals.

    Args:
        min_step: Earliest step allowed to trigger stopping (warmup guard).
        nll_patience: Consecutive non-improving ``dev_nll`` checks before stopping.
        nll_tol: Minimum improvement required to reset patience.
        max_kl: Safety upper bound on KL divergence vs. base policy.
        max_trunc: Safety upper bound on generation truncation rate.
        max_zero_var: Zero-variance prompt fraction threshold for saturation stopping
            when ``dev_nll`` has not improved.
    """

    def __init__(
        self,
        min_step: int = 12,
        nll_patience: int = 2,
        nll_tol: float = 0.005,
        max_kl: float = 0.25,
        max_trunc: float = 0.08,
        max_zero_var: float = 0.80,
    ) -> None:
        if min_step < 0:
            raise ValueError("min_step must be >= 0")
        if nll_patience < 1:
            raise ValueError("nll_patience must be >= 1")
        self.min_step = int(min_step)
        self.nll_patience = int(nll_patience)
        self.nll_tol = float(nll_tol)
        self.max_kl = float(max_kl)
        self.max_trunc = float(max_trunc)
        self.max_zero_var = float(max_zero_var)

        self.best_step: int = -1
        self.best_dev_nll: float = float("inf")
        self.bad_nll_count: int = 0
        self.history: list[StopSnapshot] = []
        self.triggered_decision: StopDecision | None = None

    @staticmethod
    def select_operator(alpha_ema: float | None, sqrt_v_k: float | None) -> str:
        """Select EMA denoising operator via Theorem 6D (strictly FP32 inputs)."""
        if alpha_ema is not None and sqrt_v_k is not None and alpha_ema > sqrt_v_k:
            return "norm_matched_ema"
        return "prefix_ema"

    def update(self, snap: StopSnapshot) -> StopDecision:
        """Ingest one :class:`StopSnapshot` and return a :class:`StopDecision`."""
        self.history.append(snap)
        improved = snap.dev_nll < (self.best_dev_nll - self.nll_tol)
        if improved or self.best_step < 0:
            self.best_dev_nll = float(snap.dev_nll)
            self.best_step = int(snap.step)
            self.bad_nll_count = 0
        else:
            self.bad_nll_count += 1

        op = self.select_operator(snap.alpha_ema, snap.sqrt_v_k)
        metrics = {
            "step": int(snap.step),
            "dev_nll": float(snap.dev_nll),
            "kl_vs_base": float(snap.kl_vs_base),
            "truncation_rate": float(snap.truncation_rate),
            "zero_var_waste": float(snap.zero_var_waste),
            "alpha_ema": snap.alpha_ema,
            "sqrt_v_k": snap.sqrt_v_k,
            "bad_nll_count": self.bad_nll_count,
        }

        if snap.step < self.min_step:
            return StopDecision(False, "warmup", self.best_step, self.best_dev_nll, op, metrics)

        if snap.truncation_rate >= self.max_trunc:
            dec = StopDecision(True, "truncation_guard", self.best_step, self.best_dev_nll, op, metrics)
        elif snap.kl_vs_base >= self.max_kl:
            dec = StopDecision(True, "kl_guard", self.best_step, self.best_dev_nll, op, metrics)
        elif self.bad_nll_count >= self.nll_patience:
            dec = StopDecision(True, "dev_nll_rebound", self.best_step, self.best_dev_nll, op, metrics)
        elif snap.zero_var_waste >= self.max_zero_var and not improved:
            dec = StopDecision(True, "zero_var_saturation", self.best_step, self.best_dev_nll, op, metrics)
        else:
            return StopDecision(False, "continue", self.best_step, self.best_dev_nll, op, metrics)

        if self.triggered_decision is None:
            self.triggered_decision = dec
        return dec
