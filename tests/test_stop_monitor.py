"""Unit tests for OnlineStopMonitor (FP32 early stopping & Theorem 6D operator selection)."""
from __future__ import annotations

import pytest

from trace_rl import OnlineStopMonitor, StopDecision, StopSnapshot


def test_min_step_warmup_prevents_premature_stop():
    mon = OnlineStopMonitor(min_step=12, nll_patience=1, max_kl=0.10, max_trunc=0.05)
    d = mon.update(StopSnapshot(step=6, dev_nll=1.0, kl_vs_base=0.50, truncation_rate=0.20))
    assert not d.should_stop
    assert d.reason == "warmup"


def test_dev_nll_rebound_triggers_after_patience():
    mon = OnlineStopMonitor(min_step=12, nll_patience=2, nll_tol=0.005)
    assert not mon.update(StopSnapshot(step=6, dev_nll=0.90)).should_stop
    assert not mon.update(StopSnapshot(step=12, dev_nll=0.80)).should_stop
    d1 = mon.update(StopSnapshot(step=18, dev_nll=0.802))
    assert not d1.should_stop and d1.best_step == 12
    d2 = mon.update(StopSnapshot(step=24, dev_nll=0.815))
    assert isinstance(d2, StopDecision)
    assert d2.should_stop
    assert d2.reason == "dev_nll_rebound"
    assert d2.best_step == 12
    assert d2.best_dev_nll == pytest.approx(0.80)


def test_safety_guards_kl_and_truncation():
    mon_t = OnlineStopMonitor(min_step=10, max_trunc=0.08)
    d_t = mon_t.update(StopSnapshot(step=12, dev_nll=0.70, truncation_rate=0.09))
    assert d_t.should_stop and d_t.reason == "truncation_guard"

    mon_k = OnlineStopMonitor(min_step=10, max_kl=0.25)
    d_k = mon_k.update(StopSnapshot(step=12, dev_nll=0.70, kl_vs_base=0.27))
    assert d_k.should_stop and d_k.reason == "kl_guard"


def test_zero_var_saturation_requires_stall():
    mon = OnlineStopMonitor(min_step=10, nll_patience=3, max_zero_var=0.80)
    assert not mon.update(StopSnapshot(step=12, dev_nll=0.80, zero_var_waste=0.85)).should_stop
    d = mon.update(StopSnapshot(step=18, dev_nll=0.799, zero_var_waste=0.85))
    assert d.should_stop and d.reason == "zero_var_saturation"


def test_theorem_6d_operator_selection():
    mon = OnlineStopMonitor(min_step=12)
    d_lin = mon.update(StopSnapshot(step=18, dev_nll=0.75, alpha_ema=0.65, sqrt_v_k=0.72))
    assert d_lin.recommended_operator == "prefix_ema"
    d_conc = mon.update(StopSnapshot(step=24, dev_nll=0.72, alpha_ema=0.76, sqrt_v_k=0.72))
    assert d_conc.recommended_operator == "norm_matched_ema"


def test_clean_monotone_trajectory_continues():
    mon = OnlineStopMonitor(min_step=12, nll_patience=2, max_kl=0.25, max_trunc=0.08)
    for step, nll in [(6, 0.95), (12, 0.88), (18, 0.82), (24, 0.78), (30, 0.75)]:
        d = mon.update(StopSnapshot(step=step, dev_nll=nll, kl_vs_base=0.05, truncation_rate=0.01, zero_var_waste=0.40))
        expected = "warmup" if step < 12 else "continue"
        assert not d.should_stop and d.reason == expected
    assert mon.best_step == 30
