from __future__ import annotations

import pytest

from trace_rl.core.length_guard import (
    LengthGuardSelector,
    recommend_dev_size_and_cap,
)


def test_length_guard_selection_and_fallback() -> None:
    rows = [
        {"target_step": 40, "val_final_pass@1": 0.62, "val_truncation_rate": 0.04},
        {"target_step": 50, "val_final_pass@1": 0.68, "val_truncation_rate": 0.07},
        {"target_step": 60, "val_final_pass@1": 0.75, "val_truncation_rate": 0.14},
    ]
    sel = LengthGuardSelector(max_trunc_increase=0.05)
    best, meta = sel.select(rows, stop_trunc_rate=0.03)
    assert best == 50.0
    assert meta["trunc_cap"] == pytest.approx(0.08)
    assert meta["n_eligible"] == 2
    assert not meta["used_fallback"]

    # Alternate key names
    alt_rows = [
        {"target_step": 30, "pass@1": 0.55, "truncation_rate": 0.20},
        {"target_step": 45, "pass@1": 0.52, "truncation_rate": 0.15},
    ]
    best_fb, meta_fb = sel.select(alt_rows, stop_trunc_rate=0.01)
    assert best_fb == 45.0
    assert meta_fb["used_fallback"]
    assert meta_fb["n_eligible"] == 1


def test_recommend_dev_size_and_cap() -> None:
    low = recommend_dev_size_and_cap("low")
    med = recommend_dev_size_and_cap("medium")
    high = recommend_dev_size_and_cap("high")
    assert low["max_trunc_increase"] < med["max_trunc_increase"] < high["max_trunc_increase"]
    assert med["dev_size"] == 100
    assert high["dev_size"] == 200
    with pytest.raises(ValueError):
        recommend_dev_size_and_cap("invalid")
