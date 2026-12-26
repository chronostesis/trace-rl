from __future__ import annotations

import math

import pytest

from trace_rl.eval.stats import (
    aggregate_multiseed,
    paired_bootstrap_compare,
    paired_mcnemar_exact,
)


def test_paired_mcnemar_exact() -> None:
    a = [1, 1, 0, 0, 0, 0, 0, 0]
    b = [1, 1, 1, 1, 1, 1, 1, 1]
    res = paired_mcnemar_exact(a, b)
    assert res["b_only"] == 6
    assert res["a_only"] == 0
    assert math.isclose(res["mcnemar_exact_p"], 2.0 / (2 ** 6), rel_tol=1e-12)
    assert math.isclose(res["diff_b_minus_a"], 0.75, rel_tol=1e-12)

    tie = paired_mcnemar_exact([1, 0, 1, 0], [1, 0, 1, 0])
    assert tie["mcnemar_exact_p"] == 1.0

    with pytest.raises(ValueError):
        paired_mcnemar_exact([1, 0], [1])


def test_paired_bootstrap_compare_and_multiseed() -> None:
    a = [1, 0, 0, 0, 1, 0, 0, 1, 0, 0]
    b = [1, 1, 1, 0, 1, 1, 0, 1, 1, 0]
    r1 = paired_bootstrap_compare(a, b, n_boot=2000, seed=7)
    r2 = paired_bootstrap_compare(a, b, n_boot=2000, seed=7)
    assert r1 == r2
    assert r1["ci_95"][0] <= r1["diff_b_minus_a"] <= r1["ci_95"][1]
    assert r1["p_b_gt_a"] > 0.9

    agg = aggregate_multiseed([0.5, 0.6, 0.7])
    assert agg["n"] == 3
    assert math.isclose(agg["mean"], 0.6, rel_tol=1e-12)
    assert math.isclose(agg["std"], 0.1, rel_tol=1e-12)

    single = aggregate_multiseed([0.42])
    assert single["std"] == 0.0
