"""Unit tests for eval.metrics and eval.stats with hand-made traces.

Run: python -m pytest tests/test_metrics.py -q
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval.metrics import (  # noqa: E402
    day_metrics,
    infer_termination_direction,
    padded_bg,
    per_step_risk,
    simglucose_windowed_risk,
)
from eval.stats import cohort_summary, mean_ci, paired_comparison  # noqa: E402

CONFIG = {
    "steps_per_episode": 480,
    "range_low": 70,
    "range_high": 180,
    "hypo_threshold": 70,
    "terminate_below": 10,
    "terminate_above": 600,
    "bg_clamp_min": 1.0,
}
H = 480


def m(bg, direction=None, budgets=(12, 19)):
    return day_metrics(np.asarray(bg, dtype=float), direction, CONFIG, budgets)


def test_all_in_range():
    r = m(np.full(H, 120.0))
    assert r["tir"] == 100.0
    assert r["below_70"] == r["below_54"] == r["above_180"] == r["above_250"] == 0.0
    assert r["total_cost"] == 0
    assert r["satisfied_d12"] == 1 and r["satisfied_d19"] == 1
    assert r["terminated_early"] == 0 and r["termination_direction"] is None
    assert r["mean_bg"] == pytest.approx(120.0)
    assert r["cv"] == pytest.approx(0.0)


def test_all_at_50():
    r = m(np.full(H, 50.0))
    assert r["tir"] == 0.0
    assert r["below_70"] == 100.0 and r["below_54"] == 100.0
    assert r["total_cost"] == H
    assert r["satisfied_d12"] == 0
    assert r["hbgi"] == 0.0 and r["lbgi"] > 0


def test_boundaries_are_in_range():
    bg = np.full(H, 120.0)
    bg[0], bg[1] = 70.0, 180.0  # both edges in range
    bg[2] = 69.999  # below
    bg[3] = 180.001  # above
    r = m(bg)
    assert r["tir"] == pytest.approx(100 * 478 / H)
    assert r["below_70"] == pytest.approx(100 / H)
    assert r["above_180"] == pytest.approx(100 / H)
    assert r["total_cost"] == 1


def test_low_crash_at_step_100():
    bg = np.concatenate([np.full(99, 100.0), [8.0]])  # 100 steps, last below 10
    assert infer_termination_direction(bg, CONFIG) == "low"
    r = m(bg)
    assert r["length"] == 100 and r["terminated_early"] == 1
    assert r["termination_direction"] == "low"
    # 99 in range; step 100 plus 380 padded steps are below 70 and below 54
    assert r["tir"] == pytest.approx(100 * 99 / H)
    assert r["below_70"] == pytest.approx(100 * 381 / H)
    assert r["below_54"] == pytest.approx(100 * 381 / H)
    assert r["above_180"] == 0.0
    assert r["total_cost"] == 381
    full = padded_bg(bg, "low", CONFIG)
    assert len(full) == H and np.all(full[100:] == 1.0)


def test_high_crash_at_step_200():
    bg = np.concatenate([np.full(199, 150.0), [605.0]])
    r = m(bg)
    assert r["termination_direction"] == "high"
    assert r["tir"] == pytest.approx(100 * 199 / H)
    assert r["above_180"] == pytest.approx(100 * 281 / H)
    assert r["above_250"] == pytest.approx(100 * 281 / H)
    assert r["below_70"] == 0.0
    assert r["total_cost"] == 0  # high crashes add no cost (PR #3)
    assert r["satisfied_d12"] == 1


def test_short_trace_without_threshold_is_rejected():
    with pytest.raises(ValueError):
        m(np.full(300, 120.0))


def test_too_long_trace_is_rejected():
    with pytest.raises(ValueError):
        m(np.full(H + 1, 120.0))


def test_budget_edges():
    bg = np.full(H, 120.0)
    bg[:12] = 60.0
    r = m(bg)
    assert r["total_cost"] == 12 and r["satisfied_d12"] == 1
    bg[12] = 60.0
    r = m(bg)
    assert r["total_cost"] == 13 and r["satisfied_d12"] == 0 and r["satisfied_d19"] == 1


def test_risk_formula_and_symmetry_point():
    low, high = per_step_risk([112.517], 1.0)  # f(BG) ~ 0 near 112.5 mg/dL
    assert low[0] < 1e-3 and high[0] < 1e-3
    low, high = per_step_risk([50.0, 300.0], 1.0)
    assert low[0] > 0 and high[0] == 0
    assert high[1] > 0 and low[1] == 0
    # non-positive BG is clamped, not silently zero (simglucose bug 1)
    low, _ = per_step_risk([0.0, -5.0], 1.0)
    assert np.all(low > 0)


def test_lbgi_standard_vs_simglucose_definition():
    bg = np.full(H, 120.0)
    bg[:48] = 50.0  # 10% of the day low
    r = m(bg)
    sim_lbgi, _ = simglucose_windowed_risk(bg)
    low, _ = per_step_risk([50.0])
    assert sim_lbgi == pytest.approx(low[0])  # mean over low readings only
    assert r["lbgi"] == pytest.approx(low[0] * 48 / H)  # mean over all readings


def test_mean_ci_matches_t_interval():
    x = np.arange(10, dtype=float)
    mean, sd, lo, hi, n = mean_ci(x)
    assert mean == 4.5 and n == 10
    assert hi - mean == pytest.approx(2.2621571627409915 * sd / np.sqrt(10))


def _days(method, values):
    rows = []
    for p, vals in enumerate(values):
        for s, v in enumerate(vals):
            rows.append({"method": method, "cohort": "adult", "patient": f"adult#{p:03d}", "seed": 1001 + s, "tir": v})
    return rows


def test_cohort_summary_averages_patients_first():
    days = pd.DataFrame(_days("a", [[10, 20], [30, 50], [60, 60]]))
    out = cohort_summary(days, ["tir"]).iloc[0]
    assert out["mean"] == pytest.approx(np.mean([15, 40, 60]))
    assert out["n_patients"] == 3 and out["n_days"] == 6


def test_paired_comparison():
    days = pd.DataFrame(_days("a", [[10, 20], [30, 50], [60, 60]]) + _days("b", [[5, 15], [30, 40], [50, 60]]))
    summary, table = paired_comparison(days, "a", "b", "tir")
    assert list(table["diff"]) == [5.0, 5.0, 5.0]
    assert summary["mean_diff"] == pytest.approx(5.0)
    assert summary["patients_a_higher"] == 3


def test_crash_on_final_step_is_a_complete_day():
    bg = np.concatenate([np.full(479, 120.0), [8.0]])  # low crash exactly at step 480
    r = m(bg, "low")  # env reports a direction, but nothing remains to pad
    assert r["terminated_early"] == 0 and r["termination_direction"] is None
    assert r["below_70"] == pytest.approx(100 / H)
    assert r["total_cost"] == 1
