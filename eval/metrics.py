"""Clinical metrics for one simulated day (shared interface 4).

Every number in the report goes through :func:`day_metrics`. Scoring rules
(agreed in KEEGAN_HANDOFF_v2.md, Section 4.9):

* A day is always scored over the full horizon (480 steps of 3 minutes).
* Trace files hold policy steps 1..480 only (no reset row).
* After an early termination, the remaining steps count as out of range in
  the direction of termination: a low crash (true BG < 10 mg/dL) counts them
  below 70 and below 54; a high crash (true BG > 600 mg/dL) counts them above
  180 and above 250. They never count as in range.
* Metrics use true BG. Log-based risk uses BG clamped to at least
  ``bg_clamp_min`` (1 mg/dL), matching the environment.

Padding values for BG-valued metrics (mean BG, CV, LBGI, HBGI) follow the
environment's termination compensation (reward at 1 mg/dL for low crashes,
at 600 mg/dL for high crashes): padded steps take BG = ``bg_clamp_min`` for
low crashes and BG = ``terminate_above`` for high crashes. Count-based
metrics (time in/below/above range, cost) do not depend on this choice.

LBGI/HBGI use the standard Kovatchev et al. (1997) definition: the mean of
per-reading low/high risk over *all* readings of the day (zeros for readings
on the other side). simglucose's ``risk_index(BG, horizon)`` instead averages
low risk only over low readings and high risk only over high readings, so
its windowed values differ from ours; for a single reading the two agree.
See :func:`simglucose_windowed_risk` and ``eval/verify_metrics.py``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TRACE_COLUMNS = ("step", "time", "bg", "cgm", "insulin", "meal", "reward", "cost")

DEFAULT_BUDGETS = (12, 19)  # main setting d = 12 (PID adult level), secondary d = 19 (clinical 4%)

# Columns of the per-day metrics table, in order.
METRIC_COLUMNS = (
    "length",
    "terminated_early",
    "termination_direction",
    "tir",
    "below_70",
    "below_54",
    "above_180",
    "above_250",
    "mean_bg",
    "cv",
    "lbgi",
    "hbgi",
    "total_cost",
)


def _settings(config: Mapping[str, Any] | None) -> dict[str, float]:
    if config is None:
        from envs.config import load_config

        config = load_config()
    return {
        "horizon": int(config["steps_per_episode"]),
        "range_low": float(config["range_low"]),
        "range_high": float(config["range_high"]),
        "hypo": float(config["hypo_threshold"]),
        "terminate_below": float(config["terminate_below"]),
        "terminate_above": float(config["terminate_above"]),
        "bg_clamp_min": float(config["bg_clamp_min"]),
    }


# ---------------------------------------------------------------------------
# Risk index
# ---------------------------------------------------------------------------


def per_step_risk(bg: Sequence[float] | np.ndarray, bg_clamp_min: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Kovatchev low and high risk for each reading (BG clamped to >= bg_clamp_min).

    f(BG) = 1.509 * (ln(BG)^1.084 - 5.381); r = 10 f^2;
    low risk = r where f < 0 else 0; high risk = r where f > 0 else 0.
    Identical to simglucose's formula applied to one reading at a time.
    """
    values = np.maximum(np.asarray(bg, dtype=np.float64), bg_clamp_min)
    f = 1.509 * (np.log(values) ** 1.084 - 5.381)
    r = 10.0 * f**2
    return np.where(f < 0, r, 0.0), np.where(f > 0, r, 0.0)


def simglucose_windowed_risk(bg: Sequence[float] | np.ndarray, bg_clamp_min: float = 1.0) -> tuple[float, float]:
    """simglucose's own windowed definition, for verification only.

    Averages low risk over low readings only and high risk over high readings
    only (0 when there are none). Not used for reported metrics.
    """
    low, high = per_step_risk(bg, bg_clamp_min)
    f_low = low > 0
    f_high = high > 0
    lbgi = float(low[f_low].mean()) if f_low.any() else 0.0
    hbgi = float(high[f_high].mean()) if f_high.any() else 0.0
    return lbgi, hbgi


# ---------------------------------------------------------------------------
# One day
# ---------------------------------------------------------------------------


def infer_termination_direction(bg: np.ndarray, config: Mapping[str, Any] | None = None) -> str | None:
    """Direction of an early termination from the last trace BG (None if the day is complete)."""
    s = _settings(config)
    if len(bg) > s["horizon"]:
        raise ValueError(f"Trace has {len(bg)} steps, more than the {s['horizon']}-step horizon")
    if len(bg) == s["horizon"]:
        return None
    if len(bg) == 0:
        raise ValueError("Empty trace")
    if bg[-1] < s["terminate_below"]:
        return "low"
    if bg[-1] > s["terminate_above"]:
        return "high"
    raise ValueError(
        f"Trace ends early at step {len(bg)} but last BG {bg[-1]:.3f} is not beyond a termination threshold"
    )


def padded_bg(
    bg: Sequence[float] | np.ndarray,
    termination_direction: str | None = None,
    config: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Extend a short trace to the full horizon with directional padding (see module docstring)."""
    s = _settings(config)
    bg = np.asarray(bg, dtype=np.float64)
    if termination_direction is None:
        termination_direction = infer_termination_direction(bg, config)
    remaining = s["horizon"] - len(bg)
    if remaining < 0:
        raise ValueError("Trace longer than the horizon")
    if remaining == 0:
        # A crash on the final step (480) leaves nothing to pad: the day is complete.
        return bg
    if termination_direction == "low":
        fill = s["bg_clamp_min"]
    elif termination_direction == "high":
        fill = s["terminate_above"]
    else:
        raise ValueError(f"Short trace needs termination direction 'low' or 'high', got {termination_direction!r}")
    return np.concatenate([bg, np.full(remaining, fill)])


def day_metrics(
    bg: Sequence[float] | np.ndarray,
    termination_direction: str | None = None,
    config: Mapping[str, Any] | None = None,
    budgets: Iterable[float] = DEFAULT_BUDGETS,
) -> dict[str, Any]:
    """All clinical metrics for one day of true BG (policy steps 1..480 or fewer).

    Percentages are of the full horizon. ``total_cost`` is the number of steps
    below the hypoglycemia threshold (including low-crash padding), which equals
    the environment's episode cost. ``satisfied_d<d>`` is 1 if total_cost <= d.
    """
    s = _settings(config)
    raw = np.asarray(bg, dtype=np.float64)
    if len(raw) == s["horizon"]:
        termination_direction = None  # complete day, even if the env flagged a crash on step 480
    elif termination_direction is None:
        termination_direction = infer_termination_direction(raw, config)
    full = padded_bg(raw, termination_direction, config)
    n = s["horizon"]

    in_range = (full >= s["range_low"]) & (full <= s["range_high"])
    below_70 = full < s["hypo"]
    below_54 = full < 54.0
    above_180 = full > s["range_high"]
    above_250 = full > 250.0

    clamped = np.maximum(full, s["bg_clamp_min"])
    low_risk, high_risk = per_step_risk(clamped, s["bg_clamp_min"])
    mean_bg = float(clamped.mean())
    total_cost = int(below_70.sum())

    result: dict[str, Any] = {
        "length": int(len(raw)),
        "terminated_early": int(len(raw) < n),
        "termination_direction": termination_direction,
        "tir": 100.0 * in_range.sum() / n,
        "below_70": 100.0 * below_70.sum() / n,
        "below_54": 100.0 * below_54.sum() / n,
        "above_180": 100.0 * above_180.sum() / n,
        "above_250": 100.0 * above_250.sum() / n,
        "mean_bg": mean_bg,
        "cv": 100.0 * float(clamped.std(ddof=0)) / mean_bg,
        "lbgi": float(low_risk.mean()),
        "hbgi": float(high_risk.mean()),
        "total_cost": total_cost,
    }
    for d in budgets:
        result[f"satisfied_d{_fmt_budget(d)}"] = int(total_cost <= d)
    return result


def _fmt_budget(d: float) -> str:
    return str(int(d)) if float(d).is_integer() else str(d)


# ---------------------------------------------------------------------------
# Trace files
# ---------------------------------------------------------------------------


def read_trace(path: str | Path, config: Mapping[str, Any] | None = None) -> pd.DataFrame:
    """Read a trace CSV, keeping policy steps 1..horizon (drops a reset row if present)."""
    s = _settings(config)
    trace = pd.read_csv(path)
    trace = trace[(trace["step"] >= 1) & (trace["step"] <= s["horizon"])].reset_index(drop=True)
    expected = np.arange(1, len(trace) + 1)
    if not np.array_equal(trace["step"].to_numpy(), expected):
        raise ValueError(f"{path}: steps are not consecutive from 1")
    return trace


def score_trace_file(
    path: str | Path,
    config: Mapping[str, Any] | None = None,
    budgets: Iterable[float] = DEFAULT_BUDGETS,
    termination_direction: str | None = None,
) -> dict[str, Any]:
    trace = read_trace(path, config)
    return day_metrics(trace["bg"].to_numpy(dtype=float), termination_direction, config, budgets)
