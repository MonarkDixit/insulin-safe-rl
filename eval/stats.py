"""Aggregation of per-day metrics: patient-level CIs, paired comparisons,
spread across training seeds (handoff Section 4.9).

Input everywhere is the per-day metrics table produced by the harness
(one row per method x patient x eval seed [x train_seed]), with columns
``method, cohort, patient, seed`` plus metric columns from eval.metrics.

Confidence intervals: days from one patient are correlated, so we average
each patient's days first and treat the 10 patient means of a cohort as the
sample: mean +/- t(0.975, n-1) * SD / sqrt(n). Raw bounds are kept;
``lower_display`` truncates at 0 for plotting/printing percentages.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats as st

SUMMARY_METRICS = (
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


def mean_ci(values: Sequence[float] | np.ndarray, level: float = 0.95) -> tuple[float, float, float, float, int]:
    """Mean, SD, lower, upper of a t-interval for the mean. Returns (mean, sd, lower, upper, n)."""
    x = np.asarray(values, dtype=np.float64)
    n = len(x)
    mean = float(x.mean())
    if n < 2:
        return mean, float("nan"), float("nan"), float("nan"), n
    sd = float(x.std(ddof=1))
    half = float(st.t.ppf(0.5 + level / 2, df=n - 1)) * sd / np.sqrt(n)
    return mean, sd, mean - half, mean + half, n


def patient_means(days: pd.DataFrame, metrics: Sequence[str] = SUMMARY_METRICS) -> pd.DataFrame:
    """Average each patient's days (and training seeds, if present) per method."""
    metrics = [m for m in metrics if m in days.columns]
    return days.groupby(["method", "cohort", "patient"], as_index=False)[metrics].mean()


def cohort_summary(
    days: pd.DataFrame,
    metrics: Sequence[str] = SUMMARY_METRICS,
    level: float = 0.95,
) -> pd.DataFrame:
    """Long table: method, cohort, metric, n_patients, n_days, mean, sd, lower, upper, lower_display."""
    per_patient = patient_means(days, metrics)
    rows = []
    for (method, cohort), group in per_patient.groupby(["method", "cohort"], sort=False):
        n_days = int(((days["method"] == method) & (days["cohort"] == cohort)).sum())
        for metric in metrics:
            if metric not in group:
                continue
            mean, sd, lower, upper, n = mean_ci(group[metric], level)
            rows.append(
                {
                    "method": method,
                    "cohort": cohort,
                    "metric": metric,
                    "n_patients": n,
                    "n_days": n_days,
                    "mean": mean,
                    "sd_patient_means": sd,
                    "lower": lower,
                    "upper": upper,
                    "lower_display": max(lower, 0.0) if not np.isnan(lower) else lower,
                }
            )
    return pd.DataFrame(rows)


def counts_summary(days: pd.DataFrame, budgets: Sequence[str] | None = None) -> pd.DataFrame:
    """Per method/cohort: days, early terminations by direction, constraint satisfaction rates."""
    if budgets is None:
        budgets = [c for c in days.columns if c.startswith("satisfied_d")]
    rows = []
    for (method, cohort), g in days.groupby(["method", "cohort"], sort=False):
        row = {
            "method": method,
            "cohort": cohort,
            "days": len(g),
            "early_terminations": int(g["terminated_early"].sum()),
            "early_low": int((g["termination_direction"] == "low").sum()),
            "early_high": int((g["termination_direction"] == "high").sum()),
        }
        for b in budgets:
            row[f"{b}_pct"] = 100.0 * float(g[b].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_comparison(
    days: pd.DataFrame,
    method_a: str,
    method_b: str,
    metric: str,
    cohort: str | None = None,
    level: float = 0.95,
) -> tuple[dict, pd.DataFrame]:
    """Paired per-patient difference (a - b) on the same patients and eval seeds.

    Only (patient, seed) pairs present for both methods are used, so the
    comparison is like-for-like. Returns a summary dict and the per-patient
    differences table.
    """
    sel = days if cohort is None else days[days["cohort"] == cohort]
    keys = ["cohort", "patient", "seed"]
    a = sel[sel["method"] == method_a].groupby(keys)[metric].mean()
    b = sel[sel["method"] == method_b].groupby(keys)[metric].mean()
    joined = pd.concat({"a": a, "b": b}, axis=1).dropna()
    if joined.empty:
        raise ValueError(f"No common (patient, seed) days for {method_a} and {method_b}")
    per_patient = joined.groupby(level=["cohort", "patient"]).mean()
    per_patient["diff"] = per_patient["a"] - per_patient["b"]
    mean, sd, lower, upper, n = mean_ci(per_patient["diff"], level)
    if n >= 2 and sd > 0:
        p_value = float(st.ttest_1samp(per_patient["diff"], 0.0).pvalue)
    else:
        p_value = float("nan")
    summary = {
        "method_a": method_a,
        "method_b": method_b,
        "metric": metric,
        "cohort": cohort or "all",
        "n_patients": n,
        "n_days_per_method": int(len(joined)),
        "mean_a": float(per_patient["a"].mean()),
        "mean_b": float(per_patient["b"].mean()),
        "mean_diff": mean,
        "lower": lower,
        "upper": upper,
        "p_value_paired_t": p_value,
        "patients_a_higher": int((per_patient["diff"] > 0).sum()),
        "patients_a_lower": int((per_patient["diff"] < 0).sum()),
    }
    table = per_patient.reset_index().rename(columns={"a": method_a, "b": method_b})
    return summary, table


def across_train_seeds(
    days: pd.DataFrame,
    metrics: Sequence[str] = ("tir", "below_70"),
    seed_column: str = "train_seed",
) -> pd.DataFrame:
    """For RL methods with several training seeds: cohort mean per training seed,
    then mean, SD, min and max across training seeds."""
    if seed_column not in days.columns:
        raise ValueError(f"Column {seed_column!r} not in metrics table")
    per_seed = days.groupby(["method", "cohort", seed_column])[list(metrics)].mean().reset_index()
    rows = []
    for (method, cohort), g in per_seed.groupby(["method", "cohort"], sort=False):
        for metric in metrics:
            v = g[metric].to_numpy()
            rows.append(
                {
                    "method": method,
                    "cohort": cohort,
                    "metric": metric,
                    "n_train_seeds": len(v),
                    "mean": float(v.mean()),
                    "sd_across_seeds": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
                    "min": float(v.min()),
                    "max": float(v.max()),
                }
            )
    return pd.DataFrame(rows)
