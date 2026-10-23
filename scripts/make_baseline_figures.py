import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import t


matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from envs.config import load_config


RESULTS_ROOT = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_ROOT / "figures"
METHODS = ("basal_bolus", "pid")
METHOD_LABELS = {"basal_bolus": "Basal-bolus", "pid": "PID"}
METHOD_COLORS = {"basal_bolus": "#1f77b4", "pid": "#ff7f0e"}
COHORTS = ("adult", "adolescent", "child")


def trace_path(method: str, cohort: str, patient: str, seed: int) -> Path:
    return RESULTS_ROOT / method / cohort / f"{patient}_seed{seed}.csv"


def load_trace(
    method: str,
    cohort: str,
    patient: str,
    seed: int,
    sample_time_min: float,
) -> pd.DataFrame:
    trace = pd.read_csv(
        trace_path(method, cohort, patient, seed),
        parse_dates=["time"],
    )
    trace["elapsed_hours"] = trace["step"] * sample_time_min / 60.0
    return trace


def make_trace_figure(patient: str, seed: int, config: dict) -> Path:
    cohort = patient.split("#", maxsplit=1)[0]
    traces = {
        method: load_trace(
            method,
            cohort,
            patient,
            seed,
            float(config["sample_time_min"]),
        )
        for method in METHODS
    }
    figure, (bg_axis, insulin_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )

    bg_axis.axhspan(70, 180, color="#2ca02c", alpha=0.14, label="70–180 mg/dL")
    for method, trace in traces.items():
        bg_axis.plot(
            trace["elapsed_hours"],
            trace["bg"],
            color=METHOD_COLORS[method],
            linewidth=1.5,
            label=METHOD_LABELS[method],
        )
        insulin_axis.plot(
            trace["elapsed_hours"],
            trace["insulin"],
            color=METHOD_COLORS[method],
            linewidth=1.2,
            label=METHOD_LABELS[method],
        )

    meal_trace = traces["basal_bolus"]
    for index, (_, meal) in enumerate(
        meal_trace.loc[
            meal_trace["meal"] > 0,
            ["elapsed_hours", "meal"],
        ].iterrows()
    ):
        bg_axis.axvline(
            meal["elapsed_hours"],
            color="#555555",
            linestyle=":",
            alpha=0.65,
            label="Meal" if index == 0 else None,
        )

    bg_axis.set_ylabel("True BG (mg/dL)")
    bg_axis.set_xlim(0, 24)
    bg_axis.grid(alpha=0.2)
    bg_axis.legend(loc="upper left", ncol=2)
    insulin_axis.set_xlabel("Elapsed episode time (hours)")
    insulin_axis.set_ylabel("Insulin (U/min)")
    insulin_axis.grid(alpha=0.2)
    insulin_axis.legend(loc="upper right")
    figure.suptitle(
        f"Preliminary baseline trace — {patient}, seed {seed}",
        fontweight="bold",
    )
    figure.tight_layout()

    output_path = (
        FIGURES_DIR
        / f"{patient.replace('#', '')}_seed{seed}_trace_preliminary.png"
    )
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def full_horizon_bg(
    trace: pd.DataFrame,
    horizon: int,
    terminate_below: float,
    terminate_above: float,
) -> np.ndarray:
    policy_steps = trace.loc[
        (trace["step"] >= 1) & (trace["step"] <= horizon)
    ]
    bg = policy_steps["bg"].to_numpy(dtype=float)
    if len(bg) < horizon:
        if bg[-1] < terminate_below:
            padding = np.full(horizon - len(bg), terminate_below - 1.0)
        elif bg[-1] > terminate_above:
            padding = np.full(horizon - len(bg), terminate_above + 1.0)
        else:
            raise RuntimeError("Short trace has no termination direction")
        bg = np.concatenate([bg, padding])
    return bg


def episode_metrics(config: dict) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        episodes = pd.read_csv(RESULTS_ROOT / method / "episodes.csv")
        for episode in episodes.itertuples(index=False):
            trace = load_trace(
                method,
                episode.cohort,
                episode.patient,
                int(episode.seed),
                float(config["sample_time_min"]),
            )
            bg = full_horizon_bg(
                trace,
                int(config["steps_per_episode"]),
                float(config["terminate_below"]),
                float(config["terminate_above"]),
            )
            rows.append(
                {
                    "method": method,
                    "cohort": episode.cohort,
                    "patient": episode.patient,
                    "seed": int(episode.seed),
                    "time_in_range": np.mean((bg >= 70) & (bg <= 180)) * 100,
                    "below_70": np.mean(bg < 70) * 100,
                }
            )
    return pd.DataFrame(rows)


def mean_and_ci(
    values: pd.Series,
    critical_value: float,
) -> tuple[float, float, float]:
    mean = float(values.mean())
    half_width = (
        critical_value
        * float(values.std(ddof=1))
        / np.sqrt(len(values))
    )
    return mean, mean - half_width, mean + half_width


def make_cohort_figure(
    config: dict,
) -> tuple[Path, list[dict], list[dict]]:
    metrics = episode_metrics(config)
    episode_intervals = []
    patient_intervals = []
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    x_positions = np.arange(len(COHORTS))
    width = 0.36

    for method_index, method in enumerate(METHODS):
        offset = (method_index - 0.5) * width
        for axis, metric, target, title in (
            (axes[0], "time_in_range", 70.0, "Time in range"),
            (axes[1], "below_70", 4.0, "Time below 70 mg/dL"),
        ):
            means = []
            lower_errors = []
            upper_errors = []
            for cohort in COHORTS:
                values = metrics.loc[
                    (metrics["method"] == method)
                    & (metrics["cohort"] == cohort),
                    metric,
                ]
                episode_mean, episode_lower, episode_upper = mean_and_ci(
                    values,
                    1.96,
                )
                patient_means = (
                    metrics.loc[
                        (metrics["method"] == method)
                        & (metrics["cohort"] == cohort),
                        ["patient", metric],
                    ]
                    .groupby("patient")[metric]
                    .mean()
                )
                mean, lower, upper = mean_and_ci(
                    patient_means,
                    float(t.ppf(0.975, df=len(patient_means) - 1)),
                )
                means.append(mean)
                lower_errors.append(mean - max(lower, 0.0))
                upper_errors.append(upper - mean)
                episode_intervals.append(
                    {
                        "method": method,
                        "cohort": cohort,
                        "metric": metric,
                        "episodes": len(values),
                        "mean": episode_mean,
                        "lower": episode_lower,
                        "upper": episode_upper,
                    }
                )
                patient_intervals.append(
                    {
                        "method": method,
                        "cohort": cohort,
                        "metric": metric,
                        "patients": len(patient_means),
                        "mean": mean,
                        "lower": lower,
                        "upper": upper,
                    }
                )
            axis.bar(
                x_positions + offset,
                means,
                width,
                yerr=np.array([lower_errors, upper_errors]),
                capsize=4,
                color=METHOD_COLORS[method],
                label=METHOD_LABELS[method],
            )
            axis.axhline(
                target,
                color="#333333",
                linestyle="--",
                linewidth=1.2,
                label=f"Clinical target ({target:g}%)",
            )
            axis.set_title(title)
            axis.set_ylabel("Percent of day")
            axis.set_xticks(x_positions, [name.title() for name in COHORTS])
            axis.grid(axis="y", alpha=0.2)

    for axis in axes:
        handles, labels = axis.get_legend_handles_labels()
        unique = dict(zip(labels, handles))
        axis.legend(unique.values(), unique.keys(), fontsize=8)
    figure.suptitle(
        "Preliminary baseline outcomes with 95% confidence intervals",
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.01,
        "95% CI across patient means (n = 10 per cohort), "
        "lower bounds truncated at 0",
        ha="center",
        fontsize=9,
    )
    figure.tight_layout(rect=(0, 0.035, 1, 1))

    output_path = FIGURES_DIR / "cohort_metrics_preliminary.png"
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path, episode_intervals, patient_intervals


def main() -> None:
    config = load_config()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cohort_path, episode_intervals, patient_intervals = make_cohort_figure(config)
    outputs = [
        make_trace_figure("adult#001", 1001, config),
        make_trace_figure("child#008", 1001, config),
        cohort_path,
    ]
    for output in outputs:
        print(output.relative_to(PROJECT_ROOT))
    print("EPISODE-LEVEL 95% CONFIDENCE INTERVALS")
    print("mean +/- 1.96 * sample_sd / sqrt(200 episodes)")
    print("method,cohort,metric,episodes,mean_pct,lower_95_pct,upper_95_pct")
    for interval in episode_intervals:
        print(
            f"{interval['method']},{interval['cohort']},"
            f"{interval['metric']},{interval['episodes']},"
            f"{interval['mean']:.12f},{interval['lower']:.12f},"
            f"{interval['upper']:.12f}"
        )
    print("PATIENT-LEVEL 95% CONFIDENCE INTERVALS (USED IN BAR CHART)")
    print(
        "20-seed mean per patient, then cohort mean +/- "
        "t(0.975, df=9) * patient_mean_sd / sqrt(10 patients)"
    )
    print("method,cohort,metric,patients,mean_pct,lower_95_pct,upper_95_pct")
    for interval in patient_intervals:
        print(
            f"{interval['method']},{interval['cohort']},"
            f"{interval['metric']},{interval['patients']},"
            f"{interval['mean']:.12f},{interval['lower']:.12f},"
            f"{interval['upper']:.12f}"
        )


if __name__ == "__main__":
    main()
