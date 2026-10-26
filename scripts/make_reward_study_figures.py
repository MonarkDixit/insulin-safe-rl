import csv
from functools import lru_cache
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import t


matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = PROJECT_ROOT / "results"
CURVES_DIR = RESULTS_ROOT / "reward_study" / "curves"
FIGURES_DIR = RESULTS_ROOT / "figures"
SUMMARY_PATH = RESULTS_ROOT / "reward_study" / "summary.csv"

REWARDS = ("in_range", "risk", "asymmetric")
REWARD_LABELS = {
    "in_range": "In-range",
    "risk": "Risk",
    "asymmetric": "Asymmetric",
}
REWARD_COLORS = {
    "in_range": "#1f77b4",
    "risk": "#2ca02c",
    "asymmetric": "#d62728",
}
PATIENTS = tuple(f"adult#{index:03d}" for index in range(1, 11))
EVAL_SEEDS = tuple(range(1001, 1021))
HORIZON = 480
SAMPLE_TIME_MIN = 3.0


def load_summary() -> pd.DataFrame:
    return pd.read_csv(SUMMARY_PATH)


def reward_runs(summary: pd.DataFrame) -> dict[tuple[str, int], str]:
    seed_rows = summary.loc[summary["statistic"] == "seed"]
    return {
        (str(row.reward), int(row.run_seed)): str(row.method)
        for row in seed_rows.itertuples(index=False)
    }


def save_figure(figure: plt.Figure, filename: str) -> Path:
    output_path = FIGURES_DIR / filename
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    return output_path


def make_training_curves(
    runs: dict[tuple[str, int], str],
) -> Path:
    metrics = (
        ("time_in_range_pct", "Time in range (%)"),
        ("below_70_pct", "Time below 70 mg/dL (%)"),
        ("policy_action_std", "Policy action standard deviation"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharex=True)

    for reward in REWARDS:
        run_curves = []
        for seed in range(3):
            curve = pd.read_csv(CURVES_DIR / f"{runs[(reward, seed)]}.csv")
            curve = curve.sort_values("timestep")
            for metric, _ in metrics:
                curve[f"{metric}_smooth"] = (
                    curve[metric]
                    .rolling(window=5, center=True, min_periods=1)
                    .mean()
                )
            run_curves.append(curve)

        grid_end = min(int(curve["timestep"].max()) for curve in run_curves)
        grid = np.arange(4_800, grid_end + 1, 4_800)
        for axis, (metric, ylabel) in zip(axes, metrics):
            aligned = np.vstack(
                [
                    np.interp(
                        grid,
                        curve["timestep"],
                        curve[f"{metric}_smooth"],
                    )
                    for curve in run_curves
                ]
            )
            axis.plot(
                grid,
                aligned.mean(axis=0),
                color=REWARD_COLORS[reward],
                linewidth=2,
                label=REWARD_LABELS[reward],
            )
            axis.fill_between(
                grid,
                aligned.min(axis=0),
                aligned.max(axis=0),
                color=REWARD_COLORS[reward],
                alpha=0.16,
            )
            axis.set_xlabel("Training timesteps")
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.2)

    axes[0].legend()
    figure.suptitle(
        "Preliminary PPO reward-study training curves",
        fontweight="bold",
    )
    figure.text(
        0.5,
        0.01,
        "Preliminary · centered rolling mean over 5 logged points per run; "
        "line = 3-seed mean, band = seed min–max after interpolation to a "
        "shared 4,800-step grid\n"
        "Training episodes with exploration noise (stochastic policy); "
        "held-out evaluation uses the deterministic policy and scores differ.",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.09, 1, 1))
    return save_figure(
        figure,
        "reward_training_curves_preliminary.png",
    )


def safety_tradeoff_rows(summary: pd.DataFrame) -> list[dict[str, object]]:
    rows = []
    for reward in REWARDS:
        for seed in range(3):
            row = summary.loc[
                (summary["reward"] == reward)
                & (summary["statistic"] == "seed")
                & (summary["run_seed"] == seed)
            ].iloc[0]
            rows.append(
                {
                    "method": reward,
                    "kind": "seed",
                    "seed": seed,
                    "time_in_range_pct": float(row["time_in_range_pct"]),
                    "below_70_pct": float(row["below_70_pct"]),
                }
            )
        mean_row = summary.loc[
            (summary["reward"] == reward)
            & (summary["statistic"] == "mean")
        ].iloc[0]
        rows.append(
            {
                "method": reward,
                "kind": "mean",
                "seed": None,
                "time_in_range_pct": float(mean_row["time_in_range_pct"]),
                "below_70_pct": float(mean_row["below_70_pct"]),
            }
        )

    for method in ("basal_bolus", "pid"):
        row = summary.loc[summary["method"] == method].iloc[0]
        rows.append(
            {
                "method": method,
                "kind": "reference",
                "seed": None,
                "time_in_range_pct": float(row["time_in_range_pct"]),
                "below_70_pct": float(row["below_70_pct"]),
            }
        )
    return rows


def make_safety_tradeoff(rows: list[dict[str, object]]) -> Path:
    figure, axis = plt.subplots(figsize=(8.5, 6.5))
    for reward in REWARDS:
        seed_rows = [
            row
            for row in rows
            if row["method"] == reward and row["kind"] == "seed"
        ]
        mean_row = next(
            row
            for row in rows
            if row["method"] == reward and row["kind"] == "mean"
        )
        axis.scatter(
            [row["below_70_pct"] for row in seed_rows],
            [row["time_in_range_pct"] for row in seed_rows],
            color=REWARD_COLORS[reward],
            s=38,
            alpha=0.65,
        )
        for row in seed_rows:
            axis.annotate(
                f"s{row['seed']}",
                (row["below_70_pct"], row["time_in_range_pct"]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=7,
                color=REWARD_COLORS[reward],
            )
        axis.scatter(
            mean_row["below_70_pct"],
            mean_row["time_in_range_pct"],
            color=REWARD_COLORS[reward],
            marker="X",
            s=150,
            edgecolor="black",
            linewidth=0.7,
            label=f"{REWARD_LABELS[reward]} mean",
        )

    reference_styles = {
        "basal_bolus": ("Basal-bolus", "D"),
        "pid": ("PID", "P"),
    }
    for method, (label, marker) in reference_styles.items():
        row = next(item for item in rows if item["method"] == method)
        axis.scatter(
            row["below_70_pct"],
            row["time_in_range_pct"],
            color="#333333",
            marker=marker,
            s=105,
            label=label,
        )

    axis.axvline(4, color="#555555", linestyle="--", label="4% below-70 target")
    axis.axhline(70, color="#888888", linestyle="--", label="70% TIR target")
    axis.set_xlabel("Time below 70 mg/dL (%)")
    axis.set_ylabel("Time in range 70–180 mg/dL (%)")
    axis.set_title(
        "Preliminary adult safety–performance tradeoff",
        fontweight="bold",
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    return save_figure(figure, "safety_tradeoff_preliminary.png")


@lru_cache(maxsize=None)
def trace_metrics(
    method: str,
    patient: str,
    seed: int,
) -> tuple[float, float]:
    path = RESULTS_ROOT / method / "adult" / f"{patient}_seed{seed}.csv"
    trace = pd.read_csv(path)
    trace = trace.loc[(trace["step"] >= 1) & (trace["step"] <= HORIZON)]
    bg = trace["bg"].to_numpy(dtype=float)
    if len(bg) < HORIZON:
        if bg[-1] < 10:
            padding = np.full(HORIZON - len(bg), 9.0)
        elif bg[-1] > 600:
            padding = np.full(HORIZON - len(bg), 601.0)
        else:
            raise RuntimeError(f"Short trace has no termination direction: {path}")
        bg = np.concatenate([bg, padding])
    return (
        100.0 * float(np.mean((bg >= 70) & (bg <= 180))),
        100.0 * float(np.mean(bg < 70)),
    )


def paired_comparisons(
    runs: dict[tuple[str, int], str],
) -> list[dict[str, float | str]]:
    comparisons = []
    critical_value = float(t.ppf(0.975, df=9))
    for reward in REWARDS:
        differences = {"time_in_range_pct": [], "below_70_pct": []}
        for patient in PATIENTS:
            pid_values = np.asarray(
                [trace_metrics("pid", patient, seed) for seed in EVAL_SEEDS]
            )
            ppo_values = np.asarray(
                [
                    trace_metrics(runs[(reward, run_seed)], patient, seed)
                    for run_seed in range(3)
                    for seed in EVAL_SEEDS
                ]
            )
            differences["time_in_range_pct"].append(
                float(ppo_values[:, 0].mean() - pid_values[:, 0].mean())
            )
            differences["below_70_pct"].append(
                float(ppo_values[:, 1].mean() - pid_values[:, 1].mean())
            )

        for metric, values in differences.items():
            values_array = np.asarray(values)
            mean = float(values_array.mean())
            half_width = (
                critical_value
                * float(values_array.std(ddof=1))
                / np.sqrt(len(values_array))
            )
            comparisons.append(
                {
                    "reward": reward,
                    "metric": metric,
                    "mean": mean,
                    "lower": mean - half_width,
                    "upper": mean + half_width,
                }
            )
    return comparisons


def make_paired_figure(
    comparisons: list[dict[str, float | str]],
) -> Path:
    figure, axis = plt.subplots(figsize=(9, 5.5))
    x_positions = np.arange(len(REWARDS))
    metric_styles = {
        "time_in_range_pct": ("TIR", -0.13, "o", "#1f77b4"),
        "below_70_pct": ("Below 70", 0.13, "s", "#d62728"),
    }
    for metric, (label, offset, marker, color) in metric_styles.items():
        rows = [
            next(
                row
                for row in comparisons
                if row["reward"] == reward and row["metric"] == metric
            )
            for reward in REWARDS
        ]
        means = np.asarray([float(row["mean"]) for row in rows])
        lower_errors = np.asarray(
            [float(row["mean"]) - float(row["lower"]) for row in rows]
        )
        upper_errors = np.asarray(
            [float(row["upper"]) - float(row["mean"]) for row in rows]
        )
        axis.errorbar(
            x_positions + offset,
            means,
            yerr=np.vstack([lower_errors, upper_errors]),
            fmt=marker,
            color=color,
            capsize=5,
            markersize=7,
            linewidth=1.5,
            label=label,
        )

    axis.axhline(0, color="#444444", linestyle="--", linewidth=1.2)
    axis.set_xticks(
        x_positions,
        [REWARD_LABELS[reward] for reward in REWARDS],
    )
    axis.set_ylabel("PPO − PID difference (percentage points)")
    axis.set_title(
        "Preliminary paired adult comparison versus PID",
        fontweight="bold",
    )
    axis.grid(axis="y", alpha=0.2)
    axis.legend()
    figure.text(
        0.5,
        0.01,
        "Preliminary · 95% CI across patient-level paired differences "
        "(n = 10, t distribution, df = 9)",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    return save_figure(figure, "paired_pid_differences_preliminary.png")


def load_plot_trace(method: str) -> pd.DataFrame:
    path = RESULTS_ROOT / method / "adult" / "adult#001_seed1001.csv"
    trace = pd.read_csv(path)
    trace["elapsed_hours"] = trace["step"] * SAMPLE_TIME_MIN / 60.0
    return trace


def make_trace_comparison(
    summary: pd.DataFrame,
    runs: dict[tuple[str, int], str],
) -> tuple[Path, str]:
    risk_rows = summary.loc[
        (summary["reward"] == "risk")
        & (summary["statistic"] == "seed")
    ]
    best_row = risk_rows.loc[risk_rows["time_in_range_pct"].idxmax()]
    best_seed = int(best_row["run_seed"])
    best_method = runs[("risk", best_seed)]
    methods = {
        "basal_bolus": ("Basal-bolus", "#1f77b4"),
        "pid": ("PID", "#ff7f0e"),
        best_method: (f"PPO risk (seed {best_seed})", "#2ca02c"),
    }
    traces = {method: load_plot_trace(method) for method in methods}

    figure, (bg_axis, insulin_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
    )
    bg_axis.axhspan(70, 180, color="#2ca02c", alpha=0.12, label="70–180 mg/dL")
    for method, (label, color) in methods.items():
        trace = traces[method]
        bg_axis.plot(
            trace["elapsed_hours"],
            trace["bg"],
            color=color,
            linewidth=1.4,
            label=label,
        )
        insulin_axis.plot(
            trace["elapsed_hours"],
            trace["insulin"],
            color=color,
            linewidth=1.15,
            label=label,
        )

    meal_trace = traces["basal_bolus"]
    meal_active = meal_trace["meal"] > 0
    meal_onsets = meal_trace.loc[
        meal_active & ~meal_active.shift(fill_value=False),
        "elapsed_hours",
    ]
    for index, meal_hour in enumerate(meal_onsets):
        for axis in (bg_axis, insulin_axis):
            axis.axvline(
                meal_hour,
                color="#555555",
                linestyle=":",
                alpha=0.6,
                label="Meal onset" if index == 0 and axis is bg_axis else None,
            )

    bg_axis.set_ylabel("True BG (mg/dL)")
    bg_axis.grid(alpha=0.2)
    bg_axis.legend(loc="upper left", ncol=2)
    insulin_axis.set_xlabel("Elapsed episode time (hours)")
    insulin_axis.set_ylabel("Insulin delivered (U/min)")
    insulin_axis.set_xlim(0, 24)
    insulin_axis.grid(alpha=0.2)
    insulin_axis.legend(loc="upper right")
    figure.suptitle(
        "Preliminary adult#001 trace comparison: eval seed 1001",
        fontweight="bold",
    )
    figure.tight_layout()
    return (
        save_figure(
            figure,
            "adult001_seed1001_reward_trace_preliminary.png",
        ),
        best_method,
    )


def print_safety_numbers(rows: list[dict[str, object]]) -> None:
    print("FIGURE 2 EXACT NUMBERS")
    print("method,kind,seed,time_in_range_pct,below_70_pct")
    for row in rows:
        seed = "" if row["seed"] is None else row["seed"]
        print(
            f"{row['method']},{row['kind']},{seed},"
            f"{float(row['time_in_range_pct']):.12f},"
            f"{float(row['below_70_pct']):.12f}"
        )


def print_paired_numbers(
    comparisons: list[dict[str, float | str]],
) -> None:
    print("FIGURE 3 EXACT NUMBERS")
    print("reward,metric,mean_difference_pct,lower_95_pct,upper_95_pct")
    for row in comparisons:
        print(
            f"{row['reward']},{row['metric']},"
            f"{float(row['mean']):.12f},"
            f"{float(row['lower']):.12f},"
            f"{float(row['upper']):.12f}"
        )


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    summary = load_summary()
    runs = reward_runs(summary)

    training_path = make_training_curves(runs)
    safety_rows = safety_tradeoff_rows(summary)
    safety_path = make_safety_tradeoff(safety_rows)
    comparisons = paired_comparisons(runs)
    paired_path = make_paired_figure(comparisons)
    trace_path, best_risk_method = make_trace_comparison(summary, runs)

    print("TRAINING CURVE CAPTION")
    print(
        "Centered rolling mean over 5 logged points per run; curves are "
        "linearly interpolated to a shared 4,800-step grid before computing "
        "the 3-seed mean and min-max band. Training episodes use exploration "
        "noise (stochastic policy); held-out evaluation uses the deterministic "
        "policy and scores differ."
    )
    print_safety_numbers(safety_rows)
    print_paired_numbers(comparisons)
    print(f"BEST PPO-RISK TRACE METHOD: {best_risk_method}")
    print("OUTPUT FILES")
    for path in (training_path, safety_path, paired_path, trace_path):
        print(path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
