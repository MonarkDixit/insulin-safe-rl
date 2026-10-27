"""Report figures, regenerated from results/ (handoff Section 8, Step 3).

    python -m eval.plots --methods basal_bolus pid
    python -m eval.plots --methods basal_bolus pid ppo_in_range --reference pid --traces adult#001:1001 child#008:1002

Requires each method to be scored first (``python -m eval.harness score``),
which writes results/<method>/day_metrics.csv. Figures go to results/figures/.

Figures:
  cohort_bars.png             TIR and time below 70 per method and cohort, patient-level 95% CIs, target lines
  trace_<patient>_seed<s>.png full-day true BG (70-180 band), insulin, meals; x axis = elapsed hours
  paired_<metric>_vs_<ref>.png per-patient difference from a reference method, with mean and 95% CI
  tradeoff.png                TIR vs time below 70 (one point per method and cohort), with budget lines
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.config import load_config  # noqa: E402
from eval.harness import COHORTS, DEFAULT_RESULTS, load_day_metrics  # noqa: E402
from eval.metrics import read_trace  # noqa: E402
from eval.stats import cohort_summary, paired_comparison  # noqa: E402

# Fixed categorical order; a method keeps its color across every figure.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#7f5fd6", "#8a6a3a"]
KNOWN_ORDER = ["basal_bolus", "pid", "capped_basal_bolus", "bc_pid", "td3bc_pid", "bc_capped_basal_bolus", "td3bc_capped_basal_bolus"]
LABELS = {
    "basal_bolus": "Basal-bolus (meal-announced)",
    "pid": "PID",
    "capped_basal_bolus": "Capped basal-bolus",
    "bc_pid": "BC (PID data)",
    "td3bc_pid": "TD3+BC (PID data)",
    "bc_capped_basal_bolus": "BC (capped BB data)",
    "td3bc_capped_basal_bolus": "TD3+BC (capped BB data)",
}
INK = "#2b2b2b"
MUTED = "#6b6b6b"
GRID = "#e4e4e4"
RANGE_BAND = "#1baf7a"
CI_NOTE = "95% CI across patient means (n = 10 per cohort), lower bounds truncated at 0"


def method_colors(methods: list[str]) -> dict[str, str]:
    """Baselines keep fixed slots; other methods take the next slots in sorted order."""
    colors = {m: PALETTE[i] for i, m in enumerate(KNOWN_ORDER)}
    others = sorted(m for m in methods if m not in KNOWN_ORDER)
    for i, m in enumerate(others):
        colors[m] = PALETTE[(len(KNOWN_ORDER) + i) % len(PALETTE)]
    return {m: colors[m] for m in methods}


def label(method: str) -> str:
    return LABELS.get(method, method)


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def cohort_bars(days: pd.DataFrame, methods: list[str], out: Path, title_suffix: str = "(preliminary)") -> Path:
    ci = cohort_summary(days, ["tir", "below_70"]).set_index(["method", "cohort", "metric"])
    colors = method_colors(methods)
    cohorts = [c for c in COHORTS if c in set(days["cohort"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    width = 0.8 / len(methods)
    x = np.arange(len(cohorts))
    for ax, metric, target, title, better in (
        (axes[0], "tir", 70.0, "Time in range 70–180 mg/dL", "higher is better"),
        (axes[1], "below_70", 4.0, "Time below 70 mg/dL", "lower is better"),
    ):
        for i, m in enumerate(methods):
            means, lo, hi = [], [], []
            for c in cohorts:
                if (m, c, metric) in ci.index:
                    r = ci.loc[(m, c, metric)]
                    means.append(r["mean"])
                    lo.append(r["mean"] - r["lower_display"])
                    hi.append(r["upper"] - r["mean"])
                else:
                    means.append(np.nan)
                    lo.append(0)
                    hi.append(0)
            pos = x + (i - (len(methods) - 1) / 2) * width
            ax.bar(pos, means, width * 0.92, color=colors[m], label=label(m), zorder=2)
            ax.errorbar(pos, means, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=3)
        ax.axhline(target, color=INK, linestyle="--", linewidth=1.1, zorder=4)
        ax.text(len(cohorts) - 0.5, target, f" target {'>' if metric == 'tir' else '<'}{target:g}%", va="bottom",
                ha="right", fontsize=8.5, color=INK)
        ax.set_xticks(x, [c.title() for c in cohorts])
        ax.set_ylabel("% of day", color=INK)
        ax.set_title(f"{title}\n({better})", fontsize=11, color=INK)
        _style(ax)
    axes[0].set_ylim(0, 105)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle(f"Clinical outcomes by cohort {title_suffix}", fontweight="bold", color=INK)
    fig.text(0.5, 0.005, f"{CI_NOTE}; 20 held-out eval days per patient.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    path = out / "cohort_bars.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def trace_figure(methods: list[str], patient: str, seed: int, out: Path, results_root: Path, config: dict) -> Path:
    cohort = patient.split("#")[0]
    colors = method_colors(methods)
    dt = float(config["sample_time_min"]) / 60.0
    fig, (ax_bg, ax_ins) = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    ax_bg.axhspan(70, 180, color=RANGE_BAND, alpha=0.13, label="Target range 70–180", zorder=0)
    meals = None
    for m in methods:
        path = results_root / m / cohort / f"{patient}_seed{seed}.csv"
        if not path.exists():
            continue
        tr = read_trace(path, config)
        hours = tr["step"] * dt  # elapsed hours, not time of day (avoids the midnight wrap)
        ax_bg.plot(hours, tr["bg"], color=colors[m], linewidth=1.8, label=label(m), zorder=2)
        ax_ins.plot(hours, tr["insulin"], color=colors[m], linewidth=1.4, label=label(m), zorder=2)
        if len(tr) < int(config["steps_per_episode"]):
            ax_bg.plot(hours.iloc[-1], tr["bg"].iloc[-1], marker="X", markersize=9, color=colors[m], zorder=3,
                       linestyle="", label=f"{label(m)}: early termination (BG < 10)")
        if meals is None:
            meals = tr.loc[tr["meal"] > 0, ["step", "meal"]]
    if meals is not None and len(meals):
        # one marker per meal start (meal runs over consecutive steps)
        starts = meals[meals["step"].diff().fillna(99) > 1]
        for k, s in enumerate(starts["step"]):
            ax_bg.axvline(s * dt, color=MUTED, linestyle=":", linewidth=1, label="Meal start" if k == 0 else None)
    ax_bg.set_ylabel("True BG (mg/dL)", color=INK)
    ax_bg.set_xlim(0, 24)
    ax_bg.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax_ins.set_ylabel("Insulin (U/min)", color=INK)
    ax_ins.set_xlabel("Elapsed time in episode (hours)", color=INK)
    ax_ins.set_yscale("symlog", linthresh=0.05)
    ax_ins.set_ylim(bottom=0)
    ax_ins.text(0.005, 0.97, "symlog scale (meal boluses are ~100x basal)", transform=ax_ins.transAxes,
                fontsize=8, color=MUTED, va="top")
    for a in (ax_bg, ax_ins):
        _style(a)
        a.set_xticks(range(0, 25, 3))
    fig.suptitle(f"Full-day trace: {patient}, eval seed {seed} (preliminary)", fontweight="bold", color=INK)
    fig.tight_layout()
    path = out / f"trace_{patient.replace('#', '')}_seed{seed}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def paired_figure(days: pd.DataFrame, method: str, reference: str, metric: str, out: Path) -> Path:
    cohorts = [c for c in COHORTS if c in set(days["cohort"])]
    color = method_colors([method, reference])[method]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ticks = []
    for i, c in enumerate(cohorts):
        s, t = paired_comparison(days, method, reference, metric, c)
        jitter = np.linspace(-0.15, 0.15, len(t))
        ax.scatter(i + jitter, t["diff"], s=28, color=color, alpha=0.75, edgecolor="white", linewidth=0.8, zorder=2)
        ax.errorbar(i + 0.32, s["mean_diff"], yerr=[[s["mean_diff"] - s["lower"]], [s["upper"] - s["mean_diff"]]],
                    fmt="D", color=INK, markersize=6, capsize=4, zorder=3)
        ax.annotate(f"{s['mean_diff']:+.1f}\n[{s['lower']:+.1f}, {s['upper']:+.1f}]", (i + 0.38, s["mean_diff"]),
                    fontsize=8, color=INK, va="center")
        ticks.append(c.title())
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_xticks(range(len(cohorts)), ticks)
    ax.set_xlim(-0.5, len(cohorts) - 0.2)
    names = {"tir": "time in range", "below_70": "time below 70"}
    ax.set_ylabel(f"{label(method)} − {label(reference)}\n{names.get(metric, metric)} (percentage points)", color=INK)
    ax.set_title(f"Paired per-patient difference in {names.get(metric, metric)} (preliminary)", color=INK, fontsize=11)
    _style(ax)
    fig.text(0.5, -0.02, "Dots: one patient (mean of 20 shared eval days). Diamond: mean with paired 95% CI (n = 10).",
             ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    path = out / f"paired_{metric}_{method}_vs_{reference}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def tradeoff_figure(days: pd.DataFrame, methods: list[str], out: Path, budgets=(12, 19), horizon: int = 480) -> Path:
    ci = cohort_summary(days, ["tir", "below_70"]).set_index(["method", "cohort", "metric"])
    colors = method_colors(methods)
    markers = {"adult": "o", "adolescent": "s", "child": "^"}
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for d, ls in zip(budgets, ("--", ":")):
        pct = 100 * d / horizon
        ax.axvline(pct, color=MUTED, linestyle=ls, linewidth=1)
        ax.text(pct, 101, f" d = {d} ({pct:.1f}%)", fontsize=8, color=MUTED, rotation=90, va="top")
    for m in methods:
        for c in COHORTS:
            if (m, c, "tir") not in ci.index:
                continue
            ax.scatter(ci.loc[(m, c, "below_70"), "mean"], ci.loc[(m, c, "tir"), "mean"], s=70, marker=markers[c],
                       color=colors[m], edgecolor="white", linewidth=1.5, zorder=3)
    handles = [plt.Line2D([], [], color=colors[m], marker="o", linestyle="", label=label(m)) for m in methods]
    handles += [plt.Line2D([], [], color=MUTED, marker=mk, linestyle="", label=c.title()) for c, mk in markers.items()]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="lower left")
    ax.set_xlabel("Time below 70 mg/dL (%)  (lower is safer)", color=INK)
    ax.set_ylabel("Time in range (%)", color=INK)
    ax.set_title("Safety–performance tradeoff (cohort means, preliminary)", color=INK, fontsize=11)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    path = out / "tradeoff.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=["basal_bolus", "pid"])
    p.add_argument("--reference", default="pid", help="Reference method for paired-difference plots")
    p.add_argument("--traces", nargs="*", default=["adult#001:1001", "child#008:1002"], help="patient:seed pairs")
    p.add_argument("--trace-methods", nargs="+", help="Methods drawn in trace figures (default: --methods)")
    p.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    args = p.parse_args(argv)

    config = load_config()
    out = args.results_root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    days = load_day_metrics(args.methods, args.results_root)
    paths = [cohort_bars(days, args.methods, out)]
    for item in args.traces:
        patient, seed = item.rsplit(":", 1)
        paths.append(trace_figure(args.trace_methods or args.methods, patient, int(seed), out, args.results_root, config))
    for m in args.methods:
        if m != args.reference and args.reference in args.methods:
            for metric in ("tir", "below_70"):
                paths.append(paired_figure(days, m, args.reference, metric, out))
    paths.append(tradeoff_figure(days, args.methods, out))
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
