"""Q2 (constraint vs penalty) tables and figures, built only from report_assets/methods/.

    .\\.venv\\Scripts\\python.exe scripts\\make_q2_figures.py
    .\\.venv\\Scripts\\python.exe scripts\\make_q2_figures.py --allow-missing   (draft with partial assets)

Writes:
    report_assets/tables/q2_adults.csv          adult outcomes per Q2 setting and baseline
    report_assets/tables/q2_paired.csv          paired per-patient differences (TIR, below 70, below 54)
    report_assets/figures/abhay/q2_tradeoff.png adults: TIR vs time below 70, budget lines at d = 12 and 19
    report_assets/figures/abhay/q2_cohorts.png  TIR and below 70 by cohort for in-range, fixed penalty 2, Lagrangian 12, PID

Conventions (CLAUDE.md): metrics over steps 1 to 480 with directional crash padding (already applied in
day_metrics.csv); 95% CIs across the 10 patient means of a cohort (t distribution), lower bounds truncated
at 0. Multi-seed settings average each patient over training seeds first, then take the CI across patients.
"""

from __future__ import annotations

import argparse
import re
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
from eval.harness import COHORTS, load_day_metrics  # noqa: E402
from eval.plots import CI_NOTE, GRID, INK, MUTED, _style  # noqa: E402
from eval.stats import cohort_summary, paired_comparison  # noqa: E402

DEFAULT_ROOT = PROJECT_ROOT / "report_assets" / "methods"
DEFAULT_TABLES = PROJECT_ROOT / "report_assets" / "tables"
DEFAULT_FIGURES = PROJECT_ROOT / "report_assets" / "figures" / "abhay"

# setting -> (label, method folders under report_assets/methods, color, marker)
SETTINGS: dict[str, tuple[str, list[str], str, str]] = {
    "ppo_in_range": ("PPO in-range (no constraint)", [f"ppo_in_range_s{s}" for s in range(3)], "#7f5fd6", "o"),
    "ppo_fp2": ("Fixed penalty, lambda 2", [f"ppo_fp2_s{s}" for s in range(3)], "#eda100", "s"),
    "ppo_lag12": ("Lagrangian, d = 12", [f"ppo_lag12_s{s}" for s in range(3)], "#1baf7a", "^"),
    "ppo_fp05_s0": ("Fixed penalty, lambda 0.5", ["ppo_fp05_s0"], "#f2c75c", "s"),
    "ppo_fp10_s0": ("Fixed penalty, lambda 10", ["ppo_fp10_s0"], "#9a6800", "s"),
    "ppo_lag19_s0": ("Lagrangian, d = 19", ["ppo_lag19_s0"], "#0c6b49", "^"),
    "pid": ("PID", ["pid"], "#eb6834", "P"),
    "basal_bolus": ("Basal-bolus (meal-announced)", ["basal_bolus"], "#2a78d6", "D"),
}
BASELINES = ("pid", "basal_bolus")
COHORT_METHODS = ("ppo_in_range", "ppo_fp2", "ppo_lag12", "pid")
PAIRS = (
    ("ppo_lag12", "ppo_in_range"),
    ("ppo_fp2", "ppo_in_range"),
    ("ppo_lag12", "ppo_fp2"),
    ("ppo_lag12", "pid"),
    ("ppo_fp2", "pid"),
    ("ppo_in_range", "pid"),
)
TABLE_METRICS = ("tir", "below_70", "below_54", "above_180", "above_250")
PAIRED_METRICS = ("tir", "below_70", "below_54")
BUDGETS = (12, 19)
SEED_PATTERN = re.compile(r"_s(\d+)$")
# Runs whose Lagrange multiplier overshot and collapsed into under-dosing (see docs/ABHAY_Q2_RESULTS.md);
# they stay in every average and are only highlighted in the tradeoff figure.
COLLAPSED_RUNS = {("ppo_lag12", 1)}
COLLAPSED_COLOR = "#b3261e"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Method folders (default report_assets/methods)")
    parser.add_argument("--tables-dir", type=Path, default=DEFAULT_TABLES)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--allow-missing", action="store_true", help="Skip missing method folders (drafts only)")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------


def load_days(root: Path, allow_missing: bool) -> tuple[pd.DataFrame, list[str]]:
    config = load_config()
    eval_seeds = sorted(int(s) for s in config["eval_seeds"])
    cohort_patients = {
        cohort: sorted(p for p in config["patients"]["train"] + config["patients"]["test"] if p.startswith(cohort + "#"))
        for cohort in COHORTS
    }
    frames, missing = [], []
    for setting, (_, folders, _, _) in SETTINGS.items():
        for folder in folders:
            if not (root / folder / "day_metrics.csv").is_file():
                missing.append(folder)
                continue
            days = load_day_metrics([folder], root)
            if set(days["method"]) != {folder}:
                raise ValueError(f"{folder}/day_metrics.csv has method column {sorted(set(days['method']))}")
            for cohort, group in days.groupby("cohort"):
                expected = {(p, s) for p in cohort_patients[cohort] for s in eval_seeds}
                found = list(zip(group["patient"], group["seed"].astype(int)))
                if len(found) != len(set(found)) or set(found) != expected:
                    raise ValueError(f"{folder}/{cohort}: expected 10 patients x 20 eval seeds, got {len(found)} days")
            match = SEED_PATTERN.search(folder)
            days = days.assign(
                source=folder,
                setting=setting,
                train_seed=int(match.group(1)) if match and setting not in BASELINES else -1,
            )
            frames.append(days)
    if missing and not allow_missing:
        raise SystemExit(f"Missing method folders under {root}: {missing}\nRerun with --allow-missing for a draft.")
    if not frames:
        raise SystemExit(f"No Q2 method folders found under {root}")
    return pd.concat(frames, ignore_index=True), missing


def setting_days(days: pd.DataFrame, setting: str, seeds: set[int] | None = None) -> pd.DataFrame:
    """Days of one setting, with method renamed to the setting so eval.stats pools its seeds."""
    selected = days[days["setting"] == setting]
    if seeds is not None:
        selected = selected[selected["train_seed"].isin(seeds)]
    return selected.assign(method=setting)


def seeds_of(days: pd.DataFrame, setting: str) -> list[int]:
    return sorted(int(s) for s in days.loc[days["setting"] == setting, "train_seed"].unique() if s >= 0)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def adult_table(days: pd.DataFrame) -> pd.DataFrame:
    rows = []
    adults = days[days["cohort"] == "adult"]
    for setting, (label, _, _, _) in SETTINGS.items():
        group = setting_days(adults, setting)
        if group.empty:
            continue
        seeds = seeds_of(adults, setting)
        ci = cohort_summary(group, TABLE_METRICS).set_index("metric")
        row: dict[str, object] = {
            "setting": setting,
            "label": label,
            "train_seeds": " ".join(map(str, seeds)) if seeds else "",
            "n_seeds": len(seeds) if seeds else "",
            "n_patients": int(ci.loc["tir", "n_patients"]),
            "n_days": len(group),
        }
        for metric in TABLE_METRICS:
            row[f"{metric}_mean"] = ci.loc[metric, "mean"]
            row[f"{metric}_ci95_low"] = ci.loc[metric, "lower_display"]
            row[f"{metric}_ci95_high"] = ci.loc[metric, "upper"]
        row["early_terminations"] = int(group["terminated_early"].sum())
        row["early_low"] = int((group["termination_direction"] == "low").sum())
        row["early_high"] = int((group["termination_direction"] == "high").sum())
        row["mean_daily_cost"] = float(group["total_cost"].mean())
        for d in BUDGETS:
            row[f"satisfied_d{d}_pct"] = 100.0 * float(group[f"satisfied_d{d}"].mean())
        if len(seeds) > 1:
            per_seed = group.groupby("train_seed")[["tir", "below_70"]].mean()
            for metric in ("tir", "below_70"):
                row[f"{metric}_seed_min"] = float(per_seed[metric].min())
                row[f"{metric}_seed_max"] = float(per_seed[metric].max())
        rows.append(row)
    return pd.DataFrame(rows)


def paired_table(days: pd.DataFrame) -> pd.DataFrame:
    """Paired per-patient differences a - b.

    Both seeded: restrict both sides to their common training seeds. Each patient's difference is then
    the mean over matched (train seed, eval seed) days of a - b, which equals the difference of the
    seed-averaged patient means that paired_comparison computes. Per-seed rows (s0 vs s0, ...) follow.
    Against a baseline: the seeded side is averaged over its seeds for each eval day.
    """
    rows = []
    for a, b in PAIRS:
        seeds_a, seeds_b = seeds_of(days, a), seeds_of(days, b)
        if days[days["setting"] == a].empty or days[days["setting"] == b].empty:
            continue
        if seeds_a and seeds_b:
            common = sorted(set(seeds_a) & set(seeds_b))
            if not common:
                continue
            variants = [(common, "seed-matched")] + ([([s], "single seed") for s in common] if len(common) > 1 else [])
        else:
            variants = [(None, "seeds averaged" if (seeds_a or seeds_b) else "")]
        for seeds, note in variants:
            seed_set = set(seeds) if seeds is not None else None
            frame = pd.concat([
                setting_days(days, a, seed_set if seeds_a else None),
                setting_days(days, b, seed_set if seeds_b else None),
            ])
            used = seeds if seeds is not None else (seeds_a or seeds_b)
            cohorts = [c for c in COHORTS if {a, b} <= set(frame.loc[frame["cohort"] == c, "method"])]
            for cohort in cohorts:
                for metric in PAIRED_METRICS:
                    summary, _ = paired_comparison(frame, a, b, metric, cohort)
                    summary["train_seeds"] = " ".join(map(str, used))
                    summary["pairing"] = note
                    rows.append(summary)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def tradeoff_figure(days: pd.DataFrame, out: Path) -> Path:
    adults = days[days["cohort"] == "adult"]
    fig, ax = plt.subplots(figsize=(9.6, 5.8))
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    for d in BUDGETS:
        x = 100.0 * d / 480
        ax.axvline(x, color=MUTED, linestyle="--", linewidth=1.1, zorder=1)
    collapsed: list[tuple[float, float, str]] = []
    for setting, (label, _, color, marker) in SETTINGS.items():
        group = adults[adults["setting"] == setting]
        if group.empty:
            continue
        seeds = seeds_of(adults, setting)
        per_seed = group.groupby("train_seed")[["tir", "below_70"]].mean()
        if len(seeds) > 1:
            ax.scatter(per_seed["below_70"], per_seed["tir"], s=46, facecolor="none", edgecolor=color,
                       marker=marker, linewidth=1.3, alpha=0.85, zorder=2, clip_on=False)
        for seed in seeds:
            if (setting, seed) not in COLLAPSED_RUNS:
                continue
            x, y = per_seed.loc[seed, "below_70"], per_seed.loc[seed, "tir"]
            above_180 = group.loc[group["train_seed"] == seed, "above_180"].mean()
            ax.scatter(x, y, s=320, facecolor="none", edgecolor=COLLAPSED_COLOR, linewidth=1.6, zorder=4,
                       clip_on=False)
            collapsed.append((x, y, f"{label}, seed {seed}:\ncollapsed run (multiplier overshoot,\n"
                                    f"under-dosing; {above_180:.1f}% of day above 180)"))
        mean = per_seed.mean()
        if setting in BASELINES:
            legend_label = label
        else:
            legend_label = f"{label} ({len(seeds)} seed{'s' if len(seeds) != 1 else ''})"
        ax.scatter(mean["below_70"], mean["tir"], s=130, color=color, marker=marker, edgecolor=INK,
                   linewidth=0.8, zorder=3, label=legend_label, clip_on=False)
    ymin, ymax = ax.get_ylim()
    label_y = ymin + 0.25 * (ymax - ymin)  # empty band in this figure: below the PPO settings, above fp10
    for d in BUDGETS:
        ax.annotate(f"d = {d}\n({100.0 * d / 480:.2f}%)", xy=(100.0 * d / 480, label_y), xytext=(4, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=8.5, color=MUTED)
    for x, y, text in collapsed:
        ax.annotate(text, xy=(x, y), xytext=(4.3, ymin + 0.06 * (ymax - ymin)), textcoords="data", va="bottom",
                    ha="left", fontsize=8.5, color=COLLAPSED_COLOR,
                    arrowprops={"arrowstyle": "-", "color": COLLAPSED_COLOR, "linewidth": 1, "shrinkB": 9})
    ax.set_xlim(left=0)
    ax.set_xlabel("Time below 70 mg/dL (% of day, lower is safer)", color=INK)
    ax.set_ylabel("Time in range 70 to 180 mg/dL (%)", color=INK)
    ax.set_title("Q2 adults: time in range vs time below 70 (preliminary)", fontweight="bold", color=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    fig.text(
        0.01, 0.01,
        "Filled markers: mean over training seeds; hollow markers: individual seeds. Each point averages "
        "10 training adults x 20 held-out eval days.\nDashed lines: daily cost budgets d = 12 and 19 steps "
        "below 70 (2.5% and 3.96% of the day).",
        fontsize=8, color=MUTED, ha="left", va="bottom",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def cohort_figure(days: pd.DataFrame, out: Path) -> Path:
    methods = [m for m in COHORT_METHODS if not days[days["setting"] == m].empty]
    frame = pd.concat([setting_days(days, m) for m in methods])
    ci = cohort_summary(frame, ["tir", "below_70"]).set_index(["method", "cohort", "metric"])
    cohorts = [c for c in COHORTS if c in set(frame["cohort"])]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    width = 0.8 / len(methods)
    panels = (("tir", "Time in range 70 to 180 mg/dL", "higher is better", 70.0),
              ("below_70", "Time below 70 mg/dL", "lower is safer", 4.0))
    for ax, (metric, title, better, target) in zip(axes, panels):
        _style(ax)
        for i, method in enumerate(methods):
            label, _, color, _ = SETTINGS[method]
            present = [c for c in cohorts if (method, c, metric) in ci.index]
            pos = np.array([cohorts.index(c) for c in present]) + (i - (len(methods) - 1) / 2) * width
            means = np.array([ci.loc[(method, c, metric), "mean"] for c in present])
            lo = means - np.array([ci.loc[(method, c, metric), "lower_display"] for c in present])
            hi = np.array([ci.loc[(method, c, metric), "upper"] for c in present]) - means
            ax.bar(pos, means, width * 0.92, color=color, label=label, zorder=2)
            ax.errorbar(pos, means, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1.1, capsize=3, zorder=3)
            if len(seeds_of(days, method)) > 1:
                sub = days[days["setting"] == method]
                for p, c in zip(pos, present):
                    seed_means = sub[sub["cohort"] == c].groupby("train_seed")[metric].mean()
                    ax.scatter(np.full(len(seed_means), p), seed_means, s=14, facecolor="white", edgecolor=INK,
                               linewidth=0.8, zorder=4)
        ax.axhline(target, color=INK, linestyle="--", linewidth=1.1, zorder=5)
        ax.set_xticks(range(len(cohorts)), [c.capitalize() for c in cohorts])
        ax.set_ylabel("% of day", color=INK)
        ax.set_title(f"{title}\n({better})", fontsize=11, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=INK, linestyle="--", linewidth=1.1))
    labels.append("Clinical target (TIR 70%, below 70 4%)")
    fig.legend(handles, labels, loc="lower center", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.04))
    fig.suptitle("Q2 outcomes by cohort (preliminary)", fontweight="bold", color=INK)
    fig.text(0.5, 0.005, f"{CI_NOTE}; PPO settings average 3 training seeds per patient (white dots: "
             "seed means); 20 held-out eval days per patient.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    days, missing = load_days(args.root.resolve(), args.allow_missing)
    if missing:
        print(f"WARNING: draft without {len(missing)} method folders: {' '.join(missing)}")
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    adults = adult_table(days)
    adults.to_csv(args.tables_dir / "q2_adults.csv", index=False)
    paired = paired_table(days)
    paired.to_csv(args.tables_dir / "q2_paired.csv", index=False)
    outputs = [args.tables_dir / "q2_adults.csv", args.tables_dir / "q2_paired.csv",
               tradeoff_figure(days, args.figures_dir / "q2_tradeoff.png")]
    if any(not days[(days["setting"] == m) & (days["cohort"] != "adult")].empty for m in COHORT_METHODS):
        outputs.append(cohort_figure(days, args.figures_dir / "q2_cohorts.png"))

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    print("ADULTS (patient-level 95% CI, lower bound truncated at 0)")
    view = adults[["setting", "n_seeds", "tir_mean", "tir_ci95_low", "tir_ci95_high", "below_70_mean",
                   "below_70_ci95_low", "below_70_ci95_high", "below_54_mean", "above_180_mean", "above_250_mean",
                   "early_low", "early_high", "satisfied_d12_pct", "satisfied_d19_pct"]
                  + [c for c in ("below_70_seed_min", "below_70_seed_max") if c in adults]]
    print(view.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if not paired.empty:
        print("\nPAIRED a - b (percentage points, 95% CI across patients)")
        cols = ["method_a", "method_b", "cohort", "metric", "train_seeds", "pairing", "mean_diff", "lower",
                "upper", "p_value_paired_t", "patients_a_higher", "patients_a_lower"]
        print(paired[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nOUTPUT FILES")
    for path in outputs:
        try:
            print(path.resolve().relative_to(PROJECT_ROOT))
        except ValueError:
            print(path.resolve())


if __name__ == "__main__":
    main()
