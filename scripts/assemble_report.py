"""Final cross-method tables and figures (Keegan, Task 4).

    python scripts/assemble_report.py

Reads ONLY report_assets/methods/ (the committed exports) and writes:

  report_assets/tables/
    summary_ci.csv        every method and every multi-seed family: patient-level 95% CIs per cohort and metric
    summary_counts.csv    days, early terminations (low/high), constraint satisfaction at d = 12 and d = 19
    headline.csv          per cohort: TIR, below 70, below 54, above 250, early terminations for the headline methods
    paired_vs_pid.csv     every method and family vs pid, per cohort: paired per-patient differences with 95% CIs
  report_assets/figures/final/
    cohort_bars.png       TIR and below 70 by cohort for the headline methods, with CIs and target lines
    generalization.png    adult -> adolescent -> child change in TIR and below 70 (Q4)
    tradeoff_adults.png   TIR vs below 70 on adults for every method family
    traces.png            adult#001 and child#008 (seed 1001): basal_bolus, pid, ppo_risk_s1

Multi-seed families: methods named <family>_s<N> (and bc_pid, which is seed 0 of the BC-on-PID family
bc_pid, bc_pid_s1..s4) are pooled by averaging each patient over seeds first, then a 95% t-interval
across the 10 patient means. Early terminations for a family are reported per seed (days out of 200).

"Best offline method" (headline): among the learned offline families (bc_*, td3bc_*, cql_*), the one with
the highest adult TIR whose adult time below 70 is under the 4% clinical target; if none meets the
target, the highest adult TIR. Families are compared pooled over their seeds, never by best seed.
Note: this selection uses evaluation results and is for reporting only, not model selection.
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
sys.path.insert(0, str(PROJECT_ROOT))

from eval.harness import COHORTS, load_day_metrics  # noqa: E402
from eval.stats import cohort_summary, counts_summary, paired_comparison  # noqa: E402

METHODS_ROOT = PROJECT_ROOT / "report_assets" / "methods"
TABLES = PROJECT_ROOT / "report_assets" / "tables"
FIGURES = PROJECT_ROOT / "report_assets" / "figures" / "final"

HEADLINE_FAMILIES = ["basal_bolus", "pid", "ppo_risk", "ppo_in_range", "ppo_lag12", "ppo_fp2"]
OFFLINE_PREFIXES = ("bc_", "td3bc_", "cql_")
BEHAVIOR_POLICIES = {"capped_basal_bolus", "pid_noki", "extended_basal_bolus"}
TRACE_METHODS = ["basal_bolus", "pid", "ppo_risk_s1"]
TRACE_DAYS = [("adult#001", 1001), ("child#008", 1001)]

LABELS = {
    "basal_bolus": "Basal-bolus (told meal sizes)",
    "pid": "PID",
    "ppo_risk": "PPO, risk reward",
    "ppo_in_range": "PPO, in-range reward",
    "ppo_asymmetric": "PPO, asymmetric reward",
    "ppo_risk_1m": "PPO, risk reward, 1M steps",
    "ppo_lag12": "PPO-Lagrangian, d = 12",
    "ppo_lag19": "PPO-Lagrangian, d = 19",
    "ppo_fp05": "PPO, fixed penalty 0.5",
    "ppo_fp2": "PPO, fixed penalty 2",
    "ppo_fp10": "PPO, fixed penalty 10",
    "ppo_risk_fp02": "PPO, risk + penalty 0.2",
    "ppo_risk_lag12": "PPO, risk + Lagrangian, d = 12",
    "ppo_risk_s1": "PPO, risk reward (seed 1)",
    "capped_basal_bolus": "Capped basal-bolus (behavior)",
    "pid_noki": "PID without integral (behavior)",
    "extended_basal_bolus": "Extended basal-bolus (behavior)",
    "bc_pid": "BC on PID data",
    "td3bc_pid": "TD3+BC on PID data",
    "bc_capped_bb": "BC on capped basal-bolus data",
    "td3bc_capped_bb": "TD3+BC on capped basal-bolus data",
    "bc_pid_noki": "BC on PID-without-integral data",
    "bc_ext_bb": "BC on extended basal-bolus data",
    "td3bc_ext_bb": "TD3+BC on extended basal-bolus data",
    "bc_pid_noise": "BC on noisy PID data",
    "td3bc_pid_noise": "TD3+BC on noisy PID data",
    "cql_pid_noise": "CQL on noisy PID data",
}
# Fixed colors per headline slot (validated categorical palette from eval/plots.py, fixed order)
SLOT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7f5fd6", "#e87ba4", "#8a6a3a"]
GROUP_COLORS = {"Baselines": "#2b2b2b", "Q1 reward design": "#1baf7a", "Q2 safe RL": "#7f5fd6",
                "Q3 offline behavior": "#8a6a3a", "Q3 offline learned": "#eb6834"}
INK, MUTED, GRID = "#2b2b2b", "#6b6b6b", "#e4e4e4"
CI_NOTE = "95% CI across patient means (n = 10 per cohort), lower bounds truncated at 0"
METRICS = ("tir", "below_70", "below_54", "above_180", "above_250", "mean_bg", "cv", "lbgi", "hbgi", "total_cost")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def family_of(method: str) -> str:
    return re.sub(r"_s\d+$", "", method)


def label(name: str) -> str:
    return LABELS.get(name, name)


def group_of(family: str) -> str:
    if family in ("basal_bolus", "pid"):
        return "Baselines"
    if family in BEHAVIOR_POLICIES:
        return "Q3 offline behavior"
    if family.startswith(OFFLINE_PREFIXES):
        return "Q3 offline learned"
    if family.startswith(("ppo_lag", "ppo_fp", "ppo_risk_fp", "ppo_risk_lag")):
        return "Q2 safe RL"
    return "Q1 reward design"


def load_all() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Per-day rows for every method, and the same rows relabelled by family (with train_seed)."""
    methods = sorted(p.name for p in METHODS_ROOT.iterdir() if (p / "day_metrics.csv").is_file())
    if not methods:
        sys.exit(f"No methods found under {METHODS_ROOT}")
    days = load_day_metrics(methods, METHODS_ROOT)
    bad = days.groupby("method")["seed"].apply(lambda s: set(s) - set(range(1001, 1021)))
    if any(len(v) for v in bad):
        sys.exit(f"Non-eval seeds found in report_assets: {bad[bad.map(len) > 0].to_dict()}")
    families: dict[str, list[str]] = {}
    for m in methods:
        families.setdefault(family_of(m), []).append(m)
    fam_days = days.copy()
    fam_days["train_seed"] = fam_days["method"]
    fam_days["method"] = fam_days["method"].map(family_of)
    return days, fam_days, families


def n_seeds_label(n: int) -> str:
    return "1 seed" if n == 1 else f"{n} seeds"


def pick_best_offline(fam_ci: pd.DataFrame, families: dict[str, list[str]]) -> tuple[str | None, str]:
    cands = [f for f in families if f.startswith(OFFLINE_PREFIXES)]
    rows = []
    for f in cands:
        sel = fam_ci[(fam_ci["method"] == f) & (fam_ci["cohort"] == "adult")].set_index("metric")
        if {"tir", "below_70"} <= set(sel.index):
            rows.append((f, sel.loc["tir", "mean"], sel.loc["below_70", "mean"]))
    if not rows:
        return None, "no learned offline methods in report_assets"
    safe = [r for r in rows if r[2] < 4.0]
    pool, rule = (safe, "highest adult TIR with adult time below 70 under 4%") if safe else (rows, "highest adult TIR (none under 4% below 70)")
    best = max(pool, key=lambda r: r[1])
    return best[0], f"{best[0]} ({rule}: TIR {best[1]:.1f}%, below 70 {best[2]:.1f}%)"


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def fmt(mean: float, lo: float, hi: float, digits: int = 1) -> str:
    return f"{mean:.{digits}f} [{max(lo, 0.0):.{digits}f}, {hi:.{digits}f}]"


def build_tables(days, fam_days, families):
    TABLES.mkdir(parents=True, exist_ok=True)
    multi = {f: ms for f, ms in families.items() if len(ms) > 1}

    # 1. summary_ci / summary_counts: every method, plus pooled multi-seed families
    ci_methods = cohort_summary(days, METRICS)
    ci_methods.insert(1, "kind", "method")
    ci_methods.insert(2, "n_seeds", 1)
    fam_multi_days = fam_days[fam_days["method"].isin(multi)]
    ci_fams = cohort_summary(fam_multi_days, METRICS) if len(fam_multi_days) else pd.DataFrame()
    if len(ci_fams):
        ci_fams.insert(1, "kind", "family (seeds pooled)")
        ci_fams.insert(2, "n_seeds", ci_fams["method"].map(lambda f: len(multi[f])))
    summary_ci = pd.concat([ci_methods, ci_fams], ignore_index=True)
    summary_ci.to_csv(TABLES / "summary_ci.csv", index=False)

    counts_methods = counts_summary(days)
    counts_methods.insert(1, "kind", "method")
    counts_methods.insert(2, "n_seeds", 1)
    parts = [counts_methods]
    if len(fam_multi_days):
        cf = counts_summary(fam_multi_days)
        n = cf["method"].map(lambda f: len(multi[f]))
        cf.insert(1, "kind", "family (seeds pooled)")
        cf.insert(2, "n_seeds", n)
        for c in ("early_terminations", "early_low", "early_high"):
            cf[c + "_per_seed"] = cf[c] / n
        parts.append(cf)
    summary_counts = pd.concat(parts, ignore_index=True)
    summary_counts.to_csv(TABLES / "summary_counts.csv", index=False)

    # family-level CI for every family (single-seed families equal their method)
    fam_ci = cohort_summary(fam_days, METRICS)
    fam_counts = counts_summary(fam_days)

    # 2. headline
    best_offline, best_note = pick_best_offline(fam_ci, families)
    headline_fams = [f for f in HEADLINE_FAMILIES if f in families]
    missing = [f for f in HEADLINE_FAMILIES if f not in families]
    if best_offline:
        headline_fams.append(best_offline)
    rows = []
    for f in headline_fams:
        n = len(families[f])
        for cohort in COHORTS:
            sel = fam_ci[(fam_ci["method"] == f) & (fam_ci["cohort"] == cohort)].set_index("metric")
            if sel.empty:
                continue
            cnt = fam_counts[(fam_counts["method"] == f) & (fam_counts["cohort"] == cohort)].iloc[0]
            row = {"method": f, "label": label(f), "seeds": n_seeds_label(n), "cohort": cohort,
                   "role": "best offline" if f == best_offline else ""}
            for m in ("tir", "below_70", "below_54", "above_250"):
                r = sel.loc[m]
                row[f"{m}_mean"], row[f"{m}_lower"], row[f"{m}_upper"] = r["mean"], r["lower"], r["upper"]
                row[m] = fmt(r["mean"], r["lower"], r["upper"])
            row["early_terminations_per_seed"] = cnt["early_terminations"] / n
            rows.append(row)
    headline = pd.DataFrame(rows)
    headline.to_csv(TABLES / "headline.csv", index=False)

    # 3. paired vs pid: every method, plus pooled multi-seed families
    pairs = []
    for kind, frame, names in (("method", days, sorted(days["method"].unique())),
                               ("family (seeds pooled)", fam_days, sorted(multi))):
        for name in names:
            if name == "pid":
                continue
            sub = frame[frame["method"].isin([name, "pid"])]
            for cohort in COHORTS:
                if not ((sub["method"] == name) & (sub["cohort"] == cohort)).any():
                    continue
                for metric in ("tir", "below_70", "below_54"):
                    s, _ = paired_comparison(sub, name, "pid", metric, cohort)
                    s["kind"] = kind
                    s["n_seeds"] = len(multi[name]) if kind != "method" else 1
                    pairs.append(s)
    paired = pd.DataFrame(pairs)
    paired = paired[["kind", "method_a", "n_seeds", "method_b", "cohort", "metric", "n_patients", "mean_a", "mean_b",
                     "mean_diff", "lower", "upper", "p_value_paired_t", "patients_a_higher", "patients_a_lower"]]
    paired.to_csv(TABLES / "paired_vs_pid.csv", index=False)
    return fam_ci, headline, headline_fams, best_note, missing


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def headline_label(f, families):
    n = len(families[f])
    return label(f) + (f" ({n_seeds_label(n)})" if n > 1 else "")


def fig_cohort_bars(fam_ci, headline_fams, families):
    colors = {f: SLOT_COLORS[i % len(SLOT_COLORS)] for i, f in enumerate(headline_fams)}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    x = np.arange(len(COHORTS))
    width = 0.84 / len(headline_fams)
    for ax, metric, target, title, better in (
        (axes[0], "tir", 70.0, "Time in range 70 to 180 mg/dL", "higher is better"),
        (axes[1], "below_70", 4.0, "Time below 70 mg/dL", "lower is better"),
    ):
        for i, f in enumerate(headline_fams):
            means, lo, hi = [], [], []
            for c in COHORTS:
                sel = fam_ci[(fam_ci["method"] == f) & (fam_ci["cohort"] == c) & (fam_ci["metric"] == metric)]
                if sel.empty:
                    means.append(np.nan), lo.append(0), hi.append(0)
                    continue
                r = sel.iloc[0]
                means.append(r["mean"])
                lo.append(r["mean"] - max(r["lower"], 0.0))
                hi.append(r["upper"] - r["mean"])
            pos = x + (i - (len(headline_fams) - 1) / 2) * width
            ax.bar(pos, means, width * 0.9, color=colors[f], label=headline_label(f, families), zorder=2)
            ax.errorbar(pos, means, yerr=[lo, hi], fmt="none", ecolor=INK, elinewidth=1, capsize=2.5, zorder=3)
        ax.axhline(target, color=INK, linestyle="--", linewidth=1.1, zorder=4)
        ax.text(2.5, target, f"target\n{'>' if metric == 'tir' else '<'} {target:g}%", va="center", ha="left",
                fontsize=8.5, color=INK, zorder=5)
        ax.set_xticks(x, [c.title() for c in COHORTS])
        ax.set_xlim(-0.5, 2.85)
        ax.set_ylabel("% of day", color=INK)
        ax.set_title(f"{title} ({better})", fontsize=11, color=INK)
        _style(ax)
    axes[0].set_ylim(0, 105)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=min(4, len(labels_)), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Clinical outcomes by cohort (trained on adults; adolescents and children held out)",
                 fontweight="bold", color=INK)
    fig.text(0.5, -0.07, f"{CI_NOTE}. Multi-seed methods: each patient averaged over seeds first.",
             ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path = FIGURES / "cohort_bars.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_generalization(fam_ci, headline_fams, families):
    colors = {f: SLOT_COLORS[i % len(SLOT_COLORS)] for i, f in enumerate(headline_fams)}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4))
    x = np.arange(len(COHORTS))
    offsets = np.linspace(-0.12, 0.12, len(headline_fams))
    for ax, metric, target, title in ((axes[0], "tir", 70.0, "Time in range (%)"),
                                      (axes[1], "below_70", 4.0, "Time below 70 mg/dL (%)")):
        for i, f in enumerate(headline_fams):
            ys, lo, hi, xs = [], [], [], []
            for k, c in enumerate(COHORTS):
                sel = fam_ci[(fam_ci["method"] == f) & (fam_ci["cohort"] == c) & (fam_ci["metric"] == metric)]
                if sel.empty:
                    continue
                r = sel.iloc[0]
                xs.append(x[k] + offsets[i])
                ys.append(r["mean"])
                lo.append(r["mean"] - max(r["lower"], 0.0))
                hi.append(r["upper"] - r["mean"])
            ax.errorbar(xs, ys, yerr=[lo, hi], color=colors[f], marker="o", markersize=6, linewidth=2,
                        capsize=3, elinewidth=1, label=headline_label(f, families), zorder=3)
        ax.axhline(target, color=INK, linestyle="--", linewidth=1)
        ax.text(2.3, target, f"target\n{'>' if metric == 'tir' else '<'} {target:g}%", va="center", ha="left",
                fontsize=8.5, color=INK)
        ax.set_xticks(x, ["Adult (trained on)", "Adolescent (held out)", "Child (held out)"])
        ax.set_xlim(-0.4, 2.65)
        ax.set_title(title, fontsize=11, color=INK)
        _style(ax)
    axes[0].set_ylim(0, 102)
    axes[1].set_ylim(bottom=0)
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=min(4, len(labels_)), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Generalization from adults to adolescents and children (Q4)", fontweight="bold", color=INK)
    fig.text(0.5, -0.07, f"Mean with {CI_NOTE}.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    path = FIGURES / "generalization.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_tradeoff(fam_ci, families):
    rows = []
    for f in families:
        sel = fam_ci[(fam_ci["method"] == f) & (fam_ci["cohort"] == "adult")].set_index("metric")
        if {"tir", "below_70"} <= set(sel.index):
            rows.append((f, sel.loc["below_70", "mean"], sel.loc["tir", "mean"], group_of(f)))
    order = list(GROUP_COLORS)
    rows.sort(key=lambda r: (order.index(r[3]), -r[2]))
    fig, (ax, ax_key) = plt.subplots(1, 2, figsize=(14, 6.6), gridspec_kw={"width_ratios": [2.3, 1]})
    ax.axvline(4.0, color=MUTED, linestyle="--", linewidth=1)
    ax.axhline(70.0, color=MUTED, linestyle="--", linewidth=1)
    ax.text(4.0, 1.5, " 4% below-70 target", fontsize=8, color=MUTED, va="bottom")
    ax.text(0.3, 70.5, "70% TIR target", fontsize=8, color=MUTED, va="bottom")
    xs = sorted(r[1] for r in rows)
    # Cap the x-axis when one point is a far outlier, so the rest of the chart stays readable.
    x_cap = None
    if len(xs) >= 2 and xs[-1] > 3 * max(xs[-2], 1.0):
        x_cap = max(xs[-2] * 1.35, xs[-2] + 1.5)
    ax.set_ylim(0, 102)
    ax.set_xlim(-0.5, (x_cap if x_cap else max(xs) * 1.08 + 0.5))
    fig.canvas.draw()
    placed = []  # label boxes in display pixels

    def free(box):
        return all(box[2] < b[0] or box[0] > b[2] or box[3] < b[1] or box[1] > b[3] for b in placed)

    # Reserve the marker positions so number labels never sit on top of another point.
    for f, b70, tir, g in rows:
        mx, my = ax.transData.transform((min(b70, x_cap - 0.15) if x_cap is not None else b70, tir))
        placed.append((mx - 6, my - 6, mx + 6, my + 6))
    offsets = [(6, 5), (6, -12), (-16, 5), (-16, -12), (6, 15), (-16, 15), (6, -22), (-16, -22),
               (16, -4), (-26, -4), (6, 25), (-16, 25), (6, -32), (-16, -32)]
    for k, (f, b70, tir, g) in enumerate(rows, start=1):
        x = b70
        outlier = x_cap is not None and b70 > x_cap
        if outlier:
            x = x_cap - 0.15
        ax.scatter(x, tir, s=70, color=GROUP_COLORS[g], edgecolor="white", linewidth=1.2, zorder=3,
                   marker=">" if outlier else "o")
        px, py = ax.transData.transform((x, tir))
        w, h = 7 * len(str(k)) + 2, 11
        for dx, dy in (offsets if not outlier else [(-30, 8), (-30, -16)] + offsets):
            box = (px + dx, py + dy, px + dx + w, py + dy + h)
            if free(box):
                break
        placed.append(box)
        ax.annotate(str(k), (x, tir), textcoords="offset points", xytext=(dx * 72 / fig.dpi, dy * 72 / fig.dpi),
                    fontsize=8, color=INK, zorder=4,
                    arrowprops=None if abs(dx) + abs(dy) <= 22 else dict(arrowstyle="-", color=MUTED, lw=0.5))
        if outlier:
            ax.annotate(f"{b70:.1f}% below 70 (off scale)", (x, tir), textcoords="offset points", xytext=(-10, -26),
                        fontsize=7.5, color=MUTED, ha="right")
    ax.set_xlabel("Time below 70 mg/dL on adults (%, lower is safer)", color=INK)
    ax.set_ylabel("Time in range on adults (%)", color=INK)
    ax.set_title("Safety versus performance on adults, every method", fontsize=11, color=INK)
    _style(ax, "both")
    ax_key.axis("off")
    y = 1.0
    last_group = None
    step = min(0.045, 0.95 / (len(rows) + len(order)))
    for k, (f, b70, tir, g) in enumerate(rows, start=1):
        if g != last_group:
            y -= step * 0.4
            ax_key.text(0.0, y, g, transform=ax_key.transAxes, fontsize=9, fontweight="bold",
                        color=GROUP_COLORS[g], va="top")
            y -= step
            last_group = g
        n = len(families[f])
        ax_key.text(0.04, y, f"{k:>2}  {label(f)}" + (f" ({n} seeds)" if n > 1 else ""),
                    transform=ax_key.transAxes, fontsize=8.5, color=INK, va="top", family="monospace")
        ax_key.text(1.0, y, f"{tir:5.1f} / {b70:4.1f}", transform=ax_key.transAxes, fontsize=8.5, color=INK,
                    va="top", ha="right", family="monospace")
        y -= step
    ax_key.text(1.0, 1.03, "TIR / <70 (%)", transform=ax_key.transAxes, fontsize=8.5, color=MUTED, ha="right")
    fig.text(0.5, -0.02, "Adult cohort means over 200 eval days (10 patients x 20 seeds); "
             "multi-seed methods pooled over seeds.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    path = FIGURES / "tradeoff_adults.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_traces():
    present = [m for m in TRACE_METHODS if (METHODS_ROOT / m / "traces").is_dir()]
    fig, axes = plt.subplots(len(TRACE_DAYS), 1, figsize=(13, 8.2), sharex=True)
    for ax, (patient, seed) in zip(np.atleast_1d(axes), TRACE_DAYS):
        ax.axhspan(70, 180, color="#1baf7a", alpha=0.12, zorder=0)
        for y in (54, 250):
            ax.axhline(y, color=MUTED, linestyle="--", linewidth=0.9)
        meals = None
        for i, m in enumerate(present):
            path = METHODS_ROOT / m / "traces" / f"{patient}_seed{seed}.csv"
            if not path.is_file():
                continue
            tr = pd.read_csv(path)
            tr = tr[(tr["step"] >= 1) & (tr["step"] <= 480)]
            hours = tr["step"] * 3 / 60
            ax.plot(hours, tr["bg"], color=SLOT_COLORS[i if m != "ppo_risk_s1" else 2], linewidth=1.9,
                    label=label(m), zorder=2)
            if len(tr) < 480:
                ax.plot(hours.iloc[-1], tr["bg"].iloc[-1], marker="X", markersize=9, color=SLOT_COLORS[i], zorder=3)
            if meals is None:
                meals = tr.loc[(tr["meal"] > 0) & (tr["meal"].shift(fill_value=0) == 0), "step"]
        if meals is not None:
            for s in meals:
                ax.axvline(s * 3 / 60, color=MUTED, linestyle=":", linewidth=1)
        ax.set_ylabel("True BG (mg/dL)", color=INK)
        ax.set_title(f"{patient}, eval seed {seed}" + ("  (training cohort)" if patient.startswith("adult")
                                                        else "  (held-out cohort)"), fontsize=11, color=INK,
                     loc="left")
        ax.set_ylim(0, None)
        _style(ax, "both")
    axes[-1].set_xlabel("Elapsed time in the day (hours); dotted lines mark meals", color=INK)
    axes[-1].set_xlim(0, 24)
    axes[-1].set_xticks(range(0, 25, 3))
    handles, labels_ = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=len(labels_), frameon=False, fontsize=9.5,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Full-day glucose traces: the same policy on an adult and a child", fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    path = FIGURES / "traces.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------


def main(argv=None) -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args(argv)
    days, fam_days, families = load_all()
    print(f"Loaded {len(days)} days from {days['method'].nunique()} methods in {len(families)} families "
          f"from {METHODS_ROOT.relative_to(PROJECT_ROOT)}")
    for f, ms in sorted(families.items()):
        print(f"  {f:<22} {n_seeds_label(len(ms)):<8} {', '.join(ms)}")

    fam_ci, headline, headline_fams, best_note, missing = build_tables(days, fam_days, families)
    print(f"\nBest offline method: {best_note}")
    if missing:
        print(f"Headline methods not yet in report_assets (skipped): {', '.join(missing)}")

    FIGURES.mkdir(parents=True, exist_ok=True)
    paths = [fig_cohort_bars(fam_ci, headline_fams, families), fig_generalization(fam_ci, headline_fams, families),
             fig_tradeoff(fam_ci, families), fig_traces()]

    pd.set_option("display.width", 220)
    print("\nHeadline (mean [95% CI]; early terminations per seed, out of 200 days)")
    print(headline[["label", "seeds", "cohort", "tir", "below_70", "below_54", "above_250",
                    "early_terminations_per_seed"]].to_string(index=False))
    print("\nWrote:")
    for p in [TABLES / n for n in ("summary_ci.csv", "summary_counts.csv", "headline.csv", "paired_vs_pid.csv")] + paths:
        print(f"  {p.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
