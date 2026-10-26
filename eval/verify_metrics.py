"""Verification of eval.metrics and the harness (promised in the proposal).

Run after the baseline traces exist (scripts/run_baselines.py or
`python -m eval.harness run --policy basal_bolus` / `--policy pid`):

    python -m eval.verify_metrics

Checks:
  1. Section 6 reproduction: cohort percentages and patient-level 95% CIs for
     basal-bolus and PID match Monark's reference tables (KEEGAN_HANDOFF_v2.md,
     Section 6) to the printed precision (6 decimals).
  2. Day-by-day agreement with Monark's temporary scorer
     (scripts/run_baselines.py: score_trace) on every day.
  3. Metric cost equals the environment's episode cost (episodes.csv) on every day.
  4. Per-step LBGI/HBGI equal simglucose's risk_index(BG, 1) on every reading,
     and equal the environment's info["lbgi"/"hbgi"] on re-simulated days.
  5. Daily LBGI/HBGI differ from simglucose's windowed risk_index(BG, 480)
     only through its averaging: ours = simglucose x (fraction of low/high readings).

Writes results/eval/verification_report.txt and exits non-zero on any failure.
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.config import load_config  # noqa: E402
from eval.harness import DEFAULT_RESULTS, load_day_metrics, score_method  # noqa: E402
from eval.metrics import per_step_risk, read_trace  # noqa: E402
from eval.stats import cohort_summary  # noqa: E402

# KEEGAN_HANDOFF_v2.md, Section 6 (from Monark's results/summary_temp.csv)
SECTION6_PCT = [
    # method, cohort, tir, below70, below54, above180, above250, early
    ("basal_bolus", "adult", 95.963542, 0.084375, 0.000000, 3.952083, 0.000000, 0),
    ("basal_bolus", "adolescent", 83.986458, 0.906250, 0.233333, 15.107292, 1.792708, 0),
    ("basal_bolus", "child", 76.687500, 12.441667, 4.420833, 10.870833, 4.157292, 2),
    ("pid", "adult", 87.608333, 2.490625, 0.759375, 9.901042, 0.241667, 0),
    ("pid", "adolescent", 73.906250, 5.606250, 2.137500, 20.487500, 6.068750, 3),
    ("pid", "child", 68.681250, 12.434375, 5.952083, 18.884375, 8.040625, 15),
]
SECTION6_CI = [
    # method, cohort, metric, mean, lower, upper (raw, before truncation)
    ("basal_bolus", "adult", "tir", 95.963542, 92.766583, 99.160501),
    ("basal_bolus", "adolescent", "tir", 83.986458, 74.796700, 93.176217),
    ("basal_bolus", "child", "tir", 76.687500, 66.765672, 86.609328),
    ("basal_bolus", "adult", "below_70", 0.084375, -0.020564, 0.189314),
    ("basal_bolus", "adolescent", "below_70", 0.906250, 0.302172, 1.510328),
    ("basal_bolus", "child", "below_70", 12.441667, 5.057560, 19.825773),
    ("pid", "adult", "tir", 87.608333, 82.462361, 92.754306),
    ("pid", "adolescent", "tir", 73.906250, 63.471077, 84.341423),
    ("pid", "child", "tir", 68.681250, 60.110285, 77.252215),
    ("pid", "adult", "below_70", 2.490625, -0.052093, 5.033343),
    ("pid", "adolescent", "below_70", 5.606250, 2.466424, 8.746076),
    ("pid", "child", "below_70", 12.434375, 5.493859, 19.374891),
]
SECTION6_EARLY = {
    ("basal_bolus", "child#008", 1017), ("basal_bolus", "child#008", 1019),
    ("pid", "adolescent#002", 1002), ("pid", "adolescent#002", 1009), ("pid", "adolescent#002", 1017),
    ("pid", "child#003", 1009), ("pid", "child#006", 1009),
    *{("pid", "child#008", s) for s in (1002, 1003, 1004, 1006, 1008, 1009, 1011, 1014, 1015, 1016, 1017, 1019, 1020)},
}
TOL = 5e-7  # reference values are printed to 6 decimals


class Checker:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, ok: bool, label: str) -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            self.failures += 1


def check_section6(days: pd.DataFrame, c: Checker) -> None:
    print("\n== 1. Reproduction of Section 6 tables ==")
    print(f"{'method':<12}{'cohort':<12}{'metric':<10}{'ours':>13}{'reference':>13}{'abs diff':>11}")
    names = ("tir", "below_70", "below_54", "above_180", "above_250")
    worst = 0.0
    for method, cohort, *ref in SECTION6_PCT:
        g = days[(days["method"] == method) & (days["cohort"] == cohort)]
        c.check(len(g) == 200, f"{method}/{cohort}: 200 days (got {len(g)})")
        for name, ref_value in zip(names, ref[:5]):
            ours = float(g[name].mean())
            diff = abs(ours - ref_value)
            worst = max(worst, diff)
            print(f"{method:<12}{cohort:<12}{name:<10}{ours:>13.6f}{ref_value:>13.6f}{diff:>11.1e}")
            c.check(diff < TOL, f"{method}/{cohort}/{name}")
        c.check(int(g["terminated_early"].sum()) == ref[5], f"{method}/{cohort}: {ref[5]} early terminations")
    early = {(r.method, r.patient, int(r.seed)) for r in days[days["terminated_early"] == 1].itertuples()}
    c.check(early == SECTION6_EARLY, "early-terminated days are exactly the listed (method, patient, seed) days")
    c.check(set(days.loc[days["terminated_early"] == 1, "termination_direction"]) <= {"low"}, "all early terminations are low")

    print("\nPatient-level 95% CIs (raw bounds)")
    ci = cohort_summary(days, ["tir", "below_70"]).set_index(["method", "cohort", "metric"])
    for method, cohort, metric, mean, lower, upper in SECTION6_CI:
        row = ci.loc[(method, cohort, metric)]
        diffs = [abs(row["mean"] - mean), abs(row["lower"] - lower), abs(row["upper"] - upper)]
        worst = max(worst, *diffs)
        print(f"{method:<12}{cohort:<12}{metric:<10} ours {row['mean']:.6f} [{row['lower']:.6f}, {row['upper']:.6f}]"
              f"  ref {mean:.6f} [{lower:.6f}, {upper:.6f}]")
        c.check(max(diffs) < TOL, f"CI {method}/{cohort}/{metric}")
    print(f"Largest absolute difference from Section 6: {worst:.2e} percentage points")


def check_against_temp_scorer(days: pd.DataFrame, config: dict, results_root: Path, c: Checker) -> None:
    print("\n== 2. Day-by-day agreement with scripts/run_baselines.py score_trace ==")
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from run_baselines import score_trace  # Monark's temporary scorer (read-only use)

    mismatches = 0
    for r in days.itertuples():
        bg = read_trace(results_root / r.method / r.cohort / f"{r.patient}_seed{r.seed}.csv", config)["bg"].to_numpy(float)
        ref = score_trace(r.method, r.cohort, r.patient, r.seed, bg, config)
        for ours_name, ref_name in (("tir", "in_range"), ("below_70", "below_70"), ("below_54", "below_54"),
                                    ("above_180", "above_180"), ("above_250", "above_250")):
            if abs(getattr(r, ours_name) - 100.0 * ref[ref_name] / ref["steps"]) > 1e-9:
                mismatches += 1
        if (ref["termination_direction"] or "") != (r.termination_direction or ""):
            mismatches += 1
    c.check(mismatches == 0, f"all {len(days)} days agree with score_trace ({mismatches} mismatches)")


def check_costs(days: pd.DataFrame, results_root: Path, c: Checker) -> None:
    print("\n== 3. Metric cost vs environment episode cost ==")
    worst = 0.0
    for method in days["method"].unique():
        eps = pd.read_csv(results_root / method / "episodes.csv").set_index(["patient", "seed"])
        g = days[days["method"] == method].set_index(["patient", "seed"])
        worst = max(worst, float((g["total_cost"] - eps.loc[g.index, "total_cost"]).abs().max()))
    c.check(worst == 0.0, f"total_cost equals episodes.csv total_cost on every day (max diff {worst})")


def check_risk(days: pd.DataFrame, config: dict, results_root: Path, c: Checker) -> pd.DataFrame:
    print("\n== 4. Per-step risk vs simglucose risk_index(BG, 1) and env info ==")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with redirect_stdout(io.StringIO()):
            from simglucose.analysis.risk import risk_index

    clamp = float(config["bg_clamp_min"])
    max_step_diff = 0.0
    rows = []
    for r in days.itertuples():
        bg = read_trace(results_root / r.method / r.cohort / f"{r.patient}_seed{r.seed}.csv", config)["bg"].to_numpy(float)
        bgc = np.maximum(bg, clamp)
        low, high = per_step_risk(bgc, clamp)
        sim = np.array([risk_index([v], 1)[:2] for v in bgc])
        max_step_diff = max(max_step_diff, float(np.abs(sim[:, 0] - low).max()), float(np.abs(sim[:, 1] - high).max()))
        if r.terminated_early:
            continue  # windowed comparison below uses complete days only
        sim_l, sim_h, _ = risk_index(bgc, len(bgc))
        rows.append({
            "method": r.method, "cohort": r.cohort, "patient": r.patient, "seed": r.seed,
            "lbgi_standard": r.lbgi, "lbgi_simglucose": float(sim_l), "frac_low": float((low > 0).mean()),
            "hbgi_standard": r.hbgi, "hbgi_simglucose": float(sim_h), "frac_high": float((high > 0).mean()),
        })
    c.check(max_step_diff < 1e-9, f"per-step LBGI/HBGI equal simglucose risk_index(BG, 1) on all readings (max diff {max_step_diff:.1e})")

    # Re-simulate two days and compare with the env's own info values.
    from baselines import PIDPolicy
    from envs import make_core_env

    g = config["pid"]
    env_diff = 0.0
    for patient, seed in (("adult#001", 1001), ("child#008", 1002)):
        env = make_core_env(patient, "in_range", config)
        pol = PIDPolicy(g["kp"], g["ki"], g["kd"], target=g["target"], action_cap_multiplier=config["action_cap_multiplier"])
        obs, info = env.reset(seed=seed)
        pol.reset()
        done = False
        while not done:
            obs, _, te, tr, info = env.step(pol(obs, info))
            done = te or tr
            low, high = per_step_risk([info["bg"]], clamp)
            env_diff = max(env_diff, abs(low[0] - info["lbgi"]), abs(high[0] - info["hbgi"]))
    c.check(env_diff < 1e-9, f"per-step LBGI/HBGI equal env info['lbgi'/'hbgi'] on re-simulated PID days (max diff {env_diff:.1e})")
    return pd.DataFrame(rows)


def check_windowed(risk: pd.DataFrame, c: Checker) -> None:
    print("\n== 5. Daily LBGI/HBGI: standard definition vs simglucose windowed ==")
    l_err = (risk["lbgi_standard"] - risk["lbgi_simglucose"] * risk["frac_low"]).abs().max()
    h_err = (risk["hbgi_standard"] - risk["hbgi_simglucose"] * risk["frac_high"]).abs().max()
    c.check(l_err < 1e-9 and h_err < 1e-9,
            f"standard = simglucose x fraction of low/high readings on all {len(risk)} complete days "
            f"(max error {max(l_err, h_err):.1e})")
    summ = risk.groupby(["method", "cohort"], sort=False)[["lbgi_standard", "lbgi_simglucose", "hbgi_standard", "hbgi_simglucose"]].mean()
    print("Cohort means over complete days (simglucose's windowed values overstate LBGI because they ignore in-range readings):")
    print(summ.to_string(float_format=lambda v: f"{v:.3f}"))


def main() -> int:
    config = load_config()
    results_root = DEFAULT_RESULTS
    out = io.StringIO()

    class Tee(io.TextIOBase):
        def write(self, s):
            sys.__stdout__.write(s)
            out.write(s)
            return len(s)

    c = Checker()
    with redirect_stdout(Tee()):
        print("Metric verification (eval/verify_metrics.py)")
        for method in ("basal_bolus", "pid"):
            score_method(method, results_root, config)
        days = load_day_metrics(["basal_bolus", "pid"], results_root)
        days["cohort"] = days["cohort"].astype(str)
        check_section6(days, c)
        check_against_temp_scorer(days, config, results_root, c)
        check_costs(days, results_root, c)
        risk = check_risk(days, config, results_root, c)
        check_windowed(risk, c)
        print(f"\n{'ALL CHECKS PASSED' if c.failures == 0 else f'{c.failures} CHECK(S) FAILED'}")
    report = results_root / "eval" / "verification_report.txt"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(out.getvalue(), encoding="utf-8")
    print(f"Report written to {report.relative_to(PROJECT_ROOT)}")
    return 1 if c.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
