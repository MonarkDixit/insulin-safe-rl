"""One-command offline RL pipeline for the interim report (Keegan).

    python scripts/run_offline_interim.py --workers 8            # full run (~30-45 min on a 10-core laptop)
    python scripts/run_offline_interim.py --workers 8 --skip-td3bc
    python scripts/run_offline_interim.py --quick --workers 2    # smoke test (a few minutes)

Steps (each is skipped if its output already exists, unless --force):
  1. Datasets on the 10 adult training patients, training seeds only (20 days/patient):
     runs/datasets/pid.npz and runs/datasets/capped_basal_bolus.npz
  2. Evaluate the capped basal-bolus behavior policy on eval seeds (all cohorts)
  3. Train BC (and TD3+BC, reward in_range) on each dataset -> runs/offline/<name>/model.d3
  4. Evaluate every offline policy on eval seeds (all cohorts) with eval/harness.py
  5. Score, patient-level CIs, paired comparisons vs the behavior policy, figures
  6. Write results/eval/offline_interim_summary.txt

Requires the baseline traces in results/basal_bolus and results/pid
(scripts/run_baselines.py, or the results zip).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.offline.datasets import generate  # noqa: E402
from agents.offline.train_offline import train  # noqa: E402
from eval.harness import COHORTS, compare, evaluate, score_method, summarize  # noqa: E402

BEHAVIORS = ("pid", "capped_basal_bolus")
RESULTS = PROJECT_ROOT / "results"


def log(msg: str) -> None:
    print(f"\n[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def has_results(method: str, n_expected: int) -> bool:
    path = RESULTS / method / "episodes.csv"
    return path.exists() and len(pd.read_csv(path)) >= n_expected


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    p.add_argument("--days-per-patient", type=int, default=20)
    p.add_argument("--skip-td3bc", action="store_true")
    p.add_argument("--bc-seeds", nargs="+", type=int, default=[0],
                   help="Training seeds for BC on PID data (seed 0 = bc_pid; others = bc_pid_s<seed>)")
    p.add_argument("--quick", action="store_true", help="Smoke test: 2 patients, 2 days, 2 eval seeds, short training")
    p.add_argument("--force", action="store_true", help="Redo steps even if outputs exist")
    args = p.parse_args()

    for m in ("basal_bolus", "pid"):
        if not (RESULTS / m / "episodes.csv").exists():
            sys.exit(f"Missing results/{m}: run scripts/run_baselines.py first (or unzip the baseline results).")

    quick = args.quick
    ds_dir = PROJECT_ROOT / "runs" / ("datasets_quick" if quick else "datasets")
    runs_dir = PROJECT_ROOT / "runs" / ("offline_quick" if quick else "offline")
    train_patients = ["adult#001", "adult#002"] if quick else None
    days = 2 if quick else args.days_per_patient
    eval_patients = ["adult#001", "adolescent#001", "child#001"] if quick else None
    eval_seeds = [1001, 1002] if quick else None
    n_eval = (len(eval_patients) * len(eval_seeds)) if quick else 600
    suffix = "_quick" if quick else ""
    algos = ["bc"] + ([] if args.skip_td3bc else ["td3bc"])
    steps = {"bc": 500, "td3bc": 500} if quick else {"bc": 20_000, "td3bc": 50_000}
    started = time.perf_counter()

    # 1. datasets
    for b in BEHAVIORS:
        if args.force or not (ds_dir / f"{b}.npz").exists():
            log(f"Generating dataset: {b} ({days} days x {len(train_patients or range(10))} adults, training seeds)")
            generate(b, days, train_patients, 0.0, 0, args.workers, ds_dir)
        else:
            log(f"Dataset exists, skipping: {ds_dir / (b + '.npz')}")

    # 2. capped basal-bolus on eval seeds
    cbb = "capped_basal_bolus" + suffix
    if args.force or not has_results(cbb, n_eval):
        log("Evaluating capped basal-bolus behavior policy on eval seeds (all cohorts)")
        evaluate("capped_basal_bolus", cbb, None, eval_patients, eval_seeds, args.workers)

    # 3-4. train and evaluate offline policies
    offline_methods = []
    for algo in algos:
        for b in BEHAVIORS:
            name = f"{algo}_{b}{suffix}"
            model = runs_dir / name / "model.d3"
            if args.force or not model.exists():
                log(f"Training {algo} on {b} data ({steps[algo]} gradient steps)")
                train(algo, ds_dir / f"{b}.npz", "in_range", 1.0, steps[algo], 0, name, runs_dir)
            if args.force or not has_results(name, n_eval):
                log(f"Evaluating {name} on eval seeds (all cohorts)")
                evaluate(f"d3rlpy:{model}", name, None, eval_patients, eval_seeds, args.workers)
            offline_methods.append(name)

    # 3b. extra BC training seeds on PID data (closed-loop BC is sensitive to the training run)
    bc_seed_methods = [f"bc_pid{suffix}"] if f"bc_pid{suffix}" in offline_methods else []
    for seed in args.bc_seeds:
        if seed == 0:
            continue
        name = f"bc_pid_s{seed}{suffix}"
        model = runs_dir / name / "model.d3"
        if args.force or not model.exists():
            log(f"Training bc on pid data, training seed {seed}")
            train("bc", ds_dir / "pid.npz", "in_range", 1.0, steps["bc"], seed, name, runs_dir)
        if args.force or not has_results(name, n_eval):
            log(f"Evaluating {name} on eval seeds (all cohorts)")
            evaluate(f"d3rlpy:{model}", name, None, eval_patients, eval_seeds, args.workers)
        bc_seed_methods.append(name)

    # 5. scoring, CIs, paired comparisons, figures
    log("Scoring and aggregating")
    methods = ["basal_bolus", "pid", cbb] + offline_methods
    for m in methods + [m for m in bc_seed_methods if m not in methods]:
        score_method(m, RESULTS)
    ci, counts = summarize(methods, RESULTS)
    pairs = []
    for m in offline_methods:
        behavior = "pid" if "_pid" in m else cbb
        pairs.append(compare(m, behavior, ["tir", "below_70", "below_54"], RESULTS))
    if not quick:
        pairs.append(compare("pid", cbb, ["tir", "below_70"], RESULTS))
        from eval import plots

        log("Making figures")
        plots.main([
            "--methods", *methods, "--reference", "pid",
            "--traces", "adult#001:1001", "child#008:1002",
            "--trace-methods", "pid", f"bc_pid", *(["td3bc_pid"] if "td3bc" in algos else []),
        ])

    # 6. summary
    view = ci[ci["metric"].isin(["tir", "below_70", "below_54", "above_180"])].copy()
    view["value"] = view.apply(lambda r: f"{r['mean']:.1f} [{r['lower_display']:.1f}, {r['upper']:.1f}]", axis=1)
    table = view.pivot_table(index=["method", "cohort"], columns="metric", values="value", aggfunc="first")
    table = table[["tir", "below_70", "below_54", "above_180"]]
    table = table.reindex([(m, c) for m in methods for c in COHORTS if (m, c) in table.index])
    table = table.join(counts.set_index(["method", "cohort"])[["early_terminations", "satisfied_d12_pct"]])
    paired = pd.concat(pairs, ignore_index=True)
    paired_view = paired[["method_a", "method_b", "metric", "cohort", "mean_a", "mean_b", "mean_diff", "lower", "upper",
                          "patients_a_higher", "patients_a_lower"]]
    text = (
        "OFFLINE RL INTERIM SUMMARY (preliminary)\n"
        f"runtime_minutes: {(time.perf_counter() - started) / 60:.1f}\n\n"
        "Cohort means [95% CI across patient means]\n"
        f"{table.to_string()}\n\n"
        "Paired per-patient differences (a - b), 95% CI\n"
        f"{paired_view.to_string(index=False, float_format=lambda v: f'{v:.2f}')}\n"
    )
    if len(bc_seed_methods) > 1:
        from eval.harness import load_day_metrics
        from eval.stats import across_train_seeds, cohort_summary

        days_bc = load_day_metrics(bc_seed_methods, RESULTS)
        days_bc["train_seed"] = days_bc["method"]
        days_bc["method"] = "bc_pid (all seeds)"
        spread = across_train_seeds(days_bc, ("tir", "below_70", "below_54"))
        pooled = cohort_summary(days_bc, ("tir", "below_70", "below_54"))
        per_seed = (
            load_day_metrics(bc_seed_methods, RESULTS)
            .groupby(["method", "cohort"], sort=False)[["tir", "below_70", "terminated_early"]]
            .agg({"tir": "mean", "below_70": "mean", "terminated_early": "sum"})
        )
        text += (
            f"\nBC on PID data across {len(bc_seed_methods)} training seeds ({', '.join(bc_seed_methods)})\n"
            f"Per training seed (cohort mean; early_terminations = days):\n{per_seed.to_string(float_format=lambda v: f'{v:.1f}')}\n\n"
            f"Spread across training seeds:\n{spread.to_string(index=False, float_format=lambda v: f'{v:.2f}')}\n\n"
            "Pooled (patient means averaged over seeds, 95% CI across patients):\n"
            f"{pooled[['cohort', 'metric', 'mean', 'lower_display', 'upper']].to_string(index=False, float_format=lambda v: f'{v:.2f}')}\n"
        )
    out = RESULTS / "eval" / f"offline_interim_summary{suffix}.txt"
    out.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"Summary written to {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
