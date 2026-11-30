"""Final offline RL runs (Keegan, Task 2 and Task 5.2): one command, adults only.

    python scripts/run_final_offline.py --workers 8
    python scripts/run_final_offline.py --quick --workers 4      # smoke test (about 2 minutes)

Task 2, Ki = 0 test (does PID's integral term explain why BC cannot imitate PID?):
  1. evaluate the behavior pid_noki (PID with ki = 0) on adults, eval seeds
  2. dataset runs/datasets/pid_noki.npz: 20 days x 10 adults, training seeds (same size as the PID dataset)
  3. BC with the same settings as bc_pid (20,000 steps, seed 0) -> bc_pid_noki, evaluated on adults

Task 5.2, noisy PID data (does action noise give BC and offline RL the coverage they lacked?):
  4. dataset runs/datasets/pid_noise0.1.npz: PID with Gaussian noise (std 0.1) on the agent action
  5. BC (20,000 steps) and TD3+BC (50,000 steps), the interim settings, and CQL, all reward in_range
     -> bc_pid_noise, td3bc_pid_noise, cql_pid_noise, evaluated on adults.
     CQL is about 10x slower per step than TD3+BC on CPU, so it runs 20,000 steps (--cql-steps) with
     4 PyTorch threads (--cql-threads) instead of the 50,000-step default: a time-budget deviation,
     recorded in its meta.json and in the summary. --skip-cql leaves it out.

Then exports the 5 methods to report_assets/methods/ (scripts/export_report_assets.py) and writes
results/eval/final_offline_summary.txt with the Task 2 comparison (pid vs bc_pid, pid_noki vs bc_pid_noki:
TIR, below 70, early terminations, BC train MAE) and the noisy-data results with paired differences vs pid.
pid and bc_pid are read from report_assets/methods/ (already on main).

Each step is skipped if its output already exists, unless --force.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.offline.datasets import generate  # noqa: E402
from agents.offline.train_offline import train  # noqa: E402
from eval.harness import evaluate, load_day_metrics  # noqa: E402
from eval.stats import cohort_summary, paired_comparison  # noqa: E402

RESULTS = PROJECT_ROOT / "results"
ASSETS = PROJECT_ROOT / "report_assets" / "methods"
NOISE_STD = 0.1
EXPORTS = ["pid_noki", "bc_pid_noki", "bc_pid_noise", "td3bc_pid_noise", "cql_pid_noise"]


def log(msg: str) -> None:
    print(f"\n[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def has_results(method: str, n_expected: int) -> bool:
    path = RESULTS / method / "episodes.csv"
    return path.exists() and len(pd.read_csv(path)) >= n_expected


def bc_mae(run_dir: Path) -> float | None:
    meta = run_dir / "meta.json"
    return json.loads(meta.read_text())["train_action_mae_on_dataset"] if meta.exists() else None


def adult_row(days: pd.DataFrame, method: str) -> dict:
    g = days[(days["method"] == method) & (days["cohort"] == "adult")]
    ci = cohort_summary(g, ("tir", "below_70", "below_54")).set_index("metric")

    def cell(m):
        r = ci.loc[m]
        return f"{r['mean']:.1f} [{max(r['lower'], 0):.1f}, {r['upper']:.1f}]"

    return {"method": method, "adult_days": len(g), "TIR %": cell("tir"), "below 70 %": cell("below_70"),
            "below 54 %": cell("below_54"), "early terminations": int(g["terminated_early"].sum()),
            "early low/high": f"{int((g['termination_direction'] == 'low').sum())}/"
                              f"{int((g['termination_direction'] == 'high').sum())}"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    p.add_argument("--quick", action="store_true", help="Smoke test: 2 adults, 2 days, 2 eval seeds, short training, no export")
    p.add_argument("--force", action="store_true", help="Redo steps even if outputs exist")
    p.add_argument("--cql-steps", type=int, default=20_000, help="CQL gradient steps (default 20,000)")
    p.add_argument("--cql-threads", type=int, default=4, help="PyTorch threads for CQL training (default 4)")
    p.add_argument("--skip-cql", action="store_true", help="Leave CQL out (training, evaluation, export)")
    args = p.parse_args()

    quick = args.quick
    sfx = "_quick" if quick else ""
    ds_dir = PROJECT_ROOT / "runs" / ("datasets_quick" if quick else "datasets")
    runs_dir = PROJECT_ROOT / "runs" / ("offline_quick" if quick else "offline")
    train_patients = ["adult#001", "adult#002"] if quick else None
    days_pp = 2 if quick else 20
    eval_patients = ["adult#001", "adult#002"] if quick else None
    eval_cohorts = None if quick else ["adult"]
    eval_seeds = [1001, 1002] if quick else None
    n_eval = 4 if quick else 200
    steps = {"bc": 300, "td3bc": 300, "cql": 300} if quick else {"bc": 20_000, "td3bc": 50_000, "cql": args.cql_steps}
    algos = ("bc", "td3bc") if args.skip_cql else ("bc", "td3bc", "cql")
    exports = [e for e in EXPORTS if not (args.skip_cql and e.startswith("cql"))]
    started = time.perf_counter()

    if not quick:
        for m in ("pid", "bc_pid"):
            if not (ASSETS / m / "day_metrics.csv").exists():
                sys.exit(f"Missing report_assets/methods/{m}: pull main first (it is needed for the comparison).")

    # Task 2: behavior, dataset, BC
    m = "pid_noki" + sfx
    if args.force or not has_results(m, n_eval):
        log("Evaluating the pid_noki behavior (PID, ki = 0) on adults, eval seeds")
        evaluate("pid_noki", m, eval_cohorts, eval_patients, eval_seeds, args.workers)
    datasets = {"pid_noki": ("pid_noki", 0.0), f"pid_noise{NOISE_STD:g}": ("pid", NOISE_STD)}
    for name, (behavior, noise) in datasets.items():
        if args.force or not (ds_dir / f"{name}.npz").exists():
            log(f"Generating dataset {name} ({days_pp} days per adult, training seeds, noise std {noise:g})")
            generate(behavior, days_pp, train_patients, noise, 0, args.workers, ds_dir, name)
        else:
            log(f"Dataset exists, skipping: {ds_dir / (name + '.npz')}")

    jobs = [("bc", "pid_noki", "bc_pid_noki")] + [
        (algo, f"pid_noise{NOISE_STD:g}", f"{algo}_pid_noise") for algo in algos
    ]
    for algo, dataset, name in jobs:
        run_name = name + sfx
        model = runs_dir / run_name / "model.d3"
        if args.force or not model.exists():
            log(f"Training {algo} on {dataset} ({steps[algo]} gradient steps, seed 0, reward in_range)")
            train(algo, ds_dir / f"{dataset}.npz", "in_range", 1.0, steps[algo], 0, run_name, runs_dir,
                  threads=args.cql_threads if algo == "cql" else 1)
        if args.force or not has_results(run_name, n_eval):
            log(f"Evaluating {run_name} on adults, eval seeds")
            evaluate(f"d3rlpy:{model}", run_name, eval_cohorts, eval_patients, eval_seeds, args.workers)

    # Export (full run only)
    if not quick:
        for name in exports:
            log(f"Exporting {name} to report_assets/methods/{name}")
            cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "export_report_assets.py"), "--method", name, "--name", name]
            if (ASSETS / name).exists():
                cmd.append("--force")
            subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)

    # Summary
    root = RESULTS if quick else ASSETS
    names = [n + sfx for n in exports] if quick else ["pid", "bc_pid"] + exports
    days = load_day_metrics(names, root)
    mae = {n: bc_mae(runs_dir / (n + sfx)) for n in ("bc_pid_noki", "bc_pid_noise", "td3bc_pid_noise", "cql_pid_noise")}
    mae["bc_pid"] = bc_mae(PROJECT_ROOT / "runs" / "offline" / "bc_pid")

    task2 = [n for n in (["pid", "bc_pid"] if not quick else []) + ["pid_noki" + sfx, "bc_pid_noki" + sfx]]
    t2 = pd.DataFrame([adult_row(days, n) for n in task2])
    t2["BC train MAE"] = t2["method"].map(lambda n: mae.get(n.replace(sfx, "") if sfx else n))
    noise_names = [f"{a}_pid_noise{sfx}" for a in algos]
    t5 = pd.DataFrame([adult_row(days, n) for n in noise_names])
    t5["train MAE"] = t5["method"].map(lambda n: mae.get(n.replace(sfx, "") if sfx else n))

    paired_rows = []
    if not quick:
        for a, b in [("bc_pid", "pid"), ("bc_pid_noki", "pid_noki"), ("pid_noki", "pid"),
                     *[(f"{a}_pid_noise", "pid") for a in algos], ("bc_pid_noise", "bc_pid")]:
            for metric in ("tir", "below_70"):
                s, _ = paired_comparison(days, a, b, metric, "adult")
                paired_rows.append({"a": a, "b": b, "metric": metric, "mean_a": s["mean_a"], "mean_b": s["mean_b"],
                                    "diff (a - b)": s["mean_diff"], "lower": s["lower"], "upper": s["upper"],
                                    "patients a higher": s["patients_a_higher"]})
    paired = pd.DataFrame(paired_rows)

    pd.set_option("display.width", 220)
    text = (
        f"FINAL OFFLINE RUNS (adults, eval seeds{'; QUICK SMOKE TEST, numbers meaningless' if quick else ''})\n"
        f"runtime_minutes: {(time.perf_counter() - started) / 60:.1f}\n\n"
        "Task 2: Ki = 0 test. If BC imitates the no-integral PID much better than PID, the integral-term "
        "hypothesis is supported.\n"
        f"{t2.to_string(index=False)}\n\n"
        f"Task 5.2: noisy PID data (Gaussian noise std {NOISE_STD:g} on the agent action). Training steps: "
        f"BC {steps['bc']}, TD3+BC {steps['td3bc']}" + ("" if args.skip_cql else f", CQL {steps['cql']} (reduced from the 50,000 default for time)") + "\n"
        f"{t5.to_string(index=False)}\n"
    )
    if len(paired):
        text += ("\nPaired per-patient differences on adults (a - b, percentage points, 95% CI, n = 10)\n"
                 f"{paired.to_string(index=False, float_format=lambda v: f'{v:.2f}')}\n")
    out = RESULTS / "eval" / f"final_offline_summary{sfx}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"Summary written to {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
