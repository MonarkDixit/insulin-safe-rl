"""Reproduce the project's reported results with one command.

    python3.10 reproduce.py                    # quick: set up, test, rerun every model on 9 test days each (~15 min)
    python3.10 reproduce.py --level core       # rerun every model on all 200 adult test days (~2 h)
    python3.10 reproduce.py --level core --all-cohorts   # ... and on teens and children (~5-6 h)
    python3.10 reproduce.py --level full       # retrain every model, then evaluate (~10-12 h)
    python3.10 reproduce.py --methods pid ppo_risk_s1    # any level, only some methods

On Windows use ``py -3.10 reproduce.py``.

What it does:
  1. Setup: creates .venv (Python 3.10) if needed, installs simglucose 0.2.11 and
     requirements.txt, then reruns itself inside .venv. Skipped when already done.
  2. Unit tests (pytest).
  3. Inference: evaluates the baselines and every trained model in models/ on the
     held-out test days (eval seeds 1001-1020) through the same harness used for the report.
  4. Comparison: checks the fresh per-day results against report_assets/methods/,
     which hold the numbers behind every table and figure in the report.

quick and core rerun the committed models, so every time-based metric (time in range,
below 70/54, above 180/250, daily cost) must match the report exactly; LBGI/HBGI may
differ by floating-point noise (< 0.01) between computers.
full retrains every model from its recorded settings first; on a different computer,
training can differ slightly, so full checks that each method's fresh mean falls
inside the reported 95% confidence interval.

Output goes to reproduce_output/<level>/ (comparison.csv and the raw evaluation results).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path, PureWindowsPath

REPO = Path(__file__).resolve().parent
VENV = REPO / ".venv"
VENV_PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
READY_MARKER = VENV / ".reproduce_ready"
METHODS_DIR = REPO / "report_assets" / "methods"
MODELS_DIR = REPO / "models"

BASELINES = ("basal_bolus", "pid", "capped_basal_bolus", "pid_noki")
QUICK_PATIENTS = ("adult#001", "adult#004", "adult#007")
QUICK_SEEDS = (1001, 1002, 1003)
# Time-in-range style metrics and daily cost must agree to 1e-6. LBGI/HBGI may differ in the
# 5th decimal across CPUs: neural-network outputs carry tiny floating-point differences that
# move glucose by up to ~1e-3 mg/dL without changing any time-based metric.
PERCENT_METRICS = ("tir", "below_70", "below_54", "above_180", "above_250", "total_cost")
RISK_METRICS = ("lbgi", "hbgi")
PERCENT_TOLERANCE = 1e-6
RISK_TOLERANCE = 1e-2

# Offline datasets (20 days x 10 training adults, training seeds) and models, as in the report.
OFFLINE_DATASETS = {  # name: (behavior policy, action noise std)
    "pid": ("pid", 0.0),
    "capped_basal_bolus": ("capped_basal_bolus", 0.0),
    "pid_noki": ("pid_noki", 0.0),
    "pid_noise0.1": ("pid", 0.1),
}
OFFLINE_MODELS = {  # method: (algorithm, dataset, gradient steps, training seed)
    "bc_pid": ("bc", "pid", 20_000, 0),
    "bc_pid_s1": ("bc", "pid", 20_000, 1),
    "bc_pid_s2": ("bc", "pid", 20_000, 2),
    "bc_pid_s3": ("bc", "pid", 20_000, 3),
    "bc_pid_s4": ("bc", "pid", 20_000, 4),
    "td3bc_pid": ("td3bc", "pid", 50_000, 0),
    "bc_capped_bb": ("bc", "capped_basal_bolus", 20_000, 0),
    "td3bc_capped_bb": ("td3bc", "capped_basal_bolus", 50_000, 0),
    "bc_pid_noki": ("bc", "pid_noki", 20_000, 0),
    "bc_pid_noise": ("bc", "pid_noise0.1", 20_000, 0),
    "td3bc_pid_noise": ("td3bc", "pid_noise0.1", 50_000, 0),
    "cql_pid_noise": ("cql", "pid_noise0.1", 20_000, 0),
}


def log(msg: str) -> None:
    print(f"\n[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# 1. Environment setup
# ---------------------------------------------------------------------------


def _requirements_hash() -> str:
    return hashlib.sha256((REPO / "requirements.txt").read_bytes()).hexdigest()


def _python310() -> list[str]:
    if sys.version_info[:2] == (3, 10):
        return [sys.executable]
    if os.name == "nt" and shutil.which("py"):
        return ["py", "-3.10"]
    found = shutil.which("python3.10")
    if found:
        return [found]
    sys.exit("Python 3.10 is required. Install it, then run: python3.10 reproduce.py")


def _in_venv() -> bool:
    return Path(sys.prefix).resolve() == VENV.resolve()


def setup_environment() -> None:
    """Create and populate .venv, then rerun this script inside it."""
    if not VENV_PYTHON.exists():
        log("Creating .venv (Python 3.10)")
        subprocess.run([*_python310(), "-m", "venv", str(VENV)], check=True)
    ready = READY_MARKER.exists() and READY_MARKER.read_text().strip() == _requirements_hash()
    if not ready:
        pip = [str(VENV_PYTHON), "-m", "pip", "install"]
        log("Installing simglucose 0.2.11 (first, so its own dependencies resolve)")
        subprocess.run([*pip, "simglucose==0.2.11"], check=True)
        log("Installing pinned project requirements")
        subprocess.run([*pip, "-r", str(REPO / "requirements.txt")], check=True)
        subprocess.run([*pip, "pytest"], check=True)
        READY_MARKER.write_text(_requirements_hash())
    else:
        log(".venv is ready, skipping installation")
    log("Continuing inside .venv")
    code = subprocess.call([str(VENV_PYTHON), str(REPO / "reproduce.py"), *sys.argv[1:]], cwd=REPO)
    sys.exit(code)


# ---------------------------------------------------------------------------
# 2-4. Tests, inference, comparison (run inside .venv)
# ---------------------------------------------------------------------------


def run_tests() -> bool:
    log("Running unit tests")
    return subprocess.call([sys.executable, "-m", "pytest", "tests", "-q"], cwd=REPO) == 0


def reported_methods() -> list[str]:
    return sorted(p.name for p in METHODS_DIR.iterdir() if (p / "day_metrics.csv").exists())


def committed_spec(method: str) -> str | None:
    """Harness policy spec for a reported method, or None if its model is not in models/."""
    if method in BASELINES:
        return method
    folder = MODELS_DIR / method
    if (folder / "final_model.zip").exists():
        return f"sb3:{folder}"
    if (folder / "model.d3").exists():
        return f"d3rlpy:{folder / 'model.d3'}"
    return None


def reported_days(method: str):
    import pandas as pd

    return pd.read_csv(METHODS_DIR / method / "day_metrics.csv")


def evaluate_method(spec: str, method: str, level: str, all_cohorts: bool, workers: int, results: Path):
    from eval.harness import evaluate

    reported = reported_days(method)
    if level == "quick":
        patients = [p for p in QUICK_PATIENTS if p in set(reported["patient"])]
        return evaluate(spec, method, None, patients, list(QUICK_SEEDS), workers, results)
    cohorts = sorted(reported["cohort"].unique()) if all_cohorts else ["adult"]
    cohorts = [c for c in cohorts if c in set(reported["cohort"])]
    return evaluate(spec, method, cohorts, None, None, workers, results)


def compare(method: str, fresh, level: str) -> dict:
    """Per-day comparison with the reported results for the same patients and days."""
    from eval.stats import cohort_summary

    reported = reported_days(method)
    keys = ["cohort", "patient", "seed"]
    joined = fresh.merge(reported, on=keys, suffixes=("_new", "_reported"))
    row = {"method": method, "days": len(joined)}
    row["tir_new"] = joined["tir_new"].mean()
    row["tir_reported"] = joined["tir_reported"].mean()
    row["below_70_new"] = joined["below_70_new"].mean()
    row["below_70_reported"] = joined["below_70_reported"].mean()
    def max_diff(metrics):
        return max((joined[f"{m}_new"] - joined[f"{m}_reported"]).abs().max() for m in metrics)

    row["max_diff_percent_metrics"] = max_diff(PERCENT_METRICS)
    row["max_diff_risk_index"] = max_diff(RISK_METRICS)
    if level != "full":
        same = row["max_diff_percent_metrics"] <= PERCENT_TOLERANCE and row["max_diff_risk_index"] <= RISK_TOLERANCE
        row["status"] = "MATCH" if same else "DIFFERS"
        return row
    # Retrained models: is the fresh adult mean inside the reported 95% CI?
    adults = reported[reported["cohort"] == "adult"]
    ci = cohort_summary(adults, ("tir",)).set_index("metric").loc["tir"]
    new_mean = fresh.loc[fresh["cohort"] == "adult", "tir"].mean()
    row["reported_tir_ci"] = f"[{ci['lower']:.1f}, {ci['upper']:.1f}]"
    row["status"] = "WITHIN CI" if ci["lower"] <= new_mean <= ci["upper"] else "OUTSIDE CI"
    return row


# ---------------------------------------------------------------------------
# Full level: retrain from the recorded settings
# ---------------------------------------------------------------------------


def _ppo_command(cli_args: dict) -> list[str]:
    cmd = [sys.executable, str(REPO / "scripts" / "train_ppo.py"), "--no-wandb"]
    simple = ("reward", "total_timesteps", "run_seed", "n_steps", "batch_size", "n_epochs",
              "learning_rate", "gamma", "gae_lambda", "ent_coef", "log_std_init", "torch_threads")
    for key in simple:
        if cli_args.get(key) is not None:
            cmd += [f"--{key.replace('_', '-')}", str(cli_args[key])]
    transform = cli_args.get("transform") or "identity"
    cmd += ["--transform", transform]
    if transform == "fixed_penalty":
        cmd += ["--penalty-lambda", str(cli_args["penalty_lambda"])]
    if transform == "lagrangian":
        cmd += ["--cost-limit", str(cli_args["cost_limit"]),
                "--lambda-init", str(cli_args.get("lambda_init", 0.0)),
                "--lambda-lr", str(cli_args.get("lambda_lr", 0.01))]
    elif cli_args.get("cost_limit") is not None:
        cmd += ["--cost-limit", str(cli_args["cost_limit"])]
    if cli_args.get("patients"):
        cmd += ["--patients", *cli_args["patients"]]
    return cmd


def retrain(method: str, dry_run: bool) -> str | None:
    """Retrain one reported method; return the harness spec of the new model."""
    import yaml

    if method in BASELINES:
        return method
    if method in OFFLINE_MODELS:
        algo, dataset, steps, seed = OFFLINE_MODELS[method]
        datasets_dir = REPO / "runs" / "reproduce" / "datasets"
        models_dir = REPO / "runs" / "reproduce" / "offline"
        model = models_dir / method / "model.d3"
        if dry_run:
            print(f"  {method}: {algo} on {dataset}, {steps} steps, seed {seed}")
            return None
        if not (datasets_dir / f"{dataset}.npz").exists():
            from agents.offline.datasets import generate

            behavior, noise = OFFLINE_DATASETS[dataset]
            log(f"Logging dataset {dataset} (behavior {behavior}, noise {noise})")
            generate(behavior, 20, None, noise, 0, min(os.cpu_count() or 1, 8), datasets_dir, dataset)
        if not model.exists():
            from agents.offline.train_offline import train

            log(f"Training {method}: {algo}, {steps} steps, seed {seed}")
            train(algo, datasets_dir / f"{dataset}.npz", "in_range", 1.0, steps, seed, method, models_dir,
                  threads=4 if algo == "cql" else 1)
        return f"d3rlpy:{model}"
    info = yaml.safe_load((METHODS_DIR / method / "run_info.yaml").read_text(encoding="utf-8"))
    if not info.get("cli_args"):
        print(f"  {method}: no recorded training settings, skipped")
        return None
    cmd = _ppo_command(info["cli_args"])
    if dry_run:
        print(f"  {method}: {' '.join(cmd[2:])}")
        return None
    runs = REPO / "runs"
    before = set(runs.iterdir()) if runs.exists() else set()
    log(f"Training {method}")
    subprocess.run(cmd, cwd=REPO, check=True)
    new_dirs = [p for p in runs.iterdir() if p not in before and (p / "final_model.zip").exists()]
    if len(new_dirs) != 1:
        raise RuntimeError(f"Could not identify the new run directory for {method}")
    return f"sb3:{new_dirs[0]}"


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--level", choices=("quick", "core", "full"), default="quick")
    parser.add_argument("--all-cohorts", action="store_true",
                        help="core/full: evaluate on every cohort reported for a method, not only adults")
    parser.add_argument("--methods", nargs="+", help="Only these reported methods (default: all)")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--skip-setup", action="store_true", help="Use the current Python environment as is")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="full: list what would be retrained")
    args = parser.parse_args()

    if not args.skip_setup and not _in_venv():
        setup_environment()  # reruns this script inside .venv and exits

    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    import pandas as pd

    started = time.perf_counter()
    out = REPO / "reproduce_output" / args.level
    results = out / "results"
    results.mkdir(parents=True, exist_ok=True)

    tests_ok = True if args.skip_tests else run_tests()

    methods = args.methods or reported_methods()
    unknown = sorted(set(methods) - set(reported_methods()))
    if unknown:
        sys.exit(f"Not reported methods: {unknown}")

    rows, not_run = [], []
    if args.level == "full" and args.dry_run:
        log("Full level, dry run: models that would be retrained")
        for method in methods:
            retrain(method, dry_run=True)
        return

    log(f"Level {args.level}: evaluating {len(methods)} reported methods")
    for method in methods:
        spec = retrain(method, dry_run=False) if args.level == "full" else committed_spec(method)
        if spec is None:
            not_run.append(method)
            continue
        log(f"Evaluating {method}")
        fresh = evaluate_method(spec, method, args.level, args.all_cohorts, args.workers, results)
        rows.append(compare(method, fresh, args.level))

    table = pd.DataFrame(rows)
    table.to_csv(out / "comparison.csv", index=False)
    pd.set_option("display.width", 200)
    log("Results: fresh run vs report (time in range and below 70 in %, averaged over the days compared)")
    if not table.empty:
        print(table.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    if not_run:
        print(f"\nNot rerun (trained model not in models/): {', '.join(not_run)}")
        print("Their reported per-day results are in report_assets/methods/.")

    good = {"MATCH", "WITHIN CI"}
    passed = int(table["status"].isin(good).sum()) if not table.empty else 0
    print(f"\nTests: {'passed' if tests_ok else 'FAILED'}")
    print(f"Methods reproduced: {passed} of {len(table)} rerun ({len(not_run)} without a committed model)")
    print(f"Details: {out.relative_to(REPO) / 'comparison.csv'}")
    print(f"Total time: {(time.perf_counter() - started) / 60:.1f} min")
    sys.exit(0 if tests_ok and passed == len(table) else 1)


if __name__ == "__main__":
    main()
