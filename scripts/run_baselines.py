import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from envs import make_core_env
from envs.config import load_config
from baselines import BasalBolusPolicy, PIDPolicy


TRACE_COLUMNS = (
    "step",
    "time",
    "bg",
    "cgm",
    "insulin",
    "meal",
    "reward",
    "cost",
)
EPISODE_COLUMNS = (
    "method",
    "cohort",
    "patient",
    "seed",
    "length",
    "terminated_early",
    "total_reward",
    "total_cost",
)


def cohort_for(patient_name: str) -> str:
    return patient_name.split("#", maxsplit=1)[0]


def make_policy(method: str, config: dict[str, Any]):
    if method == "basal_bolus":
        return BasalBolusPolicy(target=config["pid"]["target"])
    if method == "pid":
        gains = config["pid"]
        return PIDPolicy(
            gains["kp"],
            gains["ki"],
            gains["kd"],
            target=gains["target"],
            action_cap_multiplier=config["action_cap_multiplier"],
        )
    raise ValueError(f"Unknown baseline method: {method}")


def run_episode(
    task: tuple[str, str, int, dict[str, Any], str],
) -> dict[str, Any]:
    method, patient_name, seed, config, results_root_text = task
    cohort = cohort_for(patient_name)
    env = make_core_env(patient_name, "in_range", config)
    policy = make_policy(method, config)
    observation, info = env.reset(seed=seed)
    policy.reset()

    trace_rows = []
    total_reward = 0.0
    total_cost = 0.0
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = policy(observation, info)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        total_cost += float(info["cost"])
        trace_rows.append(
            {
                "step": info["step"],
                "time": info["time"].isoformat(),
                "bg": info["bg"],
                "cgm": info["cgm"],
                "insulin": info["insulin_delivered"],
                "meal": info["meal"],
                "reward": reward,
                "cost": info["cost"],
            }
        )

    trace_path = (
        Path(results_root_text)
        / method
        / cohort
        / f"{patient_name}_seed{seed}.csv"
    )
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", newline="", encoding="utf-8") as trace_file:
        writer = csv.DictWriter(trace_file, fieldnames=TRACE_COLUMNS)
        writer.writeheader()
        writer.writerows(trace_rows)

    bg = np.asarray([float(row["bg"]) for row in trace_rows])
    return {
        "episode": {
            "method": method,
            "cohort": cohort,
            "patient": patient_name,
            "seed": seed,
            "length": len(trace_rows),
            "terminated_early": bool(info["terminated_early"]),
            "total_reward": total_reward,
            "total_cost": total_cost,
        },
        "summary": {
            "method": method,
            "cohort": cohort,
            "steps": len(bg),
            "in_range": int(np.sum((bg >= 70) & (bg <= 180))),
            "below_70": int(np.sum(bg < 70)),
            "below_54": int(np.sum(bg < 54)),
            "above_180": int(np.sum(bg > 180)),
            "above_250": int(np.sum(bg > 250)),
            "terminated_early": int(bool(info["terminated_early"])),
        },
    }


def write_episode_files(
    results: list[dict[str, Any]],
    results_root: Path,
    methods: list[str],
) -> None:
    for method in methods:
        rows = [
            result["episode"]
            for result in results
            if result["episode"]["method"] == method
        ]
        rows.sort(key=lambda row: (row["cohort"], row["patient"], row["seed"]))
        output_path = results_root / method / "episodes.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(
                output_file,
                fieldnames=EPISODE_COLUMNS,
            )
            writer.writeheader()
            writer.writerows(rows)


def print_sanity_summary(results: list[dict[str, Any]]) -> None:
    grouped: dict[tuple[str, str], dict[str, int]] = {}
    for result in results:
        summary = result["summary"]
        key = (summary["method"], summary["cohort"])
        totals = grouped.setdefault(
            key,
            {
                "steps": 0,
                "in_range": 0,
                "below_70": 0,
                "below_54": 0,
                "above_180": 0,
                "above_250": 0,
                "terminated_early": 0,
                "episodes": 0,
            },
        )
        for metric in (
            "steps",
            "in_range",
            "below_70",
            "below_54",
            "above_180",
            "above_250",
            "terminated_early",
        ):
            totals[metric] += summary[metric]
        totals["episodes"] += 1

    print("TEMPORARY SANITY-CHECK METRICS (final metrics owned by evaluation)")
    for (method, cohort), totals in sorted(grouped.items()):
        steps = totals["steps"]
        print(
            f"{method}/{cohort}: episodes={totals['episodes']}, "
            f"TIR={100 * totals['in_range'] / steps:.6f}%, "
            f"below70={100 * totals['below_70'] / steps:.6f}%, "
            f"below54={100 * totals['below_54'] / steps:.6f}%, "
            f"above180={100 * totals['above_180'] / steps:.6f}%, "
            f"above250={100 * totals['above_250'] / steps:.6f}%, "
            f"early_terminations={totals['terminated_early']}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline evaluations.")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 1, 8),
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=("basal_bolus", "pid"),
        default=["basal_bolus", "pid"],
    )
    parser.add_argument("--patients", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    all_patients = config["patients"]["train"] + config["patients"]["test"]
    patients = args.patients or all_patients
    seeds = args.seeds or config["eval_seeds"]

    unknown_patients = set(patients) - set(all_patients)
    if unknown_patients:
        raise ValueError(f"Unknown patients: {sorted(unknown_patients)}")
    non_eval_seeds = set(seeds) - set(config["eval_seeds"])
    if non_eval_seeds:
        raise ValueError(f"Seeds are not eval seeds: {sorted(non_eval_seeds)}")

    results_root = PROJECT_ROOT / "results"
    tasks = [
        (method, patient, seed, config, str(results_root))
        for method in args.methods
        for patient in patients
        for seed in seeds
    ]

    started_at = time.perf_counter()
    if args.workers == 1:
        results = [run_episode(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(run_episode, tasks))
    elapsed = time.perf_counter() - started_at

    write_episode_files(results, results_root, args.methods)
    print_sanity_summary(results)
    print(f"runs: {len(tasks)}")
    print(f"workers: {args.workers}")
    print(f"runtime_seconds: {elapsed:.6f}")
    print(f"runs_per_second: {len(tasks) / elapsed:.6f}")


if __name__ == "__main__":
    main()
