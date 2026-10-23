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
SUMMARY_COLUMNS = (
    "method",
    "cohort",
    "episodes",
    "time_in_range_pct",
    "below_70_pct",
    "below_54_pct",
    "above_180_pct",
    "above_250_pct",
    "early_terminations",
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


def score_trace(
    method: str,
    cohort: str,
    patient_name: str,
    seed: int,
    bg: np.ndarray,
    config: dict[str, Any],
) -> dict[str, Any]:
    horizon = int(config["steps_per_episode"])
    if len(bg) > horizon:
        raise ValueError(f"Trace has more than {horizon} policy steps")
    remaining_steps = horizon - len(bg)
    termination_direction = None
    if remaining_steps:
        if bg[-1] > float(config["terminate_above"]):
            termination_direction = "high"
        elif bg[-1] < float(config["terminate_below"]):
            termination_direction = "low"
        else:
            raise RuntimeError("Short trace has no threshold direction")

    below_70 = int(np.sum(bg < 70))
    below_54 = int(np.sum(bg < 54))
    above_180 = int(np.sum(bg > 180))
    above_250 = int(np.sum(bg > 250))
    if termination_direction == "high":
        above_180 += remaining_steps
        above_250 += remaining_steps
    elif termination_direction == "low":
        below_70 += remaining_steps
        below_54 += remaining_steps

    return {
        "method": method,
        "cohort": cohort,
        "patient": patient_name,
        "seed": seed,
        "steps": horizon,
        "in_range": int(np.sum((bg >= 70) & (bg <= 180))),
        "below_70": below_70,
        "below_54": below_54,
        "above_180": above_180,
        "above_250": above_250,
        "terminated_early": int(remaining_steps > 0),
        "termination_direction": termination_direction,
    }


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
        "summary": score_trace(
            method,
            cohort,
            patient_name,
            seed,
            bg,
            config,
        ),
    }


def load_existing_results(
    methods: list[str],
    patients: list[str],
    seeds: list[int],
    config: dict[str, Any],
    results_root: Path,
) -> list[dict[str, Any]]:
    horizon = int(config["steps_per_episode"])
    results = []
    for method in methods:
        for patient_name in patients:
            cohort = cohort_for(patient_name)
            for seed in seeds:
                path = (
                    results_root
                    / method
                    / cohort
                    / f"{patient_name}_seed{seed}.csv"
                )
                with path.open(newline="", encoding="utf-8") as trace_file:
                    rows = [
                        row
                        for row in csv.DictReader(trace_file)
                        if 1 <= int(row["step"]) <= horizon
                    ]
                bg = np.asarray([float(row["bg"]) for row in rows])
                results.append(
                    {
                        "summary": score_trace(
                            method,
                            cohort,
                            patient_name,
                            seed,
                            bg,
                            config,
                        )
                    }
                )
    return results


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


def summarize_results(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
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

    rows = []
    for (method, cohort), totals in sorted(grouped.items()):
        steps = totals["steps"]
        rows.append(
            {
                "method": method,
                "cohort": cohort,
                "episodes": totals["episodes"],
                "time_in_range_pct": 100 * totals["in_range"] / steps,
                "below_70_pct": 100 * totals["below_70"] / steps,
                "below_54_pct": 100 * totals["below_54"] / steps,
                "above_180_pct": 100 * totals["above_180"] / steps,
                "above_250_pct": 100 * totals["above_250"] / steps,
                "early_terminations": totals["terminated_early"],
            }
        )
    return rows


def write_temp_summary(rows: list[dict[str, Any]], path: Path) -> None:
    replaced_methods = {str(row["method"]) for row in rows}
    preserved_rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as existing_file:
            preserved_rows = [
                row
                for row in csv.DictReader(existing_file)
                if row["method"] not in replaced_methods
            ]
    combined_rows = preserved_rows + rows
    combined_rows.sort(key=lambda row: (row["method"], row["cohort"]))
    with path.open("w", newline="", encoding="utf-8") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        writer.writerows(combined_rows)


def print_sanity_summary(
    rows: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> None:
    print("TEMPORARY SANITY-CHECK METRICS (final metrics owned by evaluation)")
    for row in rows:
        print(
            f"{row['method']}/{row['cohort']}: "
            f"episodes={row['episodes']}, "
            f"TIR={row['time_in_range_pct']:.6f}%, "
            f"below70={row['below_70_pct']:.6f}%, "
            f"below54={row['below_54_pct']:.6f}%, "
            f"above180={row['above_180_pct']:.6f}%, "
            f"above250={row['above_250_pct']:.6f}%, "
            f"early_terminations={row['early_terminations']}"
        )
    print("EARLY TERMINATIONS")
    early = [
        result["summary"]
        for result in results
        if result["summary"]["terminated_early"]
    ]
    if not early:
        print("none")
    for item in sorted(
        early,
        key=lambda value: (
            value["method"],
            value["cohort"],
            value["patient"],
            value["seed"],
        ),
    ):
        print(
            f"{item['method']}/{item['patient']}/seed{item['seed']}: "
            f"{item['termination_direction']}"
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
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Recompute summaries from existing traces without simulation.",
    )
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
    if args.summary_only:
        results = load_existing_results(
            args.methods,
            patients,
            seeds,
            config,
            results_root,
        )
    elif args.workers == 1:
        results = [run_episode(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(run_episode, tasks))
    elapsed = time.perf_counter() - started_at

    if not args.summary_only:
        write_episode_files(results, results_root, args.methods)
    summary_rows = summarize_results(results)
    write_temp_summary(summary_rows, results_root / "summary_temp.csv")
    print_sanity_summary(summary_rows, results)
    print(f"runs: {len(tasks)}")
    print(f"workers: {args.workers}")
    print(f"summary_only: {args.summary_only}")
    print(f"runtime_seconds: {elapsed:.6f}")
    print(f"runs_per_second: {len(tasks) / elapsed:.6f}")


if __name__ == "__main__":
    main()
