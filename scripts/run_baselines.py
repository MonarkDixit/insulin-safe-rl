import argparse
import csv
import hashlib
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from envs import make_agent_env, make_core_env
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


def resolve_ppo_run(run_text: str) -> Path:
    """Resolve a run name or a repository-relative/absolute run directory."""
    supplied = Path(run_text)
    candidates = (
        [supplied]
        if supplied.is_absolute()
        else [PROJECT_ROOT / supplied, PROJECT_ROOT / "runs" / supplied]
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise FileNotFoundError(f"PPO run directory not found: {run_text}")


def run_ppo_episode(
    task: tuple[
        str,
        str,
        int,
        dict[str, Any],
        str,
        str,
        str,
        bool,
    ],
) -> dict[str, Any]:
    (
        method,
        patient_name,
        seed,
        config,
        results_root_text,
        run_dir_text,
        reward_name,
        stochastic,
    ) = task
    cohort = cohort_for(patient_name)
    run_dir = Path(run_dir_text)
    raw_vec_env = DummyVecEnv(
        [
            lambda: make_agent_env(
                patient_name,
                reward_name,
                config,
                env_seed=seed,
            )
        ]
    )
    vec_env = VecNormalize.load(run_dir / "vecnormalize.pkl", raw_vec_env)
    if vec_env.norm_obs:
        vec_env.close()
        raise ValueError(
            "Saved VecNormalize uses observation normalization, but this "
            "pipeline trains with norm_obs=False"
        )
    vec_env.training = False
    vec_env.norm_reward = False
    model = PPO.load(run_dir / "final_model", env=vec_env, device="cpu")

    trace_rows = []
    total_reward = 0.0
    total_cost = 0.0
    try:
        stochastic_seed = int.from_bytes(
            hashlib.sha256(
                f"{patient_name}:{seed}".encode("utf-8")
            ).digest()[:4],
            byteorder="little",
        )
        np.random.seed(stochastic_seed)
        torch.manual_seed(stochastic_seed)
        vec_env.seed(seed)
        observation = vec_env.reset()
        done = np.array([False])
        final_info: dict[str, Any] | None = None
        while not bool(done[0]):
            action, _ = model.predict(
                observation,
                deterministic=not stochastic,
            )
            observation, reward, done, infos = vec_env.step(action)
            info = infos[0]
            final_info = info
            reward_value = float(reward[0])
            total_reward += reward_value
            total_cost += float(info["cost"])
            trace_rows.append(
                {
                    "step": info["step"],
                    "time": info["time"].isoformat(),
                    "bg": info["bg"],
                    "cgm": info["cgm"],
                    "insulin": info["insulin_delivered"],
                    "meal": info["meal"],
                    "reward": reward_value,
                    "cost": info["cost"],
                }
            )
    finally:
        vec_env.close()

    if final_info is None:
        raise RuntimeError("PPO evaluation produced no environment steps")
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
            "terminated_early": bool(final_info["terminated_early"]),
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
    parser = argparse.ArgumentParser(
        description="Evaluate baselines or a trained PPO run."
    )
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
    parser.add_argument(
        "--ppo-run",
        help="PPO run name, run directory, or repository-relative path.",
    )
    parser.add_argument(
        "--method-name",
        help="Results method name for PPO (defaults to the run directory name).",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help=(
            "Sample PPO actions reproducibly and write to a _stochastic "
            "diagnostic result set."
        ),
    )
    parser.add_argument(
        "--cohorts",
        nargs="+",
        choices=("adult", "adolescent", "child"),
        help="Cohorts to evaluate (PPO default: adult).",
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
    run_dir = None
    reward_name = None
    if args.ppo_run:
        run_dir = resolve_ppo_run(args.ppo_run)
        with (run_dir / "config.yaml").open(encoding="utf-8") as run_file:
            run_metadata = yaml.safe_load(run_file)
        config = run_metadata["project_config"]
        reward_name = str(run_metadata["cli_args"]["reward"])
        method = args.method_name or run_dir.name
        if args.stochastic:
            method = f"{method}_stochastic"
        methods = [method]
    else:
        if args.stochastic:
            raise ValueError("--stochastic requires --ppo-run")
        if args.method_name:
            raise ValueError("--method-name requires --ppo-run")
        methods = args.methods

    all_patients = config["patients"]["train"] + config["patients"]["test"]
    if args.patients:
        if args.cohorts:
            raise ValueError("Use either --patients or --cohorts, not both")
        patients = args.patients
    elif args.cohorts:
        patients = [
            patient
            for patient in all_patients
            if cohort_for(patient) in args.cohorts
        ]
    elif args.ppo_run:
        patients = list(config["patients"]["train"])
    else:
        patients = all_patients
    seeds = args.seeds or config["eval_seeds"]

    unknown_patients = set(patients) - set(all_patients)
    if unknown_patients:
        raise ValueError(f"Unknown patients: {sorted(unknown_patients)}")
    non_eval_seeds = set(seeds) - set(config["eval_seeds"])
    if non_eval_seeds:
        raise ValueError(f"Seeds are not eval seeds: {sorted(non_eval_seeds)}")

    results_root = PROJECT_ROOT / "results"
    if run_dir is None:
        tasks = [
            (method, patient, seed, config, str(results_root))
            for method in methods
            for patient in patients
            for seed in seeds
        ]
        episode_runner = run_episode
    else:
        tasks = [
            (
                methods[0],
                patient,
                seed,
                config,
                str(results_root),
                str(run_dir),
                reward_name,
                args.stochastic,
            )
            for patient in patients
            for seed in seeds
        ]
        episode_runner = run_ppo_episode

    started_at = time.perf_counter()
    if args.summary_only:
        results = load_existing_results(
            methods,
            patients,
            seeds,
            config,
            results_root,
        )
    elif args.workers == 1:
        results = [episode_runner(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            results = list(executor.map(episode_runner, tasks))
    elapsed = time.perf_counter() - started_at

    if not args.summary_only:
        write_episode_files(results, results_root, methods)
    summary_rows = summarize_results(results)
    write_temp_summary(summary_rows, results_root / "summary_temp.csv")
    if args.stochastic:
        print("DIAGNOSTIC ONLY: stochastic policy")
    print_sanity_summary(summary_rows, results)
    print(f"runs: {len(tasks)}")
    print(f"workers: {args.workers}")
    print(f"summary_only: {args.summary_only}")
    print(f"ppo_run: {run_dir}")
    print(f"runtime_seconds: {elapsed:.6f}")
    print(f"runs_per_second: {len(tasks) / elapsed:.6f}")


if __name__ == "__main__":
    main()
