import argparse
import itertools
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
from envs.config import DEFAULT_CONFIG_PATH, load_config
from baselines.pid import PIDPolicy


TRAINING_SEEDS = (11, 22, 33)
KP_VALUES = (0.015, 0.02, 0.025)
KI_VALUES = (0.000075, 0.0001, 0.00015)
KD_VALUES = (2.0, 4.0, 8.0)


def evaluate_episode(
    task: tuple[float, float, float, str, int, dict[str, Any]],
) -> tuple[float, float, float, float, float]:
    kp, ki, kd, patient_name, seed, config = task
    env = make_core_env(patient_name, "in_range", config)
    observation, info = env.reset(seed=seed)
    policy = PIDPolicy(
        kp,
        ki,
        kd,
        target=config["pid"]["target"],
        action_cap_multiplier=config["action_cap_multiplier"],
    )
    policy.reset()
    glucose = []
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = policy(observation, info)
        observation, _, terminated, truncated, info = env.step(action)
        glucose.append(float(info["bg"]))

    if len(glucose) < config["steps_per_episode"]:
        glucose.extend(
            [glucose[-1]]
            * (config["steps_per_episode"] - len(glucose))
        )
    values = np.asarray(glucose, dtype=float)
    time_in_range = float(np.mean((values >= 70) & (values <= 180)) * 100)
    time_below_70 = float(np.mean(values < 70) * 100)
    return kp, ki, kd, time_in_range, time_below_70


def save_pid_gains(path: Path, kp: float, ki: float, kd: float) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    in_pid = False
    replacements = {"kp": kp, "ki": ki, "kd": kd}
    for index, line in enumerate(lines):
        if line == "pid:":
            in_pid = True
            continue
        if in_pid and line and not line.startswith(" "):
            break
        if in_pid:
            stripped = line.strip()
            key = stripped.split(":", maxsplit=1)[0]
            if key in replacements:
                lines[index] = f"  {key}: {replacements[key]:g}"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune the PID baseline.")
    parser.add_argument(
        "--workers",
        type=int,
        default=min(os.cpu_count() or 1, 8),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config()
    eval_seeds = set(config["eval_seeds"])
    if eval_seeds.intersection(TRAINING_SEEDS):
        raise ValueError("PID training seeds overlap configured eval seeds")

    combinations = list(
        itertools.product(KP_VALUES, KI_VALUES, KD_VALUES)
    )
    tasks = [
        (kp, ki, kd, patient, seed, config)
        for kp, ki, kd in combinations
        for patient in config["patients"]["train"]
        for seed in TRAINING_SEEDS
    ]

    started_at = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        episode_results = list(executor.map(evaluate_episode, tasks))

    grouped: dict[tuple[float, float, float], list[tuple[float, float]]] = {
        combination: [] for combination in combinations
    }
    for kp, ki, kd, time_in_range, time_below_70 in episode_results:
        grouped[(kp, ki, kd)].append((time_in_range, time_below_70))

    summaries = []
    print("PID GRID SEARCH (temporary tuning metrics)")
    print("Kp       Ki         Kd       mean_TIR_%  mean_below70_%  feasible")
    for combination in combinations:
        metrics = grouped[combination]
        mean_tir = float(np.mean([metric[0] for metric in metrics]))
        mean_below = float(np.mean([metric[1] for metric in metrics]))
        feasible = mean_below < 4.0
        summaries.append((*combination, mean_tir, mean_below, feasible))
        print(
            f"{combination[0]:<8g} {combination[1]:<10g} "
            f"{combination[2]:<8g} {mean_tir:<11.6f} "
            f"{mean_below:<15.6f} {feasible}"
        )

    feasible_summaries = [summary for summary in summaries if summary[5]]
    if not feasible_summaries:
        raise RuntimeError("No PID gain combination met the below-70 constraint")
    best = max(feasible_summaries, key=lambda summary: summary[3])
    save_pid_gains(DEFAULT_CONFIG_PATH, best[0], best[1], best[2])

    elapsed = time.perf_counter() - started_at
    print(
        f"BEST: Kp={best[0]:g}, Ki={best[1]:g}, Kd={best[2]:g}, "
        f"mean_TIR={best[3]:.6f}%, mean_below70={best[4]:.6f}%"
    )
    print(
        "best_at_kp_edge: "
        f"{best[0] in (min(KP_VALUES), max(KP_VALUES))}"
    )
    print(
        "best_at_ki_edge: "
        f"{best[1] in (min(KI_VALUES), max(KI_VALUES))}"
    )
    print(
        "best_at_kd_edge: "
        f"{best[2] in (min(KD_VALUES), max(KD_VALUES))}"
    )
    print(f"training seeds: {list(TRAINING_SEEDS)}")
    print(f"combinations: {len(combinations)}")
    print(f"episodes: {len(tasks)}")
    print(f"workers: {args.workers}")
    print(f"runtime_seconds: {elapsed:.6f}")


if __name__ == "__main__":
    main()
