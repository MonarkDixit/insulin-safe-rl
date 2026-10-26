import csv
from pathlib import Path
from typing import Any

import wandb


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "reward_study" / "curves"
WANDB_PROJECT = "mdixit12-university-of-maryland/insulin-safe-rl"
REWARDS = ("in_range", "risk", "asymmetric")
RUN_SEEDS = (0, 1, 2)

WANDB_KEYS = {
    "_step": "timestep",
    "episode_stats/time_in_range_pct": "time_in_range_pct",
    "episode_stats/below_70_pct": "below_70_pct",
    "episode_stats/below_54_pct": "below_54_pct",
    "episode_stats/above_180_pct": "above_180_pct",
    "episode_stats/above_250_pct": "above_250_pct",
    "episode_stats/total_cost": "total_cost",
    "episode_stats/terminated_early": "terminated_early",
    "policy/action_std": "policy_action_std",
}


def reward_study_key(run: Any) -> tuple[int, str] | None:
    cli_args = run.config.get("cli_args", {})
    if cli_args.get("total_timesteps") != 300_000:
        return None
    seed = cli_args.get("run_seed")
    reward = cli_args.get("reward")
    if seed not in RUN_SEEDS or reward not in REWARDS:
        return None
    return int(seed), str(reward)


def main() -> None:
    try:
        api = wandb.Api()
        project_runs = list(api.runs(WANDB_PROJECT))
    except Exception as error:
        raise SystemExit(f"W&B API unreachable: {error}") from error

    selected: dict[tuple[int, str], Any] = {}
    for run in project_runs:
        key = reward_study_key(run)
        if key is None:
            continue
        if key in selected:
            raise RuntimeError(
                f"Multiple 300k W&B runs found for seed={key[0]}, "
                f"reward={key[1]}"
            )
        selected[key] = run

    expected = {(seed, reward) for seed in RUN_SEEDS for reward in REWARDS}
    missing = expected - set(selected)
    if missing:
        raise RuntimeError(f"Missing reward-study W&B runs: {sorted(missing)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(WANDB_KEYS.values())
    for key in sorted(selected):
        run = selected[key]
        history = run.scan_history(keys=list(WANDB_KEYS), page_size=1000)
        rows = [
            {
                output_key: row.get(wandb_key)
                for wandb_key, output_key in WANDB_KEYS.items()
            }
            for row in history
        ]
        if not rows:
            raise RuntimeError(f"No logged history found for {run.name}")
        rows.sort(key=lambda row: int(row["timestep"]))

        output_path = OUTPUT_DIR / f"{run.name}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(
            f"{run.name}: rows={len(rows)}, "
            f"timesteps={rows[0]['timestep']}-{rows[-1]['timestep']}, "
            f"path={output_path.relative_to(PROJECT_ROOT)}"
        )


if __name__ == "__main__":
    main()
