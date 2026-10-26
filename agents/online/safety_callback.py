"""Episode-cost diagnostics and the SB3 reward-penalty Lagrangian fallback.

This is not OmniSafe PPOLag: it uses SB3's existing single reward critic.
Dual ascent uses undiscounted, unnormalized costs of episodes completed in
the current rollout, including the environment's low-crash compensation.
"""

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


def dual_update(weight: float, learning_rate: float, mean_cost: float, limit: float) -> float:
    """Projected dual ascent in raw episode-cost units."""
    values = (weight, learning_rate, mean_cost, limit)
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("Dual-update inputs must be finite and nonnegative")
    updated = max(0.0, weight + learning_rate * (mean_cost - limit))
    if not math.isfinite(updated):
        raise ValueError("Lagrange multiplier overflowed")
    return updated


class SafetyTrainingCallback(BaseCallback):
    """Record rollout diagnostics and broadcast one multiplier for the next rollout.

    No completed episodes means no dual update. A partial episode is retained
    by the worker wrappers until completion; it is never treated as a day or
    padded at a rollout boundary. Episodes can span multiplier updates.
    """

    def __init__(
        self,
        *,
        transform: str,
        penalty_weight: float,
        cost_limit: float | None,
        lambda_lr: float,
        run_dir: Path,
        wandb_run: Any | None = None,
    ) -> None:
        super().__init__(verbose=0)
        self.transform = transform
        self.penalty_weight = penalty_weight
        self.cost_limit = cost_limit
        self.lambda_lr = lambda_lr
        self.run_dir = run_dir
        self.wandb_run = wandb_run
        self.completed: list[dict[str, Any]] = []
        self.rollouts = 0
        self.dual_updates = 0

    def _on_rollout_start(self) -> None:
        self.completed = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode_stats" in info:
                self.completed.append(
                    dict(info["episode_stats"]) | info["reward_transform_episode"]
                )
        return True

    def _on_rollout_end(self) -> None:
        self.rollouts += 1
        previous_weight = self.penalty_weight
        row: dict[str, Any] = {
            "timesteps": self.num_timesteps,
            "rollout": self.rollouts,
            "completed_episodes": len(self.completed),
            "penalty_weight_used": previous_weight,
            "penalty_weight_next": previous_weight,
            "cost_limit": self.cost_limit,
            "mean_episode_cost": None,
            "constraint_satisfaction_rate": None,
            "mean_base_return": None,
            "mean_transformed_return": None,
            "time_in_range_pct": None,
            "below_70_pct": None,
            "below_54_pct": None,
            "early_termination_rate": None,
            "dual_updated": False,
        }
        if self.completed:
            costs = np.asarray([item["total_cost"] for item in self.completed], dtype=float)
            mean_cost = float(costs.mean())
            row["mean_episode_cost"] = mean_cost
            if self.cost_limit is not None:
                row["constraint_satisfaction_rate"] = float((costs <= self.cost_limit).mean())
            for output, field in (
                ("mean_base_return", "base_return"),
                ("mean_transformed_return", "transformed_return"),
                ("time_in_range_pct", "time_in_range_pct"),
                ("below_70_pct", "below_70_pct"),
                ("below_54_pct", "below_54_pct"),
                ("early_termination_rate", "terminated_early"),
            ):
                row[output] = float(np.mean([item[field] for item in self.completed]))
            if self.transform == "lagrangian":
                assert self.cost_limit is not None
                next_weight = dual_update(
                    previous_weight, self.lambda_lr, mean_cost, self.cost_limit
                )
                # VecNormalize/VecMonitor forward this RPC to every subprocess.
                # The just-finished rollout retains its original rewards.
                self.training_env.env_method("set_penalty_weight", next_weight)
                self.penalty_weight = next_weight
                self.dual_updates += 1
                row["penalty_weight_next"] = next_weight
                row["dual_updated"] = True

        csv_path = self.run_dir / "safety_training.csv"
        write_header = not csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        state = {
            "transform": self.transform,
            "penalty_weight": self.penalty_weight,
            "cost_limit": self.cost_limit,
            "lambda_lr": self.lambda_lr,
            "rollouts": self.rollouts,
            "dual_updates": self.dual_updates,
            "timesteps": self.num_timesteps,
            "cost_units": "undiscounted full-horizon episode steps below 70",
        }
        (self.run_dir / "safety_state.json").write_text(
            json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        metrics = {
            f"safety/{key}": value
            for key, value in row.items()
            if value is not None and key != "timesteps"
        }
        for key, value in metrics.items():
            self.logger.record(key, value)
        if self.wandb_run is not None:
            self.wandb_run.log(metrics, step=self.num_timesteps)
