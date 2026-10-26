import argparse
import subprocess
import sys
import time
from collections import deque
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import (
    SubprocVecEnv,
    VecMonitor,
    VecNormalize,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agents.online.episode_stats import EpisodeStatsWrapper
from agents.online.reward_transforms import (
    IdentityRewardTransform,
    RewardTransformWrapper,
)
from envs import make_agent_env
from envs.config import load_config


EPISODE_STAT_FIELDS = (
    "time_in_range_pct",
    "below_70_pct",
    "below_54_pct",
    "above_180_pct",
    "above_250_pct",
    "total_cost",
    "terminated_early",
)


def build_training_env(
    patient_name: str,
    reward_name: str,
    config: dict[str, Any],
    env_seed: int,
):
    """Build one picklable worker environment."""
    env = make_agent_env(
        patient_name,
        reward_name,
        config,
        env_seed=env_seed,
    )
    env = RewardTransformWrapper(env, IdentityRewardTransform())
    return EpisodeStatsWrapper(env, horizon=int(config["steps_per_episode"]))


class EpisodeStatsCallback(BaseCallback):
    """Print and optionally upload rolling means of completed episodes."""

    def __init__(
        self,
        *,
        wandb_run: Any | None,
        window_size: int = 100,
    ) -> None:
        super().__init__(verbose=0)
        self.wandb_run = wandb_run
        self.recent: deque[dict[str, Any]] = deque(maxlen=window_size)
        self.latest_means: dict[str, float] = {}
        self.latest_policy_std = float("nan")

    def _on_step(self) -> bool:
        completed = [
            info["episode_stats"]
            for info in self.locals["infos"]
            if "episode_stats" in info
        ]
        if not completed:
            return True

        self.recent.extend(completed)
        self.latest_means = {
            field: float(np.mean([float(item[field]) for item in self.recent]))
            for field in EPISODE_STAT_FIELDS
        }
        self.latest_policy_std = float(
            torch.exp(self.model.policy.log_std.detach()).mean().cpu().item()
        )
        rendered = ", ".join(
            f"{field}={value:.6f}"
            for field, value in self.latest_means.items()
        )
        print(
            f"episode_stats timesteps={self.num_timesteps} "
            f"window={len(self.recent)} {rendered}, "
            f"policy_action_std={self.latest_policy_std:.6f}",
            flush=True,
        )
        if self.wandb_run is not None:
            self.wandb_run.log(
                {
                    f"episode_stats/{field}": value
                    for field, value in self.latest_means.items()
                }
                | {
                    "policy/action_std": self.latest_policy_std,
                },
                step=self.num_timesteps,
            )
        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on glucose control.")
    parser.add_argument(
        "--reward",
        required=True,
        choices=("in_range", "risk", "asymmetric"),
    )
    parser.add_argument("--total-timesteps", type=int, default=300_000)
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--patients", nargs="+")
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument(
        "--log-std-init",
        type=float,
        default=-1.0,
        help=(
            "Initial policy log standard deviation (default: -1.0). The "
            "lopsided action mapping makes std=1.0 deliver several times "
            "basal on average and caused crash-heavy early training."
        ),
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="Main-process PyTorch threads (default: 1 for repeatable CPU runs).",
    )
    parser.add_argument("--no-wandb", action="store_true")
    return parser.parse_args()


def git_commit_hash() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def main() -> None:
    args = parse_args()
    if args.torch_threads is not None:
        if args.torch_threads < 1:
            raise ValueError("--torch-threads must be at least 1")
        torch.set_num_threads(args.torch_threads)
    config = load_config()
    patients = args.patients or list(config["patients"]["train"])
    known_patients = set(config["patients"]["train"] + config["patients"]["test"])
    unknown = set(patients) - known_patients
    if unknown:
        raise ValueError(f"Unknown patients: {sorted(unknown)}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"ppo_{args.reward}_seed{args.run_seed}_{timestamp}"
    run_dir = PROJECT_ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)

    resolved = {
        "run_name": run_name,
        "git_commit": git_commit_hash(),
        "cli_args": vars(args),
        "patients": patients,
        "env_seeds": {
            patient: args.run_seed * 1000 + index
            for index, patient in enumerate(patients)
        },
        "project_config": config,
    }
    with (run_dir / "config.yaml").open("w", encoding="utf-8") as config_file:
        yaml.safe_dump(resolved, config_file, sort_keys=False)
    (run_dir / "git_commit.txt").write_text(
        resolved["git_commit"] + "\n",
        encoding="utf-8",
    )

    wandb_run = None
    if not args.no_wandb:
        import wandb

        wandb_run = wandb.init(
            project="insulin-safe-rl",
            name=run_name,
            tags=[
                "method=ppo",
                f"reward={args.reward}",
                f"run_seed={args.run_seed}",
            ],
            config=resolved,
        )

    env_fns = [
        partial(
            build_training_env,
            patient,
            args.reward,
            config,
            args.run_seed * 1000 + env_index,
        )
        for env_index, patient in enumerate(patients)
    ]
    vec_env = None
    started_at = time.perf_counter()
    callback = EpisodeStatsCallback(wandb_run=wandb_run)
    try:
        vec_env = SubprocVecEnv(env_fns, start_method="spawn")
        vec_env = VecMonitor(vec_env)
        vec_env = VecNormalize(
            vec_env,
            norm_obs=False,
            norm_reward=True,
            gamma=args.gamma,
        )
        model = PPO(
            "MlpPolicy",
            vec_env,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            ent_coef=args.ent_coef,
            policy_kwargs={"log_std_init": args.log_std_init},
            seed=args.run_seed,
            device="cpu",
            verbose=1,
        )
        model.learn(
            total_timesteps=args.total_timesteps,
            callback=callback,
            progress_bar=False,
        )
        model.save(run_dir / "final_model")
        vec_env.save(run_dir / "vecnormalize.pkl")
        elapsed = time.perf_counter() - started_at
        print(f"run_name: {run_name}")
        print(f"requested_timesteps: {args.total_timesteps}")
        print(f"actual_timesteps: {model.num_timesteps}")
        print(f"wall_clock_seconds: {elapsed:.6f}")
        print(
            "environment_steps_per_second: "
            f"{model.num_timesteps / elapsed:.6f}"
        )
        print(f"final_episode_stats: {callback.latest_means}")
        print(f"final_policy_action_std: {callback.latest_policy_std:.12f}")
        if wandb_run is not None:
            print(f"wandb_run_url: {wandb_run.url}")
        print("saved_files:")
        for path in sorted(run_dir.iterdir()):
            print(f"  {path.relative_to(PROJECT_ROOT)}")
    finally:
        if vec_env is not None:
            vec_env.close()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
