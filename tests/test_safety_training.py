"""Focused checks for penalty accounting and real spawned-worker updates."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor, VecNormalize

from agents.online.episode_stats import EpisodeStatsWrapper
from agents.online.reward_transforms import (
    FixedPenaltyRewardTransform,
    IdentityRewardTransform,
    RewardTransformWrapper,
)
from agents.online.safety_callback import SafetyTrainingCallback, dual_update
from scripts.train_ppo import initial_episode_seeds, parse_args


class FourStepDay(gym.Env):
    """Deterministic toy day whose four costs are independent of actions."""

    observation_space = gym.spaces.Box(0.0, 200.0, (1,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        return np.array([60.0], dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        return np.array([60.0], dtype=np.float32), 1.0, False, self.steps == 4, {
            "step": self.steps, "bg": 60.0, "cost": 1.0, "terminated_early": False,
        }


def make_toy_worker():
    return EpisodeStatsWrapper(
        RewardTransformWrapper(FourStepDay(), FixedPenaltyRewardTransform(0.0)),
        horizon=4,
    )


class SafetyTrainingTests(unittest.TestCase):
    def test_full_terminal_cost_is_penalized_and_info_is_not_mutated(self):
        info = {"cost": 450.0, "termination_direction": "low"}
        self.assertEqual(FixedPenaltyRewardTransform(2.0)(0.0, info), -900.0)
        self.assertEqual(info["cost"], 450.0)
        self.assertEqual(FixedPenaltyRewardTransform(2.0)(-7.0, {"cost": 0}), -7.0)
        self.assertEqual(IdentityRewardTransform()(3.0, info), 3.0)

    def test_invalid_penalties_and_missing_cost_fail(self):
        for value in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                FixedPenaltyRewardTransform(value)
        with self.assertRaises(KeyError):
            FixedPenaltyRewardTransform(1.0)(0.0, {})

    def test_projected_dual_update(self):
        self.assertEqual(dual_update(1.0, 0.5, 20.0, 12.0), 5.0)
        self.assertEqual(dual_update(1.0, 0.5, 0.0, 12.0), 0.0)
        self.assertEqual(dual_update(1.0, 0.5, 12.0, 12.0), 1.0)

    def test_cli_preserves_plain_ppo_defaults_and_requires_explicit_budget(self):
        plain = parse_args(["--reward", "in_range"])
        self.assertEqual(plain.transform, "identity")
        self.assertEqual(plain.log_std_init, -1.0)
        self.assertEqual(plain.torch_threads, 1)
        self.assertEqual(plain.total_timesteps, 300000)
        for flags in (
            ["--transform", "fixed_penalty"],
            ["--transform", "lagrangian"],
            ["--transform", "fixed_penalty", "--penalty-lambda", "nan"],
        ):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                parse_args(["--reward", "in_range", *flags])

    def test_first_reset_worker_offsets_cannot_leak_evaluation_seeds(self):
        reserved = list(range(1001, 1021))
        self.assertEqual(initial_episode_seeds(0, 10, reserved), list(range(10)))
        with self.assertRaises(ValueError):
            initial_episode_seeds(1000, 10, reserved)
        with self.assertRaises(ValueError):
            initial_episode_seeds(1001, 1, reserved)

    def test_episode_returns_reset_and_report_pre_normalization_values(self):
        env = RewardTransformWrapper(FourStepDay(), FixedPenaltyRewardTransform(2.0))
        for _ in range(2):
            env.reset()
            for _ in range(4):
                _, reward, _, _, info = env.step(np.zeros(1))
                self.assertEqual(reward, -1.0)
            self.assertEqual(info["reward_transform_episode"], {
                "base_return": 4.0, "transformed_return": -4.0,
            })

    def test_dual_updates_reach_all_spawned_workers_and_skip_partial_days(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as directory:
            env = VecNormalize(
                VecMonitor(SubprocVecEnv([make_toy_worker, make_toy_worker], start_method="spawn")),
                norm_obs=False, norm_reward=True,
            )
            try:
                callback = SafetyTrainingCallback(
                    transform="lagrangian", penalty_weight=0.0, cost_limit=1.0,
                    lambda_lr=0.5, run_dir=Path(directory),
                )
                model = PPO("MlpPolicy", env, n_steps=2, batch_size=4, n_epochs=1,
                            seed=7, device="cpu", verbose=0)
                model.learn(total_timesteps=16, callback=callback)
                self.assertEqual(env.env_method("get_penalty_weight"), [3.0, 3.0])
                with (Path(directory) / "safety_training.csv").open() as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([int(row["completed_episodes"]) for row in rows], [0, 2, 0, 2])
                self.assertEqual([float(row["penalty_weight_next"]) for row in rows], [0, 1.5, 1.5, 3])
                self.assertEqual(rows[0]["mean_episode_cost"], "")
                self.assertEqual(float(rows[3]["mean_episode_cost"]), 4.0)
                self.assertEqual(float(rows[3]["mean_base_return"]), 4.0)
                self.assertEqual(float(rows[3]["mean_transformed_return"]), -2.0)
                self.assertEqual(float(rows[3]["constraint_satisfaction_rate"]), 0.0)
            finally:
                env.close()


if __name__ == "__main__":
    unittest.main()
