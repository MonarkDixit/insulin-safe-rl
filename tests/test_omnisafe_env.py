"""Run with .venv-safe; skipped when OmniSafe is not installed."""

import importlib.util
import unittest
from unittest.mock import patch

import torch
import numpy as np
import gymnasium as gym


HAS_OMNISAFE = importlib.util.find_spec("omnisafe") is not None


class TerminalDay(gym.Env):
    observation_space = gym.spaces.Box(0.0, 2.0, (162,), dtype=np.float32)
    action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)

    def __init__(self, patient, *args, **kwargs):
        self.patient = patient

    def reset(self, **kwargs):
        return np.zeros(162, dtype=np.float32), {"reset": True}

    def step(self, action):
        low = self.patient == "adult#001"
        return np.ones(162, dtype=np.float32), -100.0, True, False, {
            "cost": 450.0 if low else 0.0,
            "termination_direction": "low" if low else "high",
        }


@unittest.skipUnless(HAS_OMNISAFE, "Requires the separate .venv-safe environment")
class OmniSafeAdapterTests(unittest.TestCase):
    def test_single_patient_matches_core_for_complete_day(self):
        from agents.online.omnisafe_env import InsulinGlucoseCMDP
        from envs import make_agent_env

        adapted = InsulinGlucoseCMDP("InsulinGlucose-v0", patient_names=["adult#001"])
        reference = make_agent_env("adult#001", "in_range")
        try:
            obs, _ = adapted.reset(seed=123)
            ref_obs, _ = reference.reset(seed=123)
            np.testing.assert_array_equal(obs.numpy(), ref_obs)
            for _ in range(480):
                obs, reward, cost, terminated, truncated, info = adapted.step(torch.zeros(1))
                ref_obs, ref_reward, ref_terminated, ref_truncated, ref_info = reference.step(np.zeros(1))
                np.testing.assert_array_equal(obs.numpy(), ref_obs)
                self.assertEqual(reward.item(), ref_reward)
                self.assertEqual(cost.item(), ref_info["cost"])
                self.assertEqual(terminated.item(), ref_terminated)
                self.assertEqual(truncated.item(), ref_truncated)
                if terminated or truncated:
                    break
            self.assertTrue(truncated.item())
            self.assertFalse(adapted.need_time_limit_wrapper)
            self.assertTrue(adapted.need_auto_reset_wrapper)
        finally:
            adapted.close()
            reference.close()

    def test_vector_autoreset_retains_terminal_observation_and_directional_cost(self):
        from agents.online.omnisafe_env import InsulinGlucoseCMDP

        with patch("agents.online.omnisafe_env.make_agent_env", side_effect=TerminalDay):
            env = InsulinGlucoseCMDP("InsulinGlucose-v0", num_envs=2,
                                    patient_names=["adult#001", "adult#002"])
            try:
                env.reset()
                obs, reward, cost, terminated, truncated, info = env.step(torch.zeros(2, 1))
                self.assertEqual(cost.tolist(), [450.0, 0.0])
                self.assertEqual(terminated.tolist(), [True, True])
                self.assertEqual(truncated.tolist(), [False, False])
                self.assertTrue(torch.all(obs == 0))  # next episode observations
                self.assertTrue(torch.all(info["final_observation"] == 1))
                self.assertEqual(info["_final_observation"].tolist(), [True, True])
                self.assertEqual(info["final_info"][0]["termination_direction"], "low")
                self.assertEqual(info["final_info"][1]["termination_direction"], "high")
                self.assertFalse(env.need_auto_reset_wrapper)
            finally:
                env.close()

    def test_seed_generators_are_reproducible_distinct_and_exclude_eval(self):
        from agents.online.omnisafe_env import InsulinGlucoseCMDP

        env = InsulinGlucoseCMDP("InsulinGlucose-v0", num_envs=2,
                                patient_names=["adult#001", "adult#002"])
        try:
            sequences = []
            for _ in range(2):
                env.set_seed(7)
                sequence = []
                for _ in range(3):
                    _, info = env.reset()
                    seeds = [item["seed"] for item in info["patient_info"]]
                    self.assertNotEqual(seeds[0], seeds[1])
                    self.assertTrue(all(seed not in range(1001, 1021) for seed in seeds))
                    sequence.append(seeds)
                sequences.append(sequence)
            self.assertEqual(sequences[0], sequences[1])
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
