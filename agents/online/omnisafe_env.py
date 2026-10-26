"""OmniSafe 0.5.0 tensor adapter around the unchanged project environment.

Single environments use OmniSafe AutoReset. Multiple patient environments
step synchronously here and auto-reset individually, retaining terminal
observations for time-limit bootstrapping. No additional time limit is applied.
"""

from typing import Any

import numpy as np
import torch
from omnisafe.envs.core import CMDP, env_register

from envs import make_agent_env
from envs.config import load_config


@env_register
class InsulinGlucoseCMDP(CMDP):
    _support_envs = ["InsulinGlucose-v0"]
    need_time_limit_wrapper = False
    need_auto_reset_wrapper = True

    def __init__(
        self,
        env_id: str,
        num_envs: int = 1,
        device: str | torch.device = "cpu",
        patient_names: list[str] | None = None,
        reward_name: str = "in_range",
        env_seed: int = 0,
    ) -> None:
        super().__init__(env_id)
        self._device = torch.device(device)
        self._num_envs = num_envs
        self.config = load_config()
        self.patient_names = patient_names or list(self.config["patients"]["train"])
        unknown = set(self.patient_names) - set(
            self.config["patients"]["train"] + self.config["patients"]["test"]
        )
        if unknown:
            raise ValueError(f"Unknown patients: {sorted(unknown)}")
        if num_envs != 1 and num_envs != len(self.patient_names):
            raise ValueError("Use one env or exactly one env per requested patient")
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.reward_name = reward_name
        self.need_auto_reset_wrapper = num_envs == 1
        self._envs: list[Any] = []
        self.set_seed(env_seed)
        self._action_space = self._envs[0].action_space
        self._observation_space = self._envs[0].observation_space
        self._metadata = self._envs[0].metadata

    @property
    def max_episode_steps(self) -> int:
        return int(self.config["steps_per_episode"])

    def set_seed(self, seed: int) -> None:
        """Seed independent episode generators, not explicit evaluation days."""
        self.close()
        self._envs = [
            make_agent_env(patient, self.reward_name, self.config, env_seed=int(seed) * 1000 + index)
            for index, patient in enumerate(self.patient_names[:self.num_envs])
        ]

    def _tensor(self, value: Any, *, boolean: bool = False) -> torch.Tensor:
        return torch.as_tensor(
            value, dtype=torch.bool if boolean else torch.float32, device=self._device
        )

    def reset(self, seed: int | None = None, options: dict | None = None):
        if self.num_envs == 1:
            observation, info = self._envs[0].reset(seed=seed, options=options)
            return self._tensor(observation), info
        if seed is not None:
            raise ValueError("For explicit evaluation seeds use a single-patient adapter")
        results = [env.reset(options=options) for env in self._envs]
        return self._tensor(np.stack([result[0] for result in results])), {
            "patient_info": [result[1] for result in results]
        }

    def step(self, action: torch.Tensor):
        actions = action.detach().cpu().numpy()
        if self.num_envs == 1:
            obs, reward, terminated, truncated, info = self._envs[0].step(actions)
            return (
                self._tensor(obs), self._tensor(reward), self._tensor(info["cost"]),
                self._tensor(terminated, boolean=True), self._tensor(truncated, boolean=True), info,
            )
        if actions.shape != (self.num_envs, 1):
            raise ValueError(f"Expected action shape {(self.num_envs, 1)}, got {actions.shape}")
        observations, rewards, costs, terminations, truncations = [], [], [], [], []
        patient_info, final_info = [], []
        final_observations = np.zeros((self.num_envs, *self.observation_space.shape), dtype=np.float32)
        final_mask = np.zeros(self.num_envs, dtype=bool)
        for index, (env, patient_action) in enumerate(zip(self._envs, actions)):
            obs, reward, terminated, truncated, info = env.step(patient_action)
            rewards.append(reward)
            costs.append(info["cost"])
            terminations.append(terminated)
            truncations.append(truncated)
            if terminated or truncated:
                final_observations[index] = obs
                final_mask[index] = True
                final_info.append(info)
                obs, info = env.reset()
            else:
                final_info.append(None)
            observations.append(obs)
            patient_info.append(info)
        return (
            self._tensor(np.stack(observations)), self._tensor(rewards), self._tensor(costs),
            self._tensor(terminations, boolean=True), self._tensor(truncations, boolean=True),
            {
                "patient_info": patient_info, "final_info": final_info,
                "final_observation": self._tensor(final_observations),
                "_final_observation": self._tensor(final_mask, boolean=True),
            },
        )

    def render(self):
        raise NotImplementedError("The project glucose environment has no renderer")

    def close(self) -> None:
        for env in self._envs:
            env.close()
