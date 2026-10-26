"""Modular reward transformations for online agents.

A future fixed-penalty implementation can satisfy ``RewardTransform`` by
returning ``reward - penalty_weight * info["cost"]``. The environment wrapper
and training pipeline do not need to change when additional transforms are
introduced.
"""

from typing import Any, Protocol

import gymnasium
import numpy as np


class RewardTransform(Protocol):
    """Transform one environment reward using its corresponding step info."""

    def __call__(self, reward: float, info: dict[str, Any]) -> float:
        """Return the reward exposed to the learning algorithm."""
        ...


class IdentityRewardTransform:
    """Leave the environment reward unchanged."""

    def __call__(self, reward: float, info: dict[str, Any]) -> float:
        del info
        return float(reward)


class RewardTransformWrapper(gymnasium.Wrapper):
    """Apply a ``RewardTransform`` after every environment step."""

    def __init__(
        self,
        env: gymnasium.Env,
        transform: RewardTransform,
    ) -> None:
        super().__init__(env)
        self.transform = transform

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        transformed_reward = self.transform(float(reward), info)
        return observation, transformed_reward, terminated, truncated, info
