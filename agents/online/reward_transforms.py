"""Training-only reward transforms; costs remain in raw episode-step units."""

import math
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


class FixedPenaltyRewardTransform:
    """Subtract a nonnegative multiplier times the full step cost.

    The multiplier can also be updated between rollouts for the SB3
    Lagrangian fallback. In subprocess environments updates must be sent to
    *every* worker via ``env_method``; changing a parent object is insufficient.
    """

    def __init__(self, penalty_weight: float) -> None:
        self.set_penalty_weight(penalty_weight)

    def set_penalty_weight(self, value: float) -> None:
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Penalty weight must be finite and nonnegative")
        self.penalty_weight = value

    def __call__(self, reward: float, info: dict[str, Any]) -> float:
        return float(reward) - self.penalty_weight * float(info["cost"])


class RewardTransformWrapper(gymnasium.Wrapper):
    """Apply a ``RewardTransform`` after every environment step."""

    def __init__(
        self,
        env: gymnasium.Env,
        transform: RewardTransform,
    ) -> None:
        super().__init__(env)
        self.transform = transform
        self._base_return = 0.0
        self._transformed_return = 0.0

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self._base_return = 0.0
        self._transformed_return = 0.0
        return observation, info

    def set_penalty_weight(self, value: float) -> None:
        """Worker RPC used by the Lagrangian callback between rollouts."""
        if not isinstance(self.transform, FixedPenaltyRewardTransform):
            raise TypeError("Cannot set a penalty on an identity transform")
        self.transform.set_penalty_weight(value)

    def get_penalty_weight(self) -> float:
        if isinstance(self.transform, FixedPenaltyRewardTransform):
            return self.transform.penalty_weight
        return 0.0

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        transformed_reward = self.transform(float(reward), info)
        self._base_return += float(reward)
        self._transformed_return += transformed_reward
        if terminated or truncated:
            info = dict(info)
            info["reward_transform_episode"] = {
                "base_return": self._base_return,
                "transformed_return": self._transformed_return,
            }
        return observation, transformed_reward, terminated, truncated, info
