from collections import deque
from datetime import datetime
from typing import Any

import gymnasium
import numpy as np
from gymnasium import spaces


class ActionScalingWrapper(gymnasium.ActionWrapper):
    """Map an agent action in [-1, 1] around patient-specific basal insulin.

    Actions from -1 to 0 map linearly from zero to the patient's basal rate.
    Actions from 0 to 1 map linearly from basal to
    ``action_cap_multiplier * basal``. Thus an action of zero delivers normal
    basal insulin. The mapped U/min rate is clipped to ``[0, cap]`` before the
    pump applies its own rounding and hardware limits.
    """

    def __init__(self, env: gymnasium.Env, action_cap_multiplier: float) -> None:
        super().__init__(env)
        self.action_cap_multiplier = float(action_cap_multiplier)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )
        self.basal_u_per_min: float | None = None
        self.insulin_cap_u_per_min: float | None = None

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self.basal_u_per_min = float(info["patient_basal_u_per_min"])
        self.insulin_cap_u_per_min = (
            self.action_cap_multiplier * self.basal_u_per_min
        )
        return observation, info

    def action(self, action: np.ndarray) -> np.ndarray:
        if self.basal_u_per_min is None or self.insulin_cap_u_per_min is None:
            raise RuntimeError("reset() must be called before step()")
        agent_action = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        agent_action = float(np.clip(agent_action, -1.0, 1.0))
        if agent_action <= 0:
            insulin = (agent_action + 1.0) * self.basal_u_per_min
        else:
            insulin = self.basal_u_per_min + agent_action * (
                self.action_cap_multiplier - 1.0
            ) * self.basal_u_per_min
        insulin = float(np.clip(insulin, 0.0, self.insulin_cap_u_per_min))
        return np.array([insulin], dtype=np.float32)


class HistoryObservationWrapper(gymnasium.Wrapper):
    """Expose four hours of normalized CGM and insulin history.

    The first 80 values are CGM divided by 400 mg/dL. The next 80 values are
    delivered insulin divided by the patient-specific action cap. The final
    two values are sine and cosine of time of day. Histories are initialized
    by repeating the reset CGM and patient basal rate.
    """

    HISTORY_LENGTH = 80
    CGM_NORMALIZER = 400.0

    def __init__(self, env: gymnasium.Env, action_cap_multiplier: float) -> None:
        super().__init__(env)
        self.action_cap_multiplier = float(action_cap_multiplier)
        low = np.concatenate(
            [
                np.zeros(self.HISTORY_LENGTH * 2, dtype=np.float32),
                np.array([-1.0, -1.0], dtype=np.float32),
            ]
        )
        high = np.concatenate(
            [
                np.full(
                    self.HISTORY_LENGTH,
                    600.0 / self.CGM_NORMALIZER,
                    dtype=np.float32,
                ),
                # Pump rounding can place delivered insulin just above the
                # pre-pump cap, so retain a small amount of numerical headroom.
                np.full(self.HISTORY_LENGTH, 1.01, dtype=np.float32),
                np.array([1.0, 1.0], dtype=np.float32),
            ]
        )
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self._cgm_history: deque[float] = deque(maxlen=self.HISTORY_LENGTH)
        self._insulin_history: deque[float] = deque(maxlen=self.HISTORY_LENGTH)
        self._insulin_cap = 0.0

    def reset(
        self,
        **kwargs: Any,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        basal = float(info["patient_basal_u_per_min"])
        self._insulin_cap = basal * self.action_cap_multiplier
        self._cgm_history = deque(
            [float(observation[0])] * self.HISTORY_LENGTH,
            maxlen=self.HISTORY_LENGTH,
        )
        self._insulin_history = deque(
            [basal] * self.HISTORY_LENGTH,
            maxlen=self.HISTORY_LENGTH,
        )
        return self._observation(info["time"]), info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        _, reward, terminated, truncated, info = self.env.step(action)
        self._cgm_history.append(float(info["cgm"]))
        self._insulin_history.append(float(info["insulin_delivered"]))
        observation = self._observation(info["time"])
        return observation, reward, terminated, truncated, info

    def _observation(self, current_time: datetime) -> np.ndarray:
        cgm = np.asarray(self._cgm_history, dtype=np.float32) / self.CGM_NORMALIZER
        insulin = (
            np.asarray(self._insulin_history, dtype=np.float32)
            / self._insulin_cap
        )
        seconds = (
            current_time.hour * 3600
            + current_time.minute * 60
            + current_time.second
        )
        angle = 2.0 * np.pi * seconds / 86400.0
        return np.concatenate(
            [
                cgm,
                insulin,
                np.array([np.sin(angle), np.cos(angle)], dtype=np.float32),
            ]
        ).astype(np.float32, copy=False)
