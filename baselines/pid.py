from typing import Any

import numpy as np


class PIDPolicy:
    """PID insulin controller expressed in multiples of patient basal rate."""

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        *,
        target: float = 140.0,
        action_cap_multiplier: float = 10.0,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.target = float(target)
        self.action_cap_multiplier = float(action_cap_multiplier)
        self.reset()

    def reset(self) -> None:
        self._integral = 0.0
        self._previous_error: float | None = None
        self._basal_u_per_min: float | None = None

    def policy(
        self,
        observation: np.ndarray,
        info: dict[str, Any],
    ) -> float:
        cgm = float(observation[0])
        if "patient_basal_u_per_min" in info:
            self._basal_u_per_min = float(info["patient_basal_u_per_min"])
        if self._basal_u_per_min is None:
            raise RuntimeError("PIDPolicy requires reset info before stepping")
        basal = self._basal_u_per_min
        dt = float(info["sample_time"])
        error = cgm - self.target
        derivative = (
            0.0
            if self._previous_error is None
            else (error - self._previous_error) / dt
        )

        candidate_integral = self._integral + error * dt
        candidate_ratio = (
            1.0
            + self.kp * error
            + self.ki * candidate_integral
            + self.kd * derivative
        )

        # Conditional integration: reject an update that would push an
        # already saturated controller farther into saturation.
        pushes_upper = (
            candidate_ratio > self.action_cap_multiplier
            and self.ki * error > 0
        )
        pushes_lower = candidate_ratio < 0 and self.ki * error < 0
        if not (pushes_upper or pushes_lower):
            self._integral = candidate_integral

        ratio = (
            1.0
            + self.kp * error
            + self.ki * self._integral
            + self.kd * derivative
        )
        self._previous_error = error
        insulin = basal * ratio
        return float(
            np.clip(
                insulin,
                0.0,
                self.action_cap_multiplier * basal,
            )
        )

    def __call__(
        self,
        observation: np.ndarray,
        info: dict[str, Any],
    ) -> float:
        return self.policy(observation, info)
