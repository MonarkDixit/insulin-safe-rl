"""Per-episode training diagnostics derived from true blood glucose."""

from typing import Any

import gymnasium
import numpy as np


class EpisodeStatsWrapper(gymnasium.Wrapper):
    """Attach full-horizon glucose and cost diagnostics at episode end.

    Only policy steps 1 through ``horizon`` are scored. If the simulator
    terminates early, unobserved steps are counted in the termination
    direction, matching the temporary baseline summary convention.
    """

    def __init__(self, env: gymnasium.Env, horizon: int = 480) -> None:
        super().__init__(env)
        self.horizon = int(horizon)
        self._bg_values: list[float] = []
        self._total_cost = 0.0

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        observation, info = self.env.reset(**kwargs)
        self._bg_values = []
        self._total_cost = 0.0
        return observation, info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self.env.step(action)
        step = int(info["step"])
        if 1 <= step <= self.horizon:
            self._bg_values.append(float(info["bg"]))
            self._total_cost += float(info["cost"])

        if terminated or truncated:
            info = dict(info)
            info["episode_stats"] = self._episode_stats(info)
        return observation, reward, terminated, truncated, info

    def _episode_stats(self, final_info: dict[str, Any]) -> dict[str, Any]:
        bg = np.asarray(self._bg_values, dtype=np.float64)
        if len(bg) > self.horizon:
            raise RuntimeError(
                f"Episode has {len(bg)} scored steps; expected at most "
                f"{self.horizon}"
            )

        remaining = self.horizon - len(bg)
        below_70 = int(np.sum(bg < 70))
        below_54 = int(np.sum(bg < 54))
        above_180 = int(np.sum(bg > 180))
        above_250 = int(np.sum(bg > 250))
        if remaining:
            if not bool(final_info["terminated_early"]):
                raise RuntimeError(
                    "Episode ended before the horizon without early termination"
                )
            final_bg = float(final_info["bg"])
            if final_bg > 600:
                above_180 += remaining
                above_250 += remaining
            elif final_bg < 10:
                below_70 += remaining
                below_54 += remaining
            else:
                raise RuntimeError(
                    "Early termination BG does not identify a direction"
                )

        denominator = float(self.horizon)
        return {
            "time_in_range_pct": (
                100.0 * float(np.sum((bg >= 70) & (bg <= 180))) / denominator
            ),
            "below_70_pct": 100.0 * below_70 / denominator,
            "below_54_pct": 100.0 * below_54 / denominator,
            "above_180_pct": 100.0 * above_180 / denominator,
            "above_250_pct": 100.0 * above_250 / denominator,
            "total_cost": self._total_cost,
            "terminated_early": bool(final_info["terminated_early"]),
        }
