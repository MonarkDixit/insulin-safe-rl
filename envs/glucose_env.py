import copy
import io
import sys
from collections.abc import Mapping
from contextlib import redirect_stderr
from datetime import datetime, time, timedelta
from importlib.metadata import version
from pathlib import Path
from typing import Any

import gym_notices.notices
import gymnasium
import numpy as np
from gymnasium import spaces

from envs.config import load_config
from envs.rewards import compute_cost, compute_reward, termination_per_step


# Gym prints this notice directly to stderr while simglucose is imported.
# Remove only that exact notice and preserve any unrelated stderr output.
_legacy_gym_notice = gym_notices.notices.notices.get(version("gym"), "")
_import_stderr = io.StringIO()
with redirect_stderr(_import_stderr):
    from simglucose.actuator.pump import InsulinPump
    from simglucose.analysis.risk import risk_index
    from simglucose.controller.base import Action
    from simglucose.patient.t1dpatient import T1DPatient
    from simglucose.sensor.cgm import CGMSensor
    from simglucose.simulation.env import T1DSimEnv
    from simglucose.simulation.scenario_gen import RandomScenario

_remaining_stderr = _import_stderr.getvalue().replace(
    f"{_legacy_gym_notice}\n",
    "",
    1,
)
if _remaining_stderr:
    sys.stderr.write(_remaining_stderr)


class GlucoseCoreEnv(gymnasium.Env):
    """Core insulin-dosing environment backed by simglucose internals."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        patient_name: str,
        reward_name: str,
        config: Mapping[str, Any] | str | Path,
        env_seed: int | None = None,
    ) -> None:
        super().__init__()
        self.patient_name = patient_name
        self.reward_name = reward_name
        self.config = (
            dict(config)
            if isinstance(config, Mapping)
            else load_config(config)
        )

        if reward_name not in {"in_range", "risk", "asymmetric"}:
            raise ValueError(f"Unknown reward name: {reward_name!r}")

        pump = InsulinPump.withName(self.config["pump"])
        sensor = CGMSensor.withName(self.config["sensor"], seed=0)
        self.action_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array(
                [float(pump._params["max_basal"])],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )
        self.observation_space = spaces.Box(
            low=np.array([0.0], dtype=np.float32),
            high=np.array(
                [float(sensor._params["max"])],
                dtype=np.float32,
            ),
            dtype=np.float32,
        )

        self._start_time = datetime.strptime(
            self.config["start_time"],
            "%Y-%m-%d %H:%M:%S",
        )
        self._sim_env: T1DSimEnv | None = None
        self._step_count = 0
        self._episode_done = False
        self._seed = None
        self._last_obs = np.zeros(1, dtype=np.float32)
        self.env_seed = env_seed
        # None intentionally uses OS entropy and is therefore not reproducible.
        self._training_seed_rng = np.random.default_rng(env_seed)
        self._eval_seeds = {int(value) for value in self.config["eval_seeds"]}
        self._used_training_seeds: set[int] = set()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        if seed is None:
            component_seed = self._draw_training_seed()
        else:
            component_seed = int(seed)
            self._used_training_seeds.add(component_seed)
        self._seed = component_seed

        patient = T1DPatient.withName(
            self.patient_name,
            random_init_bg=True,
            seed=component_seed,
        )
        sensor = CGMSensor.withName(
            self.config["sensor"],
            seed=component_seed,
        )
        pump = InsulinPump.withName(self.config["pump"])
        scenario = RandomScenario(
            start_time=self._start_time,
            seed=component_seed,
        )
        self._sim_env = T1DSimEnv(patient, sensor, pump, scenario)
        internal_obs, _, _, internal_info = self._sim_env.reset()

        if float(self._sim_env.sample_time) != float(
            self.config["sample_time_min"]
        ):
            raise ValueError(
                "Configured sample time does not match the selected sensor: "
                f"{self.config['sample_time_min']} != {self._sim_env.sample_time}"
            )

        self._step_count = 0
        self._episode_done = False
        self._last_obs = np.array(
            [internal_obs.CGM],
            dtype=np.float32,
        )

        meal_schedule = self._preview_actual_meal_schedule(scenario)
        patient_basal = (
            float(patient._params.u2ss) * float(patient._params.BW) / 6000.0
        )
        info = self._build_info(
            internal_info,
            insulin_delivered=0.0,
            cost_value=0.0,
            terminated_early=False,
            termination_direction=None,
        )
        info.update(
            seed=component_seed,
            meal_schedule=meal_schedule,
            patient_basal_u_per_min=patient_basal,
        )
        return self._last_obs.copy(), info

    def _draw_training_seed(self) -> int:
        excluded = self._eval_seeds | self._used_training_seeds
        while True:
            candidate = int(
                self._training_seed_rng.integers(0, 2**31 - 1)
            )
            if candidate not in excluded:
                self._used_training_seeds.add(candidate)
                return candidate

    def step(
        self,
        action: np.ndarray | float,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._sim_env is None:
            raise RuntimeError("reset() must be called before step()")
        if self._episode_done:
            raise RuntimeError("reset() must be called after the episode ends")

        action_value = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        internal_action = Action(basal=action_value, bolus=0.0)
        internal_obs, _, _, internal_info = self._sim_env.step(
            internal_action,
            reward_fun=lambda _: 0.0,
        )
        self._step_count += 1

        bg_raw = float(internal_info["bg"])
        bg_clamped = max(bg_raw, float(self.config["bg_clamp_min"]))
        reward = compute_reward(self.reward_name, bg_clamped, self.config)
        step_cost = compute_cost(bg_clamped, self.config)

        termination_direction = None
        if bg_raw < float(self.config["terminate_below"]):
            termination_direction = "low"
        elif bg_raw > float(self.config["terminate_above"]):
            termination_direction = "high"
        terminated = termination_direction is not None
        truncated = bool(
            not terminated
            and self._step_count >= int(self.config["steps_per_episode"])
        )
        remaining_steps = max(
            int(self.config["steps_per_episode"]) - self._step_count,
            0,
        )
        terminated_early = terminated and remaining_steps > 0
        if terminated_early and termination_direction is not None:
            reward += remaining_steps * termination_per_step(
                self.reward_name,
                termination_direction,
                self.config,
            )
            if termination_direction == "low":
                step_cost += remaining_steps

        self._episode_done = terminated or truncated
        self._last_obs = np.array([internal_obs.CGM], dtype=np.float32)
        insulin_delivered = float(self._sim_env.insulin_hist[-1])
        info = self._build_info(
            internal_info,
            insulin_delivered=insulin_delivered,
            cost_value=step_cost,
            terminated_early=terminated_early,
            termination_direction=termination_direction,
        )
        return (
            self._last_obs.copy(),
            float(reward),
            terminated,
            truncated,
            info,
        )

    def _build_info(
        self,
        internal_info: Mapping[str, Any],
        *,
        insulin_delivered: float,
        cost_value: float,
        terminated_early: bool,
        termination_direction: str | None,
    ) -> dict[str, Any]:
        bg_raw = float(internal_info["bg"])
        bg_clamped = max(bg_raw, float(self.config["bg_clamp_min"]))
        lbgi, hbgi, risk_value = risk_index([bg_clamped], 1)
        return {
            "step": self._step_count,
            "time": internal_info["time"],
            "patient_name": self.patient_name,
            "sample_time": float(internal_info["sample_time"]),
            "bg": bg_raw,
            "bg_clamped": bg_clamped,
            "cgm": float(self._last_obs[0]),
            "insulin_delivered": float(insulin_delivered),
            "meal": float(internal_info["meal"]),
            "cost": float(cost_value),
            "lbgi": float(lbgi),
            "hbgi": float(hbgi),
            "risk": float(risk_value),
            "terminated_early": bool(terminated_early),
            "termination_direction": termination_direction,
        }

    def _preview_actual_meal_schedule(
        self,
        scenario: RandomScenario,
    ) -> list[dict[str, Any]]:
        midnight = datetime.combine(self._start_time.date(), time.min)
        seconds_since_midnight = (self._start_time - midnight).total_seconds()
        schedule = copy.deepcopy(scenario.scenario)

        if seconds_since_midnight < 1:
            random_state = scenario.random_gen.get_state()
            schedule = scenario.create_scenario()
            scenario.random_gen.set_state(random_state)

        return [
            {
                "time": (
                    midnight + timedelta(minutes=float(meal_minute))
                ).isoformat(),
                "grams": float(meal_grams),
            }
            for meal_minute, meal_grams in zip(
                schedule["meal"]["time"],
                schedule["meal"]["amount"],
            )
        ]
