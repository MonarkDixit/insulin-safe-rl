"""Behavior policies expressed in the agent's action space (handoff Section 8, Step 4).

Offline policies act through ``make_agent_env`` (action in [-1, 1], 162-dim
observation), so logged actions must be agent actions the env can deliver.

* ``AgentPID``: the locked PID baseline. Its U/min output is already within
  [0, 10 x basal], so the inverse mapping is exact and the agent env delivers
  the same insulin as the core-env PID baseline.
* ``CappedBasalBolus``: the simglucose basal-bolus controller (still told meal
  sizes through ``info["meal"]``) whose U/min dose is converted to an agent
  action and clipped to [-1, 1]. Meal boluses above 10 x basal are therefore
  cut to 10 x basal for one step, so this is a *weaker* controller than the
  real basal-bolus baseline. It is evaluated separately on eval seeds so that
  offline methods are compared against the policy that actually generated
  their data.

* ``AgentPIDNoKi`` (``pid_noki``): the same PID with the integral gain set to 0
  in code (``configs/default.yaml`` is unchanged). Its dose then depends only on
  the current CGM error and its one-step slope, both visible in the 4-hour
  observation, unlike the integral term, which accumulates error since midnight.
  Used to test whether the integral term is why BC cannot imitate PID.

All policies read the true CGM value from ``info["cgm"]`` (the same signal
the core-env baselines observe) rather than the normalized agent observation.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def insulin_to_action(insulin: float, basal: float, multiplier: float) -> float:
    """Inverse of envs.agent_wrappers.ActionScalingWrapper.action (clipped to [-1, 1])."""
    if basal <= 0:
        raise ValueError("basal must be positive")
    insulin = max(float(insulin), 0.0)
    if insulin <= basal:
        action = insulin / basal - 1.0
    else:
        action = (insulin / basal - 1.0) / (multiplier - 1.0)
    return float(np.clip(action, -1.0, 1.0))


def action_to_insulin(action: float, basal: float, multiplier: float) -> float:
    """Forward mapping, identical to ActionScalingWrapper.action (for tests)."""
    a = float(np.clip(action, -1.0, 1.0))
    insulin = (a + 1.0) * basal if a <= 0 else basal + a * (multiplier - 1.0) * basal
    return float(np.clip(insulin, 0.0, multiplier * basal))


class _AgentSpaceBehavior:
    env_kind = "agent"

    def __init__(self, config: dict[str, Any]):
        self.multiplier = float(config["action_cap_multiplier"])
        self.basal: float | None = None
        self.last_insulin_request: float | None = None

    def _dose(self, cgm_obs: np.ndarray, info: dict[str, Any]) -> float:
        raise NotImplementedError

    def reset(self) -> None:
        self.basal = None

    def __call__(self, observation: np.ndarray, info: dict[str, Any]) -> np.ndarray:
        if "patient_basal_u_per_min" in info:  # present in reset info only
            self.basal = float(info["patient_basal_u_per_min"])
        if self.basal is None:
            raise RuntimeError("Behavior policy needs the reset info before stepping")
        cgm_obs = np.array([float(info["cgm"])], dtype=np.float32)
        insulin = self._dose(cgm_obs, info)
        self.last_insulin_request = insulin
        return np.array([insulin_to_action(insulin, self.basal, self.multiplier)], dtype=np.float32)


class AgentPID(_AgentSpaceBehavior):
    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        from baselines import PIDPolicy

        g = config["pid"]
        self.pid = PIDPolicy(g["kp"], g["ki"], g["kd"], target=g["target"], action_cap_multiplier=self.multiplier)

    def reset(self) -> None:
        super().reset()
        self.pid.reset()

    def _dose(self, cgm_obs, info):
        return self.pid(cgm_obs, info)


class AgentPIDNoKi(AgentPID):
    """PID without the integral term (ki = 0), same kp, kd, target and cap as the locked PID."""

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self.pid.ki = 0.0


class CappedBasalBolus(_AgentSpaceBehavior):
    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        from baselines import BasalBolusPolicy

        self.bb = BasalBolusPolicy(target=config["pid"]["target"])

    def reset(self) -> None:
        super().reset()
        self.bb.reset()

    def _dose(self, cgm_obs, info):
        return self.bb(cgm_obs, info)


BEHAVIORS = {"pid": AgentPID, "pid_noki": AgentPIDNoKi, "capped_basal_bolus": CappedBasalBolus}


def make_behavior(name: str, config: dict[str, Any]) -> _AgentSpaceBehavior:
    if name not in BEHAVIORS:
        raise ValueError(f"Unknown behavior policy {name!r}; choose from {sorted(BEHAVIORS)}")
    return BEHAVIORS[name](config)
