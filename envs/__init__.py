from collections.abc import Mapping
from pathlib import Path
from typing import Any

import gymnasium

from envs.agent_wrappers import ActionScalingWrapper, HistoryObservationWrapper
from envs.config import load_config
from envs.glucose_env import GlucoseCoreEnv


def make_core_env(
    patient_name: str,
    reward_name: str,
    config: Mapping[str, Any] | str | Path | None = None,
) -> GlucoseCoreEnv:
    """Build the physical-unit core environment used by baselines."""
    resolved_config = load_config() if config is None else config
    return GlucoseCoreEnv(patient_name, reward_name, resolved_config)


def make_agent_env(
    patient_name: str,
    reward_name: str,
    config: Mapping[str, Any] | str | Path | None = None,
) -> gymnasium.Env:
    """Build the scaled-action, history-observation environment used by RL."""
    core_env = make_core_env(patient_name, reward_name, config)
    multiplier = float(core_env.config["action_cap_multiplier"])
    action_env = ActionScalingWrapper(core_env, multiplier)
    return HistoryObservationWrapper(action_env, multiplier)


__all__ = ["make_agent_env", "make_core_env"]
