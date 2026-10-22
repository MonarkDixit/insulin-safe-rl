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
    env_seed: int | None = None,
) -> GlucoseCoreEnv:
    """Build the physical-unit core environment used by baselines.

    ``env_seed`` makes the sequence of automatically drawn training seeds
    reproducible. With ``None``, the sequence is initialized from OS entropy.
    """
    resolved_config = load_config() if config is None else config
    return GlucoseCoreEnv(
        patient_name,
        reward_name,
        resolved_config,
        env_seed=env_seed,
    )


def make_agent_env(
    patient_name: str,
    reward_name: str,
    config: Mapping[str, Any] | str | Path | None = None,
    env_seed: int | None = None,
) -> gymnasium.Env:
    """Build the scaled-action, history-observation environment used by RL.

    ``env_seed`` makes the sequence of automatically drawn training seeds
    reproducible. With ``None``, runs use OS entropy and are not reproducible.
    """
    core_env = make_core_env(
        patient_name,
        reward_name,
        config,
        env_seed=env_seed,
    )
    multiplier = float(core_env.config["action_cap_multiplier"])
    action_env = ActionScalingWrapper(core_env, multiplier)
    return HistoryObservationWrapper(action_env, multiplier)


__all__ = ["make_agent_env", "make_core_env"]
