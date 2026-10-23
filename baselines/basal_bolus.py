from types import SimpleNamespace
from typing import Any

import numpy as np
from simglucose.controller.basal_bolus_ctrller import BBController


class BasalBolusPolicy:
    """Adapt simglucose's basal-bolus controller to the project policy API."""

    def __init__(self, target: float = 140.0) -> None:
        self.controller = BBController(target=target)

    def reset(self) -> None:
        self.controller.reset()

    def __call__(
        self,
        observation: np.ndarray,
        info: dict[str, Any],
    ) -> float:
        sim_observation = SimpleNamespace(CGM=float(observation[0]))
        action = self.controller.policy(
            sim_observation,
            reward=0.0,
            done=False,
            **info,
        )
        return float(action.basal + action.bolus)
