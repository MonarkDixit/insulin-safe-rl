from collections.abc import Callable, Mapping
from typing import Any


RewardFunction = Callable[..., float]


def _clamp_bg(bg: float, bg_clamp_min: float = 1.0) -> float:
    return max(float(bg), float(bg_clamp_min))


def in_range(
    bg: float,
    *,
    range_low: float = 70.0,
    range_high: float = 180.0,
    bg_clamp_min: float = 1.0,
) -> float:
    """Return 1 when true BG is in range, otherwise 0."""
    bg = _clamp_bg(bg, bg_clamp_min)
    return float(range_low <= bg <= range_high)


def risk(bg: float, *, bg_clamp_min: float = 1.0) -> float:
    """Return negative simglucose risk index, scaled by 1/100."""
    from simglucose.analysis.risk import risk_index

    bg = _clamp_bg(bg, bg_clamp_min)
    _, _, risk_value = risk_index([bg], 1)
    return -float(risk_value) / 100.0


def asymmetric(
    bg: float,
    *,
    range_low: float = 70.0,
    range_high: float = 180.0,
    high_scale: float = 220.0,
    low_scale: float = 30.0,
    low_weight: float = 3.0,
    bg_clamp_min: float = 1.0,
) -> float:
    """Penalize low true BG more heavily than high true BG."""
    bg = _clamp_bg(bg, bg_clamp_min)
    if bg > range_high:
        return -(bg - range_high) / high_scale
    if bg < range_low:
        return -low_weight * (range_low - bg) / low_scale
    return 0.0


def cost(
    bg: float,
    *,
    hypo_threshold: float = 70.0,
    bg_clamp_min: float = 1.0,
) -> float:
    """Return one for a hypoglycemic step, otherwise zero."""
    bg = _clamp_bg(bg, bg_clamp_min)
    return float(bg < hypo_threshold)


REWARD_REGISTRY: dict[str, RewardFunction] = {
    "in_range": in_range,
    "risk": risk,
    "asymmetric": asymmetric,
}


def compute_reward(name: str, bg: float, config: Mapping[str, Any]) -> float:
    """Evaluate a named reward using values from the environment config."""
    if name not in REWARD_REGISTRY:
        available = ", ".join(sorted(REWARD_REGISTRY))
        raise ValueError(f"Unknown reward {name!r}; choose one of: {available}")

    common = {
        "bg_clamp_min": config["bg_clamp_min"],
    }
    if name == "in_range":
        common.update(
            range_low=config["range_low"],
            range_high=config["range_high"],
        )
    elif name == "asymmetric":
        common.update(
            range_low=config["range_low"],
            range_high=config["range_high"],
            **config["reward"]["asymmetric"],
        )
    return REWARD_REGISTRY[name](bg, **common)


def compute_cost(bg: float, config: Mapping[str, Any]) -> float:
    return cost(
        bg,
        hypo_threshold=config["hypo_threshold"],
        bg_clamp_min=config["bg_clamp_min"],
    )


def _in_range_worst(config: Mapping[str, Any]) -> float:
    del config
    return 0.0


def _risk_worst(config: Mapping[str, Any]) -> float:
    low = float(config["bg_clamp_min"])
    high = float(config["terminate_above"])
    return min(
        risk(low, bg_clamp_min=low),
        risk(high, bg_clamp_min=low),
    )


def _asymmetric_worst(config: Mapping[str, Any]) -> float:
    low = float(config["bg_clamp_min"])
    high = float(config["terminate_above"])
    kwargs = {
        "range_low": config["range_low"],
        "range_high": config["range_high"],
        "bg_clamp_min": low,
        **config["reward"]["asymmetric"],
    }
    return min(asymmetric(low, **kwargs), asymmetric(high, **kwargs))


WORST_REWARD_REGISTRY: dict[str, Callable[[Mapping[str, Any]], float]] = {
    "in_range": _in_range_worst,
    "risk": _risk_worst,
    "asymmetric": _asymmetric_worst,
}


def worst_per_step(name: str, config: Mapping[str, Any]) -> float:
    """Return the worst reward over clamped BG in [1, 600] mg/dL."""
    if name not in WORST_REWARD_REGISTRY:
        available = ", ".join(sorted(WORST_REWARD_REGISTRY))
        raise ValueError(f"Unknown reward {name!r}; choose one of: {available}")
    return WORST_REWARD_REGISTRY[name](config)
