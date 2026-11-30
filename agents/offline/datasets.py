"""Offline dataset generation (handoff Section 8, Step 4).

Logs a behavior policy acting through ``make_agent_env`` on the adult
training patients with *training* seeds only (the env draws seeds that
exclude eval seeds 1001-1020; each patient gets its own ``env_seed``).

    python -m agents.offline.datasets --behavior pid --days-per-patient 20 --workers 8
    python -m agents.offline.datasets --behavior capped_basal_bolus --days-per-patient 20 --workers 8
    python -m agents.offline.datasets --behavior pid_noki --days-per-patient 20 --workers 8
    python -m agents.offline.datasets --behavior pid --noise-std 0.1     # noisy variant (later)

Output: ``runs/datasets/<name>.npz`` + ``runs/datasets/<name>.json`` (``runs/`` is gitignored).

Per transition t (one 3-minute step):
    observations[t]       162-dim agent observation before acting
    actions[t]            agent action in [-1, 1] actually sent to the env
    next_observations[t]  observation after the step
    rewards_<name>[t]     reward under in_range, risk, and asymmetric, from true BG, including the
                          env's direction-aware early-termination compensation on the terminal step
    costs[t]              env cost (1 per step below 70, plus remaining steps on a low crash)
    bg[t], cgm[t], insulin[t]
    terminals[t]          1 only on early termination (BG < 10 or > 600): a true terminal state
    timeouts[t]           1 on the 480-step truncation: NOT a terminal state
    termination_direction[t]  'low', 'high', or ''
    episode[t], patient[t], seed[t], step[t]

The stored reward for the reward the env ran with (``in_range``) is checked
against the env's own reward on every step, so the recomputed rewards follow
exactly the same rules as online training.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.config import load_config  # noqa: E402

REWARD_NAMES = ("in_range", "risk", "asymmetric")
DEFAULT_OUT = PROJECT_ROOT / "runs" / "datasets"  # gitignored with runs/
BEHAVIOR_NOTES = {
    "pid": "locked PID baseline, exact in agent action space",
    "pid_noki": "locked PID with the integral gain set to 0 in code (kp, kd, target, cap unchanged)",
    "capped_basal_bolus": "basal-bolus with meal announcement, dose mapped to agent action and clipped at 10x basal",
}


def step_rewards(bg: float, direction: str | None, remaining: int, config: dict[str, Any]) -> dict[str, float]:
    """All three rewards for one step, with the env's early-termination compensation."""
    from envs.rewards import compute_reward, termination_per_step

    bg_clamped = max(float(bg), float(config["bg_clamp_min"]))
    out = {}
    for name in REWARD_NAMES:
        r = compute_reward(name, bg_clamped, config)
        if direction is not None and remaining > 0:
            r += remaining * termination_per_step(name, direction, config)
        out[name] = float(r)
    return out


def _collect_patient(task: tuple) -> dict[str, np.ndarray]:
    behavior_name, patient, env_seed, n_days, noise_std, noise_seed, config = task
    from agents.offline.behavior import make_behavior
    from envs import make_agent_env

    env = make_agent_env(patient, "in_range", config, env_seed=env_seed)
    policy = make_behavior(behavior_name, config)
    rng = np.random.default_rng(noise_seed)
    eval_seeds = {int(s) for s in config["eval_seeds"]}
    horizon = int(config["steps_per_episode"])

    cols: dict[str, list] = {k: [] for k in (
        "observations", "actions", "next_observations", "costs", "bg", "cgm", "insulin",
        "terminals", "timeouts", "termination_direction", "seed", "step", "day",
        *[f"rewards_{n}" for n in REWARD_NAMES],
    )}
    seeds_used = []
    for day in range(n_days):
        obs, info = env.reset()  # seedless reset: env draws a fresh training seed
        seed = int(info["seed"])
        if seed in eval_seeds:
            raise RuntimeError(f"Training seed {seed} is an eval seed")
        seeds_used.append(seed)
        policy.reset()
        done = False
        while not done:
            action = policy(obs, info)
            if noise_std > 0:
                action = np.clip(action + rng.normal(0.0, noise_std, size=action.shape), -1.0, 1.0).astype(np.float32)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            direction = info["termination_direction"] if terminated else None
            remaining = horizon - int(info["step"])
            rewards = step_rewards(info["bg"], direction, remaining, config)
            if abs(rewards["in_range"] - float(reward)) > 1e-9:
                raise RuntimeError(f"Recomputed reward {rewards['in_range']} != env reward {reward}")
            cols["observations"].append(obs)
            cols["actions"].append(np.asarray(action, dtype=np.float32).reshape(1))
            cols["next_observations"].append(next_obs)
            cols["costs"].append(float(info["cost"]))
            cols["bg"].append(float(info["bg"]))
            cols["cgm"].append(float(info["cgm"]))
            cols["insulin"].append(float(info["insulin_delivered"]))
            cols["terminals"].append(float(terminated))
            cols["timeouts"].append(float(truncated))
            cols["termination_direction"].append(direction or "")
            cols["seed"].append(seed)
            cols["step"].append(int(info["step"]))
            cols["day"].append(day)
            for n in REWARD_NAMES:
                cols[f"rewards_{n}"].append(rewards[n])
            obs = next_obs
    env.close()

    out = {
        "observations": np.asarray(cols["observations"], dtype=np.float32),
        "actions": np.asarray(cols["actions"], dtype=np.float32),
        "next_observations": np.asarray(cols["next_observations"], dtype=np.float32),
        "termination_direction": np.asarray(cols["termination_direction"], dtype="<U4"),
        "patient": np.asarray([patient] * len(cols["bg"]), dtype="<U16"),
    }
    for k in ("costs", "bg", "cgm", "insulin", "terminals", "timeouts", *[f"rewards_{n}" for n in REWARD_NAMES]):
        out[k] = np.asarray(cols[k], dtype=np.float32 if k.startswith(("rewards", "costs")) else np.float64)
    for k in ("seed", "step", "day"):
        out[k] = np.asarray(cols[k], dtype=np.int64)
    out["_seeds_used"] = np.asarray(seeds_used, dtype=np.int64)
    return out


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def generate(
    behavior: str,
    days_per_patient: int = 20,
    patients: list[str] | None = None,
    noise_std: float = 0.0,
    base_seed: int = 0,
    workers: int = 1,
    out_dir: Path = DEFAULT_OUT,
    name: str | None = None,
) -> Path:
    config = load_config()
    patients = patients or list(config["patients"]["train"])
    test_patients = set(config["patients"]["test"])
    if set(patients) & test_patients:
        raise ValueError("Offline datasets use training (adult) patients only")
    name = name or (f"{behavior}_noise{noise_std:g}" if noise_std > 0 else behavior)
    # distinct, reproducible env_seed per patient (and per base_seed)
    tasks = [
        (behavior, p, 10_000 * (base_seed + 1) + i, days_per_patient, noise_std, 20_000 * (base_seed + 1) + i, config)
        for i, p in enumerate(patients)
    ]
    started = time.perf_counter()
    if workers <= 1:
        parts = [_collect_patient(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_collect_patient, tasks, chunksize=1))
    elapsed = time.perf_counter() - started

    data: dict[str, np.ndarray] = {}
    episode_offset = 0
    episode_ids = []
    for part in parts:
        episode_ids.append(part["day"] + episode_offset)
        episode_offset += int(part["day"].max()) + 1
    for k in parts[0]:
        if k != "_seeds_used":
            data[k] = np.concatenate([p[k] for p in parts])
    data["episode"] = np.concatenate(episode_ids)
    seeds_used = sorted(int(s) for p in parts for s in p["_seeds_used"])

    # integrity checks
    n = len(data["bg"])
    ends = data["terminals"] + data["timeouts"]
    assert np.all(ends <= 1), "a step cannot be both terminal and timeout"
    assert int(ends.sum()) == len(patients) * days_per_patient, "every day must end exactly once"
    assert not (set(seeds_used) & {int(s) for s in config["eval_seeds"]}), "eval seed used"
    assert len(set(seeds_used)) == len(seeds_used) or len(patients) > 1

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = out_dir / f"{name}.npz"
    np.savez_compressed(npz_path, **data)
    meta = {
        "name": name,
        "behavior_policy": behavior,
        "behavior_note": BEHAVIOR_NOTES[behavior],
        "noise_std": noise_std,
        "patients": patients,
        "days_per_patient": days_per_patient,
        "transitions": int(n),
        "episodes": int(len(patients) * days_per_patient),
        "early_terminations": {
            "low": int((data["termination_direction"] == "low").sum()),
            "high": int((data["termination_direction"] == "high").sum()),
        },
        "training_seeds_min_max": [seeds_used[0], seeds_used[-1]],
        "eval_seeds_excluded": True,
        "env_seeds": [t[2] for t in tasks],
        "env_reward_used_for_collection": "in_range",
        "rewards_stored": list(REWARD_NAMES),
        "mean_in_range_reward": float(data["rewards_in_range"].mean()),
        "fraction_steps_below_70": float((data["bg"] < 70).mean()),
        "action_stats": {
            "mean": float(data["actions"].mean()),
            "frac_at_minus1": float((data["actions"] <= -0.999).mean()),
            "frac_at_plus1": float((data["actions"] >= 0.999).mean()),
        },
        "git_commit": git_commit(),
        "created": datetime.now().isoformat(timespec="seconds"),
        "generation_seconds": round(elapsed, 1),
    }
    (out_dir / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("name", "transitions", "episodes", "early_terminations",
                                            "mean_in_range_reward", "fraction_steps_below_70", "generation_seconds")}))
    return npz_path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--behavior", required=True, choices=tuple(BEHAVIOR_NOTES))
    p.add_argument("--days-per-patient", type=int, default=20)
    p.add_argument("--patients", nargs="+")
    p.add_argument("--noise-std", type=float, default=0.0, help="Gaussian noise on agent actions (0 = clean)")
    p.add_argument("--base-seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--name")
    a = p.parse_args(argv)
    generate(a.behavior, a.days_per_patient, a.patients, a.noise_std, a.base_seed, a.workers, a.out_dir, a.name)


if __name__ == "__main__":
    main()
