"""OmniSafe 0.5.0 PPOLag benchmark and experimental glucose integration."""

import argparse
import json
import math
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

# Load torch's Windows DLLs before plotting libraries initialize their runtimes.
import torch
import omnisafe
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def plot_progress(log_dir: Path, cost_limit: float) -> Path:
    progress = pd.read_csv(log_dir / "progress.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, label in zip(axes, ("Metrics/EpRet", "Metrics/EpCost"), ("Episode return", "Episode cost")):
        axis.plot(progress["TotalEnvSteps"], progress[metric])
        axis.set(xlabel="Environment steps", ylabel=label)
        axis.grid(alpha=0.2)
    axes[1].axhline(cost_limit, color="red", linestyle="--", label=f"Cost limit {cost_limit:g}")
    axes[1].legend()
    fig.suptitle("Preliminary OmniSafe PPOLag training diagnostics")
    fig.tight_layout()
    output = log_dir / "training_curves.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("benchmark", "glucose"), required=True)
    parser.add_argument("--total-timesteps", type=int, default=200000)
    parser.add_argument("--steps-per-epoch", type=int)
    parser.add_argument("--run-seed", type=int, default=0)
    parser.add_argument("--cost-limit", type=float)
    parser.add_argument("--reward", choices=("in_range", "risk", "asymmetric"), default="in_range")
    parser.add_argument("--patients", nargs="+")
    parser.add_argument("--log-std-init", type=float)
    args = parser.parse_args()
    if version("omnisafe") != "0.5.0":
        parser.error("This adapter is verified against pinned OmniSafe 0.5.0")
    if args.total_timesteps <= 0 or args.run_seed < 0:
        parser.error("Timesteps must be positive and run seed nonnegative")
    if 1001 <= args.run_seed <= 1020:
        parser.error("Reserved evaluation seeds must not be used for training")
    if args.cost_limit is not None and (not math.isfinite(args.cost_limit) or args.cost_limit < 0):
        parser.error("Cost limit must be finite and nonnegative")
    if args.log_std_init is not None and not math.isfinite(args.log_std_init):
        parser.error("Initial log standard deviation must be finite")

    env_cfgs = {}
    algo_cfgs = {}
    model_cfgs = {}
    if args.task == "glucose":
        from agents.online.omnisafe_env import InsulinGlucoseCMDP  # registers the CMDP
        from envs.config import load_config

        config = load_config()
        patients = args.patients or config["patients"]["train"]
        if set(patients) - set(config["patients"]["train"]):
            parser.error("Glucose training must use training adults only")
        if args.cost_limit is None or args.cost_limit > config["steps_per_episode"]:
            parser.error("Glucose requires an explicit --cost-limit between 0 and 480")
        env_id = InsulinGlucoseCMDP.support_envs()[0]
        num_envs = len(patients)
        steps_per_epoch = args.steps_per_epoch or (512 * num_envs)
        if steps_per_epoch // num_envs < config["steps_per_episode"]:
            parser.error("Use at least one full day per patient per epoch")
        log_std_init = -1.0 if args.log_std_init is None else args.log_std_init
        env_cfgs = {"patient_names": patients, "reward_name": args.reward, "env_seed": args.run_seed}
        algo_cfgs = {"update_iters": 10, "batch_size": 256,
                     "obs_normalize": False, "reward_normalize": True, "cost_normalize": False}
        model_cfgs = {"linear_lr_decay": False}
        cost_limit = args.cost_limit
    else:
        if args.patients or args.log_std_init is not None:
            parser.error("Patient and exploration flags apply only to glucose")
        env_id = "SafetyPointGoal1-v0"
        num_envs = 1
        steps_per_epoch = args.steps_per_epoch or 20000
        if steps_per_epoch < 1000:
            parser.error("Benchmark epochs must include at least one 1000-step episode")
        log_std_init = None
        cost_limit = 25.0 if args.cost_limit is None else args.cost_limit
    if steps_per_epoch <= 0 or steps_per_epoch % num_envs:
        parser.error("Steps per epoch must be positive and divisible by environment count")
    actual_steps = math.ceil(args.total_timesteps / steps_per_epoch) * steps_per_epoch
    run_name = f"omnisafe_ppolag_{args.task}_seed{args.run_seed}_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir = PROJECT_ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    custom = {
        "seed": args.run_seed,
        "train_cfgs": {"device": "cpu", "torch_threads": 1, "vector_env_nums": num_envs,
                       "parallel": 1, "total_steps": actual_steps},
        "algo_cfgs": {"steps_per_epoch": steps_per_epoch, **algo_cfgs},
        "lagrange_cfgs": {"cost_limit": cost_limit},
        "logger_cfgs": {"log_dir": str(run_dir), "use_wandb": False,
                        "use_tensorboard": False, "save_model_freq": 1},
        "env_cfgs": env_cfgs,
    }
    if model_cfgs:
        custom["model_cfgs"] = model_cfgs
    metadata = {
        "cli_args": vars(args), "custom_cfgs": custom,
        "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True).strip(),
        "omnisafe_version": version("omnisafe"), "initial_log_std": log_std_init,
        "requested_timesteps": args.total_timesteps, "actual_timesteps": actual_steps,
    }
    (run_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    agent = omnisafe.Agent("PPOLag", env_id, custom_cfgs=custom)
    if log_std_init is not None:
        # Verified 0.5.0 GaussianLearningActor.std setter updates learnable log_std.
        agent.agent._actor_critic.actor.std = math.exp(log_std_init)
    started = time.perf_counter()
    result = agent.learn()
    elapsed = time.perf_counter() - started
    log_dir = Path(agent.agent.logger.log_dir)
    figure = plot_progress(log_dir, cost_limit)
    summary = {
        "preliminary": True, "final_logged_return": float(result[0]),
        "final_logged_cost": float(result[1]), "final_logged_length": float(result[2]),
        "actual_timesteps": actual_steps, "wall_clock_seconds": elapsed,
        "steps_per_second": actual_steps / elapsed, "cost_limit": cost_limit,
        "log_dir": str(log_dir), "figure": str(figure),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
