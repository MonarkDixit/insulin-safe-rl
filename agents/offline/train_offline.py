"""Offline RL training with d3rlpy 2.8.1 (handoff Section 8, Step 5).

    python -m agents.offline.train_offline --algo bc    --dataset runs/datasets/pid.npz
    python -m agents.offline.train_offline --algo td3bc --dataset runs/datasets/pid.npz --reward in_range
    python -m agents.offline.train_offline --algo cql   --dataset runs/datasets/pid.npz --reward in_range

Saves ``runs/offline/<name>/model.d3`` + ``meta.json`` (gitignored ``runs/``).
Evaluate with the shared harness:
    python -m eval.harness run --policy d3rlpy:runs/offline/<name>/model.d3 --method-name <name> --cohorts adult

API checked against the installed d3rlpy 2.8.1 source:
  d3rlpy/dataset/compat.py      MDPDataset(observations, actions, rewards, terminals, timeouts=...)
  d3rlpy/dataset/episode_generator.py  episodes end at terminals OR timeouts; only terminals bootstrap to 0
  d3rlpy/algos/qlearning/bc.py, td3_plus_bc.py, cql.py   *Config(...).create(device=...)
  d3rlpy/algos/qlearning/base.py  fit(dataset, n_steps, n_steps_per_epoch, experiment_name, logger_adapter, ...)

Design choices (state these in the report):
* Datasets mark the 480-step truncation as a *timeout*, not a terminal, so value-based
  methods do not treat the end of a simulated day as a terminal state.
* Reward default ``in_range`` (0/1 per step; a low crash adds 0 for the remaining steps).
  ``risk`` and ``asymmetric`` have single-step terminal rewards of hundreds to thousands
  after an early termination; if used, rewards are divided by --reward-scale.
  BC ignores rewards.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_STEPS = {"bc": 20_000, "td3bc": 50_000, "cql": 50_000}


def load_dataset(path: Path, reward: str, reward_scale: float = 1.0):
    import d3rlpy

    data = np.load(path)
    rewards = data[f"rewards_{reward}"].astype(np.float32) / float(reward_scale)
    ds = d3rlpy.dataset.MDPDataset(
        observations=data["observations"].astype(np.float32),
        actions=data["actions"].astype(np.float32),
        rewards=rewards.reshape(-1, 1),
        terminals=data["terminals"].astype(np.float32),
        timeouts=data["timeouts"].astype(np.float32),
        action_space=d3rlpy.ActionSpace.CONTINUOUS,
        action_size=1,
    )
    n_episodes = int((data["terminals"] + data["timeouts"]).sum())
    if len(ds.episodes) != n_episodes:
        raise RuntimeError(f"d3rlpy built {len(ds.episodes)} episodes, dataset has {n_episodes}")
    return ds, int(len(rewards))


def make_algo(name: str, batch_size: int | None):
    import d3rlpy

    if name == "bc":
        cfg = d3rlpy.algos.BCConfig(batch_size=batch_size or 256, learning_rate=1e-3)
    elif name == "td3bc":
        cfg = d3rlpy.algos.TD3PlusBCConfig(batch_size=batch_size or 256, alpha=2.5)
    elif name == "cql":
        cfg = d3rlpy.algos.CQLConfig(batch_size=batch_size or 256)
    else:
        raise ValueError(f"Unknown algo {name!r}")
    return cfg.create(device=False)  # CPU


def train(
    algo: str,
    dataset: Path,
    reward: str = "in_range",
    reward_scale: float = 1.0,
    n_steps: int | None = None,
    seed: int = 0,
    name: str | None = None,
    out_root: Path = PROJECT_ROOT / "runs" / "offline",
    batch_size: int | None = None,
    threads: int = 1,
) -> Path:
    import d3rlpy
    import torch

    torch.set_num_threads(max(1, int(threads)))  # 1 by default, as in the interim runs
    d3rlpy.seed(seed)
    n_steps = n_steps or DEFAULT_STEPS[algo]
    dataset = Path(dataset)
    ds, n_transitions = load_dataset(dataset, reward, reward_scale)
    name = name or f"{algo}_{dataset.stem}_s{seed}"
    run_dir = out_root / name
    run_dir.mkdir(parents=True, exist_ok=True)

    learner = make_algo(algo, batch_size)
    started = time.perf_counter()
    learner.fit(
        ds,
        n_steps=n_steps,
        n_steps_per_epoch=min(n_steps, 5_000),
        experiment_name=name,
        with_timestamp=False,
        logger_adapter=d3rlpy.logging.FileAdapterFactory(root_dir=str(run_dir / "logs")),
        show_progress=False,
        save_interval=10**9,
    )
    elapsed = time.perf_counter() - started
    model_path = run_dir / "model.d3"
    learner.save(str(model_path))

    # Quick fit check on the training data: how closely the policy reproduces logged actions.
    data = np.load(dataset)
    idx = np.random.default_rng(seed).choice(n_transitions, size=min(5000, n_transitions), replace=False)
    pred = learner.predict(data["observations"][idx].astype(np.float32)).reshape(-1)
    mae = float(np.abs(pred - data["actions"][idx].reshape(-1)).mean())

    meta_path = dataset.with_suffix(".json")
    meta = {
        "name": name,
        "algo": algo,
        "dataset": str(dataset),
        "dataset_meta": json.loads(meta_path.read_text()) if meta_path.exists() else None,
        "reward": reward if algo != "bc" else "(unused by BC)",
        "reward_scale": reward_scale,
        "n_steps": n_steps,
        "batch_size": learner.config.batch_size,
        "seed": seed,
        "torch_threads": max(1, int(threads)),
        "transitions": n_transitions,
        "train_action_mae_on_dataset": mae,
        "train_seconds": round(elapsed, 1),
        "d3rlpy_version": d3rlpy.__version__,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: meta[k] for k in ("name", "n_steps", "train_action_mae_on_dataset", "train_seconds")}))
    return model_path


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--algo", required=True, choices=("bc", "td3bc", "cql"))
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--reward", default="in_range", choices=("in_range", "risk", "asymmetric"))
    p.add_argument("--reward-scale", type=float, default=1.0)
    p.add_argument("--n-steps", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--name")
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads (default 1)")
    a = p.parse_args(argv)
    train(a.algo, a.dataset, a.reward, a.reward_scale, a.n_steps, a.seed, a.name, batch_size=a.batch_size,
          threads=a.threads)


if __name__ == "__main__":
    main()
