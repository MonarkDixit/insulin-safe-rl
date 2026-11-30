"""Shared evaluation harness (handoff Section 8, Step 2).

One entry point evaluates any policy on held-out eval seeds, writes traces
and episodes.csv in the shared results format, scores every day with
eval.metrics, and aggregates with patient-level CIs and paired comparisons.

Policy specs:
    basal_bolus                 simglucose basal-bolus (meal-announced), core env
    pid                         locked PID baseline, core env
    capped_basal_bolus          basal-bolus through the agent env, dose clipped at 10x basal (offline behavior policy)
    pid_agent                   PID through the agent env (identical doses to pid; offline behavior policy)
    pid_noki                    PID with ki = 0 through the agent env (offline behavior policy, Ki = 0 test)
    sb3:<run dir or name>       SB3 PPO run from train_ppo.py (final_model.zip + vecnormalize.pkl)
    d3rlpy:<model path>         d3rlpy model saved with save() / learnable (.d3)

Usage (from the repo root):
    python -m eval.harness run   --policy pid --cohorts adult adolescent child --workers 8
    python -m eval.harness run   --policy sb3:runs/ppo_in_range_s0 --method-name ppo_in_range --cohorts adult
    python -m eval.harness score --methods basal_bolus pid
    python -m eval.harness compare --a basal_bolus --b pid --metric tir below_70

Outputs (under results/, gitignored):
    results/<method>/<cohort>/<patient>_seed<seed>.csv     traces (steps 1..480, no reset row)
    results/<method>/episodes.csv                          one row per day (+ termination_direction)
    results/<method>/day_metrics.csv                       per-day metrics (eval.metrics)
    results/eval/summary_ci.csv                            patient-level 95% CIs per method/cohort/metric
    results/eval/summary_counts.csv                        early terminations, constraint satisfaction
    results/eval/paired_<a>_vs_<b>.csv                     paired per-patient comparisons
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from envs.config import load_config  # noqa: E402
from eval.metrics import DEFAULT_BUDGETS, TRACE_COLUMNS, day_metrics, read_trace  # noqa: E402
from eval.stats import counts_summary, cohort_summary, paired_comparison  # noqa: E402

EPISODE_COLUMNS = (
    "method",
    "cohort",
    "patient",
    "seed",
    "length",
    "terminated_early",
    "total_reward",
    "total_cost",
    "termination_direction",  # added by the harness; existing columns unchanged
)
COHORTS = ("adult", "adolescent", "child")
BASELINES = ("basal_bolus", "pid")
# Behavior policies of the offline datasets, acting through the agent env.
AGENT_BEHAVIORS = {"capped_basal_bolus": "capped_basal_bolus", "pid_agent": "pid", "pid_noki": "pid_noki"}
DEFAULT_RESULTS = PROJECT_ROOT / "results"


def cohort_for(patient: str) -> str:
    return patient.split("#", maxsplit=1)[0]


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------


class _Policy:
    """Uniform wrapper: env_kind is 'core' (U/min actions) or 'agent' ([-1, 1] actions)."""

    env_kind = "core"

    def reset(self) -> None:  # called at each episode start
        pass

    def __call__(self, observation: np.ndarray, info: dict[str, Any]):
        raise NotImplementedError


class _Baseline(_Policy):
    env_kind = "core"

    def __init__(self, name: str, config: dict[str, Any]):
        from baselines import BasalBolusPolicy, PIDPolicy

        if name == "basal_bolus":
            self.policy = BasalBolusPolicy(target=config["pid"]["target"])
        elif name == "pid":
            g = config["pid"]
            self.policy = PIDPolicy(
                g["kp"], g["ki"], g["kd"], target=g["target"],
                action_cap_multiplier=config["action_cap_multiplier"],
            )
        else:
            raise ValueError(f"Unknown baseline {name!r}")

    def reset(self) -> None:
        self.policy.reset()

    def __call__(self, observation, info):
        return self.policy(observation, info)


class _SB3Run(_Policy):
    """SB3 PPO run saved by scripts/train_ppo.py. Deterministic actions.

    Training used VecNormalize(norm_obs=False, norm_reward=True): observations
    are not normalized, so the raw agent observation is passed to the model.
    We still load vecnormalize.pkl and refuse runs that normalized observations.
    """

    env_kind = "agent"

    def __init__(self, run_dir: Path):
        import torch
        from stable_baselines3 import PPO

        torch.set_num_threads(1)
        self.run_dir = run_dir
        stats_path = run_dir / "vecnormalize.pkl"
        if stats_path.exists():
            import pickle

            with stats_path.open("rb") as f:
                vecnorm = pickle.load(f)
            if getattr(vecnorm, "norm_obs", False):
                raise ValueError(f"{run_dir}: VecNormalize normalizes observations; not supported by this pipeline")
        self.model = PPO.load(run_dir / "final_model", device="cpu")

    def __call__(self, observation, info):
        action, _ = self.model.predict(observation, deterministic=True)
        return action


class _D3rlpyModel(_Policy):
    """d3rlpy (2.x) model saved with ``algo.save(path)`` (.d3). Deterministic actions."""

    env_kind = "agent"

    def __init__(self, path: Path):
        import d3rlpy
        import torch

        torch.set_num_threads(1)

        self.algo = d3rlpy.load_learnable(str(path), device=False)

    def __call__(self, observation, info):
        return self.algo.predict(np.asarray(observation, dtype=np.float32)[None])[0]


def resolve_run_dir(text: str) -> Path:
    p = Path(text)
    for candidate in ([p] if p.is_absolute() else [PROJECT_ROOT / p, PROJECT_ROOT / "runs" / p]):
        if candidate.is_dir():
            return candidate.resolve()
    raise FileNotFoundError(f"Run directory not found: {text}")


def build_policy(spec: str, config: dict[str, Any]) -> _Policy:
    if spec in BASELINES:
        return _Baseline(spec, config)
    if spec in AGENT_BEHAVIORS:
        from agents.offline.behavior import make_behavior

        return make_behavior(AGENT_BEHAVIORS[spec], config)
    kind, _, target = spec.partition(":")
    if kind == "sb3":
        return _SB3Run(resolve_run_dir(target))
    if kind == "d3rlpy":
        return _D3rlpyModel(Path(target).resolve())
    raise ValueError(f"Unknown policy spec {spec!r} (use basal_bolus, pid, sb3:<run>, d3rlpy:<path>)")


def default_method_name(spec: str) -> str:
    if spec in BASELINES or spec in AGENT_BEHAVIORS:
        return spec
    kind, _, target = spec.partition(":")
    return Path(target).stem if kind == "d3rlpy" else Path(target).name


def run_config_for(spec: str, base_config: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Config and reward name to evaluate with. SB3 runs carry the project config they trained on."""
    if spec.startswith("sb3:"):
        import yaml

        run_dir = resolve_run_dir(spec[4:])
        with (run_dir / "config.yaml").open(encoding="utf-8") as f:
            meta = yaml.safe_load(f)
        run_config = meta.get("project_config", base_config)
        if run_config["eval_seeds"] != base_config["eval_seeds"]:
            raise ValueError("Run config has different eval seeds from configs/default.yaml")
        return run_config, str(meta["cli_args"]["reward"])
    return base_config, "in_range"


# ---------------------------------------------------------------------------
# Episodes
# ---------------------------------------------------------------------------


def run_episode(task: tuple) -> dict[str, Any]:
    spec, method, patient, seed, reward_name, config, results_root = task
    from envs import make_agent_env, make_core_env

    policy = build_policy(spec, config)
    factory = make_core_env if policy.env_kind == "core" else make_agent_env
    env = factory(patient, reward_name, config)
    observation, info = env.reset(seed=seed)
    if int(info["seed"]) != seed:
        raise RuntimeError("Environment did not use the requested eval seed")
    policy.reset()

    rows = []
    total_reward = 0.0
    total_cost = 0.0
    done = False
    while not done:
        action = policy(observation, info)
        observation, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += float(reward)
        total_cost += float(info["cost"])
        rows.append(
            {
                "step": info["step"],
                "time": info["time"].isoformat(),
                "bg": info["bg"],
                "cgm": info["cgm"],
                "insulin": info["insulin_delivered"],
                "meal": info["meal"],
                "reward": reward,
                "cost": info["cost"],
            }
        )
    env.close()

    cohort = cohort_for(patient)
    path = Path(results_root) / method / cohort / f"{patient}_seed{seed}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=TRACE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    return {
        "method": method,
        "cohort": cohort,
        "patient": patient,
        "seed": seed,
        "length": len(rows),
        "terminated_early": bool(info["terminated_early"]),
        "total_reward": total_reward,
        "total_cost": total_cost,
        # direction only for days that ended early (a crash on step 480 leaves no steps to pad)
        "termination_direction": (info["termination_direction"] or "") if info["terminated_early"] else "",
    }


def merge_episodes(path: Path, new_rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Write episodes.csv, replacing rows for re-run (patient, seed) pairs and keeping the rest."""
    new = pd.DataFrame(new_rows, columns=EPISODE_COLUMNS)
    if path.exists():
        old = pd.read_csv(path)
        key_new = set(zip(new["patient"], new["seed"]))
        old = old[[k not in key_new for k in zip(old["patient"], old["seed"])]]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(["cohort", "patient", "seed"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(path, index=False)
    return new


def select_patients(config: dict[str, Any], cohorts: list[str] | None, patients: list[str] | None) -> list[str]:
    all_patients = list(config["patients"]["train"]) + list(config["patients"]["test"])
    if patients and cohorts:
        raise ValueError("Use either --patients or --cohorts, not both")
    if patients:
        unknown = set(patients) - set(all_patients)
        if unknown:
            raise ValueError(f"Unknown patients: {sorted(unknown)}")
        return list(patients)
    if cohorts:
        return [p for p in all_patients if cohort_for(p) in cohorts]
    return all_patients


def check_eval_seeds(seeds: list[int], config: dict[str, Any]) -> None:
    bad = sorted(set(seeds) - {int(s) for s in config["eval_seeds"]})
    if bad:
        raise ValueError(f"Refusing non-eval seeds {bad}: the harness only evaluates on eval seeds 1001-1020")


def evaluate(
    spec: str,
    method: str | None = None,
    cohorts: list[str] | None = None,
    patients: list[str] | None = None,
    seeds: list[int] | None = None,
    workers: int = 1,
    results_root: Path = DEFAULT_RESULTS,
) -> pd.DataFrame:
    base = load_config()
    config, reward_name = run_config_for(spec, base)
    method = method or default_method_name(spec)
    patient_list = select_patients(config, cohorts, patients)
    seed_list = [int(s) for s in (seeds or config["eval_seeds"])]
    check_eval_seeds(seed_list, base)

    tasks = [(spec, method, p, s, reward_name, config, str(results_root)) for p in patient_list for s in seed_list]
    started = time.perf_counter()
    if workers <= 1:
        rows = [run_episode(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(run_episode, tasks, chunksize=1))
    print(f"{method}: {len(tasks)} days in {time.perf_counter() - started:.1f}s")
    merge_episodes(Path(results_root) / method / "episodes.csv", rows)
    return score_method(method, results_root, config)


# ---------------------------------------------------------------------------
# Scoring and aggregation
# ---------------------------------------------------------------------------


def score_method(
    method: str,
    results_root: Path = DEFAULT_RESULTS,
    config: dict[str, Any] | None = None,
    budgets=DEFAULT_BUDGETS,
) -> pd.DataFrame:
    """Per-day metrics for every day listed in results/<method>/episodes.csv."""
    config = config or load_config()
    root = Path(results_root)
    episodes = pd.read_csv(root / method / "episodes.csv")
    rows = []
    for ep in episodes.itertuples(index=False):
        trace = read_trace(root / method / ep.cohort / f"{ep.patient}_seed{int(ep.seed)}.csv", config)
        direction = getattr(ep, "termination_direction", None)
        direction = direction if isinstance(direction, str) and direction else None
        if len(trace) != int(ep.length):
            raise ValueError(f"{method}/{ep.patient}/seed{ep.seed}: trace has {len(trace)} rows, episodes.csv says {ep.length}")
        metrics = day_metrics(trace["bg"].to_numpy(dtype=float), direction, config, budgets)
        if abs(metrics["total_cost"] - float(ep.total_cost)) > 1e-9:
            raise ValueError(
                f"{method}/{ep.patient}/seed{ep.seed}: metric cost {metrics['total_cost']} != env cost {ep.total_cost}"
            )
        row = {"method": method, "cohort": ep.cohort, "patient": ep.patient, "seed": int(ep.seed)}
        for extra in ("run_id", "train_seed"):
            if hasattr(ep, extra):
                row[extra] = getattr(ep, extra)
        row.update(metrics)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(root / method / "day_metrics.csv", index=False)
    return table


def load_day_metrics(methods: list[str], results_root: Path = DEFAULT_RESULTS) -> pd.DataFrame:
    frames = [pd.read_csv(Path(results_root) / m / "day_metrics.csv") for m in methods]
    days = pd.concat(frames, ignore_index=True)
    days["termination_direction"] = days["termination_direction"].fillna("")
    order = {c: i for i, c in enumerate(COHORTS)}
    days["_cohort_order"] = days["cohort"].map(order)
    days = days.sort_values(["method", "_cohort_order", "patient", "seed"]).drop(columns="_cohort_order")
    return days.reset_index(drop=True)


def summarize(methods: list[str], results_root: Path = DEFAULT_RESULTS) -> tuple[pd.DataFrame, pd.DataFrame]:
    days = load_day_metrics(methods, results_root)
    out = Path(results_root) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    ci = cohort_summary(days)
    counts = counts_summary(days)
    ci.to_csv(out / "summary_ci.csv", index=False)
    counts.to_csv(out / "summary_counts.csv", index=False)
    return ci, counts


def compare(
    method_a: str,
    method_b: str,
    metrics: list[str],
    results_root: Path = DEFAULT_RESULTS,
) -> pd.DataFrame:
    days = load_day_metrics([method_a, method_b], results_root)
    summaries, tables = [], []
    cohorts = [c for c in COHORTS if c in set(days["cohort"].astype(str))]
    for metric in metrics:
        for cohort in cohorts:
            s, t = paired_comparison(days, method_a, method_b, metric, cohort)
            summaries.append(s)
            t.insert(0, "metric", metric)
            tables.append(t)
    out = Path(results_root) / "eval"
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / f"paired_{method_a}_vs_{method_b}.csv", index=False)
    pd.concat(tables).to_csv(out / f"paired_{method_a}_vs_{method_b}_per_patient.csv", index=False)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_ci(ci: pd.DataFrame, metrics=("tir", "below_70", "below_54", "above_180", "above_250", "lbgi", "hbgi")) -> None:
    pd.set_option("display.width", 200)
    view = ci[ci["metric"].isin(metrics)].copy()
    view["ci_95"] = view.apply(lambda r: f"[{r['lower_display']:.2f}, {r['upper']:.2f}]", axis=1)
    print(view[["method", "cohort", "metric", "mean", "ci_95"]].to_string(index=False, float_format=lambda v: f"{v:.6f}"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Evaluate a policy on eval seeds, then score it")
    r.add_argument("--policy", required=True, help="basal_bolus | pid | capped_basal_bolus | pid_agent | pid_noki | sb3:<run> | d3rlpy:<path>")
    r.add_argument("--method-name", help="Results folder name (default from the policy spec)")
    r.add_argument("--cohorts", nargs="+", choices=COHORTS)
    r.add_argument("--patients", nargs="+")
    r.add_argument("--seeds", nargs="+", type=int, help="Subset of eval seeds 1001-1020 (default: all 20)")
    r.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    r.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)

    s = sub.add_parser("score", help="Score existing traces and write CI summaries")
    s.add_argument("--methods", nargs="+", required=True)
    s.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)

    c = sub.add_parser("compare", help="Paired per-patient comparison of two scored methods")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--metric", nargs="+", default=["tir", "below_70"])
    c.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)

    args = parser.parse_args(argv)
    if args.command == "run":
        evaluate(args.policy, args.method_name, args.cohorts, args.patients, args.seeds, args.workers, args.results_root)
        name = args.method_name or default_method_name(args.policy)
        ci, counts = summarize([name], args.results_root)
        _print_ci(ci)
        print(counts.to_string(index=False))
    elif args.command == "score":
        for m in args.methods:
            score_method(m, args.results_root)
        ci, counts = summarize(args.methods, args.results_root)
        _print_ci(ci)
        print(counts.to_string(index=False))
    elif args.command == "compare":
        out = compare(args.a, args.b, args.metric, args.results_root)
        print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
