"""Run the same seeded core/agent episodes in either pinned Python environment."""

import argparse
import json
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from envs import make_agent_env, make_core_env
from envs.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients", nargs="+", default=["adult#001"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path, help="Compare trajectories with a prior JSON report.")
    args = parser.parse_args()
    config = load_config()
    if args.seed in config["eval_seeds"]:
        parser.error("Setup verification must not use reserved evaluation seeds")
    report = {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("simglucose", "gymnasium", "numpy", "torch")},
        "seed": args.seed, "episodes": [],
    }
    started = time.perf_counter()
    for patient in args.patients:
        for name, factory in (("core", make_core_env), ("agent", make_agent_env)):
            env = factory(patient, "in_range", config, env_seed=args.seed)
            try:
                observation, info = env.reset(seed=args.seed)
                assert env.observation_space.contains(observation)
                basal = info["patient_basal_u_per_min"]
                random = np.random.default_rng(args.seed)
                rows = []
                while True:
                    # Exercise random actions, identically mapped for both factories.
                    action = float(random.uniform(-1.0, 1.0))
                    rate = basal * (
                        1.0 + action if action <= 0
                        else 1.0 + (config["action_cap_multiplier"] - 1.0) * action
                    )
                    observation, reward, terminated, truncated, info = env.step(
                        np.array([action if name == "agent" else rate], dtype=np.float32)
                    )
                    assert np.isfinite(observation).all()
                    assert env.observation_space.contains(observation)
                    values = [info["bg"], info["cgm"], info["insulin_delivered"], reward, info["cost"]]
                    assert np.isfinite(values).all()
                    rows.append(values)
                    if terminated or truncated:
                        break
                report["episodes"].append({
                    "patient": patient, "interface": name, "steps": len(rows),
                    "terminated": bool(terminated), "truncated": bool(truncated),
                    "trajectory": rows,
                })
                print(f"PASS {name} {patient}: steps={len(rows)} direction={info['termination_direction']}")
            finally:
                env.close()
    report["wall_clock_seconds"] = time.perf_counter() - started
    if args.compare:
        reference = json.loads(args.compare.read_text(encoding="utf-8"))
        assert reference["seed"] == report["seed"], "Comparison seeds differ"
        assert len(reference["episodes"]) == len(report["episodes"])
        for expected, actual in zip(reference["episodes"], report["episodes"]):
            for key in ("patient", "interface", "steps", "terminated", "truncated"):
                assert expected[key] == actual[key], f"Mismatch: {key}"
            np.testing.assert_allclose(actual["trajectory"], expected["trajectory"], rtol=1e-10, atol=1e-10)
        print("PASS cross-environment trajectories (rtol=atol=1e-10)")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
