"""Copy the trained models behind every reported method into models/ so they can be committed.

    python scripts/collect_models.py            # copy what is available, list what is missing
    python scripts/collect_models.py --dry-run  # only list

For each method in report_assets/methods/ the source is read from its run_info.yaml:

  PPO (Stable-Baselines3)  runs/<run_dir>/{final_model.zip, vecnormalize.pkl, config.yaml}
  offline (d3rlpy)         runs/offline/<results folder name>/{model.d3, meta.json}

Baselines (basal_bolus, pid, capped_basal_bolus, pid_noki) need no model file.
models/<method>/ then holds everything reproduce.py needs to rerun that method.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path, PureWindowsPath

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
METHODS_DIR = PROJECT_ROOT / "report_assets" / "methods"
MODELS_DIR = PROJECT_ROOT / "models"
BASELINES = {"basal_bolus", "pid", "capped_basal_bolus", "pid_noki"}
SB3_FILES = ("final_model.zip", "vecnormalize.pkl", "config.yaml")
D3RLPY_FILES = ("model.d3", "meta.json")
# Committed fallback for the demo model, which was trained on another laptop.
FALLBACKS = {"ppo_risk_s1": PROJECT_ROOT / "demo_assets" / "ppo_risk_s1"}


def _repo_path(text: str) -> Path:
    """Run paths in run_info.yaml were written on Windows or macOS; normalize both."""
    return PROJECT_ROOT.joinpath(*PureWindowsPath(text).parts)


def model_source(method: str) -> tuple[str, Path] | None:
    """(kind, source folder) for a method, or None for baselines."""
    if method in BASELINES:
        return None
    info = yaml.safe_load((METHODS_DIR / method / "run_info.yaml").read_text(encoding="utf-8"))
    if info.get("run_dir"):
        return "sb3", _repo_path(info["run_dir"])
    results_name = PureWindowsPath(info["source_folder"]).name
    return "d3rlpy", PROJECT_ROOT / "runs" / "offline" / results_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    copied, present, missing = [], [], []
    for method_dir in sorted(p for p in METHODS_DIR.iterdir() if p.is_dir()):
        method = method_dir.name
        source = model_source(method)
        if source is None:
            continue
        kind, folder = source
        files = SB3_FILES if kind == "sb3" else D3RLPY_FILES
        target = MODELS_DIR / method
        if all((target / f).exists() for f in files):
            present.append(method)
            continue
        if not all((folder / f).exists() for f in files) and method in FALLBACKS:
            folder = FALLBACKS[method]
        if not all((folder / f).exists() for f in files):
            missing.append((method, folder))
            continue
        if not args.dry_run:
            target.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(folder / f, target / f)
        copied.append(method)

    print(f"Already in models/: {len(present)}")
    print(f"{'Would copy' if args.dry_run else 'Copied'}: {len(copied)}  {' '.join(copied)}")
    print(f"Missing (model not on this machine): {len(missing)}")
    for method, folder in missing:
        print(f"  {method:<20} expected in {folder.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
