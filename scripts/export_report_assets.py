import argparse
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from eval.harness import score_method


DEFAULT_TRACES = ("adult#001:1001", "child#008:1001")
REPORT_METHODS_ROOT = PROJECT_ROOT / "report_assets" / "methods"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export small, standardized evaluation assets for sharing."
    )
    parser.add_argument(
        "--method",
        required=True,
        help="Source folder under --results-root.",
    )
    parser.add_argument(
        "--name",
        required=True,
        help="Destination short name (folder name under report_assets/methods/).",
    )
    parser.add_argument(
        "--run",
        type=Path,
        help="Optional runs/... directory used for provenance.",
    )
    parser.add_argument(
        "--traces",
        nargs="+",
        default=list(DEFAULT_TRACES),
        metavar="PATIENT:SEED",
    )
    parser.add_argument(
        "--results-root",
        type=Path,
        default=PROJECT_ROOT / "results",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def resolve_from_project(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_trace_spec(value: str) -> tuple[str, int]:
    try:
        patient, seed_text = value.rsplit(":", maxsplit=1)
        seed = int(seed_text)
    except ValueError as error:
        raise ValueError(
            f"Invalid trace {value!r}; expected PATIENT:SEED"
        ) from error
    if "#" not in patient:
        raise ValueError(
            f"Invalid patient in trace {value!r}; expected e.g. adult#001"
        )
    return patient, seed


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def relative_or_absolute(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path.resolve())


def load_run_info(run_path: Path | None) -> tuple[str | None, dict[str, Any] | None]:
    if run_path is None:
        return None, None
    resolved = resolve_from_project(run_path)
    config_path = resolved / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Run config not found: {config_path}")
    with config_path.open(encoding="utf-8") as config_file:
        run_config = yaml.safe_load(config_file)
    return relative_or_absolute(resolved), run_config.get("cli_args")


def rewrite_method_column(
    source_path: Path,
    destination_path: Path,
    method_name: str,
) -> pd.DataFrame:
    table = pd.read_csv(source_path)
    table["method"] = method_name
    table.to_csv(destination_path, index=False)
    return table


def print_summary(days: pd.DataFrame) -> None:
    print("cohort,days,mean_tir_pct,mean_below_70_pct")
    for cohort, group in days.groupby("cohort", sort=False):
        print(
            f"{cohort},{len(group)},"
            f"{group['tir'].mean():.6f},"
            f"{group['below_70'].mean():.6f}"
        )


def main() -> None:
    args = parse_args()
    results_root = resolve_from_project(args.results_root)
    source_dir = results_root / args.method
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Source method folder not found: {source_dir}")

    episodes_path = source_dir / "episodes.csv"
    if not episodes_path.is_file():
        raise FileNotFoundError(f"Episodes file not found: {episodes_path}")

    day_metrics_path = source_dir / "day_metrics.csv"
    if not day_metrics_path.is_file():
        print(f"Scoring existing traces for {args.method}; no simulation is run.")
        score_method(args.method, results_root=results_root)

    destination = REPORT_METHODS_ROOT / args.name
    if destination.exists():
        if not args.force:
            raise FileExistsError(
                f"Destination already exists: {destination}. "
                "Use --force to replace it."
            )
        shutil.rmtree(destination)
    traces_destination = destination / "traces"
    traces_destination.mkdir(parents=True)

    days = rewrite_method_column(
        day_metrics_path,
        destination / "day_metrics.csv",
        args.name,
    )
    rewrite_method_column(
        episodes_path,
        destination / "episodes.csv",
        args.name,
    )

    copied_traces = []
    for trace_spec in args.traces:
        patient, seed = parse_trace_spec(trace_spec)
        cohort = patient.split("#", maxsplit=1)[0]
        filename = f"{patient}_seed{seed}.csv"
        source_trace = source_dir / cohort / filename
        if not source_trace.is_file():
            print(
                f"WARNING: requested trace is missing: {source_trace}",
                file=sys.stderr,
            )
            continue
        shutil.copy2(source_trace, traces_destination / filename)
        copied_traces.append(trace_spec)

    run_dir, cli_args = load_run_info(args.run)
    provenance = {
        "source_method": args.method,
        "source_folder": relative_or_absolute(source_dir),
        "run_dir": run_dir,
        "cli_args": cli_args,
        "requested_traces": list(args.traces),
        "copied_traces": copied_traces,
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
    }
    with (destination / "run_info.yaml").open(
        "w",
        encoding="utf-8",
    ) as output_file:
        yaml.safe_dump(provenance, output_file, sort_keys=False)

    print(f"Exported {args.method} as {args.name}")
    print(f"destination={relative_or_absolute(destination)}")
    print(f"days={len(days)}, traces_copied={len(copied_traces)}")
    print_summary(days)


if __name__ == "__main__":
    main()
