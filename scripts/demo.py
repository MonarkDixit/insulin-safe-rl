"""Live demo: several insulin-dosing policies on the same virtual patient and day.

    python scripts/demo.py
    python scripts/demo.py --patient child#008 --seed 1001
    python scripts/demo.py --policies basal_bolus pid sb3:demo_assets/ppo_risk_s1 --speed 4 --duration 75
    python scripts/demo.py --patient adult#001 --seed 1001 --save report_assets/figures/keegan/demo_adult001.gif --no-window

Each policy steps its own environment with the same patient and eval seed, in
lockstep, so every policy sees the same meals and sensor noise. Policies and
environments are built exactly as in eval/harness.py, and the final metrics use
eval/metrics.py, so the printed numbers match the evaluation results for that day.

The whole day is simulated first (a few seconds), then animated: the top panel
shows true blood glucose with the 70-180 mg/dL target band, dashed 54 and 250
mg/dL lines and meals as they happen; the bottom panel shows insulin delivered
(symlog scale, since meal boluses are about 100x basal); the right column shows
each policy's current BG, running time in range, time below 70 and crash status.

--speed sets simulated steps (3 minutes each) per animation frame; --duration sets
how long the live window takes for the whole day. --save writes an animated GIF
with matplotlib's PillowWriter; --no-window skips the live window.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_POLICIES = ["basal_bolus", "pid", "sb3:demo_assets/ppo_risk_s1"]
NICE_LABELS = {
    "basal_bolus": "Basal-bolus (told meal sizes)",
    "pid": "PID",
    "ppo_risk_s1": "PPO, risk reward",
}
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#7f5fd6", "#eda100", "#e87ba4"]
INK, MUTED = "#2b2b2b", "#6b6b6b"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--patient", default="adult#001")
    p.add_argument("--seed", type=int, default=1001, help="Eval seed (1001-1020)")
    p.add_argument("--policies", nargs="+", default=DEFAULT_POLICIES,
                   help="Harness policy specs: basal_bolus, pid, sb3:<run dir>, d3rlpy:<model>")
    p.add_argument("--speed", type=int, default=4, help="Simulated 3-minute steps per animation frame")
    p.add_argument("--duration", type=float, default=75.0, help="Seconds the live window takes for the full day")
    p.add_argument("--save", type=Path, help="Write an animated GIF to this path")
    p.add_argument("--gif-fps", type=int, default=12)
    p.add_argument("--no-window", action="store_true", help="Do not open the live window")
    return p.parse_args(argv)


def label_for(spec: str) -> str:
    from eval.harness import default_method_name

    name = default_method_name(spec)
    return NICE_LABELS.get(name, name)


def simulate(patient: str, seed: int, specs: list[str]) -> tuple[list[dict], dict]:
    """Run every policy through the same day in lockstep. Returns per-policy step records."""
    from envs import make_agent_env, make_core_env
    from envs.config import load_config
    from eval.harness import build_policy, check_eval_seeds, run_config_for

    base = load_config()
    check_eval_seeds([seed], base)
    runs = []
    for spec in specs:
        config, reward_name = run_config_for(spec, base)
        policy = build_policy(spec, config)
        factory = make_core_env if policy.env_kind == "core" else make_agent_env
        env = factory(patient, reward_name, config)
        obs, info = env.reset(seed=seed)
        policy.reset()
        runs.append({"spec": spec, "label": label_for(spec), "env": env, "policy": policy, "obs": obs,
                     "info": info, "done": False, "bg": [], "insulin": [], "meal": [], "direction": None})

    horizon = int(base["steps_per_episode"])
    for _ in range(horizon):  # lockstep: every policy takes step t before any takes step t + 1
        for r in runs:
            if r["done"]:
                continue
            action = r["policy"](r["obs"], r["info"])
            r["obs"], _, terminated, truncated, r["info"] = r["env"].step(action)
            r["bg"].append(float(r["info"]["bg"]))
            r["insulin"].append(float(r["info"]["insulin_delivered"]))
            r["meal"].append(float(r["info"]["meal"]))
            if terminated or truncated:
                r["done"] = True
                if r["info"]["terminated_early"]:
                    r["direction"] = r["info"]["termination_direction"]
    for r in runs:
        r["env"].close()
        del r["env"], r["policy"], r["obs"], r["info"]
    return runs, base


def final_metrics(runs: list[dict], config: dict) -> list[dict]:
    from eval.metrics import day_metrics

    return [day_metrics(r["bg"], r["direction"], config) for r in runs]


def print_metrics(runs: list[dict], metrics: list[dict], patient: str, seed: int) -> None:
    print(f"\nFull-day metrics: {patient}, eval seed {seed} (scored with eval/metrics.py over 480 steps)")
    header = f"{'policy':<32}{'TIR %':>8}{'<70 %':>8}{'<54 %':>8}{'>180 %':>8}{'>250 %':>8}{'mean BG':>9}{'LBGI':>7}{'HBGI':>7}  ended"
    print(header)
    print("-" * len(header))
    for r, m in zip(runs, metrics):
        ended = "full day" if not m["terminated_early"] else f"early ({m['termination_direction']}) at step {m['length']}"
        print(f"{r['label']:<32}{m['tir']:>8.2f}{m['below_70']:>8.2f}{m['below_54']:>8.2f}{m['above_180']:>8.2f}"
              f"{m['above_250']:>8.2f}{m['mean_bg']:>9.1f}{m['lbgi']:>7.2f}{m['hbgi']:>7.2f}  {ended}")


def meal_starts(meal: list[float], sample_time: float) -> list[tuple[int, float]]:
    """(step index, grams) for each meal: consecutive steps with meal > 0 form one meal."""
    out, i = [], 0
    while i < len(meal):
        if meal[i] > 0:
            j = i
            while j < len(meal) and meal[j] > 0:
                j += 1
            out.append((i, sum(meal[i:j]) * sample_time))
            i = j
        else:
            i += 1
    return out


def build_animation(runs, metrics, config, patient, seed, speed, interval_ms, show_window):
    import matplotlib

    if not show_window:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.animation import FuncAnimation

    dt_h = float(config["sample_time_min"]) / 60.0
    horizon = int(config["steps_per_episode"])
    lo, hi = float(config["range_low"]), float(config["range_high"])
    longest = max(len(r["bg"]) for r in runs)
    meals = meal_starts(max(runs, key=lambda r: len(r["meal"]))["meal"], float(config["sample_time_min"]))
    max_bg = max(max(r["bg"]) for r in runs)
    y_top = max(350.0, min(620.0, max_bg * 1.08))

    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[3.2, 1], height_ratios=[2.3, 1], wspace=0.06, hspace=0.12)
    ax_bg = fig.add_subplot(gs[0, 0])
    ax_ins = fig.add_subplot(gs[1, 0], sharex=ax_bg)
    ax_txt = fig.add_subplot(gs[:, 1])
    ax_txt.axis("off")

    ax_bg.axhspan(lo, hi, color="#1baf7a", alpha=0.12, zorder=0)
    ax_bg.text(0.15, hi - 4, "target 70-180", va="top", fontsize=8.5, color="#13795a")
    for y, txt in ((54, "54 (severe low)"), (250, "250 (very high)")):
        ax_bg.axhline(y, color=MUTED, linestyle="--", linewidth=1)
        ax_bg.text(0.15, y + 3, txt, ha="left", va="bottom", fontsize=8, color=MUTED)
    ax_bg.set_xlim(0, 24)
    ax_bg.set_ylim(0, y_top)
    ax_bg.set_ylabel("True blood glucose (mg/dL)", color=INK)
    fig.suptitle(f"Live demo: {patient}, eval seed {seed} (same meals and sensor noise for every policy)",
                 color=INK, fontsize=12.5, fontweight="bold", x=0.06, ha="left", y=0.975)
    ax_ins.set_yscale("symlog", linthresh=0.01)
    ins_max = max(max(r["insulin"]) for r in runs)
    ax_ins.set_ylim(0, max(0.1, ins_max * 1.6))
    ticks = [t for t in (0, 0.01, 0.1, 1, 10) if t <= max(0.1, ins_max * 1.6)]
    ax_ins.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax_ins.minorticks_off()
    ax_ins.set_ylabel("Insulin (U/min, symlog)", color=INK)
    ax_ins.set_xlabel("Elapsed time in the day (hours)", color=INK)
    ax_ins.set_xticks(range(0, 25, 3))
    for a in (ax_bg, ax_ins):
        a.spines[["top", "right"]].set_visible(False)
        a.grid(color="#e4e4e4", linewidth=0.8)
        a.set_axisbelow(True)
    plt.setp(ax_bg.get_xticklabels(), visible=False)

    bg_lines, ins_lines, crash_marks = [], [], []
    for k, r in enumerate(runs):
        c = COLORS[k % len(COLORS)]
        (lb,) = ax_bg.plot([], [], color=c, linewidth=2.0, label=r["label"])
        (li,) = ax_ins.plot([], [], color=c, linewidth=1.4)
        (cm,) = ax_bg.plot([], [], marker="X", markersize=11, color=c, linestyle="", zorder=5)
        bg_lines.append(lb)
        ins_lines.append(li)
        crash_marks.append(cm)
    ax_bg.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9.5, ncol=len(runs),
                 borderaxespad=0.2)

    meal_artists = []
    for step_idx, grams in meals:
        x = (step_idx + 1) * dt_h
        v = ax_bg.axvline(x, color=MUTED, linestyle=":", linewidth=1, visible=False)
        t = ax_bg.text(x, y_top * 0.985, f"meal\n{grams:.0f} g", ha="center", va="top", fontsize=7.5,
                       color=INK, visible=False, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#cccccc", lw=0.6))
        meal_artists.append((step_idx, v, t))

    clock = ax_txt.text(0.02, 0.985, "", transform=ax_txt.transAxes, fontsize=12, fontweight="bold", va="top", color=INK)
    panels = []
    for k, r in enumerate(runs):
        y0 = 0.90 - k * (0.86 / max(len(runs), 1))
        c = COLORS[k % len(COLORS)]
        ax_txt.add_patch(plt.Rectangle((0.0, y0 - 0.2), 0.035, 0.2, transform=ax_txt.transAxes, color=c, clip_on=False))
        ax_txt.text(0.07, y0, r["label"], transform=ax_txt.transAxes, fontsize=10.5, fontweight="bold", va="top", color=INK)
        body = ax_txt.text(0.07, y0 - 0.045, "", transform=ax_txt.transAxes, fontsize=10, va="top", color=INK,
                           family="monospace", linespacing=1.45)
        panels.append(body)

    n_frames = int(np.ceil(longest / speed))
    hours = np.arange(1, horizon + 1) * dt_h
    bg_arr = [np.array(r["bg"]) for r in runs]
    ins_arr = [np.array(r["insulin"]) for r in runs]

    def update(frame):
        t = min((frame + 1) * speed, longest)
        clock.set_text(f"Time {int(t * dt_h):02d}:{int(round((t * dt_h % 1) * 60)) % 60:02d} into the day")
        for k, r in enumerate(runs):
            n = min(t, len(r["bg"]))
            bg_lines[k].set_data(hours[:n], bg_arr[k][:n])
            ins_lines[k].set_data(hours[:n], ins_arr[k][:n])
            seen = bg_arr[k][:n]
            crashed = r["direction"] is not None and t >= len(r["bg"])
            if crashed:
                crash_marks[k].set_data([hours[n - 1]], [bg_arr[k][n - 1]])
                status = f"CRASHED ({r['direction']}) at {hours[n - 1]:.1f} h"
            else:
                crash_marks[k].set_data([], [])
                status = "running" if t < horizon else "full day completed"
            tir = 100.0 * np.mean((seen >= lo) & (seen <= hi)) if n else 0.0
            below = 100.0 * np.mean(seen < 70) if n else 0.0
            text = (f"BG now        {seen[-1]:6.0f} mg/dL\n"
                    f"In range      {tir:6.1f} %\n"
                    f"Below 70      {below:6.1f} %\n"
                    f"Status        {status}")
            if t >= longest:  # final frame: show the official full-day scoring
                m = metrics[k]
                text += f"\nFull-day TIR  {m['tir']:6.1f} %  (<70 {m['below_70']:.1f} %)"
            panels[k].set_text(text)
        for step_idx, v, txt in meal_artists:
            vis = step_idx < t
            v.set_visible(vis)
            txt.set_visible(vis)
        return bg_lines + ins_lines + crash_marks + panels + [clock]

    interval = max(10, int(interval_ms))
    # The live animation is only created when a window will show it (avoids an unused-animation warning).
    anim = FuncAnimation(fig, update, frames=n_frames, interval=interval, blit=False, repeat=False) if show_window else None
    return fig, anim, update, n_frames


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.speed < 1:
        sys.exit("--speed must be at least 1")
    if args.no_window and not args.save:
        print("Note: --no-window without --save only prints the metrics table.")

    started = time.perf_counter()
    print(f"Simulating {args.patient}, eval seed {args.seed}, for: {', '.join(args.policies)}")
    runs, config = simulate(args.patient, args.seed, args.policies)
    print(f"Simulated the full day in {time.perf_counter() - started:.1f} s")
    metrics = final_metrics(runs, config)

    n_frames = -(-max(len(r["bg"]) for r in runs) // args.speed)
    interval_ms = 1000.0 * args.duration / n_frames
    show = not args.no_window

    if args.save or show:
        fig, anim, update, n_frames = build_animation(runs, metrics, config, args.patient, args.seed,
                                                      args.speed, interval_ms, show)
        if args.save:
            from matplotlib.animation import PillowWriter

            args.save.parent.mkdir(parents=True, exist_ok=True)
            hold = 3 * args.gif_fps  # hold the final frame for about 3 seconds
            frames = list(range(n_frames)) + [n_frames - 1] * hold
            from matplotlib.animation import FuncAnimation

            gif_anim = FuncAnimation(fig, update, frames=frames, blit=False, repeat=False)
            gif_anim.save(str(args.save), writer=PillowWriter(fps=args.gif_fps), dpi=80)
            print(f"Saved GIF: {args.save} ({len(frames)} frames at {args.gif_fps} fps)")
        if show:
            import matplotlib.pyplot as plt

            print(f"Live window: {n_frames} frames, about {args.duration:.0f} s. Close the window to finish.")
            plt.show()

    print_metrics(runs, metrics, args.patient, args.seed)


if __name__ == "__main__":
    main()
