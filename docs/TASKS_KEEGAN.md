# Tasks: Keegan (macOS, light compute, live demo, final evaluation assembly, Q3)

Tell your Claude: "Read CLAUDE.md, PROJECT_CONTEXT.md and docs/TASKS_KEEGAN.md, then start Task 1. One step at a time; report numbers; don't commit without asking me." Use `./.venv/bin/python` and zsh/bash commands.

**Context:** the presentation (with a required live demo) is due Mon Nov 30, 11:59 pm; the final report the following week. Monark's Windows laptop runs all heavy compute (PPO training and the large evaluations). Your Mac only gets light jobs: small datasets, offline training, adult-only evaluations. You own the **live demo** and the **final cross-method tables and figures**.

Timeline: **Sun** Tasks 1 to 3 · **Mon 10:00** demo pushed · **Mon 12:00 to 14:00** Task 4 (assembly) · **Mon 15:00** slide content to Monark · **Mon 18:00** rehearsal (you drive the demo).

---

## Task 1: Setup and quick checks (30 min)

```
git checkout main
git pull
git checkout -b keegan/final
./.venv/bin/python -m unittest discover -s tests -v
```

1. Print `train_action_mae_on_dataset` from each existing `runs/offline/*/meta.json` (how well BC fits its own training data).
2. Determinism check: `./.venv/bin/python -m eval.harness run --policy pid_agent --cohorts adult --workers 8`. Adult TIR must be exactly 87.608333 (same as `pid`). If not, stop and report: that would mean the agent-space conversion changes doses.

## Task 2: Test why BC fails on PID (about 45 min)

Hypothesis from the interim: PID's integral term accumulates error since midnight, which a 4-hour observation cannot see, so BC cannot imitate it.

1. Add a behavior `pid_noki` in `agents/offline/behavior.py`: the same PID with `ki = 0` (override in code; do not edit `configs/default.yaml`). Register it in `make_behavior` and the dataset CLI choices, and add `pid_noki` as a harness policy spec if needed for evaluation.
2. Evaluate the behavior itself: `--policy pid_noki --method-name pid_noki --cohorts adult`.
3. Dataset (same size as the PID dataset: 20 days, 10 adults, training seeds) and BC with the same settings as `bc_pid`; evaluate as `bc_pid_noki` on adults.
4. Report: `pid_noki` vs `bc_pid_noki` and `pid` vs `bc_pid` (TIR, below 70, early terminations, train MAE). If BC imitates the no-integral PID much better, the hypothesis is supported; that is a good finding for the Q3 slide either way.

## Task 3: Live demo `scripts/demo.py` (Sun evening to Mon 10:00; top priority)

Uses the committed model `demo_assets/ppo_risk_s1/` (Monark pushes it Sunday afternoon) plus the baselines.

Spec:
- CLI: `--patient adult#001 --seed 1001 --policies basal_bolus pid sb3:demo_assets/ppo_risk_s1 --speed 10 --save <path.gif> --no-window`.
- Reuse the harness policy loading and env factories (import from `eval.harness`, `envs`); do not duplicate policy code. Each policy steps its own env with the same patient and eval seed, in lockstep.
- Live matplotlib window: top panel true BG per policy with the 70 to 180 band shaded and dashed 54 and 250 lines, meal markers appearing as meals happen, x-axis in elapsed hours (step x 3 / 60, never time of day); bottom panel insulin delivered (symlog scale, since boluses are about 100x basal); a small live panel per policy: current BG, running time in range, time below 70, crash flag.
- At the end, print one metrics table per policy using `eval.metrics` (same scoring as everything else).
- `--save` writes an animated GIF with matplotlib's PillowWriter (no new dependencies). `--speed` controls steps per frame so a full day lasts about 60 to 90 seconds live.
- Must run on macOS and Windows.

Verify:
1. The demo's printed TIR and below 70 for each policy on `adult#001` seed 1001 equal the harness results for the same day (compare with `report_assets/methods/<m>/traces/` once exported, or run the harness for that one patient and seed).
2. Record two backups: `report_assets/figures/keegan/demo_adult001.gif` (everything works) and `report_assets/figures/keegan/demo_child008.gif` (child#008: shows the generalization problem).

Commit `scripts/demo.py`, any `behavior.py` changes, and the GIFs; push `keegan/final`; PR to main (ask Monark to merge by Mon 10:00).

## Task 4: Final cross-method assembly (Mon 12:00 to 14:00)

After everyone's `report_assets/methods/` are on main (`git merge main --no-edit`), have Claude write `scripts/assemble_report.py` that reads only `report_assets/methods/` and writes:

Tables (`report_assets/tables/`):
1. `summary_ci.csv` and `summary_counts.csv` for every method (patient-level CIs, constraint satisfaction at d = 12 and 19).
2. `headline.csv`: per cohort, TIR, below 70, below 54, above 250, early terminations for `basal_bolus`, `pid`, `ppo_risk` (3 seeds), `ppo_in_range` (3 seeds), `ppo_lag12` (3 seeds, if present), `ppo_fp2` (3 seeds, if present), and the best offline method. For 3-seed methods, average each patient over seeds first, then CI across the 10 patients; label as "3 seeds".
3. `paired_vs_pid.csv`: every method vs `pid`, per cohort, for TIR, below 70, below 54.

Figures (`report_assets/figures/final/`), titles without em dashes, legends never covering data:
1. `cohort_bars.png`: TIR and below 70 by cohort for the headline methods, with CIs and the 70% / 4% target lines.
2. `generalization.png` (Q4): adult to adolescent to child change in TIR and below 70 per headline method.
3. `tradeoff_adults.png`: TIR vs below 70 on adults for all methods.
4. `traces.png`: adult#001 and child#008 (seed 1001) for `basal_bolus`, `pid`, `ppo_risk_s1`, from the exported traces.

Commit and PR by Mon 14:00.

## Task 5: Offline fixes (only if Tasks 1 to 4 are done; otherwise final report)

1. `extended_basal_bolus` behavior: basal-bolus whose meal bolus goes into a queue delivered at the capped rate (10x basal) over the following steps, so the dose is feasible in the agent env but still meal-aware. Evaluate the behavior on adults, then dataset, BC and TD3+BC (`bc_ext_bb`, `td3bc_ext_bb`).
2. Noisy PID data: `--behavior pid --noise-std 0.1`, then BC, TD3+BC, CQL (`bc_pid_noise`, `td3bc_pid_noise`, `cql_pid_noise`). Adults only on the Mac.
3. Export all offline methods (including the interim ones as `bc_pid`, `td3bc_pid`, `bc_capped_bb`, `td3bc_capped_bb`, `capped_basal_bolus`) with `scripts/export_report_assets.py`.

## Task 6: Slide content (by Mon 15:00)

Send Monark bullets and figure choices for slides 7 (live demo: what you will show), 8 (evaluation method), 9 (baselines and Q4), and 12 (Q3 offline RL, including the Ki = 0 result). You drive the live demo at the presentation; keep the GIFs ready as backup.
