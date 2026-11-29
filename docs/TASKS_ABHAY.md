# Tasks: Abhay (Windows, Q2 constraint vs penalty)

Tell your Claude: "Read CLAUDE.md, PROJECT_CONTEXT.md, docs/ABHAY_SAFE_RL.md and docs/TASKS_ABHAY.md, then start Task 1. One step at a time; report numbers; don't commit without asking me."

**Context:** the presentation (with a live demo) is due Mon Nov 30, 11:59 pm. The final report is due the following week. Since the interim, Monark has taken your main Q2 sweep (seed 0 of all five settings) onto his laptop so the laptops run in parallel. Your part is the extra seeds for the two key settings, the OmniSafe benchmark, the Q2 analysis, and your Q2 slides.

Q2 settings (all on reward `in_range`, otherwise identical to the reward study defaults: 300k steps, 10 training adults, log std -1.0, 1 thread):

| Short name | Flags |
|---|---|
| `ppo_fp05_sN` | `--transform fixed_penalty --penalty-lambda 0.5` |
| `ppo_fp2_sN` | `--transform fixed_penalty --penalty-lambda 2` |
| `ppo_fp10_sN` | `--transform fixed_penalty --penalty-lambda 10` |
| `ppo_lag12_sN` | `--transform lagrangian --cost-limit 12` |
| `ppo_lag19_sN` | `--transform lagrangian --cost-limit 19` |

Reference methods already exist: `ppo_in_range_s0..s2` (unconstrained, Monark), `pid`, `basal_bolus`.

Timeline: **Sun night or Mon morning** Tasks 1 to 3 · **Mon 12:00** your assets pushed · **Mon 14:00** Q2 figures · **Mon 15:00** slide content to Monark.

---

## Task 1: Setup (30 min)

```
git checkout main
git pull
```

Both venvs should already exist from your earlier work; if not, follow README.md. Then run the tests in `.venv` (expect 7 pass, 3 skipped) and `.venv-safe` (the OmniSafe tests), and `.\.venv\Scripts\python.exe -m wandb login` if needed. Create your branch: `git checkout -b abhay/q2-final`.

## Task 2: Seeds 1 and 2 for the two key settings (about 55 min, unattended)

```
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform fixed_penalty --penalty-lambda 2 --run-seed 1; `
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform fixed_penalty --penalty-lambda 2 --run-seed 2; `
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform lagrangian --cost-limit 12 --run-seed 1; `
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform lagrangian --cost-limit 12 --run-seed 2
```

Check: no crashes; for Lagrangian runs, lambda rises early and mean episode cost moves toward 12. If lambda stays 0 throughout, stop and tell Monark.

## Task 3: Evaluate on all cohorts (about 40 min, unattended)

For each of the four runs (exact dir names from `runs/`):

```
.\.venv\Scripts\python.exe -m eval.harness run --policy sb3:runs\<run_dir> --method-name ppo_fp2_s1 --cohorts adult adolescent child --workers 8
```

Names: `ppo_fp2_s1`, `ppo_fp2_s2`, `ppo_lag12_s1`, `ppo_lag12_s2`. Report each method's adult TIR and below 70.

## Task 4: OmniSafe benchmark (about 25 min, in `.venv-safe`; never alongside Tasks 2 or 3)

Run PPO-Lagrangian on SafetyPointGoal1 for 200k steps with `scripts/train_omnisafe.py --task benchmark` (check `--help` for the cost limit; use the standard benchmark value and state it). Copy the produced `training_curves.png` to `report_assets/figures/abhay/omnisafe_pointgoal1.png` and note steps per second and final episode return and cost. This is the verification promised in the proposal; label it as an early-training comparison, since OmniSafe's published curves run much longer.

## Task 5: Export and push (by Mon 12:00)

```
.\.venv\Scripts\python.exe scripts\export_report_assets.py --method ppo_fp2_s1 --name ppo_fp2_s1 --run runs\<run_dir>
```

Repeat for the other three. Commit `report_assets/methods/<your 4>/` and `report_assets/figures/abhay/`, push `abhay/q2-final`, open a PR, ask Monark to merge.

## Task 6: Q2 analysis and figures (Mon, after Monark's seed-0 assets are on main, about 12:00)

`git checkout main; git pull; git checkout abhay/q2-final; git merge main --no-edit`. Then have Claude write `scripts/make_q2_figures.py` that reads only `report_assets/methods/` and produces:

1. `report_assets/tables/q2_adults.csv`: adult TIR, below 70, below 54, above 180, early terminations, and constraint satisfaction at d = 12 and 19, for `ppo_in_range` (3 seeds), `ppo_fp2` (3 seeds), `ppo_lag12` (3 seeds), `ppo_fp05_s0`, `ppo_fp10_s0`, `ppo_lag19_s0`, `pid`, `basal_bolus`. For 3-seed methods, average each patient over seeds first, then CI across the 10 patients.
2. Paired comparisons (use `eval.stats` / `eval.harness.compare` with `results_root=report_assets/methods`): `ppo_lag12` vs `ppo_in_range`, `ppo_fp2` vs `ppo_in_range`, `ppo_lag12` vs `ppo_fp2`, and each vs `pid`, on TIR, below 70, below 54. Seed-matched where both have seeds 0 to 2.
3. Figure `report_assets/figures/abhay/q2_tradeoff.png`: adults, x = time below 70, y = TIR, one point per setting (seed means with seed points faint), PID and basal-bolus markers, dashed lines at 2.5% (d = 12) and 4% (d = 19). No legend on top of points.
4. Figure `report_assets/figures/abhay/q2_cohorts.png`: TIR and below 70 by cohort for `ppo_in_range`, `ppo_fp2`, `ppo_lag12`, `pid`.

Commit the script, tables and figures; PR.

**What we want to learn:** does the Lagrangian method fix `in_range`'s unsafe variability (its below-70 ranged 2.5% to 9.3% across seeds) without the hand-tuning a fixed penalty needs, and at what cost in TIR?

## Task 7: Slide content (by Mon 15:00)

Send Monark 3 to 4 bullets for slide 11 (Q2: constraint vs penalty) and which figure to use. Keep claims honest: label results preliminary, and say where seeds are only 1.

## If short on time

Drop Task 4 first (it moves to the final report), then figure 4 in Task 6.
