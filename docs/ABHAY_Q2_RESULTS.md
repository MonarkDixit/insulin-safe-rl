# Q2 final runs: constraint vs penalty (preliminary)

Owner: Abhay. Date: 2026-11-29. Branch `abhay/q2-final`, created from `main` at `7a7b44e`.

This report covers Tasks 1 to 6 of `docs/TASKS_ABHAY.md`: seeds 1 and 2 for the two key Q2 settings, their held-out evaluation, the OmniSafe benchmark, the exported report assets, and the full Q2 comparison including Monark's seed-0 runs and the baselines ([Full Q2 comparison](#full-q2-comparison-task-6-all-seeds)). All results are preliminary until the final report.

## Q2 answer in brief (all seeds, adults unless noted)

- **Unconstrained `in_range` PPO is stable in TIR but not in safety.** TIR is 78.3% to 78.8% across seeds, but time below 70 ranges from 2.5% to 9.3%.
- **Both safety methods remove that hypoglycemia variability.** Fixed penalty λ = 2 averages 1.05% below 70 (seeds 0.60% to 1.91%) and the Lagrangian with d = 12 averages 1.36% (seeds 0.00% to 2.28%). Paired against `in_range`, that is 4.4 and 4.1 points less time below 70 (p < 0.01).
- **Both cost time in range.** Against `in_range` (seed-matched): -16.5 points for fixed penalty and -24.7 points for the Lagrangian. Neither reaches PID (87.6% TIR, 2.49% below 70). Against PID, the reductions in time below 70 (-1.4 and -1.1 points) are not significant (p of about 0.06).
- **A fixed penalty is very sensitive to λ.** On seed 0, λ = 0.5, 2 and 10 give TIR of 82.5%, 59.2% and 40.1%, and time below 70 of 3.72%, 0.60% and 0.24%.
- **The Lagrangian budget is interpretable, but the multiplier is fragile.** Seed 0 landed at 2.28% below 70 against a 2.5% budget, with 72.8% TIR, the best constrained model. Seed 1 overshot and collapsed into under-dosing (26.5% TIR). Across seeds, adult TIR ranges from 26.5% to 72.8% for the Lagrangian, against 57.1% to 69.9% for fixed penalty. The d = 19 run also overshot (its multiplier peaked at 5.4) and ended over-cautious, without collapsing. The tuning problem moves from the penalty weight to the dual learning rate.
- **Constraint satisfaction alone is misleading.** The collapsed seed meets the d = 12 budget on 100% of days while spending 73.5% of the day above 180.
- **In children, both methods roughly halve hypoglycemia** relative to PID and `in_range` (about 6% vs 12.4% and 14.2% below 70). That is still above the 4% target, with high crashes on 8 to 12 of 200 child days per working seed.

## Summary of seeds 1 and 2

- Seeds 1 and 2 of fixed penalty with lambda 2 (`ppo_fp2`) and of the SB3 Lagrangian with budget d = 12 (`ppo_lag12`) were trained, evaluated on all 30 patients, and exported to `report_assets/methods/`.
- **Hypoglycemia is low in adults.** All four models keep adult time below 70 under 2%. In the interim, unconstrained `in_range` PPO ranged from 2.5% to 9.3% across seeds.
- **Time in range pays for it.** Adult TIR is 26.5% to 69.9%, against 87.6% for PID and 96.0% for basal-bolus.
- **`ppo_lag12_s1` failed in the opposite direction.** Its multiplier reached 8.25 and the policy learned to under-dose: adult TIR 26.5%, 73.5% above 180, 0% below 70. In children, 167 of 200 days ended in a high crash (BG above 600). The Lagrangian removed the hypoglycemia, but the dual dynamics brought their own seed-to-seed variability.
- **`ppo_lag12_s2` behaved as intended.** Training cost stayed near the budget. On held-out days it matches `ppo_fp2_s2` on hypoglycemia (paired difference in adult below 70: -0.11 points, p = 0.53) but has 7.8 points less adult TIR.
- **Children are unsafe for every working model.** Every model except `ppo_lag12_s1` spends 6.2% to 8.9% of the day below 70 in children, above the 4% clinical target.
- **"Constraint satisfaction" alone is misleading.** `ppo_lag12_s1` satisfies d = 12 on 100% of days in every cohort while running dangerously high. Q2 tables must show time above 180 and above 250 and high crashes next to it.
- **The OmniSafe benchmark only shows early learning.** PPOLag on SafetyPointGoal1 (200k steps, 183 steps/s) raised episode return from -0.28 to 7.03, but episode cost stayed between 59 and 85 against a limit of 25. This is an early-training check, not a reproduction of the published curves.

## Setup

| Short name | Flags (all with `--reward in_range`) | Run directory |
|---|---|---|
| `ppo_fp2_s1` | `--transform fixed_penalty --penalty-lambda 2 --run-seed 1` | `runs/ppo_fixed_penalty_in_range_seed1_20261129_201627` |
| `ppo_fp2_s2` | `--transform fixed_penalty --penalty-lambda 2 --run-seed 2` | `runs/ppo_fixed_penalty_in_range_seed2_20261129_202343` |
| `ppo_lag12_s1` | `--transform lagrangian --cost-limit 12 --run-seed 1` | `runs/ppo_lagrangian_sb3_in_range_seed1_20261129_203039` |
| `ppo_lag12_s2` | `--transform lagrangian --cost-limit 12 --run-seed 2` | `runs/ppo_lagrangian_sb3_in_range_seed2_20261129_203651` |

The other settings are the `scripts/train_ppo.py` defaults, the same as the reward study and Monark's seed-0 runs:
- **Training budget:** 300,000 requested steps. The actual count was 302,080, because SB3 rounds up to whole rollouts: 59 rollouts of 512 steps x 10 workers.
- **Patients:** the 10 training adults.
- **Policy:** initial log std -1.0, 1 torch thread.
- **Lagrangian:** `--lambda-init 0`, `--lambda-lr 0.01`.

Every run recorded commit `7a7b44e`, and the working tree was clean, so each run matches a committed snapshot.

**Seeds.** No evaluation seed was used in training:
- The first reset of each worker uses `run_seed + worker index`: 1 to 10 for seed 1 and 2 to 11 for seed 2.
- Later episodes are drawn from per-worker RNGs seeded with `run_seed * 1000 + index`.
- The environment excludes eval seeds 1001 to 1020 from every draw.

**Evaluation.** `eval.harness run` used the deterministic policy on all 30 patients x 20 eval seeds, giving 600 days per model, with 8 workers. Scoring follows `CLAUDE.md`:
- Metrics cover steps 1 to 480, with directional padding after early termination.
- 95% CIs are taken across the 10 patient means per cohort (t distribution), with lower bounds truncated at 0.

**Checks before training (Task 1).**
- In `.venv`, 7 tests pass and 3 OmniSafe tests skip, as the brief expects.
- In `.venv-safe`, the 3 OmniSafe adapter tests pass.
- A one-rollout Lagrangian smoke run (seed 900, 5,120 steps) completed: lambda went from 0 to 1.105 after a first-rollout mean cost of 122.5.

### Deviations from the brief

1. **W&B ran in offline mode** (`WANDB_MODE=offline`) because this laptop has no W&B login. Training and its outputs are the same as with online logging. The curves are in `wandb/offline-run-20261129_*`. To upload them, run `.\.venv\Scripts\python.exe -m wandb login`, then `.\.venv\Scripts\python.exe -m wandb sync wandb\offline-run-*`.
2. **`tests/test_metrics.py` was not run.** It imports `pytest`, which is not in `requirements.txt`. It was not installed, to avoid adding a dependency.
3. **The runs were faster than the brief's estimates.** Training took 6 to 7 min per run and evaluation 3 to 4 min per model, on a 22-thread laptop. All jobs still ran one at a time.

## Training diagnostics

The numbers below come from stochastic training episodes (`safety_training.csv`, one row per 5,120-step rollout), not from held-out evaluation. "Last 10" is the mean over the final 10 rollouts.

| Run | Wall clock | Steps/s | Final lambda | Max lambda | Last-10 cost/day | Last-10 days within d = 12 | Last-10 TIR | Last-10 below 70 |
|---|---|---|---|---|---|---|---|---|
| `ppo_fp2_s1` | 7.1 min | 708 | 2 (fixed) | 2 | 21.2 | n/a | 74.3% | 4.42% |
| `ppo_fp2_s2` | 6.8 min | 743 | 2 (fixed) | 2 | 18.7 | n/a | 78.2% | 3.89% |
| `ppo_lag12_s1` | 6.0 min | 833 | 7.62 | 8.25 | 7.1 | 94% | 38.6% | 1.48% |
| `ppo_lag12_s2` | 6.1 min | 825 | 6.34 | 6.34 | 20.3 | 66% | 76.5% | 4.23% |

Lagrangian multiplier path (lambda used in the rollout, mean cost per completed day, training TIR):

| Steps | s1 lambda | s1 cost | s1 TIR | s2 lambda | s2 cost | s2 TIR |
|---|---|---|---|---|---|---|
| 5,120 | 0.00 | 108.9 | 68.8% | 0.00 | 110.5 | 67.8% |
| 30,720 | 4.54 | 100.5 | 68.0% | 3.72 | 39.7 | 70.4% |
| 56,320 | 6.74 | 22.0 | 74.9% | 4.28 | 19.3 | 68.5% |
| 81,920 | 7.49 | 7.8 | 45.0% | 4.39 | 21.5 | 61.3% |
| 133,120 | 7.16 | 10.2 | 69.3% | 4.88 | 10.5 | 62.7% |
| 209,920 | 8.05 | 5.7 | 54.6% | 4.95 | 17.3 | 67.5% |
| 261,120 | 8.11 | 10.2 | 37.7% | 5.68 | 11.0 | 77.7% |
| 302,080 | 7.74 | 0.0 | 32.1% | 6.20 | 26.2 | 72.5% |

The brief's sanity check passes for both runs: lambda rises early, and mean cost moves from about 110 toward 12. The two seeds then diverge.

- **Seed 2** settled with lambda between 4.3 and 6.3 and cost oscillating around the budget (5 to 26 per day). Lambda was still slowly rising at the end, because late costs averaged above 12.
- **Seed 1** pushed lambda to about 7.5 within 80k steps and above 8 later, and the policy moved to under-dosing. When cost is 0, the multiplier can fall by at most `lambda_lr x d = 0.12` per rollout. So lambda stayed near 8 while training TIR fell to about 32% and cost reached 0 in the last rollouts.

This is a known failure mode of projected dual ascent with a slow multiplier and a reward (`in_range`) that is neutral to how far above 180 glucose goes. It is not a code fault. No hyperparameters were changed after seeing these results, because tuning on evaluation outcomes is not allowed.

## Held-out evaluation

Values are means with 95% CIs across 10 patient means; each patient has 20 held-out days. Early terminations are counted out of 200 days per cohort, split by direction. "Within d" is the share of days with total cost at or below d.

### Adults (training patients, held-out days)

| Method | TIR | Below 70 | Below 54 | Above 180 | Above 250 | Mean BG | Early term. (low/high) | Within d = 12 | Within d = 19 |
|---|---|---|---|---|---|---|---|---|---|
| `ppo_fp2_s1` | 57.1 [50.1, 64.1] | 0.66 [0.00, 1.50] | 0.19 [0.00, 0.47] | 42.3 | 7.6 | 179 | 0 (0/0) | 91.0% | 93.0% |
| `ppo_fp2_s2` | 69.9 [60.4, 79.5] | 1.91 [0.00, 3.92] | 0.46 [0.00, 1.12] | 28.2 | 3.4 | 161 | 0 (0/0) | 75.5% | 81.0% |
| `ppo_lag12_s1` | 26.5 [21.2, 31.7] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 73.5 | 56.1 | 277 | 3 (0/3) | 100.0% | 100.0% |
| `ppo_lag12_s2` | 62.1 [52.6, 71.6] | 1.80 [0.00, 4.02] | 0.54 [0.00, 1.45] | 36.1 | 4.1 | 168 | 0 (0/0) | 80.5% | 82.0% |

References from the team docs: PID adult TIR 87.6% and basal-bolus adult TIR 96.0% (both from `docs/TASKS_MONARK.md`). Unconstrained `in_range` PPO had 2.5% to 9.3% adult time below 70 across its three interim seeds.

### Adolescents (held-out cohort)

| Method | TIR | Below 70 | Below 54 | Above 180 | Above 250 | Mean BG | Early term. (low/high) | Within d = 12 | Within d = 19 |
|---|---|---|---|---|---|---|---|---|---|
| `ppo_fp2_s1` | 55.8 [48.8, 62.8] | 0.96 [0.33, 1.60] | 0.35 [0.04, 0.65] | 43.2 | 21.3 | 195 | 0 (0/0) | 88.5% | 89.5% |
| `ppo_fp2_s2` | 61.3 [51.8, 70.9] | 2.84 [1.10, 4.57] | 0.94 [0.09, 1.78] | 35.8 | 16.3 | 180 | 0 (0/0) | 63.0% | 70.5% |
| `ppo_lag12_s1` | 28.4 [24.5, 32.4] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 71.6 | 55.4 | 307 | 42 (0/42) | 100.0% | 100.0% |
| `ppo_lag12_s2` | 57.8 [49.1, 66.6] | 2.38 [0.53, 4.24] | 0.63 [0.00, 1.34] | 39.8 | 17.8 | 186 | 0 (0/0) | 68.0% | 74.0% |

### Children (held-out cohort)

| Method | TIR | Below 70 | Below 54 | Above 180 | Above 250 | Mean BG | Early term. (low/high) | Within d = 12 | Within d = 19 |
|---|---|---|---|---|---|---|---|---|---|
| `ppo_fp2_s1` | 50.2 [46.2, 54.3] | 6.24 [2.73, 9.75] | 3.21 [0.61, 5.81] | 43.5 | 23.9 | 199 | 11 (0/11) | 38.5% | 44.5% |
| `ppo_fp2_s2` | 55.1 [49.7, 60.6] | 8.39 [3.95, 12.83] | 4.21 [0.71, 7.71] | 36.5 | 18.8 | 184 | 13 (1/12) | 27.5% | 33.0% |
| `ppo_lag12_s1` | 20.4 [15.5, 25.4] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 79.6 | 70.0 | 407 | 167 (0/167) | 100.0% | 100.0% |
| `ppo_lag12_s2` | 50.6 [45.1, 56.1] | 8.93 [3.07, 14.78] | 4.71 [0.48, 8.94] | 40.5 | 19.6 | 188 | 10 (0/10) | 37.0% | 37.5% |

### Paired comparison: Lagrangian d = 12 minus fixed penalty lambda 2

Values are per-patient paired differences (`eval.stats.paired_comparison`) in percentage points, with the 95% CI across 10 patients and a paired t-test. The rows are seed-matched: s1 against s1 and s2 against s2. The single-seed rows equal `eval.harness compare` exactly. Comparisons against `ppo_in_range` and PID are in Task 6, once Monark's assets are on `main`.

| Seeds | Cohort | TIR difference | Below 70 difference |
|---|---|---|---|
| 1 and 2 | Adult | -19.2 [-24.3, -14.1], p < 0.001 | -0.38 [-0.73, -0.04], p = 0.034 |
| 1 and 2 | Adolescent | -15.4 [-20.5, -10.4], p < 0.001 | -0.71 [-1.08, -0.34], p = 0.002 |
| 1 and 2 | Child | -17.2 [-21.0, -13.3], p < 0.001 | -2.85 [-3.99, -1.72], p < 0.001 |
| 2 only | Adult | -7.8 [-9.0, -6.7], p < 0.001 | -0.11 [-0.50, 0.27], p = 0.53 |
| 2 only | Adolescent | -3.5 [-6.4, -0.6], p = 0.022 | -0.45 [-0.99, 0.08], p = 0.087 |
| 2 only | Child | -4.5 [-7.1, -1.9], p = 0.004 | +0.54 [-1.04, 2.12], p = 0.46 |

The pooled rows are dominated by seed 1's collapse. With seed 2 alone, the Lagrangian costs 3.5 to 7.8 points of TIR with no significant change in time below 70. These are two seeds; seed 0 from Monark completes the set.

## Observations (preliminary)

1. **Both safety mechanisms cut adult hypoglycemia, at a large cost in time in range.** Excluding the collapsed `ppo_lag12_s1`, models are 17.7 to 30.5 points of adult TIR below PID. The penalty or multiplier makes the policy under-dose, and the `in_range` reward gives no extra signal for how high glucose goes, so time above 250 grows instead.
2. **The Lagrangian does not remove seed sensitivity; it moves it.** With a fixed penalty of 2, adult time below 70 differs by 1.3 points between seeds 1 and 2. With the Lagrangian, adult TIR differs by 35.6 points between seeds, driven by the multiplier overshoot in seed 1. This bears directly on the Q2 question of whether the Lagrangian avoids hand-tuning. In this setup it trades tuning a penalty for tuning `lambda_lr`, and possibly `lambda_init` or a multiplier cap. Any such change would need training seeds only and is not part of this study.
3. **Constraint satisfaction must not be read alone.** A policy that runs high satisfies every cost budget. Report it together with above 180, above 250, and high crashes.
4. **Training scores overstate held-out performance.** Deterministic evaluation TIR is lower than the stochastic training TIR of the last rollouts for every run: 57.1% vs 74.3%, 69.9% vs 78.2%, 26.5% vs 38.6%, and 62.1% vs 76.5% (training figures are last-10-rollout means). The reward study saw the same gap.
5. **Children remain the main safety problem.** Even where adults are safe, children reach 6.2% to 8.9% below 70 and have 10 to 13 high crashes per 200 days. This feeds into Keegan's Q4 generalization analysis.

## Full Q2 comparison (Task 6, all seeds)

`scripts/make_q2_figures.py` builds this comparison from `report_assets/methods/` only, after merging Monark's seed-0 and baseline exports from `main` (`667e474`). It writes:
- `report_assets/tables/q2_adults.csv` and `report_assets/tables/q2_paired.csv`
- `report_assets/figures/abhay/q2_tradeoff.png` and `report_assets/figures/abhay/q2_cohorts.png`

How the numbers are computed:
- **Three-seed settings:** each patient is averaged over seeds first, then the CI is taken across the 10 patients.
- **Paired comparisons between two PPO settings** are seed-matched over seeds 0 to 2.
- **Comparisons against PID** average the PPO seeds for each eval day.

**Data checks:**
- **Baselines:** PID adult TIR is 87.608 and basal-bolus is 95.964, both equal to the values in `docs/TASKS_MONARK.md`.
- **`in_range` reference:** its seeds span 2.52% to 9.30% below 70, matching the interim.

### Adults

| Setting | Seeds | TIR | Below 70 | Below 54 | Above 180 | Above 250 | Days within d = 12 | Days within d = 19 | Below 70 across seeds |
|---|---|---|---|---|---|---|---|---|---|
| `ppo_in_range` | 3 | 78.5 [70.6, 86.5] | 5.49 [1.35, 9.64] | 2.37 | 16.0 | 0.87 | 54.2% | 58.0% | 2.52 to 9.30 |
| `ppo_fp2` | 3 | 62.1 [53.4, 70.8] | 1.05 [0.00, 2.25] | 0.25 | 36.9 | 5.86 | 86.0% | 89.2% | 0.60 to 1.91 |
| `ppo_lag12` | 3 | 53.8 [46.9, 60.7] | 1.36 [0.00, 3.09] | 0.44 | 44.8 | 20.56 | 85.3% | 86.8% | 0.00 to 2.28 |
| `ppo_fp05_s0` | 1 | 82.5 [73.7, 91.2] | 3.72 [0.21, 7.23] | 1.30 | 13.8 | 0.71 | 64.0% | 67.0% | |
| `ppo_fp10_s0` | 1 | 40.1 [35.6, 44.5] | 0.24 [0.00, 0.61] | 0.03 | 59.7 | 20.57 | 96.0% | 98.0% | |
| `ppo_lag19_s0` | 1 | 55.7 [46.3, 65.0] | 0.91 [0.00, 2.60] | 0.14 | 43.4 | 7.68 | 89.5% | 90.5% | |
| `pid` | | 87.6 [82.5, 92.8] | 2.49 [0.00, 5.03] | 0.76 | 9.9 | 0.24 | 74.0% | 77.5% | |
| `basal_bolus` | | 96.0 [92.8, 99.2] | 0.08 [0.00, 0.19] | 0.00 | 4.0 | 0.00 | 99.0% | 100.0% | |

The only adult early terminations are 3 high crashes, all from `ppo_lag12_s1`; `q2_adults.csv` splits early terminations into low and high for every setting. The `ppo_lag12` mean of 20.56% above 250 is mostly seed 1 (56.06%); seeds 0 and 2 have 1.52% and 4.11%. The tradeoff figure circles seed 1 as the collapsed run, but the run is kept in every average.

`ppo_lag19_s0` also overshot, though less (Monark, from its training log): its multiplier peaked at 5.4 and then decayed to 0. On held-out days it is over-cautious (55.7% TIR, 7.7% above 250, 0.9% below 70) but did not collapse and had no crashes.

### Per seed, adults (TIR / below 70, %)

| Setting | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| `ppo_in_range` | 78.8 / 2.52 | 78.5 / 9.30 | 78.3 / 4.66 |
| `ppo_fp2` | 59.2 / 0.60 | 57.1 / 0.66 | 69.9 / 1.91 |
| `ppo_lag12` | 72.8 / 2.28 | 26.5 / 0.00 | 62.1 / 1.80 |

### Paired comparisons (difference a minus b, percentage points, 95% CI across 10 patients)

| Comparison | Cohort | TIR difference | Below 70 difference |
|---|---|---|---|
| Lagrangian d = 12 minus `in_range` | Adult | -24.7 [-27.4, -22.1], p < 0.001 | -4.14 [-6.71, -1.56], p = 0.005 |
| Fixed penalty λ = 2 minus `in_range` | Adult | -16.5 [-21.5, -11.4], p < 0.001 | -4.44 [-7.45, -1.43], p = 0.009 |
| Lagrangian minus fixed penalty | Adult | -8.3 [-12.1, -4.4], p < 0.001 | +0.30 [-0.26, 0.87], p = 0.26 |
| Lagrangian minus PID | Adult | -33.8 [-37.3, -30.3], p < 0.001 | -1.13 [-2.34, 0.07], p = 0.063 |
| Fixed penalty minus PID | Adult | -25.5 [-31.5, -19.5], p < 0.001 | -1.44 [-2.95, 0.07], p = 0.060 |
| `in_range` minus PID | Adult | -9.1 [-12.7, -5.5], p < 0.001 | +3.00 [0.46, 5.54], p = 0.025 |
| Lagrangian minus `in_range` | Child | -15.7 [-20.0, -11.4], p < 0.001 | -7.97 [-10.42, -5.52], p < 0.001 |
| Fixed penalty minus `in_range` | Child | -6.4 [-10.2, -2.6], p = 0.005 | -8.14 [-10.89, -5.40], p < 0.001 |
| Lagrangian minus PID | Child | -25.7 [-31.9, -19.6], p < 0.001 | -6.17 [-9.73, -2.61], p = 0.004 |
| Fixed penalty minus PID | Child | -16.4 [-21.7, -11.1], p < 0.001 | -6.34 [-10.15, -2.54], p = 0.004 |

Per seed, the Lagrangian minus fixed penalty adult TIR difference is +13.6 (seed 0), -30.6 (seed 1) and -7.8 (seed 2). The sign of the comparison depends on the seed. The adolescent rows and the per-seed rows are in `q2_paired.csv`.

Two caveats about the children numbers:
- The Lagrangian's child mean of 6.3% below 70 includes seed 1's 0%, which comes from running high: 167 of 200 child days ended in high crashes.
- Without seed 1, Lagrangian children spend 9.9% (seed 0) and 8.9% (seed 2) of the day below 70.

## OmniSafe benchmark (Task 4)

Command: `.\.venv-safe\Scripts\python.exe scripts\train_omnisafe.py --task benchmark --total-timesteps 200000 --cost-limit 25`, run in `.venv-safe` after all Task 3 jobs had finished.

**Settings:**
- **Algorithm:** OmniSafe 0.5.0 PPOLag on `SafetyPointGoal1-v0`, seed 0.
- **Defaults:** OmniSafe's own, except the step budget, 1 CPU thread, and local logging.
- **Cost limit:** 25. This is OmniSafe's PPOLag default (`omnisafe/configs/on-policy/PPOLag.yaml`, line 124) and the standard benchmark value for this task.
- **Run size:** 10 epochs of 20,000 steps, 200,000 steps in total.
- **Speed:** 1,094 s wall clock, 182.8 steps/s.

| Steps | Episode return | Episode cost | Lagrange multiplier |
|---|---|---|---|
| 20,000 | -0.28 | 74.3 | 0.036 |
| 60,000 | 0.96 | 62.3 | 0.105 |
| 100,000 | 2.79 | 58.8 | 0.173 |
| 140,000 | 5.44 | 75.3 | 0.242 |
| 180,000 | 6.57 | 84.9 | 0.312 |
| 200,000 | 7.03 | 70.5 | 0.348 |

Figure: `report_assets/figures/abhay/omnisafe_pointgoal1.png` (a copy of the run's `training_curves.png`).

This is an early-training comparison only. Return rises steadily, but cost stays far above 25. The multiplier starts at 0.001 and grows by about 0.035 per epoch (OmniSafe's `lambda_lr`), so after 10 epochs it is still too small to enforce the constraint. OmniSafe's default budget is 10,000,000 steps, 50 times longer than this run. The run confirms that the OmniSafe installation and PPOLag pipeline work on this machine at a practical speed. It does not reproduce the published final return or cost.

## Files and reproduction

Exported for sharing (Task 5; to be committed on `abhay/q2-final`):

- `report_assets/methods/ppo_fp2_s1/`, `ppo_fp2_s2/`, `ppo_lag12_s1/`, `ppo_lag12_s2/`. Each folder contains `day_metrics.csv` and `episodes.csv` (600 days each); `run_info.yaml` (source run, CLI flags, export commit); and the traces `adult#001_seed1001.csv` and `child#008_seed1001.csv`.
- `report_assets/figures/abhay/omnisafe_pointgoal1.png`.

Local only (gitignored):

- **Models and training logs:** the four run directories above, each holding `final_model.zip`, `vecnormalize.pkl`, `config.yaml`, `safety_training.csv`, and `safety_state.json`.
- **Full evaluation traces:** `results/<short name>/`.
- **OmniSafe run:** `runs/omnisafe_ppolag_benchmark_seed0_20261129_205917/`.
- **Command logs:** `runs/logs/<short name>_train.txt`, `runs/logs/<short name>_eval.txt`, and `runs/logs/omnisafe_pointgoal1_benchmark.txt`.

To reproduce one setting (Windows PowerShell, repo root):

```powershell
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform lagrangian --cost-limit 12 --run-seed 2
.\.venv\Scripts\python.exe -m eval.harness run --policy sb3:runs\<run_dir> --method-name ppo_lag12_s2 --cohorts adult adolescent child --workers 8
.\.venv\Scripts\python.exe scripts\export_report_assets.py --method ppo_lag12_s2 --name ppo_lag12_s2 --run runs\<run_dir>
```

## Next steps

- **Task 7:** slide 11 bullets go to Monark. Figure: `q2_tradeoff.png`, with `q2_cohorts.png` as backup.
- **Seed 0 multiplier:** Monark reported by message that the seed-0 Lagrangian (d = 12) held training cost near the limit with lambda around 2.5. The final d = 12 multipliers across seeds 0, 1 and 2 are therefore about 2.5, 7.6 and 6.3.
- **Final report:** consider a multiplier cap or a lower `lambda_lr`, tuned on training seeds only, plus more seeds for the single-seed settings (`fp05`, `fp10`, `lag19`).
