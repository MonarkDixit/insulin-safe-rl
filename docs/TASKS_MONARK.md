# Tasks: Monark (Windows, heavy compute, integration, slides)

Tell your Claude: "Read CLAUDE.md, PROJECT_CONTEXT.md and docs/TASKS_MONARK.md, then start Task 1. One step at a time; report numbers; don't commit without asking me."

Your laptop runs all heavy compute (Abhay's main Q2 sweep and every large evaluation). Keegan is on a Mac with light compute; Abhay joins later.

Timeline: **Sun 15:00** setup pushed · **Sun night** compute queue running · **Mon 12:00** your report_assets pushed · **Mon 15:00** slide content from teammates · **Mon 18:00** rehearsal with live demo · **Mon 23:59** submit.

---

## Task 1: Setup branch (now, about 45 min)

```
git checkout main
git pull
git checkout -b monark/final-setup
```

1. Add the files from Claude chat: `CLAUDE.md`, `docs/TASKS_MONARK.md`, `docs/TASKS_ABHAY.md`, `docs/TASKS_KEEGAN.md`, `report_assets/README.md`.
2. Have your Claude write **`scripts/export_report_assets.py`** with this spec:
   - Args: `--method <folder under results/>` (required), `--name <short name from CLAUDE.md>` (required), `--run <runs/... dir>` (optional, for provenance), `--traces` (default `adult#001:1001 child#008:1001`), `--results-root` (default `results`), `--force`.
   - If `results/<method>/day_metrics.csv` is missing, create it with the harness scoring function (`eval.harness.score_method`); do not re-simulate.
   - Copy `day_metrics.csv` and `episodes.csv` to `report_assets/methods/<name>/`, rewriting any `method` column to `<name>`.
   - Copy the requested trace files that exist into `report_assets/methods/<name>/traces/`; warn (do not fail) for missing ones.
   - Write `run_info.yaml` with source folder, run dir, the run's `config.yaml` CLI args if `--run` is given, export time, and `git rev-parse HEAD`.
   - Refuse to overwrite an existing `<name>` folder unless `--force`.
   - Print cohorts, day counts per cohort, and mean TIR / below 70 per cohort so the export can be checked by eye.
   - Verify: export `pid` (`--method pid --name pid`) and `basal_bolus`; the printed adult TIR must be 87.608333 and 95.963542.
3. **Demo model:** copy `runs/ppo_risk_seed1_20261025_155332/{final_model.zip,vecnormalize.pkl,config.yaml}` to `demo_assets/ppo_risk_s1/`, plus a short `demo_assets/README.md` (what the model is: PPO, risk reward, seed 1, 300k steps, best adult TIR 83.6%). Confirm the folder is a few hundred KB, then check it loads: `.\.venv\Scripts\python.exe -m eval.harness run --policy sb3:demo_assets/ppo_risk_s1 --method-name demo_check --cohorts adult --patients adult#001 --seeds 1001`.
4. Commit only those files (check `git status` first), push, open a PR into `main`, merge it.
5. Delete merged branches: `git push origin --delete Abhay_safe_rl keegan/eval monark/interim-figures`
6. Message Keegan and Abhay that main has CLAUDE.md, their briefs, the export script, and the demo model.

## Task 2: Start the Q2 sweep (Abhay's longest task, about 65 min)

Seed 0 for all five Q2 settings, same settings as the interim reward study (defaults: 300k steps, 10 adults, log std -1.0, 1 thread), `in_range` reward, W&B on. Run sequentially in one terminal:

```
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform fixed_penalty --penalty-lambda 0.5 --run-seed 0; `
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform fixed_penalty --penalty-lambda 2 --run-seed 0; `
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform fixed_penalty --penalty-lambda 10 --run-seed 0; `
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform lagrangian --cost-limit 12 --run-seed 0; `
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform lagrangian --cost-limit 19 --run-seed 0
```

Sanity checks to ask Claude for afterwards (from the training logs or W&B): no crashes; Lagrangian lambda rises early and the logged mean episode cost moves toward d; fixed penalty 10 should look more cautious than 0.5. If lambda stays 0 for the whole Lagrangian run, stop and report.

## Task 3: Overnight compute queue (start right after Task 2, unattended)

Have Claude build ONE chained command list with the exact run directory names from `runs/`, log each command's output to `runs/logs/<name>.txt`, and run it in a single terminal. Order:

1. Q2 evaluations (method names from CLAUDE.md):
   - `ppo_fp05_s0`, `ppo_fp10_s0`, `ppo_lag19_s0`: `--cohorts adult` (about 4 min each)
   - `ppo_fp2_s0`, `ppo_lag12_s0`: `--cohorts adult adolescent child` (about 10 min each)
2. Q1 re-evaluation under short names on all three cohorts (9 models x about 10 min): `ppo_in_range_s0..s2`, `ppo_risk_s0..s2`, `ppo_asymmetric_s0..s2`, from the existing `runs/ppo_<reward>_seed<N>_*` dirs.
3. `risk` at 1M steps: `scripts\train_ppo.py --reward risk --total-timesteps 1000000 --run-seed 0` (about 45 to 55 min), then evaluate as `ppo_risk_1m_s0` on all three cohorts.

Command form: `.\.venv\Scripts\python.exe -m eval.harness run --policy sb3:runs\<run_dir> --method-name <short_name> --cohorts ... --workers 8`

Before sleeping: laptop plugged in, Windows sleep set to Never, W&B logged in.

**Morning verification (ask Claude to check):** every queued job finished; the re-evaluated adult numbers reproduce the interim exactly (for example `ppo_risk_s0` adult TIR 81.922917, `ppo_in_range_s1` below 70 9.298958); Q2 adult results look sensible (report TIR and below 70 for each).

## Task 4: Export and push (Mon, by 12:00)

Export with `scripts/export_report_assets.py`: `basal_bolus`, `pid`, the 10 Q1 methods, and the 5 Q2 seed-0 methods (pass `--run` for each PPO method). Copy your existing interim figures from `results/figures/` to `report_assets/figures/monark/`. Commit on branch `monark/final-assets`, PR, merge.

## Task 5: Slides (Mon, from about 12:00)

Build the deck with Claude chat (it has the full project history and the architecture diagram). Rubric order and owners:

| # | Slide | Content owner | Source |
|---|---|---|---|
| 1 | Title, team | Monark | |
| 2 | Introduction, project overview | Monark | proposal |
| 3 | Problem statement, research question, Q1 to Q4 | Monark | proposal |
| 4 | Proposed solution (CMDP, safe RL, offline RL) | Monark | interim Sec. 3 |
| 5 | Tools and technologies | Monark | interim Sec. 7 |
| 6 | Architecture diagram (very important) | Monark | architecture.png |
| 7 | Live demo | Keegan drives | scripts/demo.py |
| 8 | Evaluation: metrics, eval seeds, patient-level CIs, paired tests | Keegan | interim Sec. 4 |
| 9 | Results: baselines and Q4 generalization | Keegan | tables/, figures |
| 10 | Results: Q1 reward design | Monark | figures/monark |
| 11 | Results: Q2 constraint vs penalty | Abhay | figures/abhay |
| 12 | Results: Q3 offline RL | Keegan | figures/keegan |
| 13 | Limitations and future scope | Monark | |

Teammates send their slide content (3 to 4 bullets plus figure choice) by **Mon 15:00**. Include the demo GIF as a backup in slide 7.

## Task 6: Rehearsal and submit (Mon 18:00 to 23:59)

Full run-through with the live demo on the presenting laptop; fall back to the GIF if anything fails. Submit by 23:59.

## Cut list if time runs short (move to the final report)

`ppo_risk_1m_s0`, Abhay's OmniSafe benchmark, Keegan's extended-bolus and noisy-data runs.
