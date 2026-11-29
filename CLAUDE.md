# CLAUDE.md: instructions for Claude working in this repo

Read this file, `PROJECT_CONTEXT.md`, and your owner's task brief in `docs/` (TASKS_MONARK.md, TASKS_ABHAY.md, or TASKS_KEEGAN.md) before doing anything.

## Project in one paragraph

MSML 635 group project: safe and offline RL for automated insulin dosing in Type 1 diabetes, on simglucose (UVA/Padova 2008, 30 virtual patients: 10 adults for training, 10 adolescents and 10 children for testing). The research question: can a constrained RL agent beat the clinical basal-bolus controller on time in range without more hypoglycemia, with unannounced meals and varied patients? Sub-questions: Q1 reward design (Monark), Q2 constraint vs penalty (Abhay), Q3 offline RL (Keegan), Q4 generalization to adolescents and children (Keegan, with everyone's models). The interim report is done. **Deadlines: final presentation with a live demo is due Monday Nov 30, 2026 at 11:59 pm; final report the following week.**

## How to work with your person

- Work in small, verifiable steps. Before a step, say what you will do and why in one or two sentences. After it, report concrete numbers, not just "done".
- Never assume a run worked. Read the output, check numbers against the expectations in the task brief, and flag anything suspicious (NaN, all-zero metrics, identical results across settings, crashes).
- **Never commit or push without your person's go-ahead.** When a step is worth committing, say so and give copy-paste commands. Always `git status` first and `git add <specific files>`; never `git add .`.
- Give terminal commands for your person's OS: **Windows PowerShell** for Monark and Abhay, **zsh/bash** for Keegan (macOS).
- Surface every deviation from the plan or from defaults explicitly, with the reason. If a task brief instruction looks wrong, stop and ask instead of improvising.
- When unsure how a library behaves, read the installed source and quote file paths and lines instead of guessing.
- Do only what the task asks. No extra features, no refactors, no new dependencies.

## Hard rules (do not break)

1. **Eval seeds 1001 to 1020 are for evaluation only.** Never train, tune, or select models on them.
2. **Do not change** `envs/`, `baselines/`, `configs/default.yaml`, `requirements*.txt`, or the defaults of `scripts/train_ppo.py`. Add flags or new files instead, and only if the task brief says so.
3. **Never commit** `.venv*/`, `runs/`, `results/`, `wandb/`, raw datasets, or scratch files (`notebooks/_*.py`). Exceptions are listed under "Sharing results" and "Demo assets" below.
4. **One heavy job at a time per laptop.** PPO training uses 10 worker processes and evaluation uses 8. Running two at once halves both and can freeze the machine. Chain commands sequentially instead.
5. Merge with `git merge main --no-edit` (without `--no-edit`, git opens Vim in the terminal).

## Environments

- Main env `.venv` (Python 3.10, gymnasium 1.0, SB3, d3rlpy): almost everything.
  - Windows: `.\.venv\Scripts\python.exe <script>`
  - macOS: `./.venv/bin/python <script>`
- `.venv-safe` (gymnasium 0.28, OmniSafe): only `scripts/train_omnisafe.py` and `tests/test_omnisafe_env.py`.
- Known harmless noise: the legacy gym "unmaintained" notice, `pkg_resources` deprecation warning, and `pip check` complaints about simglucose's gym pins. Do not "fix" these. Never upgrade setuptools.
- Run everything from the repo root. If git says "not a git repository", the terminal is in the parent folder: `cd` into the repo.

## Key commands (Windows form; on macOS use ./.venv/bin/python)

```
# Train PPO (10 adults, 300k steps, W&B on; add --no-wandb to skip)
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward risk --run-seed 0
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform fixed_penalty --penalty-lambda 2 --run-seed 0
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform lagrangian --cost-limit 12 --run-seed 0

# Evaluate any policy on eval seeds (writes results/<method>/..., then prints CIs)
.\.venv\Scripts\python.exe -m eval.harness run --policy sb3:runs\<run_dir> --method-name <short_name> --cohorts adult adolescent child --workers 8
.\.venv\Scripts\python.exe -m eval.harness run --policy pid --cohorts adult adolescent child
.\.venv\Scripts\python.exe -m eval.harness run --policy d3rlpy:runs\offline\<name>\model.d3 --method-name <short_name> --cohorts adult

# Score existing traces / paired comparison
.\.venv\Scripts\python.exe -m eval.harness score --methods pid basal_bolus
.\.venv\Scripts\python.exe -m eval.harness compare --a <method_a> --b pid --metric tir below_70 below_54

# Offline RL
.\.venv\Scripts\python.exe -m agents.offline.datasets --behavior pid --days-per-patient 20 --noise-std 0.1 --name pid_noise01
.\.venv\Scripts\python.exe -m agents.offline.train_offline --algo bc --dataset runs\datasets\<name>.npz --name <model_name>

# Export results for sharing (see below)
.\.venv\Scripts\python.exe scripts\export_report_assets.py --method <results folder> --name <short_name>

# Tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Check `--help` on any script before using an unfamiliar flag.

Timing on Monark's laptop: a 300k-step PPO run takes 11 to 14 minutes; evaluating one policy on all 600 test days (30 patients x 20 seeds) takes about 10 minutes with 8 workers; adults only (200 days) takes 3 to 4 minutes.

## Sharing results across laptops: `report_assets/`

`results/` and `runs/` are gitignored and huge, so each person evaluates **their own** models and commits only small, standardized files:

```
report_assets/
  methods/<short_name>/day_metrics.csv     one row per evaluated day (from eval.harness / eval.metrics)
  methods/<short_name>/episodes.csv        one row per day
  methods/<short_name>/run_info.yaml       optional: source run, flags, seeds, git commit
  methods/<short_name>/traces/<patient>_seed<seed>.csv   only adult#001_seed1001 and child#008_seed1001
  figures/<owner>/*.png                    figures for slides and the report
  tables/                                  final assembled tables (Keegan)
```

The `method` column inside a copied `day_metrics.csv` must equal `<short_name>`. Because the layout mirrors `results/`, `eval.harness` functions work on it with `results_root=report_assets/methods`.

Use `scripts/export_report_assets.py` (written by Monark first) to export: it scores the method if `day_metrics.csv` is missing, rewrites the `method` column, copies the two standard traces, and refuses to overwrite a different method without `--force`.

### Method short names (use exactly these)

| Group | Short names |
|---|---|
| Baselines | `basal_bolus`, `pid` |
| Q1 (Monark) | `ppo_in_range_s0..s2`, `ppo_risk_s0..s2`, `ppo_asymmetric_s0..s2`, `ppo_risk_1m_s0` |
| Q2 (Monark seed 0, Abhay seeds 1-2) | `ppo_fp05_s0`, `ppo_fp2_s0..s2`, `ppo_fp10_s0`, `ppo_lag12_s0..s2`, `ppo_lag19_s0` |
| Q3 behavior policies (Keegan) | `capped_basal_bolus`, `pid_noki`, `extended_basal_bolus` |
| Q3 learned (Keegan) | `bc_pid`, `td3bc_pid`, `bc_capped_bb`, `td3bc_capped_bb`, `bc_pid_noki`, `bc_ext_bb`, `td3bc_ext_bb`, `bc_pid_noise`, `td3bc_pid_noise`, `cql_pid_noise` |

`fp` = fixed penalty with lambda (05 means 0.5); `lag` = SB3 Lagrangian with cost limit d; `_sN` = training seed N.

## Demo assets: `demo_assets/`

Small trained models needed by the live demo on another laptop are committed under `demo_assets/<short_name>/` (final_model.zip, vecnormalize.pkl, config.yaml). Keep it to the one or two models the demo uses.

## Reporting conventions

- Metrics are scored over steps 1 to 480; days that end early are padded in the direction of the crash.
- Confidence intervals are computed across patient means (n = 10 per cohort, t-distribution), lower bounds truncated at 0.
- Compare methods with paired per-patient differences against PID (and, for Q2, against plain `ppo_in_range`).
- Label results "preliminary" until the final report. Figure titles and text: no em dashes.
