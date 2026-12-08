# Safe and Offline RL for Automated Insulin Dosing

MSML 635 (Reinforcement Learning) group project, University of Maryland.
Group 4: Monark Dixit, Abhayraj Singh, Keegan Sanctis.

Code: https://github.com/MonarkDixit/insulin-safe-rl
Final report: [final_report.pdf](final_report.pdf)

**To reproduce the reported results, run one command** (details in
[Reproducing the results](#reproducing-the-results)):

```bash
python3.10 reproduce.py        # Windows: py -3.10 reproduce.py
```

We ask whether a reinforcement learning agent can dose insulin for people with
Type 1 diabetes better than a standard controller, without causing more low
blood sugar, when it is never told about meals. We study this on the
UVA/Padova simulator (simglucose) through four questions:

| | Question | Methods |
|---|---|---|
| Q1 | Which reward gives the best control? | PPO with three rewards: in-range, risk index, asymmetric |
| Q2 | Is a limit on lows better than a fixed penalty? | PPO with a fixed penalty vs a learned Lagrangian multiplier |
| Q3 | Can a policy be learned only from logged data? | Behavior cloning (BC), TD3+BC and CQL on logged controller data |
| Q4 | Does a policy trained on adults work for teens and children? | Every policy trained on adults, tested on all three cohorts |

## Main results

Adults, 200 held-out test days (10 patients × 20 days). Time in range is
70 to 180 mg/dL; the clinical targets are above 70% in range and below 4% of the
day under 70 mg/dL. Multi-seed rows average the seeds per patient first.

| Method | Seeds | In range | Below 70 |
|---|---|---|---|
| Basal-bolus (told every meal, upper reference) | 1 | 96.0% | 0.1% |
| PID (same information as our agents) | 1 | 87.6% | 2.5% |
| PPO, risk reward | 3 | 82.2% | 3.6% |
| PPO, in-range reward | 3 | 78.5% | 5.5% |
| PPO, asymmetric reward | 3 | 39.7% | 0.1% |
| PPO, in-range reward + fixed penalty λ = 2 | 3 | 62.1% | 1.1% |
| PPO, in-range reward + Lagrangian, d = 12 | 3 | 53.8% | 1.4% |
| PPO, risk reward + fixed penalty λ = 0.2 | 3 | 69.2% | 1.4% |
| TD3+BC on noisy PID data (best offline) | 1 | 52.3% | 1.9% |

- No learned method beats PID. PPO with the risk reward meets both clinical
  targets on adults, but is 5.4 points below PID in time in range (paired test,
  p = 0.01) with no significant difference in time below 70.
- Both safety methods cut lows to about 1% of the day, at a cost of 16 to 25
  points of time in range. The Lagrangian did not beat the fixed penalty. With
  the risk reward, the same kind of penalty keeps 7 more points of time in range
  at similar lows, but results vary widely across seeds (63% to 80%).
- Offline RL falls well short of its data source; small errors compound over a
  day in closed loop.
- Every controller, including the clinical one, does worse on children: PID
  goes from 87.6% in range (adults) to 68.7% (children), PPO-risk from 82.2% to
  60.2%.

Full tables with 95% confidence intervals are in `report_assets/tables/`.

## How it works

- **Simulator:** simglucose 0.2.11 (UVA/Padova 2008 model), 30 virtual patients,
  Dexcom CGM and Insulet pump, one reading every 3 minutes, one episode = one day
  (480 steps) with seeded random meals.
- **Constrained MDP:** the agent sees the last 4 hours of CGM and insulin plus the
  time of day (162 values) and picks an action in [−1, 1], mapped to an insulin
  rate from 0 to 10× the patient's basal rate (0 = basal). Each step below
  70 mg/dL costs 1; the daily budget is d = 12 steps.
- **Rewards:** `in_range` (+1 when 70 to 180 mg/dL), `risk` (negative glucose risk
  index), `asymmetric` (penalty grows with distance from range, lows weighted 3×).
- **Safety:** fixed penalty trains on reward − λ × cost; the Lagrangian learns λ
  by dual ascent after every rollout (`agents/online/`).
- **Offline:** datasets of 20 days × 10 adults (96,000 transitions) logged from
  PID, PID without its integral term, PID with action noise, and a capped
  basal-bolus controller; trained with d3rlpy.
- **Split:** train on the 10 adults; test on adults, 10 adolescents and 10
  children. Evaluation seeds 1001 to 1020 are never used for training or tuning,
  and the code refuses them.

### Evaluation protocol

Every method goes through the same harness (`eval/harness.py`):

- 20 held-out days per patient, scored over all 480 steps. A day that ends early
  (glucose below 10 or above 600 mg/dL) is padded in the direction of the crash,
  so crashing never improves the score.
- Metrics follow the clinical consensus: time in range, below 70 and 54, above
  180 and 250, LBGI/HBGI, and the share of days within the cost budget.
- 95% confidence intervals across the 10 patient means per cohort, and paired
  per-patient tests against PID.
- Our metrics reproduce simglucose's own results (`eval/verify_metrics.py`).

## Repository layout

```
envs/            simulator wrapper, agent action/observation wrappers, rewards
baselines/       basal-bolus and PID controllers
agents/online/   reward transforms (fixed penalty, Lagrangian), training callbacks, OmniSafe adapter
agents/offline/  behavior policies, dataset logging, BC / TD3+BC / CQL training
eval/            metrics, confidence intervals and paired tests, evaluation harness, plots
scripts/         training, evaluation, figure and demo entry points
configs/         default environment and training configuration
tests/           unit tests (metrics, safety training, OmniSafe adapter)
models/          trained models behind the reported results (PPO and offline)
demo_assets/     trained PPO model used by the live demo
report_assets/   exported per-day results for every method, final tables and figures
reproduce.py     one-command setup, inference and check against the reported results
final_report.pdf the final project report
docs/            design and experiment notes per team member
```

`runs/` (trained models, datasets) and `results/` (raw traces) are created
locally and not committed. `report_assets/methods/<method>/` holds the per-day
metrics, episode list and run settings for every method in the report.

## Setup

Two Python 3.10 environments are needed, because d3rlpy and OmniSafe require
incompatible Gymnasium versions. We verified that both produce identical
trajectories for the same seeded day.

```bash
# Main environment: simglucose, Stable-Baselines3, d3rlpy (almost everything)
python3.10 -m venv .venv
./.venv/bin/python -m pip install simglucose==0.2.11
./.venv/bin/python -m pip install -r requirements.txt

# Safe RL environment: OmniSafe and Safety-Gymnasium (only scripts/train_omnisafe.py)
python3.10 -m venv .venv-safe
./.venv-safe/bin/python -m pip install -r requirements-safe.txt
./.venv-safe/bin/python -m pip install simglucose==0.2.11 --no-deps
```

On Windows, use `py -3.10 -m venv .venv` and `.\.venv\Scripts\python.exe`
instead of `./.venv/bin/python`. All commands below run from the repository
root. Everything runs on CPU.

## Reproducing the results

### 1. One command: `reproduce.py`

```bash
python3.10 reproduce.py                  # Windows: py -3.10 reproduce.py
```

Needs only Python 3.10. The script:

1. creates `.venv` and installs simglucose 0.2.11 and the pinned requirements
   (about 5 minutes, first run only), then continues inside it;
2. runs the unit tests;
3. reruns PID, basal-bolus and every trained model in `models/` on held-out test
   days, through the same evaluation harness used for the report;
4. compares the fresh per-day results with `report_assets/methods/`, the data
   behind every table and figure in the report, and prints MATCH or DIFFERS for
   each method.

| Level | Command | Time | What is rerun |
|---|---|---|---|
| quick (default) | `python3.10 reproduce.py` | ~15 min | every model on 9 test days (3 adults × 3 days) |
| core | `python3.10 reproduce.py --level core` | ~2 h | every model on all 200 adult test days (`--all-cohorts` adds teens and children) |
| full | `python3.10 reproduce.py --level full` | ~10–12 h | retrains every model from its recorded settings, then evaluates |

For quick and core, every time-based metric (time in range, below 70/54, above
180/250, daily cost) must match the report exactly; the glucose risk indices may
differ by floating-point noise (below 0.01) between computers. For full, models
are retrained, so the check is that each method's adult time in range falls
inside the reported 95% confidence interval. Results are written to
`reproduce_output/<level>/comparison.csv`.

To rebuild the report's tables and figures from the committed results:

```bash
./.venv/bin/python scripts/assemble_report.py      # final tables and figures
./.venv/bin/python scripts/make_q2_figures.py      # Q2 tables and figures
```

### 2. Run individual experiments

Training uses 10 parallel environments; one 300k-step PPO run takes about
12 minutes on a laptop, and evaluating one policy on all 600 test days takes
about 10 minutes. Runs are reproducible from their seeds.

```bash
# Baselines on all 30 patients (PID gains were tuned on training seeds with scripts/tune_pid.py)
./.venv/bin/python scripts/run_baselines.py

# Q1: reward study (repeat for --run-seed 0 1 2)
./.venv/bin/python scripts/train_ppo.py --reward risk --run-seed 0
./.venv/bin/python scripts/train_ppo.py --reward in_range --run-seed 0
./.venv/bin/python scripts/train_ppo.py --reward asymmetric --run-seed 0

# Q2: fixed penalty and Lagrangian (repeat for --run-seed 0 1 2)
./.venv/bin/python scripts/train_ppo.py --reward in_range --transform fixed_penalty --penalty-lambda 2 --run-seed 0
./.venv/bin/python scripts/train_ppo.py --reward in_range --transform lagrangian --cost-limit 12 --run-seed 0

# Q3: offline datasets, BC / TD3+BC / CQL, and their evaluation
./.venv/bin/python scripts/run_offline_interim.py --workers 8   # PID and capped basal-bolus data
./.venv/bin/python scripts/run_final_offline.py --workers 8     # PID without integral, noisy PID data, CQL

# Q4 and all evaluation: any trained policy on any cohort
./.venv/bin/python -m eval.harness run --policy sb3:runs/<run_dir> --method-name <name> --cohorts adult adolescent child
./.venv/bin/python -m eval.harness compare --a <name> --b pid --metric tir below_70 below_54

# Copy a result into report_assets/ so the report scripts pick it up
./.venv/bin/python scripts/export_report_assets.py --method <name> --name <name> --run runs/<run_dir>

# Copy the trained models behind every reported method into models/ (used by reproduce.py)
./.venv/bin/python scripts/collect_models.py
```

Add `--no-wandb` to `train_ppo.py` to train without Weights & Biases logging.
The OmniSafe PPO-Lagrangian check runs in the safe environment:
`./.venv-safe/bin/python scripts/train_omnisafe.py --task benchmark`.

### 3. Live demo

Plays basal-bolus, PID and the trained PPO agent side by side on the same
patient and day.

```bash
./.venv/bin/python scripts/demo.py                                   # adult#001, test day 1001
./.venv/bin/python scripts/demo.py --patient child#008 --seed 1001  # same day, a child
```

## Limitations

- 3 training seeds for the main settings (1 for some) and 300k training steps.
- One simulator, which gives children adult-sized meals.
- The action scale is lopsided: +1 adds 9× basal, −1 removes only 1× basal.
- CQL was trained for 20k gradient steps; CPO was not attempted; the OmniSafe
  PPO-Lagrangian was checked on Safety-Gymnasium only, not used in our results.

## Known setup warnings

These are expected and harmless:

- `pip check` reports simglucose's Gym and Gymnasium pins. The project uses
  simglucose's simulation engine directly, not its bundled Gym environments.
- Importing simglucose prints a legacy Gym notice about NumPy 2.
- `pkg_resources` deprecation warnings: both environments pin setuptools 78.1.0
  because simglucose still imports it.

## References

- Kovatchev et al. In silico preclinical trials: a proof of concept in closed-loop control of type 1 diabetes. *J. Diabetes Sci. Technol.*, 2009.
- Xie. simglucose v0.2.11. github.com/jxx123/simglucose, 2018.
- Battelino et al. Clinical targets for CGM data interpretation. *Diabetes Care*, 2019.
- Raffin et al. Stable-Baselines3. *JMLR*, 2021. Seno and Imai. d3rlpy. *JMLR*, 2022. Ji et al. OmniSafe. *JMLR*, 2024.
