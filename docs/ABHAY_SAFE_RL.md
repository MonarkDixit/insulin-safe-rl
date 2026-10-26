# Abhay's safety RL implementation

Work branch: `Abhay_safe_rl`, based on `monark/train-ppo` at `52adfd7`.
The shared environment, baselines, default YAML, dependency pins, and result
schema are unchanged. This branch extends Monark's PPO entry point.

## Methods and units

`scripts/train_ppo.py --transform identity` remains plain PPO and is the default.
`fixed_penalty` subtracts `penalty_lambda * info["cost"]` before VecNormalize.
`lagrangian` is the **SB3 reward-penalty fallback**, not OmniSafe PPOLag or CPO.
It uses the same PPO policy and single reward critic, with projected dual ascent:

```text
lambda_next = max(0, lambda + lambda_lr * (mean_completed_episode_cost - cost_limit))
```

Each rollout uses a constant multiplier in every worker. At the end, the parent
broadcasts the next multiplier with `env_method` to all spawned workers. Costs
are raw, undiscounted full-day costs from `EpisodeStatsWrapper`, including
remaining steps after a low crash. Reward normalization does not normalize the
dual-update costs. High-crash compensation remains exactly as implemented by
the shared environment.

Only episodes completed in that rollout enter the update. If none finish,
lambda is unchanged; partial episodes carry on. A completed episode may span
rollouts with different multipliers, so its transformed return can reflect
more than one multiplier. There is no extra multiplier clipping or smoothing.
This completed-episode estimate is a practical fallback, not a proof of
constraint satisfaction; shorter early-crash episodes can be overrepresented
in a rollout. Evaluate both average cost and the fraction of days within budget.

## Explicit choices

- Existing PPO defaults are retained, including `log_std_init=-1.0`, one torch
  thread, reward normalization, and the 10-adult training split.
- Fixed penalties require `--penalty-lambda`; there is no silently selected weight.
- Lagrangian runs require `--cost-limit`. `12` and `19` are proposed experiment
  settings from the handoff, not an already agreed final budget.
- New fallback defaults are `--lambda-init 0` and `--lambda-lr 0.01`. These are
  implementation starting values, not tuned hyperparameters. Tune only with
  training/validation seeds, never evaluation seeds.
- Safety transforms reject held-out patients. SB3 seeds its **first** reset
  explicitly with `run_seed + worker_index`, bypassing automatic seed drawing.
  The entry point rejects any overlap of these seeds with the evaluation set
  (including run seed 1000 with ten workers), and records them in the config.
  Subsequent automatic episode seed exclusion remains in the core environment.
- Python 3.10.20 was installed using the existing `uv` tool on this machine;
  the handoff author's machine used 3.10.11. Package pins were not changed.

## Verification and smoke runs (PowerShell)

Install both environments using the README first. No W&B login is needed for
the commands below. The random-action setup check uses seed 123 and verifies
finite values and observation bounds; early termination is an expected valid
outcome of random dosing.

```powershell
.\.venv\Scripts\python.exe scripts\verify_glucose_setup.py --output runs\setup\main.json
.\.venv-safe\Scripts\python.exe scripts\verify_glucose_setup.py --compare runs\setup\main.json --output runs\setup\safe.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --total-timesteps 20480 --no-wandb
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform fixed_penalty --penalty-lambda 2 --cost-limit 12 --total-timesteps 20480 --no-wandb
.\.venv\Scripts\python.exe scripts\train_ppo.py --reward in_range --transform lagrangian --cost-limit 12 --lambda-lr 0.01 --total-timesteps 20480 --no-wandb
```

The tests exercise cost compensation, multiplier projection, episode return
accounting, CLI validation, and real Windows-compatible `spawn` workers with
VecMonitor and VecNormalize. They check that partial days do not trigger an
update and that changed multipliers affect subsequent worker rewards.

## Outputs and evaluation

Each run retains Monark's model, VecNormalize statistics, config, and commit
metadata. New outputs under the ignored run directory are:

- `safety_training.csv`: per-rollout episode count, raw mean cost, base and
  transformed episode returns, glucose metrics, constraint satisfaction (0–1),
  and current/next multipliers. Missing episode estimates are empty, not zero.
- `safety_state.json`: current multiplier, explicit budget, learning rate, and
  update count. This is an audit artifact, not a full training-resume checkpoint.

Metrics also go to SB3's logger and, when enabled, W&B. Run names distinguish
`ppo`, `ppo_fixed_penalty`, and `ppo_lagrangian_sb3`. The CLI choices are saved
in `config.yaml`; W&B tags include method, transform, initial penalty, and budget.

Use the existing `scripts/run_baselines.py --ppo-run <run-directory>` to evaluate
any of these models deterministically. It evaluates the original environment
reward and raw cost, not the training penalty, with saved normalization statistics
in evaluation mode. The result format is unchanged. Do not use evaluation runs
to select weights, budgets, exploration settings, or checkpoints.

Smoke tests establish integration, not effectiveness. The Q2 experiment still
needs matched training budgets/seeds for plain PPO, several fixed penalties,
and Lagrangian budgets 12/19, followed by Keegan's patient-level paired analysis.
An improvement over PID or fixed penalties must be supported by those results.

## OmniSafe integration

`agents/online/omnisafe_env.py` registers `InsulinGlucose-v0`. It wraps the
unchanged agent environment, outputs torch tensors, and exposes `info["cost"]`
as the separate cost output. It does not add another time limit. Single-patient
instances use OmniSafe AutoReset; vector instances synchronously step one
environment per patient and retain terminal observations when resetting.
The one-env instance created internally by OmniSafe uses the first requested
patient; it is not the project's final multi-patient evaluation harness.

`scripts/train_omnisafe.py` supports two tasks:

```powershell
# Small executable-path check; not enough for the proposal benchmark comparison.
.\.venv-safe\Scripts\python.exe scripts\train_omnisafe.py --task benchmark --total-timesteps 4000 --steps-per-epoch 2000

# Longer preliminary benchmark run, to run when ready for the interim study.
.\.venv-safe\Scripts\python.exe scripts\train_omnisafe.py --task benchmark --total-timesteps 200000

# Experimental glucose PPOLag, all ten adults, explicit budget.
.\.venv-safe\Scripts\python.exe scripts\train_omnisafe.py --task glucose --cost-limit 12 --total-timesteps 10240

.\.venv-safe\Scripts\python.exe -m unittest discover -s tests -p test_omnisafe_env.py -v
```

The benchmark uses SafetyPointGoal1-v0 with OmniSafe's PPOLag defaults except
the explicit step budget/epoch size, CPU thread count (1), and local logging
(W&B/TensorBoard off, model saved each epoch). Its default cost limit is 25.
The glucose runner additionally sets one env per adult, 512 steps per env per
epoch, 10 update iterations, batch size 256, observation normalization off,
reward normalization on, cost normalization off, no learning-rate decay, and
initial policy log std -1.0. These are explicit runner settings, not changes
to Monark's defaults. Other OmniSafe algorithm defaults remain in effect.
Requested steps round **up** to a full epoch and both counts are recorded.

OmniSafe writes its resolved config, progress CSV, and checkpoints; the runner
adds CLI/commit metadata, runtime/throughput JSON, and return/cost PNG curves.
On this Windows installation, importing plotting libraries before torch caused
a c10.dll initialization failure; importing torch first resolved it without
changing dependencies.

Do not treat OmniSafe and SB3 runs as numerically equivalent: OmniSafe uses
separate reward/cost critics, different reward normalization, initialization,
optimizer settings, and rollout handling. In version 0.5.0 it resets the env
and episode accumulators at each epoch, discarding incomplete episode tails
from episode statistics. The runner requires at least one full day per env
per epoch. Full experiment design must account for these differences; the
SB3 fixed-penalty/fallback comparison shares more of the training pipeline.

OmniSafe checkpoints are **not** accepted by `run_baselines.py --ppo-run`.
Integration with Keegan's final evaluator remains separate work; no held-out
glucose evaluation or model selection was performed here. CPO remains stretch
work and is not implemented by this runner.

## Installed-source evidence

Paths below are relative to the repo; these are installed pinned sources,
not vendored project files.

- `.venv/Lib/site-packages/stable_baselines3/common/on_policy_algorithm.py:262`
  calls `rollout_buffer.compute_returns_and_advantage(...)`; line 266 then
  calls `callback.on_rollout_end()`. Thus a dual update affects the next
  rollout, not returns already calculated for the current update.
- `.venv/Lib/site-packages/stable_baselines3/common/vec_env/subproc_vec_env.py:57`
  uses `method = env.get_wrapper_attr(data[0])` for worker method calls.
- `.venv/Lib/site-packages/stable_baselines3/common/base_class.py:572` calls
  `self.env.seed(seed)`; `common/vec_env/base_vec_env.py:308` sets
  `self._seeds = [seed + idx for idx in range(self.num_envs)]`.
- `.venv-safe/Lib/site-packages/omnisafe/envs/core.py:106` specifies the six-part
  tensor step result; line 132 specifies reset. Its wrapper flags are declared
  at lines 54–55.
- `.venv-safe/Lib/site-packages/omnisafe/adapter/onpolicy_adapter.py:151` uses
  `self._ep_cost += info.get('original_cost', cost).cpu()`. The sum is raw,
  undiscounted episode cost. `algorithms/on_policy/naive_lagrange/ppo_lag.py:73`
  reads `Jc = self._logger.get_stats('Metrics/EpCost')[0]` for dual updates.
  This is a logged episode-cost mean, not a guarantee for every day; the
  algorithm still uses cost discounting for its cost advantages.
- `.venv-safe/Lib/site-packages/omnisafe/adapter/onpolicy_adapter.py:80` calls
  `obs, _ = self.reset()` at rollout start, following `_reset_log()`.
- `.venv-safe/Lib/site-packages/omnisafe/models/actor/gaussian_learning_actor.py:136`
  exposes a `std` setter that fills the learnable log standard deviation. The
  glucose runner uses it before learning rather than altering library source.

## Local verification on October 25, 2026

These are integration checks, not final scientific results.

- Both pinned environments installed; no requirements file changed.
- Seven main-environment tests and three separate OmniSafe tests passed.
  The main test discovery skips the three OmniSafe tests, which were run
  explicitly in `.venv-safe`. Compilation and `git diff --check` also passed.
- Seed-123 core and agent trajectories matched between environments to
  `rtol=atol=1e-10`, with 480 steps each.
- Plain PPO, fixed penalty (lambda 2), and SB3 Lagrangian (d=12, lr=0.01)
  each completed 20,480 steps on ten adults, run seed 0, W&B disabled.
  Measured throughput was approximately 494, 510, and 520 steps/s respectively;
  these are local timing observations, not controlled performance benchmarks.
- The fallback multiplier progressed 0 → 0.927 → 2.129 → 3.345 → 4.18.
  High training costs drove the increases. This does not show constraint
  satisfaction or superiority over another method.
- All three SB3 models and saved normalization states reloaded successfully;
  two deterministic 480-step episodes at training-check seed 123 matched
  exactly, and rewards were verified to be the original environment rewards.
- OmniSafe SafetyPointGoal1-v0 completed 4,000 steps and saved a plot, at about
  130 steps/s. Its final logged mean cost was 93.25 against budget 25; this
  smoke run did not meet the constraint and is too short for a benchmark claim.
- OmniSafe glucose PPOLag completed 10,240 steps on ten adults, at about
  152 steps/s. Its final logged mean cost was 107.7 against budget 12;
  it also did not meet the constraint in this short run.
- Generated models, logs, JSON verification evidence, and plots are under
  gitignored `runs/`; they are not part of the source changes.
- These smoke runs used an uncommitted working tree. Their commit metadata
  identifies the parent commit, not a complete snapshot of the modified code.
  Commit the reviewed implementation before conducting reportable experiments.
  W&B was disabled for verification; remote logging was not exercised.

Next research work: the longer benchmark and published-curve comparison,
training-seed-only hyperparameter experiments, matched multi-seed Q2 runs,
OmniSafe evaluation integration, paired patient-level analysis, and optionally
CPO after PPO-Lagrangian is established. Confirm the final budget and interim
deadline with the team before treating any setting as the final study design.
