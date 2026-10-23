# Project context (MSML 635 group project)

Title: Safe and Offline Reinforcement Learning for Automated Insulin Dosing in Type 1 Diabetes
Team: Monark Dixit (environment, baselines, reward study), Abhayraj Singh (PPO, PPO-Lagrangian, CPO via OmniSafe), Keegan Sanctis (evaluation harness, offline RL via d3rlpy, cross-cohort generalization)

Simulator: simglucose (Python implementation of the 2008 UVA/Padova T1D simulator), 30 virtual patients: 10 children, 10 adolescents, 10 adults.

MDP (CMDP), decided after simglucose source investigation:
- Simulator step: 3 minutes (Dexcom CGM), 480 steps per simulated day
- Observation (agent-facing): last 4 hours of CGM readings (80 values) and insulin delivered (80 values), plus time of day encoded as sin/cos
- Action, two layers:
  - Core env: insulin rate in U/min, clipped only by Insulet pump limits (baselines use this)
  - Agent wrapper: action a in [-1, 0] maps linearly from 0 to patient basal, and a in [0, 1] maps linearly from patient basal to k x basal; k is configurable (default 10), so a=-1 gives 0, a=0 gives basal, and a=1 gives k x basal; patient basal = u2ss * BW / 6000 U/min
- Reward, cost and metrics use TRUE blood glucose, clamped to at least 1 mg/dL; observations use CGM
- Rewards (selectable by name):
  - in_range: +1 if 70 <= BG <= 180, else 0
  - risk: -(risk index of BG) / 100
  - asymmetric: 0 in range; above 180: -(BG - 180) / 220; below 70: -3 * (70 - BG) / 30 (weights configurable)
- Cost: 1 per step with BG < 70 mg/dL
- Termination: only if BG < 10 or BG > 600 mg/dL (simulator validity limits); otherwise truncate at 480 steps
- Early termination compensation: add (remaining steps x worst per-step reward of the active reward function) to the final reward, and (remaining steps) to the final cost
- Policy interface: every method maps (observation, info) -> insulin rate in U/min. RL agents ignore info; the basal-bolus baseline reads meal information from info.

Split: train on adults, test on adolescents and children, with fixed held-out meal scenarios and seeds.

Baselines: simglucose's basal-bolus controller and a tuned PID controller.

Shared interfaces (do not change without team agreement):
1. Environment factory: build env from (patient name, seed, reward name)
2. Policy interface: every method maps observation -> insulin dose
3. Results format: every evaluation writes the same table columns and trace files to results/

Libraries: Python 3.10, simglucose, gymnasium, stable-baselines3, omnisafe, safety-gymnasium, d3rlpy, torch (CPU), pandas, numpy, matplotlib, wandb.

Working rules for the AI assistant:
- Do only what the current prompt asks. Do not create extra files or features.
- Never silently change versions, defaults, or design decisions. List every deviation explicitly.
- When unsure about a library's behavior, read its installed source code and quote the relevant lines with file paths instead of guessing.