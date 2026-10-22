# Project context (MSML 635 group project)

Title: Safe and Offline Reinforcement Learning for Automated Insulin Dosing in Type 1 Diabetes
Team: Monark Dixit (environment, baselines, reward study), Abhayraj Singh (PPO, PPO-Lagrangian, CPO via OmniSafe), Keegan Sanctis (evaluation harness, offline RL via d3rlpy, cross-cohort generalization)

Simulator: simglucose (Python implementation of the 2008 UVA/Padova T1D simulator), 30 virtual patients: 10 children, 10 adolescents, 10 adults.

Planned MDP (CMDP):
- Observation: last 4 hours of CGM readings and insulin delivered, plus time of day
- Action: continuous insulin rate, clipped to a patient-safe maximum
- Reward: selectable by name (in-range indicator, negative glycemic risk index, asymmetric reward penalizing lows more than highs)
- Cost: 1 for each step with glucose below 70 mg/dL, reported separately from reward
- Termination: only at extreme glucose values (planned: below 40 or above 400 mg/dL), NOT at 70 mg/dL
- Episode: one simulated day with randomized meals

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