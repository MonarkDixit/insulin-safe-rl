# Demo assets

`ppo_risk_s1/` contains the Stable-Baselines3 PPO model used by the live demo.
It was trained with the risk reward, training seed 1, and 300,000 requested
timesteps on the 10 adult patients. It was the best 300k PPO-risk seed in the
adult evaluation, with 83.633333% time in range across the 20 held-out
evaluation seeds.

The folder includes `final_model.zip`, `vecnormalize.pkl`, and the resolved
training `config.yaml`. Load it through the evaluation harness as
`sb3:demo_assets/ppo_risk_s1`.
